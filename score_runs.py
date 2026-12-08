#!/usr/bin/env python3
"""
score_runs.py - re-score every saved sweep run against CORUM with BOTH Jaccard and the MCODE-paper
overlap score, and write one tidy CSV (one row per run) for figures and sensitivity analysis.

No Cytoscape and no MCODE needed. It only reads files:
  1. the cluster files sweep.py saved (one .json per run),
  2. your CORUM file,
  3. the cleaned edge list sweep.py saved (used for the network's protein list and cluster density).

Usage
-----
    conda activate mcode
    python score_runs.py                       # uses the paths in the EDIT THESE block below
    python score_runs.py --clusters-dir results/clusters_null1 --out results/scores_null1.csv

The two scores (for a predicted cluster of size a and a CORUM complex of size b sharing i proteins)
----------------------------------------------------------------------------------------------
    Jaccard  = i / (a + b - i)
    Overlap  = i^2 / (a * b)          (the overlap score from the original MCODE paper)
Jaccard is never lower than Overlap. They are equal when one set sits entirely inside the other.

How the run-level numbers are built (the same logic for both scores)
--------------------------------------------------------------------
    * For every CORUM complex, find its best-scoring cluster.
          mean_best_complex  = average of those best scores (no threshold)
          recall_<t>         = fraction of complexes whose best score is >= t
    * For every cluster, find its best-scoring complex.
          mean_best_cluster  = average of those best scores (no threshold)
          precision_<t>      = fraction of clusters whose best score is >= t
    * f1_<t> = 2 * precision * recall / (precision + recall)
    * complexes_matched_<t> and clusters_matched_<t> are the raw counts behind recall and precision.

Protein-level and matching-based scores (Brohee & van Helden 2006; Nepusz et al. 2012)
--------------------------------------------------------------------------------------
Let T[i][j] be the number of proteins shared by complex i (N_i proteins) and cluster j.
    sn  (clustering-wise sensitivity) = sum_i max_j T[i][j] / sum_i N_i
          for each complex, the most proteins found together in ONE cluster, over all complex proteins
    ppv (positive predictive value)   = sum_j max_i T[i][j] / sum_j T[.][j],   T[.][j] = sum_i T[i][j]
          for each cluster, the most proteins that belong to ONE complex, over all proteins of the
          clusters that touch any complex (clusters sharing nothing with CORUM are left out, as in the paper)
    acc (geometric accuracy)          = sqrt(sn * ppv)
    mmr (maximum matching ratio)      = best one-to-one matching of complexes to clusters, edges weighted by the
          overlap score, total weight divided by the number of complexes. Splitting a complex over several clusters
          is penalised because only one cluster can be matched to each complex. Needs scipy (conda install scipy).
These use every protein, so they have no threshold.
"""

import argparse
import glob
import json
import os
import re
import statistics
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

# =============================================================================
# EDIT THESE
# =============================================================================

CLUSTER_DIR = "results/clusters_real"       # folder of per-run .json files saved by sweep.py
CORUM_FILE = "data/corum_humanComplexes.txt"
EDGES_FILE = None        # None = auto: results/edges_<label>.tsv next to the cluster folder
SWEEP_CSV = None         # None = auto: results/sweep_<label>.csv (only used for a consistency check)
OUT_CSV = "results/scores_jaccard_overlap.csv"

MIN_COMPLEX_SIZE = 3     # keep CORUM complexes with at least this many proteins in the network
                         # (keep this equal to sweep.py so the same complexes are scored)
TOP_N_CLUSTERS = 25      # also report the mean MCODE score of the N highest-scoring clusters (mean_mcode_score_top<N>)
JACCARD_THRESHOLDS = []
OVERLAP_THRESHOLDS = [0.2, 0.3]

# =============================================================================


def norm(name):
    return str(name).strip().upper()


# ---------------------------------------------------------------- data loading


def load_network(edges_path):
    """Return (set of protein names, adjacency dict) from the cleaned edge list."""
    df = pd.read_csv(edges_path, sep="\t", dtype=str)
    if not {"source", "target"}.issubset(df.columns):
        raise SystemExit(f"{edges_path} needs 'source' and 'target' columns; found {list(df.columns)}")
    adj = defaultdict(set)
    for a, b in zip(df["source"].map(norm), df["target"].map(norm)):
        if a != b:
            adj[a].add(b)
            adj[b].add(a)
    return set(adj), adj


def load_corum(path, network_genes, min_size):
    """Same CORUM handling as sweep.py: human only, gene symbols, in-network, >= min_size, deduplicated."""
    print(f"Reading CORUM:         {path}")
    df = pd.read_csv(path, sep="\t", dtype=str)
    org_col = next((c for c in df.columns if c.lower() == "organism"), None)
    if org_col is not None:
        human = df[df[org_col].fillna("").str.contains("human|sapiens", case=False)]
        if len(human) > 0:
            df = human
    cands = [c for c in df.columns if "gene" in c.lower() and "subunit" in c.lower()]
    if not cands:
        raise SystemExit(f"Could not find the gene-name column in the CORUM file. Columns: {list(df.columns)}")
    gene_col = cands[0]
    seen, complexes = set(), []
    for raw in df[gene_col].dropna():
        genes = {norm(g) for g in str(raw).replace(",", ";").split(";") if g.strip()}
        in_net = frozenset(genes & network_genes)
        if len(in_net) >= min_size and in_net not in seen:
            seen.add(in_net)
            complexes.append(in_net)
    print(f"  gene-name column {gene_col!r}; complexes kept: {len(complexes):,} "
          f"(>= {min_size} proteins in the network, duplicates removed)")
    if not complexes:
        raise SystemExit("No CORUM complexes overlap the network. Check gene-symbol naming.")
    return complexes


def load_run(path):
    with open(path) as fh:
        data = json.load(fh)
    raw = data["clusters"] if isinstance(data, dict) else data
    params = data.get("params", {}) if isinstance(data, dict) else {}
    clusters = [{"score": float(c.get("score", float("nan"))),
                 "nodes": frozenset(norm(n) for n in c["nodes"])} for c in raw]
    return params, clusters


def params_from_run_id(run_id):
    """Fallback if a file has no params: parse 'real_vwp0.2_k2_h1_f0'."""
    m = re.search(r"vwp([\d.]+)_k(\d+)_h([01])_f([01])", run_id)
    if not m:
        return {}
    return dict(vwp=float(m.group(1)), kcore=int(m.group(2)),
                haircut=m.group(3) == "1", fluff=m.group(4) == "1")


# -------------------------------------------------------------------- scoring


def pair_scores(i, a, b):
    """Jaccard and overlap score for a cluster of size a, complex of size b, sharing i proteins."""
    return i / (a + b - i), (i * i) / (a * b)


def score_run(csets, complexes):
    """Best Jaccard/overlap per complex and per cluster."""
    g2c = defaultdict(list)
    for k, s in enumerate(csets):
        for g in s:
            g2c[g].append(k)
    best_complex = {"jaccard": [], "overlap": []}
    best_cluster = {"jaccard": [0.0] * len(csets), "overlap": [0.0] * len(csets)}
    for cset in complexes:
        shared = defaultdict(int)
        for g in cset:
            for k in g2c.get(g, ()):
                shared[k] += 1
        b = len(cset)
        bj = bo = 0.0
        for k, i in shared.items():
            j, o = pair_scores(i, len(csets[k]), b)
            if j > bj:
                bj = j
            if o > bo:
                bo = o
            if j > best_cluster["jaccard"][k]:
                best_cluster["jaccard"][k] = j
            if o > best_cluster["overlap"][k]:
                best_cluster["overlap"][k] = o
        best_complex["jaccard"].append(bj)
        best_complex["overlap"].append(bo)
    return best_complex, best_cluster


def shared_counts(csets, complexes):
    """Sparse contingency table: for each complex, {cluster index: number of shared proteins}."""
    g2c = defaultdict(list)
    for k, st in enumerate(csets):
        for g in st:
            g2c[g].append(k)
    table = []
    for cset in complexes:
        shared = defaultdict(int)
        for g in cset:
            for k in g2c.get(g, ()):
                shared[k] += 1
        table.append(shared)
    return table


_WARNED_SCIPY = False


def sn_ppv_acc_mmr(csets, complexes):
    """Brohee & van Helden Sn / PPV / Acc and the Nepusz et al. maximum matching ratio."""
    global _WARNED_SCIPY
    nan = float("nan")
    table = shared_counts(csets, complexes)
    n_c = len(complexes)
    total_complex_prot = sum(len(c) for c in complexes)
    col_max = defaultdict(int)       # max_i T[i][j]
    col_sum = defaultdict(int)       # sum_i T[i][j]
    row_max_sum = 0
    for shared in table:
        if shared:
            row_max_sum += max(shared.values())
        for k, v in shared.items():
            col_sum[k] += v
            if v > col_max[k]:
                col_max[k] = v
    sn = row_max_sum / total_complex_prot if total_complex_prot else nan
    denom = sum(col_sum.values())
    ppv = sum(col_max.values()) / denom if denom else nan
    acc = (sn * ppv) ** 0.5 if denom and total_complex_prot else nan

    mmr = nan
    if not csets:
        mmr = 0.0
    else:
        try:
            from scipy.optimize import linear_sum_assignment
        except ImportError:
            if not _WARNED_SCIPY:
                print("  NOTE: scipy is not installed, so mmr is left empty. Install it with: conda install scipy")
                _WARNED_SCIPY = True
        else:
            rows = [i for i, sh in enumerate(table) if sh]
            cols = sorted({k for sh in table for k in sh})
            if not rows:
                mmr = 0.0
            else:
                cidx = {k: n for n, k in enumerate(cols)}
                w = np.zeros((len(rows), len(cols)))
                for r, i in enumerate(rows):
                    b = len(complexes[i])
                    for k, v in table[i].items():
                        w[r, cidx[k]] = v * v / (b * len(csets[k]))
                ri, ci = linear_sum_assignment(w, maximize=True)
                mmr = float(w[ri, ci].sum()) / n_c
    return {"sn": sn, "ppv": ppv, "acc": acc, "mmr": mmr}


def cluster_density(nodes, adj):
    n = len(nodes)
    if n < 2:
        return 0.0
    e = sum(len(adj.get(g, frozenset()) & nodes) for g in nodes) / 2
    return 2 * e / (n * (n - 1))


def build_row(run_id, label, params, clusters, complexes, adj, n_network_nodes):
    csets = [c["nodes"] for c in clusters]
    best_complex, best_cluster = score_run(csets, complexes)
    sizes = [len(s) for s in csets]
    clustered = set().union(*csets) if csets else set()
    nan = float("nan")
    row = {
        "run_id": run_id, "network": label,
        "vwp": params.get("vwp"), "kcore": params.get("kcore"),
        "haircut": params.get("haircut"), "fluff": params.get("fluff"),
        "n_clusters": len(csets),
        "n_clustered_nodes": len(clustered),
        "coverage": len(clustered) / n_network_nodes,
        "mean_size": statistics.mean(sizes) if sizes else nan,
        "median_size": statistics.median(sizes) if sizes else nan,
        "max_size": max(sizes) if sizes else 0,
        "mean_density": statistics.mean(cluster_density(s, adj) for s in csets) if csets else nan,
        "mean_mcode_score": statistics.mean(c["score"] for c in clusters) if clusters else nan,
        "max_mcode_score": max((c["score"] for c in clusters), default=nan),
        "median_mcode_score": statistics.median(c["score"] for c in clusters) if clusters else nan,
        f"mean_mcode_score_top{TOP_N_CLUSTERS}": (
            statistics.mean(sorted((c["score"] for c in clusters), reverse=True)[:TOP_N_CLUSTERS]) if clusters else nan),
        "n_complexes_eval": len(complexes),
    }
    row.update(sn_ppv_acc_mmr(csets, complexes))
    for metric, thresholds in (("jaccard", JACCARD_THRESHOLDS), ("overlap", OVERLAP_THRESHOLDS)):
        bc, bk = best_complex[metric], best_cluster[metric]
        row[f"{metric}_mean_best_complex"] = statistics.mean(bc)
        row[f"{metric}_mean_best_cluster"] = statistics.mean(bk) if bk else nan
        for t in thresholds:
            n_c = sum(x >= t for x in bc)
            n_k = sum(x >= t for x in bk)
            recall = n_c / len(bc)
            precision = n_k / len(bk) if bk else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
            row[f"{metric}_recall_{t}"] = recall
            row[f"{metric}_precision_{t}"] = precision
            row[f"{metric}_f1_{t}"] = f1
            row[f"{metric}_complexes_matched_{t}"] = n_c
            row[f"{metric}_clusters_matched_{t}"] = n_k
    return row


# ----------------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser(description="Score saved MCODE sweep runs with Jaccard and overlap score.")
    ap.add_argument("--clusters-dir", default=CLUSTER_DIR)
    ap.add_argument("--corum", default=CORUM_FILE)
    ap.add_argument("--edges", default=EDGES_FILE)
    ap.add_argument("--sweep-csv", default=SWEEP_CSV)
    ap.add_argument("--out", default=OUT_CSV)
    ap.add_argument("--min-complex-size", type=int, default=MIN_COMPLEX_SIZE)
    args = ap.parse_args()

    cdir = args.clusters_dir.rstrip("/\\")
    if not os.path.isdir(cdir):
        raise SystemExit(f"Cluster folder not found: {cdir}\nEdit CLUSTER_DIR at the top of this script "
                         "or pass --clusters-dir.")
    files = sorted(glob.glob(os.path.join(cdir, "*.json")))
    if not files:
        raise SystemExit(f"No .json run files in {cdir}")
    results_dir = os.path.dirname(cdir) or "."
    label = os.path.basename(cdir).replace("clusters_", "", 1)
    edges_path = args.edges or os.path.join(results_dir, f"edges_{label}.tsv")
    if not os.path.exists(edges_path):
        raise SystemExit(f"Edge list not found: {edges_path}\nsweep.py saves it as results/edges_<label>.tsv "
                         "when it runs. Set EDGES_FILE at the top of this script or pass --edges.")
    if not os.path.exists(args.corum):
        raise SystemExit(f"CORUM file not found: {args.corum}\nEdit CORUM_FILE at the top or pass --corum.")

    print(f"Reading network:       {edges_path}")
    nodes, adj = load_network(edges_path)
    print(f"  {len(nodes):,} proteins")
    complexes = load_corum(args.corum, nodes, args.min_complex_size)

    print(f"\nScoring {len(files)} run(s) from {cdir} ...")
    rows = []
    for n, path in enumerate(files, 1):
        run_id = os.path.splitext(os.path.basename(path))[0]
        params, clusters = load_run(path)
        if not params or any(k not in params for k in ("vwp", "kcore", "haircut", "fluff")):
            params = {**params_from_run_id(run_id), **params}
        rows.append(build_row(run_id, label, params, clusters, complexes, adj, len(nodes)))
        print(f"  [{n}/{len(files)}] {run_id}", flush=True)

    df = pd.DataFrame(rows).sort_values(["haircut", "fluff", "kcore", "vwp"], na_position="last",
                                        ascending=[False, True, True, True]).reset_index(drop=True)
    num_cols = df.select_dtypes(include=[float]).columns
    df[num_cols] = df[num_cols].round(6)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"\nWrote {len(df)} rows x {len(df.columns)} columns to {args.out}")

    # consistency check against sweep.py's own Jaccard numbers
    sweep_csv = args.sweep_csv or os.path.join(results_dir, f"sweep_{label}.csv")
    if os.path.exists(sweep_csv):
        sw = pd.read_csv(sweep_csv)
        m = df.merge(sw, on="run_id", suffixes=("", "_sweep"))
        diffs = []
        if "mean_best_jaccard" in m:
            diffs.append(("mean best Jaccard", (m["jaccard_mean_best_complex"] - m["mean_best_jaccard"]).abs().max()))
        for t in JACCARD_THRESHOLDS:
            for name, ours in (("recall", f"jaccard_recall_{t}"), ("precision", f"jaccard_precision_{t}")):
                theirs = f"{name}_j{t}"
                if theirs in m and ours in m:
                    diffs.append((f"{name} at Jaccard {t}", (m[ours] - m[theirs]).abs().max()))
        print(f"\nCheck against {sweep_csv} ({len(m)} runs in common):")
        for name, d in diffs:
            print(f"  {name:<28} largest difference {d:.2e}")
        if diffs and max(d for _, d in diffs) < 1e-5:
            print("  Jaccard numbers agree with sweep.py's own scoring.")
        elif diffs:
            print("  WARNING: these differ. Check that CORUM_FILE and MIN_COMPLEX_SIZE match what sweep.py used.")
    else:
        print(f"\n(no {sweep_csv} found, so the consistency check was skipped)")


if __name__ == "__main__":
    main()
