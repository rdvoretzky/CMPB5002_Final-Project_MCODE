#!/usr/bin/env python3
"""
sweep.py - MCODE parameter sweep driver (Cytoscape + py4cytoscape)

What it does
------------
1. Loads the STRING physical-interaction network (confidence >= 700), using gene symbols as node names.
2. Loads CORUM human complexes (the benchmark).
3. For each parameter setting in the chosen grid:
     - runs MCODE inside Cytoscape,
     - reads the clusters back,
     - scores them against CORUM (Jaccard overlap) and computes cluster statistics,
     - appends ONE ROW to a results CSV (so a crash never loses finished runs).
4. Re-running the same command skips runs already in the CSV (resume).

Typical use (Cytoscape must be open and running for everything except --check-data)
------------------------------------------------------------------------------------
    conda activate mcode
    python sweep.py --check-data              # loads data only, no Cytoscape needed
    python sweep.py --mode default            # 1 run at MCODE defaults (validate against the GUI!)
    python sweep.py --mode test               # 2 x 2 test grid (4 runs)
    python sweep.py --mode recommended        # 23 runs
    python sweep.py --mode full               # 80 runs
    python sweep.py --mode default --rewire 1 # same, on degree-preserving rewired "null" network 1
    python sweep.py --mode single --vwp 0.3 --kcore 3 --haircut true --fluff false

Outputs (in ./results by default)
---------------------------------
    sweep_<label>.csv              one row per run (this is the table you analyse)
    clusters_<label>/<run_id>.json the raw clusters from every run (lets you re-score later)
    environment_<label>.json       software versions and settings, for your Methods section

<label> is "real" for the true network and "null<seed>" for rewired networks.
"""

import argparse
import csv
import itertools
import json
import os
import statistics
import sys
import time
from collections import defaultdict
from datetime import datetime

import numpy as np
import pandas as pd

# =============================================================================
# SETTINGS YOU MAY WANT TO EDIT
# =============================================================================

# --- input files (override on the command line with --links / --info / --corum) ---
STRING_LINKS = "data/cytoscape_physical_links.txt"
STRING_INFO = "data/9606.protein.info.v12.0.txt"
CORUM_FILE = "data/corum_humanComplexes.txt"
OUT_DIR = "results"

# --- preprocessing ---
MIN_STRING_SCORE = 700          # STRING combined_score; 700 == confidence 0.700
MIN_COMPLEX_SIZE = 3            # CORUM complexes need >= this many proteins present in the network
EXPECTED_EDGES = 86519          # from your own preprocessing; only used to print a sanity check
EXPECTED_NODES = 10746

# --- the parameter grid ---
DEFAULTS = dict(vwp=0.2, kcore=2, haircut=True, fluff=True)   # Cytoscape MCODE defaults
VWP_VALUES = [0, 0.01, 0.02, 0.03, 0.04, 0.05]       
# "node score cutoff" in Cytoscape's MCODE
KCORE_VALUES = [1, 2, 3, 4, 5, 6, 7]
TEST_VWP_VALUES = [0.1, 0.2]
TEST_KCORE_VALUES = [2, 4]

# --- MCODE settings held fixed in every run ---
DEGREE_CUTOFF = 2
MAX_DEPTH = 100
FLUFF_NODE_DENSITY_CUTOFF = 0.1

# --- evaluation ---
THRESHOLDS = [0.3, 0.5, 0.7]     # Jaccard cutoffs for "this cluster matches this complex"
PRIMARY_THRESHOLD = 0.5          # the one used in the progress printout / final summary

# =============================================================================
# DATA LOADING
# =============================================================================


def norm(name):
    """Normalise a gene symbol so STRING and CORUM names can be compared."""
    return str(name).strip().upper()


def canonicalize(df, verbose=True):
    """Upper-case names, drop self-loops, treat edges as undirected, drop duplicates."""
    a = df["source"].map(norm).to_numpy(dtype=str)
    b = df["target"].map(norm).to_numpy(dtype=str)
    lo = np.where(a < b, a, b)
    hi = np.where(a < b, b, a)
    out = pd.DataFrame({"source": lo, "target": hi})
    n_self = int((out["source"] == out["target"]).sum())
    out = out[out["source"] != out["target"]]
    n_before = len(out)
    out = out.drop_duplicates().reset_index(drop=True)
    if verbose:
        print(f"  self-loops removed: {n_self:,}; duplicate edges removed: {n_before - len(out):,} "
              "(STRING lists each pair in both directions, so this is normally about half the rows)")
    return out


def load_edges_string(links_path, info_path, min_score):
    """Read the raw STRING physical links file and map protein IDs to gene symbols."""
    print(f"Reading STRING links:  {links_path}")
    links = pd.read_csv(links_path, sep=r"\s+")
    need = {"protein1", "protein2", "combined_score"}
    if not need.issubset(links.columns):
        raise SystemExit(f"Links file needs columns {sorted(need)}; found {list(links.columns)}")
    n_raw = len(links)
    links = links[links["combined_score"] >= min_score]
    n_conf = len(links)

    print(f"Reading STRING info:   {info_path}")
    info = pd.read_csv(info_path, sep="\t")
    id_col = info.columns[0]  # '#string_protein_id'
    if "preferred_name" not in info.columns:
        raise SystemExit(f"Info file needs a 'preferred_name' column; found {list(info.columns)}")
    name_map = dict(zip(info[id_col], info["preferred_name"]))

    df = pd.DataFrame({
        "source": links["protein1"].map(name_map),
        "target": links["protein2"].map(name_map),
    })
    n_unmapped = int(df.isna().any(axis=1).sum())
    df = df.dropna()
    edges = canonicalize(df)
    print(f"  raw rows: {n_raw:,}; score >= {min_score}: {n_conf:,}; "
          f"rows lacking a gene symbol: {n_unmapped:,}")
    return edges


def load_edges_csv(path, info_path=None):
    """
    Read an edge list you already preprocessed (for example, exported from Cytoscape).
    Accepted layouts:
      1. a .sif file (Cytoscape: File > Export > Network to File > SIF): "A interaction B"
      2. a table with 'source' and 'target' columns
      3. a Cytoscape edge-table export with a 'name' or 'shared name' column like "A (pp) B"
    If the names are STRING IDs (9606.ENSP...), they are converted to gene symbols using --info.
    """
    print(f"Reading edge list:     {path}")
    low = path.lower()
    if low.endswith(".sif"):
        rows = []
        with open(path) as fh:
            for line in fh:
                parts = line.split()
                if len(parts) >= 3:                    # lines with one name are isolated nodes
                    rows.append((parts[0], parts[-1]))
        df = pd.DataFrame(rows, columns=["source", "target"])
        print("  detected: SIF file")
    else:
        sep = "\t" if low.endswith((".tsv", ".txt")) else ","
        raw = pd.read_csv(path, sep=sep, dtype=str)
        cols = {c.lower(): c for c in raw.columns}
        if "source" in cols and "target" in cols:
            df = raw[[cols["source"], cols["target"]]].set_axis(["source", "target"], axis=1)
            print("  detected: 'source' and 'target' columns")
        else:
            name_col = cols.get("shared name") or cols.get("name")
            parsed = None
            if name_col is not None:
                parsed = raw[name_col].str.extract(r"^(\S+) \([^)]*\) (\S+)$")
            if parsed is None or parsed.isna().all().all():
                raise SystemExit("Could not find the two protein names per edge.\n"
                                 f"Columns in the file: {list(raw.columns)}\n"
                                 "Use a SIF export, or a file with 'source' and 'target' columns.")
            df = parsed.set_axis(["source", "target"], axis=1).dropna()
            print(f"  detected: Cytoscape edge-table column {name_col!r} ('A (interaction) B')")

    looks_string = df["source"].astype(str).str.startswith("9606.").mean() > 0.5
    if looks_string:
        if not info_path or not os.path.exists(info_path):
            raise SystemExit("Node names look like STRING IDs (9606.ENSP...), but the STRING protein info "
                             f"file was not found at {info_path!r}.\nRe-run with "
                             "--info <path to your protein.info file> so they can be converted to gene symbols.")
        info = pd.read_csv(info_path, sep="\t")
        name_map = dict(zip(info[info.columns[0]], info["preferred_name"]))
        n0 = len(df)
        df = pd.DataFrame({"source": df["source"].map(name_map), "target": df["target"].map(name_map)}).dropna()
        print(f"  converted STRING IDs to gene symbols; edges without a symbol dropped: {n0 - len(df):,}")
    print(f"  edges read: {len(df):,}")
    return canonicalize(df)


def rewire_edges(edges, seed):
    """Degree-preserving random rewiring (the 'null' network)."""
    import networkx as nx
    G = nx.from_pandas_edgelist(edges, "source", "target")
    n_swaps = 10 * G.number_of_edges()
    print(f"Rewiring network (seed {seed}): {n_swaps:,} edge swaps ... ", end="", flush=True)
    nx.double_edge_swap(G, nswap=n_swaps, max_tries=n_swaps * 100, seed=seed)
    print("done")
    return canonicalize(pd.DataFrame(list(G.edges()), columns=["source", "target"]), verbose=False)


def load_corum(path, network_genes, min_size, gene_col=None):
    """Return {complex_id: frozenset(genes in network)} for human CORUM complexes."""
    print(f"Reading CORUM:         {path}")
    df = pd.read_csv(path, sep="\t", dtype=str)
    org_col = next((c for c in df.columns if c.lower() == "organism"), None)
    if org_col is not None:
        human = df[df[org_col].fillna("").str.contains("human|sapiens", case=False)]
        if len(human) > 0:
            df = human
    if gene_col is None:
        cands = [c for c in df.columns if "gene" in c.lower() and "subunit" in c.lower()]
        if not cands:
            raise SystemExit("Could not find the gene-name column in the CORUM file.\n"
                             f"Columns are: {list(df.columns)}\n"
                             "Re-run with --corum-gene-col \"<column name>\".")
        gene_col = cands[0]
    print(f"  using gene-name column: {gene_col!r}")

    complexes, seen = {}, set()
    all_genes, mapped = set(), set()
    n_total = 0
    for idx, raw in df[gene_col].items():
        if pd.isna(raw):
            continue
        genes = {norm(g) for g in str(raw).replace(",", ";").split(";") if g.strip()}
        if not genes:
            continue
        n_total += 1
        all_genes |= genes
        in_net = genes & network_genes
        mapped |= in_net
        if len(in_net) >= min_size:
            fs = frozenset(in_net)
            if fs not in seen:          # CORUM contains many identical/redundant complexes
                seen.add(fs)
                complexes[f"corum{idx}"] = fs
    pct = 100 * len(mapped) / max(1, len(all_genes))
    print(f"  CORUM complexes read: {n_total:,}; distinct genes: {len(all_genes):,}; "
          f"found in network: {len(mapped):,} ({pct:.1f}%)")
    print(f"  complexes kept (>= {min_size} proteins in network, duplicates removed): {len(complexes):,}")
    if not complexes:
        raise SystemExit("No CORUM complexes overlap the network. Check gene-symbol naming.")
    return complexes


def build_adjacency(edges):
    adj = defaultdict(set)
    for a, b in zip(edges["source"], edges["target"]):
        adj[a].add(b)
        adj[b].add(a)
    return adj


# =============================================================================
# THE PARAMETER GRID
# =============================================================================


def build_runs(mode, args):
    """Return the list of parameter dictionaries to run for a given mode."""
    d = DEFAULTS
    if mode == "default":
        return [dict(d)]
    if mode == "single":
        return [dict(vwp=args.vwp, kcore=args.kcore, haircut=args.haircut, fluff=args.fluff)]
    if mode == "test":     # 2 x 2
        return [dict(d, vwp=v, kcore=k)
                for v, k in itertools.product(TEST_VWP_VALUES, TEST_KCORE_VALUES)]
    if mode == "recommended":   # full VWP x k-core grid + 3 haircut/fluff toggles = 23
        runs = [dict(d, vwp=v, kcore=k) for v, k in itertools.product(VWP_VALUES, KCORE_VALUES)]
        runs += [dict(d, haircut=h, fluff=f) for h, f in [(False, False), (True, True), (False, True)]]
        return runs
    if mode == "grid":     # VWP x k-core only, haircut on and fluff off
        return [dict(vwp=v, kcore=k, haircut=True, fluff=False)
                for v, k in itertools.product(VWP_VALUES, KCORE_VALUES)]
    if mode == "full":     # everything crossed: 5 x 4 x 2 x 2 = 80
        return [dict(vwp=v, kcore=k, haircut=h, fluff=f)
                for v, k, h, f in itertools.product(VWP_VALUES, KCORE_VALUES, [True, False], [False, True])]
    raise SystemExit(f"Unknown mode {mode!r}")


def make_run_id(label, p):
    return f"{label}_vwp{p['vwp']}_k{p['kcore']}_h{int(p['haircut'])}_f{int(p['fluff'])}"


# =============================================================================
# CYTOSCAPE / MCODE
# =============================================================================


def connect_cytoscape():
    try:
        import py4cytoscape as p4c
    except ImportError:
        raise SystemExit("py4cytoscape is not installed in this environment.\n"
                         "  conda activate mcode\n"
                         "  conda install -c conda-forge py4cytoscape   (or: pip install py4cytoscape)")
    try:
        p4c.cytoscape_ping()
    except Exception as e:
        raise SystemExit("Could not reach Cytoscape. Open Cytoscape, wait for it to finish "
                         f"starting, leave it running, then try again.\n({e})")
    try:
        p4c.install_app("MCODE")   # harmless if already installed; needs internet if not
    except Exception as e:
        print(f"  (note: could not confirm the MCODE app is installed: {e})")
    return p4c


def load_network_into_cytoscape(p4c, edges, label, work_dir):
    """Send the edge list to Cytoscape; returns the network SUID."""
    os.makedirs(work_dir, exist_ok=True)
    path = os.path.abspath(os.path.join(work_dir, f"edges_{label}.tsv"))
    edges[["source", "target"]].to_csv(path, sep="\t", index=False)
    print(f"Loading network into Cytoscape ({len(edges):,} edges) ... ", end="", flush=True)
    try:
        res = p4c.import_network_from_tabular_file(
            path, first_row_as_column_names=True, start_load_row=1,
            column_type_list="s,t", delimiters="\t")
        net_suid = res["networks"][0]
    except Exception as e:
        print(f"\n  file import failed ({e}); trying data-frame import instead ... ", end="", flush=True)
        df = edges[["source", "target"]].copy()
        df["interaction"] = "pp"
        net_suid = p4c.create_network_from_data_frames(
            edges=df, title=f"mcode_sweep_{label}", collection=f"mcode_sweep_{label}")
    p4c.set_current_network(net_suid)
    print("done")
    try:
        n_nodes, n_edges = p4c.get_node_count(net_suid), p4c.get_edge_count(net_suid)
        print(f"  Cytoscape reports {n_nodes:,} nodes and {n_edges:,} edges")
        if n_edges != len(edges):
            print(f"  WARNING: expected {len(edges):,} edges - check how Cytoscape read the file")
    except Exception:
        pass
    return net_suid


def get_suid_to_name(p4c, net_suid):
    nodes = p4c.get_table_columns(table="node", columns=["name"], network=net_suid)
    if "SUID" in nodes.columns:
        keys = nodes["SUID"]
    else:
        keys = nodes.index
    return {int(k): norm(v) for k, v in zip(keys, nodes["name"])}


def run_mcode_once(p4c, params, suid_to_name, retries=1):
    """Run MCODE with the given parameters; return a list of {'score', 'seed', 'nodes'}."""
    cmd = ("mcode cluster"
           f" degreeCutoff={DEGREE_CUTOFF}"
           f" fluff={str(params['fluff']).lower()}"
           f" fluffNodeDensityCutoff={FLUFF_NODE_DENSITY_CUTOFF}"
           f" haircut={str(params['haircut']).lower()}"
           " includeLoops=false"
           f" kCore={params['kcore']}"
           f" maxDepthFromStart={MAX_DEPTH}"
           " network=current"
           f" nodeScoreCutoff={params['vwp']}"
           " scope=NETWORK")
    last_err = None
    for attempt in range(retries + 1):
        try:
            res = p4c.commands.commands_post(cmd)
            raw = res.get("clusters", []) if isinstance(res, dict) else []
            clusters, n_missing = [], 0
            for c in raw:
                names = []
                for suid in c.get("nodes", []):
                    nm = suid_to_name.get(int(suid))
                    if nm is None:
                        n_missing += 1
                    else:
                        names.append(nm)
                if names:
                    clusters.append({
                        "score": float(c.get("score", float("nan"))),
                        "seed": suid_to_name.get(int(c["seedNode"])) if "seedNode" in c else None,
                        "nodes": names,
                    })
            if n_missing:
                print(f" (warning: {n_missing} cluster nodes could not be mapped to names)", end="")
            return clusters
        except Exception as e:     # noqa: BLE001
            last_err = e
            time.sleep(2)
    raise RuntimeError(f"MCODE call failed: {last_err}")


def remove_mcode_columns(p4c, net_suid):
    """MCODE adds columns to the node table every run; remove them so the table doesn't pile up."""
    try:
        for col in p4c.get_table_column_names(table="node", network=net_suid):
            if col.startswith("MCODE::"):
                p4c.delete_table_column(col, table="node", network=net_suid)
    except Exception:
        pass


# =============================================================================
# EVALUATION
# =============================================================================


def cluster_density(nodes, adj):
    n = len(nodes)
    if n < 2:
        return 0.0
    e = sum(len(adj.get(g, frozenset()) & nodes) for g in nodes) / 2
    return 2 * e / (n * (n - 1))


def evaluate(clusters, complexes, adj, n_network_nodes):
    """Compute all metrics for one run. `clusters` = list of {'score','nodes'}."""
    csets = [set(c["nodes"]) for c in clusters]
    g2c = defaultdict(list)
    for i, s in enumerate(csets):
        for g in s:
            g2c[g].append(i)

    best_for_complex = []
    best_for_cluster = [0.0] * len(csets)
    for cset in complexes.values():
        cand = set()
        for g in cset:
            cand.update(g2c.get(g, ()))
        best = 0.0
        for i in cand:
            inter = len(cset & csets[i])
            j = inter / (len(cset) + len(csets[i]) - inter)
            if j > best:
                best = j
            if j > best_for_cluster[i]:
                best_for_cluster[i] = j
        best_for_complex.append(best)

    nan = float("nan")
    sizes = [len(s) for s in csets]
    clustered = set().union(*csets) if csets else set()
    row = {
        "n_clusters": len(csets),
        "n_clustered_nodes": len(clustered),
        "coverage": len(clustered) / n_network_nodes,
        "mean_size": statistics.mean(sizes) if sizes else nan,
        "median_size": statistics.median(sizes) if sizes else nan,
        "max_size": max(sizes) if sizes else 0,
        "mean_density": statistics.mean(cluster_density(s, adj) for s in csets) if csets else nan,
        "mean_score": statistics.mean(c["score"] for c in clusters) if clusters else nan,
        "n_complexes_eval": len(complexes),
        "mean_best_jaccard": statistics.mean(best_for_complex),
    }
    for t in THRESHOLDS:
        recall = sum(b >= t for b in best_for_complex) / len(best_for_complex)
        precision = (sum(b >= t for b in best_for_cluster) / len(csets)) if csets else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        row[f"recall_j{t}"] = recall
        row[f"precision_j{t}"] = precision
        row[f"f1_j{t}"] = f1
    return row


def csv_fieldnames():
    names = ["run_id", "network", "vwp", "kcore", "haircut", "fluff",
             "n_clusters", "n_clustered_nodes", "coverage", "mean_size", "median_size",
             "max_size", "mean_density", "mean_score", "n_complexes_eval", "mean_best_jaccard"]
    for t in THRESHOLDS:
        names += [f"recall_j{t}", f"precision_j{t}", f"f1_j{t}"]
    return names + ["runtime_sec", "timestamp"]


def append_row(csv_path, row):
    new = not os.path.exists(csv_path)
    with open(csv_path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=csv_fieldnames())
        if new:
            w.writeheader()
        w.writerow(row)


def completed_run_ids(csv_path):
    if not os.path.exists(csv_path):
        return set()
    return set(pd.read_csv(csv_path)["run_id"])


# =============================================================================
# MAIN
# =============================================================================


def str2bool(s):
    if isinstance(s, bool):
        return s
    if s.lower() in ("true", "t", "yes", "1"):
        return True
    if s.lower() in ("false", "f", "no", "0"):
        return False
    raise argparse.ArgumentTypeError("use true or false")


def parse_args():
    p = argparse.ArgumentParser(description="MCODE parameter sweep via Cytoscape.")
    p.add_argument("--mode", default="test",
                   choices=["default", "test", "grid", "recommended", "full", "single"],
                   help="which set of runs to do (default: test)")
    p.add_argument("--check-data", action="store_true",
                   help="only load and summarise the data; does not need Cytoscape")
    p.add_argument("--rewire", type=int, default=None, metavar="SEED",
                   help="degree-preserving rewire with this seed (null network)")
    p.add_argument("--links", default=STRING_LINKS)
    p.add_argument("--info", default=STRING_INFO)
    p.add_argument("--edges-csv", default=None,
                   help="use an already-filtered edge list with source,target columns instead of STRING files")
    p.add_argument("--corum", default=CORUM_FILE)
    p.add_argument("--corum-gene-col", default=None)
    p.add_argument("--min-score", type=int, default=MIN_STRING_SCORE)
    p.add_argument("--out", default=OUT_DIR)
    # only used with --mode single
    p.add_argument("--vwp", type=float, default=DEFAULTS["vwp"])
    p.add_argument("--kcore", type=int, default=DEFAULTS["kcore"])
    p.add_argument("--haircut", type=str2bool, default=DEFAULTS["haircut"])
    p.add_argument("--fluff", type=str2bool, default=DEFAULTS["fluff"])
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    # The label names the output files and run IDs. A non-default confidence cutoff gets its own
    # label so runs at different thresholds never overwrite or skip each other.
    conf = "" if args.min_score == MIN_STRING_SCORE else f"_conf{args.min_score}"
    label = ("real" if args.rewire is None else f"null{args.rewire}") + conf

    # ---- data ----
    if args.edges_csv:
        edges = load_edges_csv(args.edges_csv, args.info)
    else:
        edges = load_edges_string(args.links, args.info, args.min_score)
    nodes = set(edges["source"]) | set(edges["target"])
    print(f"Network after cleaning: {len(edges):,} edges, {len(nodes):,} nodes "
          f"(your preprocessing reported {EXPECTED_EDGES:,} and {EXPECTED_NODES:,}; "
          "only meaningful at the 700 cutoff)")
    print("  isolated nodes: 0 (nodes are built from the edge list, so none can exist)")
    if args.rewire is not None:
        edges = rewire_edges(edges, args.rewire)
    complexes = load_corum(args.corum, nodes, MIN_COMPLEX_SIZE, args.corum_gene_col)
    adj = build_adjacency(edges)

    if args.check_data:
        print("\nData check finished. No Cytoscape needed for this step.")
        return

    # ---- which runs? ----
    runs = build_runs(args.mode, args)
    csv_path = os.path.join(args.out, f"sweep_{label}.csv")
    cluster_dir = os.path.join(args.out, f"clusters_{label}")
    os.makedirs(cluster_dir, exist_ok=True)
    done = completed_run_ids(csv_path)
    todo = [r for r in runs if make_run_id(label, r) not in done]
    print(f"\nMode '{args.mode}': {len(runs)} runs requested, {len(runs) - len(todo)} already done, "
          f"{len(todo)} to do.\n")
    if not todo:
        return

    # ---- Cytoscape ----
    p4c = connect_cytoscape()
    try:
        env = {"python": sys.version, "py4cytoscape": getattr(p4c, "__version__", "unknown"),
               "cytoscape": p4c.cytoscape_version_info(), "date": datetime.now().isoformat(),
               "fixed_mcode_settings": dict(degreeCutoff=DEGREE_CUTOFF, maxDepthFromStart=MAX_DEPTH,
                                            fluffNodeDensityCutoff=FLUFF_NODE_DENSITY_CUTOFF),
               "min_string_score": args.min_score, "min_complex_size": MIN_COMPLEX_SIZE,
               "n_edges": len(edges), "n_nodes": len(nodes), "n_complexes_eval": len(complexes)}
        with open(os.path.join(args.out, f"environment_{label}.json"), "w") as fh:
            json.dump(env, fh, indent=2, default=str)
    except Exception:
        pass

    net_suid = load_network_into_cytoscape(p4c, edges, label, args.out)
    failures = []
    try:
        suid_to_name = get_suid_to_name(p4c, net_suid)
        for i, params in enumerate(todo, 1):
            run_id = make_run_id(label, params)
            print(f"[{i}/{len(todo)}] {run_id} ...", end="", flush=True)
            t0 = time.time()
            try:
                clusters = run_mcode_once(p4c, params, suid_to_name)
            except Exception as e:     # noqa: BLE001
                print(f" FAILED: {e}")
                failures.append(run_id)
                continue
            with open(os.path.join(cluster_dir, f"{run_id}.json"), "w") as fh:
                json.dump({"params": params, "clusters": clusters}, fh)
            metrics = evaluate(clusters, complexes, adj, len(nodes))
            secs = time.time() - t0
            row = {"run_id": run_id, "network": label, **params, **metrics,
                   "runtime_sec": round(secs, 1), "timestamp": datetime.now().isoformat(timespec="seconds")}
            append_row(csv_path, row)
            print(f" {metrics['n_clusters']} clusters, "
                  f"recall@{PRIMARY_THRESHOLD} = {metrics[f'recall_j{PRIMARY_THRESHOLD}']:.3f}, "
                  f"F1@{PRIMARY_THRESHOLD} = {metrics[f'f1_j{PRIMARY_THRESHOLD}']:.3f}  ({secs:.0f}s)")
            remove_mcode_columns(p4c, net_suid)
    except KeyboardInterrupt:
        print("\nStopped by you. Re-run the same command to resume where it left off.")
    finally:
        try:
            p4c.delete_network(net_suid)
        except Exception:
            pass

    # ---- summary ----
    if os.path.exists(csv_path):
        res = pd.read_csv(csv_path)
        key = f"f1_j{PRIMARY_THRESHOLD}"
        print(f"\nTop runs so far by {key} ({len(res)} runs in {csv_path}):")
        cols = ["vwp", "kcore", "haircut", "fluff", "n_clusters", key, "mean_best_jaccard"]
        print(res.sort_values(key, ascending=False).head(5)[cols].to_string(index=False))
    if failures:
        print(f"\n{len(failures)} run(s) failed and were not saved: {failures}\n"
              "Re-run the same command to retry them.")


if __name__ == "__main__":
    main()
