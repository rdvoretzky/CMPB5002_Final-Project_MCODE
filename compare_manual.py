#!/usr/bin/env python3
"""
compare_manual.py - check that sweep.py's MCODE clusters match a manual run in the Cytoscape window.

What it does
------------
Reads (1) the clusters saved by sweep.py for one run and (2) the clusters you exported from
Cytoscape after running MCODE by hand with the same settings, then reports whether they agree:
number of clusters, which clusters are identical (same proteins), their scores, and sizes.
No Cytoscape needed; this only reads files.

Typical use (default run)
-------------------------
    conda activate mcode
    python compare_manual.py --manual results/manual_mcode_export.txt

Choose another sweep run with --script (the cluster file for that run in results/clusters_real/):
    python compare_manual.py --manual my_export.txt --script results/clusters_real/real_vwp0.3_k3_h1_f0.json

Two ways to export the manual result from Cytoscape
---------------------------------------------------
A. (preferred) In the MCODE results panel: Options menu > "Export Result".
   This gives a tab-delimited text file with, for each cluster: rank, score, number of nodes,
   number of edges, and the node IDs. It includes scores, so scores are compared too.
B. File > Export > Table to File... > the NODE table, as CSV. It must contain the protein name
   column and an "MCODE::Clusters" column. It has no cluster scores, so only membership is compared.

If the node IDs in export A turn out to be Cytoscape's internal numbers (SUIDs) and not protein
names, also pass the node table (export B) with --node-table so the numbers can be converted to names.

Output
------
    - a summary printed to the screen, ending in PASS / CLOSE / DIFFERENT
    - results/compare_manual_vs_script.csv with one row per cluster, for details
"""

import argparse
import csv
import json
import os
import re
import sys
from collections import defaultdict

SCORE_TOL = 0.01          # scores closer than this count as equal (the GUI may round)


def norm(x):
    """Same name normalisation as sweep.py (upper case, no stray quotes or brackets)."""
    return str(x).strip().strip("\"'[]()").strip().upper()


# =============================================================================
# READING THE SCRIPT'S CLUSTERS
# =============================================================================


def load_script_clusters(path):
    with open(path) as fh:
        data = json.load(fh)
    raw = data["clusters"] if isinstance(data, dict) else data
    params = data.get("params") if isinstance(data, dict) else None
    clusters = []
    for i, c in enumerate(raw, 1):
        clusters.append({
            "id": f"script#{i}",
            "score": float(c["score"]),
            "nodes": frozenset(norm(n) for n in c["nodes"]),
        })
    return clusters, params


# =============================================================================
# READING THE MANUAL (CYTOSCAPE) CLUSTERS
# =============================================================================


def read_node_table(path):
    """Return the node table as a list of dict rows (CSV, comma or tab separated)."""
    with open(path, encoding="utf-8-sig", errors="replace", newline="") as fh:
        text = fh.read()
    delim = "\t" if text.split("\n", 1)[0].count("\t") > text.split("\n", 1)[0].count(",") else ","
    return list(csv.DictReader(text.splitlines(), delimiter=delim))


def suid_to_name_map(node_table_path):
    rows = read_node_table(node_table_path)
    if not rows:
        raise SystemExit(f"{node_table_path} has no rows.")
    cols = {c.lower(): c for c in rows[0]}
    if "suid" not in cols or ("name" not in cols and "shared name" not in cols):
        raise SystemExit("The node table needs 'SUID' and 'name' columns to convert node numbers to names.\n"
                         f"Columns found: {list(rows[0])}")
    name_col = cols.get("name") or cols["shared name"]
    return {str(r[cols["suid"]]).strip(): norm(r[name_col]) for r in rows}


def parse_panel_export(path, suid_map=None):
    """Parse MCODE 'Export Result' text: cluster rank, score, nodes, edges, node IDs (tab-separated)."""
    with open(path, encoding="utf-8-sig", errors="replace") as fh:
        lines = fh.read().splitlines()
    clusters, param_lines, warnings = [], [], []
    for line in lines:
        parts = line.split("\t")
        if len(parts) >= 5:
            rank_m = re.search(r"\d+", parts[0])
            try:
                score, n_nodes, n_edges = float(parts[1]), int(float(parts[2])), int(float(parts[3]))
            except ValueError:
                score = None
            if score is not None and rank_m:
                ids = [x for x in re.split(r"[,;\s]+", " ".join(parts[4:]).strip(" []()\"'")) if x]
                if suid_map is not None:
                    unknown = [x for x in ids if x not in suid_map]
                    if unknown:
                        warnings.append(f"cluster {rank_m.group()}: {len(unknown)} node number(s) not in the node table")
                    ids = [suid_map[x] for x in ids if x in suid_map]
                names = frozenset(norm(x) for x in ids)
                if len(names) != n_nodes:
                    warnings.append(f"cluster {rank_m.group()}: file says {n_nodes} nodes but {len(names)} were read")
                clusters.append({"id": f"manual#{rank_m.group()}", "score": score, "nodes": names,
                                 "edges": n_edges})
                continue
        if re.search(r"cutoff|k-core|haircut|fluff|depth|loops", line, re.I):
            param_lines.append(line.strip().replace("\t", "  "))
    return clusters, param_lines, warnings


def parse_node_table_export(path, result_set=None):
    """Parse a node-table CSV with an 'MCODE::Clusters' column; membership only (no scores)."""
    rows = read_node_table(path)
    if not rows:
        raise SystemExit(f"{path} has no rows.")
    header = list(rows[0])
    lower = {c.lower(): c for c in header}
    name_col = lower.get("name") or lower.get("shared name")
    cl_cols = [c for c in header if re.match(r"mcode[:_]+clusters?", c, re.I)]
    if name_col is None or not cl_cols:
        raise SystemExit("Could not read this file as a node-table export.\n"
                         f"Columns found: {header}\n"
                         "It needs a 'name' column and an 'MCODE::Clusters' column. If it is the MCODE "
                         "'Export Result' text file instead, it should have tab-separated columns "
                         "(rank, score, nodes, edges, node IDs).")
    warnings = []
    if result_set is not None:
        match = [c for c in cl_cols if f"({result_set})" in c]
        if not match:
            raise SystemExit(f"No MCODE::Clusters column for result set {result_set}. Found: {cl_cols}")
        cl_col = match[0]
    else:
        cl_col = cl_cols[0]
        if len(cl_cols) > 1:
            warnings.append(f"several MCODE result sets in the table {cl_cols}; using {cl_col!r}. "
                            "Use --result-set N to pick another.")
    members = defaultdict(set)
    for r in rows:
        cell = (r.get(cl_col) or "").strip()
        if not cell:
            continue
        for num in re.findall(r"(?:cluster\s*)?(\d+)", cell, re.I):
            members[int(num)].add(norm(r[name_col]))
    clusters = [{"id": f"manual#{k}", "score": None, "nodes": frozenset(v)} for k, v in sorted(members.items())]
    return clusters, [], warnings


def load_manual(path, node_table=None, result_set=None):
    suid_map = suid_to_name_map(node_table) if node_table else None
    with open(path, encoding="utf-8-sig", errors="replace") as fh:
        head = [next(fh, "") for _ in range(40)]
    looks_panel = any(len(l.split("\t")) >= 5 and re.match(r"\s*\D*\d+\s*$", l.split("\t")[0] or "")
                      and re.match(r"\s*-?\d+(\.\d+)?\s*$", l.split("\t")[1] if len(l.split("\t")) > 1 else "")
                      for l in head)
    if looks_panel:
        print("Manual file looks like the MCODE 'Export Result' text file.")
        return parse_panel_export(path, suid_map)
    print("Manual file looks like a node-table export.")
    return parse_node_table_export(path, result_set)


# =============================================================================
# COMPARING
# =============================================================================


def jaccard(a, b):
    inter = len(a & b)
    return inter / (len(a) + len(b) - inter) if (a or b) else 1.0


def compare(script, manual):
    s_by_set = {c["nodes"]: c for c in script}
    m_by_set = {c["nodes"]: c for c in manual}
    rows = []

    def best_partner(c, pool):
        best, bj = None, 0.0
        for o in pool:
            j = jaccard(c["nodes"], o["nodes"])
            if j > bj:
                best, bj = o, j
        return best, bj

    for c in manual:
        exact = s_by_set.get(c["nodes"])
        partner, j = (exact, 1.0) if exact else best_partner(c, script)
        rows.append(("manual", c, "identical" if exact else ("similar" if j > 0 else "none"), partner, j))
    for c in script:
        exact = m_by_set.get(c["nodes"])
        partner, j = (exact, 1.0) if exact else best_partner(c, manual)
        rows.append(("script", c, "identical" if exact else ("similar" if j > 0 else "none"), partner, j))
    return rows


def main():
    ap = argparse.ArgumentParser(description="Compare a manual Cytoscape MCODE result with sweep.py's saved clusters.")
    ap.add_argument("--manual", required=True, help="file exported from Cytoscape (see the header of this script)")
    ap.add_argument("--script", default="results/clusters_real/real_vwp0.2_k2_h1_f0.json",
                    help="clusters JSON saved by sweep.py for the matching run")
    ap.add_argument("--node-table", default=None, help="node-table CSV, only needed if the export holds node numbers")
    ap.add_argument("--info", default=None,
                    help="STRING protein.info file, only needed if the export holds STRING IDs (9606.ENSP...)")
    ap.add_argument("--result-set", type=int, default=None, help="MCODE result number if the node table has several")
    ap.add_argument("--out", default="results/compare_manual_vs_script.csv")
    args = ap.parse_args()

    for p in (args.manual, args.script):
        if not os.path.exists(p):
            raise SystemExit(f"File not found: {p}")

    script, params = load_script_clusters(args.script)
    manual, param_lines, warnings = load_manual(args.manual, args.node_table, args.result_set)
    if not manual:
        raise SystemExit("No clusters could be read from the manual file. Check that it is the MCODE "
                         "'Export Result' text file or a node-table export with an MCODE::Clusters column.")

    # STRING IDs (9606.ENSP...) instead of gene symbols? Convert with the STRING info file.
    names_now = set().union(*(c["nodes"] for c in manual))
    if names_now and sum(n.startswith("9606.") for n in names_now) / len(names_now) > 0.5:
        if not args.info or not os.path.exists(args.info):
            raise SystemExit(
                "The manual file uses STRING IDs (9606.ENSP...), while the script's clusters use gene symbols.\n"
                "Re-run with --info <your STRING protein.info file> (for example\n"
                "--info data/9606.protein.info.v12.0.txt) so the IDs can be converted.")
        with open(args.info, encoding="utf-8", errors="replace", newline="") as fh:
            rd = csv.reader(fh, delimiter="\t")
            head = next(rd)
            pn = head.index("preferred_name")
            id_to_sym = {norm(r[0]): norm(r[pn]) for r in rd if len(r) > pn}
        n_lost = 0
        for c in manual:
            mapped = frozenset(id_to_sym[n] for n in c["nodes"] if n in id_to_sym)
            n_lost += len(c["nodes"]) - len(mapped)
            c["nodes"] = mapped
        print(f"Converted STRING IDs to gene symbols ({n_lost} ID(s) had no symbol).")

    # node numbers instead of names?
    all_manual = set().union(*(c["nodes"] for c in manual))
    all_script = set().union(*(c["nodes"] for c in script))
    overlap = len(all_manual & all_script) / max(1, len(all_manual))
    if overlap < 0.5:
        raise SystemExit(
            f"Only {overlap:.0%} of the manual file's node IDs appear in the script's clusters.\n"
            "Most likely the IDs are Cytoscape's internal node numbers, not protein names. Export the node\n"
            "table (File > Export > Table to File, node table, CSV) and re-run with --node-table <that file>.")

    rows = compare(script, manual)
    m_rows = [r for r in rows if r[0] == "manual"]
    s_rows = [r for r in rows if r[0] == "script"]
    n_ident = sum(r[2] == "identical" for r in s_rows)
    have_scores = all(c["score"] is not None for c in manual)

    score_diffs = []
    if have_scores:
        for _, c, kind, partner, _j in m_rows:
            if kind == "identical":
                score_diffs.append(abs(c["score"] - partner["score"]))
    score_bad = sum(d > SCORE_TOL for d in score_diffs)

    # ---- write the detail CSV ----
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["source", "cluster", "size", "score", "match", "partner", "partner_size",
                    "partner_score", "jaccard_with_partner"])
        for src, c, kind, partner, j in rows:
            w.writerow([src, c["id"], len(c["nodes"]), "" if c["score"] is None else round(c["score"], 4), kind,
                        partner["id"] if partner else "", len(partner["nodes"]) if partner else "",
                        "" if not partner or partner["score"] is None else round(partner["score"], 4), round(j, 4)])

    # ---- summary ----
    print("\n=== Settings ===")
    if params:
        print("script run :", params)
    if param_lines:
        print("manual file:")
        for l in param_lines:
            print("   ", l)
    else:
        print("manual file: (no settings found in the file; check them by eye in the Cytoscape window)")

    print("\n=== Clusters ===")
    print(f"number of clusters   script: {len(script):>6}   manual: {len(manual):>6}")
    print(f"identical clusters (same proteins): {n_ident} of {len(script)} script clusters "
          f"({n_ident / max(1, len(script)):.1%})")
    print(f"proteins in any cluster   script: {len(all_script):,}   manual: {len(all_manual):,}   "
          f"in both: {len(all_script & all_manual):,}")
    s_sizes = sorted((len(c["nodes"]) for c in script), reverse=True)
    m_sizes = sorted((len(c["nodes"]) for c in manual), reverse=True)
    print(f"largest 5 cluster sizes   script: {s_sizes[:5]}   manual: {m_sizes[:5]}")
    if have_scores:
        top_s = sorted(script, key=lambda c: -c["score"])[:5]
        top_m = sorted(manual, key=lambda c: -c["score"])[:5]
        print(f"top 5 scores   script: {[round(c['score'], 2) for c in top_s]}   "
              f"manual: {[round(c['score'], 2) for c in top_m]}")
        print(f"identical clusters whose scores differ by more than {SCORE_TOL}: {score_bad} of {len(score_diffs)}")
    else:
        print("(no cluster scores in a node-table export, so only membership was compared)")

    unmatched_s = [r for r in s_rows if r[2] != "identical"]
    unmatched_m = [r for r in m_rows if r[2] != "identical"]
    if unmatched_s or unmatched_m:
        print(f"\nnot identical: {len(unmatched_s)} script clusters, {len(unmatched_m)} manual clusters. Largest few:")
        for src, c, kind, partner, j in sorted(unmatched_s + unmatched_m, key=lambda r: -len(r[1]["nodes"]))[:6]:
            tail = f"closest {partner['id']} (Jaccard {j:.2f}, size {len(partner['nodes'])})" if partner else "no overlap"
            print(f"   {c['id']:<12} size {len(c['nodes']):>4}  -> {tail}")
    if warnings:
        print("\nnotes while reading the manual file:")
        for wmsg in warnings[:8]:
            print("   -", wmsg)
        if len(warnings) > 8:
            print(f"   ... and {len(warnings) - 8} more")

    same_count = len(script) == len(manual)
    all_ident = n_ident == len(script) and same_count
    if all_ident and score_bad == 0:
        verdict = "PASS"
        msg = "The scripted run reproduces the manual Cytoscape run."
    elif n_ident / max(1, len(script)) >= 0.95 and abs(len(script) - len(manual)) <= max(2, 0.02 * len(script)):
        verdict = "CLOSE"
        msg = ("Nearly identical. Small differences can come from how ties are broken, but look at the\n"
               "non-identical clusters above and make sure they are not the largest ones.")
    else:
        verdict = "DIFFERENT"
        msg = ("These do not agree. Check, in order: (1) the network in Cytoscape has the same node and edge\n"
               "counts as results/edges_real.tsv, (2) every MCODE setting matches the script run, especially\n"
               "node score cutoff, k-core, haircut and fluff, (3) you exported the right MCODE result set.")
    print(f"\n=== Result: {verdict} ===\n{msg}\nDetails: {args.out}")


if __name__ == "__main__":
    main()
