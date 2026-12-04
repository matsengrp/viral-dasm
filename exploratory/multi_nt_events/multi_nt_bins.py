#!/usr/bin/env python3
"""Multi-nt spike codon changes split by how many tips share the node.

Standard library only; run on quokka. Reads {clade}_mutations.tsv and
{clade}_nt_mutations.csv from a mat-pcp run. Root-path nodes (leaves == the
clade's tip count) are excluded. Bins on leaves_sharing_mutations:
  1    singleton tip (or a one-leaf node)
  2-9  few tips
  10+  many tips
Writes bins_summary.tsv (one row per clade and bin, plus a POOLED row per bin)
and spectrum.tsv (one row per clade, bin and category).

Two expectations for how many 2-nt in-codon changes arise by chance:
 chain       path-cost's model. Per spike-mutating node, with t the substitutions
             per site of that branch estimated from its NON-spike nucleotide
             mutations (n, over L = 29903 - 3819 sites; unbiased n(n-1)/L^2 for t^2):
             chain_i = 3819 * t^2 / (1 - exp(-3819 t)), i.e. 1273 codons * 27
             two-nt targets * t^2 / 9, over P(>= 1 spike nt change).
 coincidence the number of pairs of spike nucleotide changes on a node, C(m,2),
             times the chance that a random pair of changes (drawn from the
             clade's own observed spike changes, site by site) falls in one codon
             at two different positions. It needs no t and keeps the real
             site and substitution-type rates; it does not model rate variation
             between branches beyond the observed m.

Usage: multi_nt_bins.py RUN_DIR OUT_DIR --clades C1 C2 ...
"""
import argparse
import csv
import math
import re
from collections import defaultdict
from pathlib import Path

S_START, SPIKE_NT, GENOME = 21563, 3819, 29903
L_OTHER = GENOME - SPIKE_NT
MUT = re.compile(r"^([ACGT])(\d+)([ACGT])$")
BINS = ("1", "2-9", "10+")
TRANSITIONS = {("A", "G"), ("G", "A"), ("C", "T"), ("T", "C")}


def bin_of(leaves):
    return "1" if leaves == 1 else "2-9" if leaves < 10 else "10+"


def categories(parts, parent_codon):
    """Spectrum categories of one 2-nt event (parts = [(ref, pos, alt), ...])."""
    (r1, p1, a1), (r2, p2, a2) = parts
    o1, o2 = (p1 - S_START) % 3, (p2 - S_START) % 3
    cats = ["pair:%s>%s+%s>%s" % (r1, a1, r2, a2)]
    cats.append("adjacent" if abs(o1 - o2) == 1 else "positions_1_and_3")
    ts = sum((r, a) in TRANSITIONS for r, a in ((r1, a1), (r2, a2)))
    cats.append(("both_transitions", "one_transition", "both_transversions")[2 - ts])
    if (r1, a1) == ("C", "T") and (r2, a2) == ("C", "T"):
        cats.append("both_C>T")
    if (r1, a1) == ("G", "A") and (r2, a2) == ("G", "A"):
        cats.append("both_G>A")
    if (r1, a1) == ("A", "G") and (r2, a2) == ("A", "G"):
        cats.append("both_A>G")
    if (r1, a1) == ("T", "C") and (r2, a2) == ("T", "C"):
        cats.append("both_T>C")
    for (r, a), o in (((r1, a1), o1), ((r2, a2), o2)):
        if (r, a) == ("C", "T") and o >= 1:           # preceding base is in the codon
            cats.append("C>T_context_known")
            if parent_codon[o - 1] == "T":
                cats.append("C>T_in_TC_context")
        if (r, a) == ("A", "G"):
            cats.append("A>G_change")
        if (r, a) == ("C", "T"):
            cats.append("C>T_change")
    return cats


def scan_clade(run, clade, r_single_only=False):
    spike = {}                                   # node -> [bin, m, n2, n3]
    r_alt = defaultdict(int)                     # (pos, alt) -> occurrences
    spec = defaultdict(int)                      # (bin, category) -> count
    max_leaves = 0
    with open(run / f"{clade}_mutations.tsv") as fh:
        fh.readline()
        for line in fh:
            node, aa, nt, cc, leaves = line.rstrip("\n").split("\t")
            lv = int(leaves)
            max_leaves = max(max_leaves, lv)
            if not aa or "S:" not in aa:
                continue
            m = n2 = n3 = 0
            evs = []
            for a, n, c in zip(aa.split(";"), nt.split(";"), cc.split(";")):
                if not a.startswith("S:"):
                    continue
                parts = [MUT.match(x).groups() for x in n.split(",")]
                parts = [(r, int(p), al) for r, p, al in parts]
                m += len(parts)
                if not r_single_only or len(parts) == 1:
                    for _, p, al in parts:
                        r_alt[(p, al, lv)] += 1      # leaves kept to drop root-path later
                if len(parts) == 2:
                    n2 += 1
                    evs.append((parts, c.split(">")[0]))
                elif len(parts) == 3:
                    n3 += 1
            if m:
                spike[node] = [lv, m, n2, n3, evs]
    # drop root-path nodes
    spike = {k: v for k, v in spike.items() if v[0] != max_leaves}
    rtot = defaultdict(float)
    for (p, al, lv), c in r_alt.items():
        if lv != max_leaves:
            rtot[p] += c
    total = sum(rtot.values())
    by_codon = defaultdict(lambda: [0.0, 0.0, 0.0])
    for p, c in rtot.items():
        by_codon[(p - S_START) // 3][(p - S_START) % 3] += c / total
    pi = sum(2 * (r[0] * r[1] + r[0] * r[2] + r[1] * r[2]) for r in by_codon.values())
    # branch lengths from the whole-branch mutation list
    n_total = {}
    with open(run / f"{clade}_nt_mutations.csv") as fh:
        fh.readline()
        for line in fh:
            node, _, muts = line.rstrip("\n").partition(",")
            if node in spike:
                n_total[node] = len(set(muts.replace(";", ",").split(",")))
    out = {b: defaultdict(float) for b in BINS}
    for node, (lv, m, n2, n3, evs) in spike.items():
        o = out[bin_of(lv)]
        n_other = max(0, n_total.get(node, m) - m)
        t = n_other / L_OTHER
        u = n_other * (n_other - 1) / L_OTHER ** 2
        o["nodes"] += 1
        o["nodes_with_2nt"] += n2 > 0
        o["entries_2nt"] += n2
        o["entries_3nt"] += n3
        o["pairs_observed"] += n2 + 3 * n3
        o["sum_n_other"] += n_other
        o["sum_t"] += t
        o["chain_expected_entries"] += SPIKE_NT * u / (1 - math.exp(-SPIKE_NT * t)) if t else 0.0
        o["coincidence_pairs_expected"] += pi * m * (m - 1) / 2
        o["spike_changes"] += m
        for parts, parent in evs:
            for cat in categories(parts, parent):
                spec[(bin_of(lv), cat)] += 1
    # background spectrum: shares of single-site changes by type in each bin
    return out, spec, pi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir"); ap.add_argument("out_dir")
    ap.add_argument("--clades", nargs="+", required=True)
    ap.add_argument("--r-single-only", action="store_true",
                    help="take the per-site change frequencies from single-nt entries only, "
                         "so the multi-nt events do not feed their own chance expectation")
    a = ap.parse_args()
    run = Path(a.run_dir) / "mutations"
    out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    rows, srows = [], []
    pooled = {b: defaultdict(float) for b in BINS}
    pooled_spec = defaultdict(int)
    for clade in a.clades:
        out, spec, pi = scan_clade(run, clade, a.r_single_only)
        for b in BINS:
            rows.append(dict(clade=clade, bin=b, pi=f"{pi:.3e}", **out[b]))
            for k, v in out[b].items():
                pooled[b][k] += v
        for (b, cat), v in spec.items():
            srows.append(dict(clade=clade, bin=b, category=cat, events=v))
            pooled_spec[(b, cat)] += v
        print(clade, "done", flush=True)
    for b in BINS:
        rows.append(dict(clade="POOLED", bin=b, **pooled[b]))
    for (b, cat), v in pooled_spec.items():
        srows.append(dict(clade="POOLED", bin=b, category=cat, events=v))
    for r in rows:
        n = r.get("nodes", 0) or 0
        r["pct_nodes_with_2nt"] = f"{100 * r.get('nodes_with_2nt', 0) / n:.3f}" if n else ""
        r["pct_chain_expected"] = f"{100 * r.get('chain_expected_entries', 0) / n:.4f}" if n else ""
        e = r.get("coincidence_pairs_expected", 0)
        r["pairs_obs_over_coincidence"] = f"{r.get('pairs_observed', 0) / e:.2f}" if e else ""
        r["mean_t_per_site"] = f"{r.get('sum_t', 0) / n:.3e}" if n else ""
    cols = ["clade", "bin", "nodes", "nodes_with_2nt", "pct_nodes_with_2nt", "entries_2nt",
            "entries_3nt", "pct_chain_expected", "mean_t_per_site", "pairs_observed",
            "coincidence_pairs_expected", "pairs_obs_over_coincidence", "spike_changes", "pi"]
    with open(out_dir / "bins_summary.tsv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t", extrasaction="ignore", restval="")
        w.writeheader(); w.writerows(rows)
    with open(out_dir / "spectrum.tsv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["clade", "bin", "category", "events"], delimiter="\t")
        w.writeheader(); w.writerows(srows)


if __name__ == "__main__":
    main()
