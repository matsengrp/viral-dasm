#!/usr/bin/env python3
"""Controls for the 2-nt in-codon excess: adjacent pairs across codon boundaries,
and recurrence of the same site pair.

Standard library only; run on quokka. Root-path nodes are excluded. Bins on
leaves_sharing_mutations as in multi_nt_bins.py (1, 2-9, 10+).

(b) adjacent_control.tsv. For every node with spike nucleotide changes, count
    pairs of changes at positions p and p+g (g = 1 adjacent, g = 2) in the
    spike CDS, split into pairs inside one codon ("within") and pairs that
    straddle a codon boundary ("cross"). The chance model is the one in
    multi_nt_bins.py: pairs per node C(m, 2) times the probability that two
    changes drawn from the clade's own per-position frequencies r_p land on
    (p, p+g): 2 * sum r_p r_{p+g}.
(c) recurrent_pairs.tsv. Each 2-nt entry is keyed by its two positions and
    substitutions. Counts per key, bin and clade.

Usage: multi_nt_controls.py RUN_DIR OUT_DIR --clades C1 C2 ... [--detail 21J]
"""
import argparse
import csv
import re
from collections import Counter, defaultdict
from pathlib import Path

S_START, S_END = 21563, 25381
MUT = re.compile(r"^([ACGT])(\d+)([ACGT])$")
BINS = ("1", "2-9", "10+")
CATS = ("gap1_within", "gap1_cross", "gap2_within", "gap2_cross")


def bin_of(lv):
    return "1" if lv == 1 else "2-9" if lv < 10 else "10+"


def cat_of(p, g):
    o = (p - S_START) % 3
    return f"gap{g}_" + ("within" if o + g <= 2 else "cross")


def scan(run, clade, detail):
    nodes = {}            # node -> (lv, sorted positions)
    events = []           # (bin, key, node, lv, codon_change)
    max_leaves = 0
    with open(run / f"{clade}_mutations.tsv") as fh:
        fh.readline()
        for line in fh:
            node, aa, nt, cc, leaves = line.rstrip("\n").split("\t")
            lv = int(leaves)
            max_leaves = max(max_leaves, lv)
            if not aa or "S:" not in aa:
                continue
            pos = []
            for a, n, c in zip(aa.split(";"), nt.split(";"), cc.split(";")):
                if not a.startswith("S:"):
                    continue
                parts = [MUT.match(x).groups() for x in n.split(",")]
                pos += [int(p) for _, p, _ in parts]
                if len(parts) == 2:
                    key = ",".join(f"{r}{p}{al}" for r, p, al in parts)
                    events.append((lv, key, node, c, a[2:]))
            nodes[node] = (lv, sorted(pos))
    nodes = {k: v for k, v in nodes.items() if v[0] != max_leaves}
    events = [e for e in events if e[0] != max_leaves]
    r = Counter()
    for lv, pos in nodes.values():
        for p in pos:
            r[p] += 1
    total = sum(r.values())
    pi = {c: 0.0 for c in CATS}
    for p, c in r.items():
        for g in (1, 2):
            if p + g in r and p + g <= S_END:
                pi[cat_of(p, g)] += 2 * (c / total) * (r[p + g] / total)
    obs = {b: Counter() for b in BINS}
    exp = {b: Counter() for b in BINS}
    for lv, pos in nodes.values():
        b = bin_of(lv)
        m = len(pos)
        for cat in CATS:
            exp[b][cat] += pi[cat] * m * (m - 1) / 2
        s = set(pos)
        for p in pos:
            for g in (1, 2):
                if p + g in s:
                    obs[b][cat_of(p, g)] += 1
    return obs, exp, events


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir"); ap.add_argument("out_dir")
    ap.add_argument("--clades", nargs="+", required=True)
    ap.add_argument("--detail", default=None, help="clade whose top recurrent pairs get neighbour stats")
    a = ap.parse_args()
    run = Path(a.run_dir) / "mutations"
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    rows, pooled_obs, pooled_exp = [], {b: Counter() for b in BINS}, {b: Counter() for b in BINS}
    pair_counts = defaultdict(Counter)           # key -> Counter of (clade, bin)
    detail_events = []
    for clade in a.clades:
        obs, exp, events = scan(run, clade, a.detail)
        for b in BINS:
            for cat in CATS:
                rows.append(dict(clade=clade, bin=b, category=cat, observed=obs[b][cat],
                                 expected=f"{exp[b][cat]:.2f}",
                                 ratio=f"{obs[b][cat] / exp[b][cat]:.2f}" if exp[b][cat] else ""))
                pooled_obs[b][cat] += obs[b][cat]; pooled_exp[b][cat] += exp[b][cat]
        for lv, key, node, c, aa in events:
            pair_counts[key][(clade, bin_of(lv))] += 1
            if clade == a.detail:
                detail_events.append((key, node, lv, c, aa))
        print(clade, flush=True)
    for b in BINS:
        for cat in CATS:
            e = pooled_exp[b][cat]
            rows.append(dict(clade="POOLED", bin=b, category=cat, observed=pooled_obs[b][cat],
                             expected=f"{e:.2f}", ratio=f"{pooled_obs[b][cat] / e:.2f}" if e else ""))
    with open(out / "adjacent_control.tsv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["clade", "bin", "category", "observed", "expected", "ratio"], delimiter="\t")
        w.writeheader(); w.writerows(rows)
    prow = []
    for key, c in pair_counts.items():
        tot = {b: sum(v for (cl, bb), v in c.items() if bb == b) for b in BINS}
        prow.append(dict(pair=key, n_1=tot["1"], n_2_9=tot["2-9"], n_10plus=tot["10+"],
                         total=sum(tot.values()), clades=len({cl for cl, _ in c}),
                         top_clade=max(((v, cl) for (cl, _), v in c.items()))[1]))
    with open(out / "pair_clade_bin.tsv", "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["pair", "clade", "bin", "events"])
        for key, c in pair_counts.items():
            for (cl, bb), v in c.items():
                w.writerow([key, cl, bb, v])
    prow.sort(key=lambda r: -r["total"])
    with open(out / "recurrent_pairs.tsv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(prow[0]), delimiter="\t")
        w.writeheader(); w.writerows(prow)
    if a.detail:
        within = Counter(k for k, *_ in detail_events)
        top = [k for k, _ in within.most_common(5)]
        sel = {n: (k, lv, c, aa) for k, n, lv, c, aa in detail_events if k in top}
        near = defaultdict(lambda: [0, 0, 0])         # key -> [events with a neighbour, events, nodes with leaves>1]
        sizes = defaultdict(list)
        with open(run / f"{a.detail}_nt_mutations.csv") as fh:
            fh.readline()
            for line in fh:
                node, _, muts = line.rstrip("\n").partition(",")
                if node not in sel:
                    continue
                key, lv, c, aa = sel[node]
                ps = [int(MUT.match(x).group(2)) for x in set(muts.replace(";", ",").split(","))]
                ev = [int(MUT.match(x).group(2)) for x in key.split(",")]
                others = [p for p in ps if p not in ev]
                has = any(abs(p - q) <= 15 for p in others for q in ev)
                near[key][0] += has; near[key][1] += 1; near[key][2] += lv > 1
                sizes[key].append(len(ps))
        with open(out / f"detail_{a.detail}.tsv", "w", newline="") as fh:
            w = csv.writer(fh, delimiter="\t")
            w.writerow(["pair", "spike_site", "codon_change_examples", "events", "nodes_shared_by_2plus_tips",
                        "events_with_another_nt_change_within_15nt_on_same_branch", "median_nt_changes_on_branch"])
            for key in top:
                ex = Counter((c, aa) for k, n, lv, c, aa in detail_events if k == key).most_common(1)[0][0]
                p1 = int(MUT.match(key.split(",")[0]).group(2))
                s = sorted(sizes[key])
                w.writerow([key, (p1 - S_START) // 3 + 1, f"{ex[0]} ({ex[1]})", near[key][1],
                            near[key][2], near[key][0], s[len(s) // 2]])


if __name__ == "__main__":
    main()
