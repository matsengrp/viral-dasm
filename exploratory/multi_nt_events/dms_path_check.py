#!/usr/bin/env python3
"""Are 2-nt events with two deleterious intermediates depleted? (DMS join)

For each 2-nt spike codon change on a DMS clade, outside the root path, whose
parent amino acid equals the DMS wildtype at that site, look up the DMS effect
of wildtype -> each intermediate amino acid and of wildtype -> the child. A
stop intermediate counts as lethal. A cost for passing through intermediates
predicts fewer events whose BOTH intermediates are deleterious (a 2-nt change
can use either route, so one open route is enough).

Null: pick the target uniformly among the possible 2-nt targets of the same
parent codon (same site) that have a tolerated endpoint, complete DMS data, and
the same number of transitions (0, 1 or 2) as the observed event. Each event
then has a probability f_i that its route is closed; the expected count is
sum f_i, the variance sum f_i (1 - f_i). This null ignores sequence context and
the real rates of each nucleotide change inside a stratum.

Usage: dms_path_check.py EVENTS_TSV DMS_DIR OUT_TSV
Standard library only. DMS files are the ones config.yaml names, with its filters.
"""
import csv
import itertools
import math
import sys
from collections import defaultdict

S_START = 21563
FLOOR = -5.0   # the better intermediate's effect is clipped here; stop codons sit on it
BASES = "TCAG"
AA = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
CODE = {a + b + c: AA[i] for i, (a, b, c) in enumerate(itertools.product(BASES, repeat=3))}
TRANSITION = {("A", "G"), ("G", "A"), ("C", "T"), ("T", "C")}
# homolog -> (clade, file, site column, effect column, filters from config.yaml)
DMS = {
    "21J": ("dadonaite2023_Delta_muteffects.csv", "reference_site", "effect",
            dict(min_times_seen=3)),
    "21K": ("dadonaite2023_BA1_muteffects.csv", "reference_site", "effect",
            dict(min_times_seen=3)),
    "23A": ("dadonaite2024_XBB15_summary.csv", "site", "spike mediated entry", {}),
    "24E": ("dadonaite2025_KP311_func_effects.csv", "site", "effect",
            dict(min_times_seen=2, max_effect_std=2.5)),
}


def load_dms(path, site_col, eff_col, min_times_seen=None, max_effect_std=None):
    wt, eff = {}, {}
    for r in csv.DictReader(open(path)):
        if r["mutant"] in ("*", "-") or r[eff_col] in ("", "NA", "nan"):
            continue
        if min_times_seen is not None and float(r["times_seen"] or 0) < min_times_seen:
            continue
        if max_effect_std is not None and float(r["effect_std"] or 1e9) > max_effect_std:
            continue
        if not r[site_col].isdigit():       # insertion labels such as 214a
            continue
        site = int(r[site_col])
        wt[site] = r["wildtype"]
        eff[(site, r["mutant"])] = float(r[eff_col])
    return wt, eff


def effect(aa, site, wt, eff):
    """DMS effect of wildtype -> aa; stop = -inf; None if not measured."""
    if aa == "*":
        return -math.inf
    if aa == wt[site]:
        return 0.0
    return eff.get((site, aa))


def route_info(parent, target, site, wt, eff, neg):
    """(class k, endpoint tolerated, route closed, clipped effect of the better
    intermediate) or None when data are missing."""
    d = [i for i in range(3) if parent[i] != target[i]]
    if len(d) != 2 or CODE[target] == "*":
        return None
    inter = [parent[:i] + target[i] + parent[i + 1:] for i in d]
    e_end = effect(CODE[target], site, wt, eff)
    e_int = [effect(CODE[x], site, wt, eff) for x in inter]
    if e_end is None or None in e_int:
        return None
    k = sum((parent[i], target[i]) in TRANSITION for i in d)
    return k, e_end > neg, max(e_int) < neg, max(max(e_int), FLOOR)


def main(events_path, dms_dir, out_path):
    events = [e for e in csv.DictReader(open(events_path), delimiter="\t")
              if e["n_nt"] == "2" and e["root_path"] == "0"]
    rows = []
    for clade, (fname, site_col, eff_col, filt) in DMS.items():
        wt, eff = load_dms(f"{dms_dir}/{fname}", site_col, eff_col, **filt)
        evs = [e for e in events if e["clade"] == clade]
        for neg_mag in (0.5, 1.0, 2.0):
            neg = -neg_mag
            for subset in ("all", "internal", "tip"):
                n_ev = n_nowt = n_mismatch = n_missing = n_deltol = n_syn = 0
                O = E = V = 0.0
                M = ME = MV = 0.0
                for e in evs:
                    if subset != "all" and e["kind"] != subset:
                        continue
                    n_ev += 1
                    first = int(e["nt"].split(",")[0][1:-1])
                    site = (first - S_START) // 3 + 1
                    parent, child = e["codon_change"].split(">")
                    if site not in wt:
                        n_nowt += 1
                        continue
                    if CODE[parent] != wt[site]:
                        n_mismatch += 1
                        continue
                    info = route_info(parent, child, site, wt, eff, neg)
                    if info is None:
                        n_missing += 1
                        continue
                    k, tol, closed, _ = info
                    if not tol:
                        n_deltol += 1
                        continue
                    f = [route_info(parent, t, site, wt, eff, neg)
                         for t in CODE if t != parent]
                    f = [x for x in f if x is not None and x[0] == k and x[1]]
                    if not f:
                        continue
                    p = sum(x[2] for x in f) / len(f)
                    O += closed; E += p; V += p * (1 - p)
                    ms = [x[3] for x in f]
                    mu = sum(ms) / len(ms)
                    M += info[3]; ME += mu
                    MV += sum((m - mu) ** 2 for m in ms) / len(ms)
                    n_syn += CODE[child] == wt[site]
                rows.append(dict(
                    clade=clade, deleterious_below=-neg_mag, subset=subset,
                    events=n_ev, site_not_in_dms=n_nowt, parent_aa_not_dms_wt=n_mismatch,
                    dms_missing=n_missing, endpoint_deleterious=n_deltol,
                    observed_closed=int(O), expected_closed=f"{E:.1f}",
                    obs_over_exp=f"{O / E:.2f}" if E else "",
                    z=f"{(O - E) / math.sqrt(V):.2f}" if V else "",
                    better_route_effect_obs=f"{M / max(1, n_ev - n_nowt - n_mismatch - n_missing - n_deltol):.3f}",
                    better_route_effect_exp=f"{ME / max(1, n_ev - n_nowt - n_mismatch - n_missing - n_deltol):.3f}",
                    z_effect=f"{(M - ME) / math.sqrt(MV):.2f}" if MV else "",
                    analyzed_syn_child=n_syn))
                # events analysed = tolerated endpoint with complete data
                rows[-1]["analyzed"] = n_ev - n_nowt - n_mismatch - n_missing - n_deltol
    with open(out_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader(); w.writerows(rows)
    for r in rows:
        print("\t".join(str(r[k]) for k in r))


if __name__ == "__main__":
    main(*sys.argv[1:4])
