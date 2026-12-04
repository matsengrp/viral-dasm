# Multi-nucleotide spike codon changes on the mat-pcp v12 tree

Scoped task, not an EPIC. Asked by the protein-dasm manuscript session on 2026-12-04.
It counts 2-nt (and 3-nt) codon changes on branches of the SARS-CoV-2 spike tree. The
count tests whether a 2-nt codon change pays a cost for its intermediate amino acids.

Source: mat-pcp run `gisaid-and-public_2026-08-06_v12`
(`/fh/fast/matsen_e/shared/viral-dasm/mat-pcp/results/gisaid-and-public_2026-08-06_v12`,
native NFS on quokka). Nothing is read from pax.

## Commands

The scripts use only the Python standard library. Run them on quokka; the run
directory is not mounted for writes on pax.

```bash
R=/fh/fast/matsen_e/shared/viral-dasm/mat-pcp/results/gisaid-and-public_2026-08-06_v12
# Counts and branch lengths, four DMS clades. 1 min. Add --paths for question 4 (11 min).
python3 -I multi_nt_events.py $R OUT --clades 21J 21K 23A 24E [--paths]
# All 56 clades, counts only. 1 min.
python3 -I multi_nt_events.py $R OUT --clades $(ls $R/mutations/*_mutations.tsv | xargs -n1 basename | sed 's/_mutations.tsv//')
# Independent check on the pcps/S files (no matUtils translation). 30 s for 24E and 23A.
python3 -I pcp_multi_nt_share.py $R 24E 23A
```

`results/four_clades/summary_by_clade.tsv` and `results/all_56_clades_nopaths/summary_by_clade.tsv`
are the committed outputs. `events.tsv` has sample names and accessions, so it is
git-ignored and stays with whoever ran the script.

## Clade mapping (config.yaml `dms:`, data/dms/PROVENANCE.md)

| DMS background | mat-pcp clade |
|---|---|
| Delta | 21J |
| BA.1 | 21K |
| XBB.1.5 | 23A |
| KP.3.1.1 | 24E |

## Definitions

- **Node.** One row of `{clade}_mutations.tsv` (`matUtils summary -t`): an internal
  node or a sampled tip, each with the mutations on the branch above it.
- **Tip** means `leaves_sharing_mutations == 1`. In 21J, 5,370 rows disagree with the
  alternative test (`|` in the node name), so tip counts depend on the test.
- **Multi-nt codon change.** A `,` inside one `nt_mutations` entry joins the nucleotide
  changes of one codon change (`G1439A,G1440A` with codon change `GGC>AAC`). `;`
  separates codon changes. A 2-nt event has 2 parts; a 3-nt event has 3.
- **mat-pcp drops these nodes.** `count_mutations.py:111` removes every node whose
  `nt_mutations` contains a `,`. The whole node goes, not only the codon change.
- **Root path.** A node with `leaves == max` lies on the path from the tree root to the
  clade founder. Other clades share it. The "in clade" figures exclude these nodes.
- **Spike** means the entry starts with `S:`. Denominators count nodes with at least
  one spike codon change, synonymous or not.

## Results (v12 run)

Command: `multi_nt_events.py $R OUT --clades 21J 21K 23A 24E --paths`
(`results/four_clades/summary_by_clade.tsv`).

| clade | DMS | sampled tips | spike nodes | with multi-nt | internal / tip | % of spike nodes | % of nonsyn-carrying nodes | 2-nt / 3-nt codon changes |
|---|---|---|---|---|---|---|---|---|
| 21J | Delta | 4,344,573 | 409,797 | 1,840 | 384 / 1,456 | 0.449 | 0.650 | 2,273 / 322 |
| 21K | BA.1 | 1,942,882 | 167,451 | 2,412 | 519 / 1,893 | 1.440 | 2.159 | 3,294 / 419 |
| 23A | XBB.1.5 | 387,907 | 59,531 | 211 | 43 / 168 | 0.354 | 0.508 | 233 / 25 |
| 24E | KP.3.1.1 | 124,359 | 22,403 | 141 | 30 / 111 | 0.629 | 0.941 | 137 / 17 |

The node counts and percentages include root-path nodes (24E: 3 of the 141; 21K: 1 of 2,412;
23A: 1 of 211; 21J: none). `events.tsv`, the branch-length table and the intermediate-codon
table exclude them (24E: 134 2-nt events, not 137). The "in clade" share in
`summary_by_clade.tsv` (`pct_s_nodes_multi_in_clade`) excludes them too.
One node can carry several multi-nt codon changes, so codon changes exceed nodes.
Re-derived by the manuscript session for 24E only (22,403 spike nodes, 141 multi-nt, 111 tip and 30 internal);
the other clades and the pooled share are not yet re-derived. An awk check must match the `S:` entry
and the `,` in the same `;`-position. Matching `,` anywhere in the row also catches non-spike entries (221 for 24E).

**What the "about 2%" could have been.** No variant reproduces 2%.
Command: `multi_nt_events.py $R OUT --clades <all 56>`. Over 56 clades, 8,691,254 nodes:

| denominator | multi-nt share |
|---|---|
| spike-mutating nodes (11,272 of 1,848,095) | 0.61% |
| same, root-path nodes excluded | 0.61% |
| nodes with a nonsynonymous spike change (11,027 of 1,223,524) | 0.90% |
| spike codon changes (15,048 of 2,127,375) | 0.71% |
| nonsynonymous spike codon changes (14,740 of 1,377,413) | 1.07% |
| internal nodes only / tips only | 0.36% / 0.77% |
| per clade, lowest to highest | 0.00% (21E) to 1.73% (21H) |

The sentence in `main.tex` ("see Methods") has no recorded derivation, and Methods does not
derive it. The training pairs cannot be its source: `pcp_multi_nt_share.py` finds 0 of
19,426 (24E) and 0 of 52,214 (23A) `pcps/S` pairs with a multi-nt codon. The paper's
1,594,774 branches equal half of the sum of `final_count` over `pcps/S/*_dasm_filter_stats.json`
(3,189,548, exactly twice 1,594,774; the glob matched 57 files and I did not find out why).

## Branch length

Unit: **MAT mutation count of the whole branch**, divided by 29,903 nt for substitutions
per site. It counts every nucleotide mutation on the branch, coding and noncoding
(`{clade}_nt_mutations.csv`). It is observed parsimony length, not an expected value.
Time-scaled lengths are not available per branch: `mat/node_dates.tsv` is keyed by the
global tree's node ids, and I did not check that they match the per-clade ids.

Median (quartiles) of mutations on the branch, 2-nt events, root path excluded:

| clade | all | internal | tip |
|---|---|---|---|
| 21J | 7 (4–13) = 2.3e-4 per site | 4 (3–8) | 9 (5–14) |
| 21K | 9 (4–16) = 3.0e-4 | 7 (3–16) | 10 (4–16) |
| 23A | 6 (3–10) = 2.0e-4 | 6 (3–9) | 6 (3–10) |
| 24E | 3 (2–7) = 1.0e-4 | 3 (2–5) | 4 (2–7) |

Event branches are selected: they carry at least 2 mutations, so they are longer than the
typical spike-mutating branch. 81% of the 21J and 77% of the 21K 2-nt events sit on tips.

## Does a sampled tip carry an intermediate codon? (`--paths`)

Intermediates are the parent codon with one of the two nucleotide changes applied.
A tip "carries" one when its final codon equals it, computed from `sample_paths.tsv`
and the clade founder codon. The 2-nt events outside the root path:

| clade | events | intermediate = founder codon | on some tip outside the event's subtree | on a tip below the event's closest mutated ancestor, outside the event's subtree |
|---|---|---|---|---|
| 21J | 2,273 | 9 | 2,223 | 48 |
| 21K | 3,293 | 30 | 3,162 | 71 |
| 23A | 232 | 5 | 181 | 7 |
| 24E | 134 | 0 | 120 | 2 |

(Columns 4 and 5 are out of the events whose intermediate is not the founder codon.)
The first count is nearly always true because some tip among thousands holds each
single-change codon. It does not show that the event's lineage passed through the
intermediate. The second count is stricter and is the one to use. Its depth depends on
how far up the closest mutated ancestor lies.
All four DMS clades were scanned, 21J (3.2 GB of paths) included.

## Not tested

- Whether these events are real double changes. APOBEC/ADAR clusters, recombinants and
  sequencing errors are plausible. Tips hold 81% (21J) and 77% (21K) of the 2-nt events, which may point to
  error-prone sequences, but this has not been checked.
- Whether UShER parsimony merges two single-nt steps into one branch, or splits one.
- Why 21H, 24H and 25C have high shares (1.5–1.7%).

## Pooled 0.61%: command, numerator and denominator (56 clades)

```bash
python3 -I multi_nt_events.py $R OUT --clades $(ls $R/mutations/*_mutations.tsv | xargs -n1 basename | sed 's/_mutations.tsv//')
```
Output: `results/all_56_clades_nopaths/summary_by_clade.tsv`, columns `s_nodes` and `s_nodes_multi`.
These counts include root-path nodes (56 of the 11,272 multi-nt nodes; 1,012 of the 1,848,095
denominator). Independent re-derivation of one clade, with the `S:` entry and the `,` matched
at the same `;`-position:

```bash
awk -F'\t' 'NR>1 { na=split($2,a,";"); split($3,n,";"); s=m=0;
  for(i=1;i<=na;i++) if (a[i] ~ /^S:/) { s=1; if (n[i] ~ /,/) m=1 }
  S+=s; M+=m } END { print S, M }' $R/mutations/24E_mutations.tsv      # 22403 141
```

| clade | spike-mutating nodes | nodes with a multi-nt spike codon change | % |
|---|---|---|---|
| 19A | 2,879 | 20 | 0.695 |
| 19B | 2,973 | 40 | 1.345 |
| 20A | 45,415 | 253 | 0.557 |
| 20B | 44,518 | 200 | 0.449 |
| 20C | 18,147 | 85 | 0.468 |
| 20D | 2,784 | 17 | 0.611 |
| 20E | 16,377 | 55 | 0.336 |
| 20F | 641 | 3 | 0.468 |
| 20G | 19,893 | 99 | 0.498 |
| 20H | 7,617 | 46 | 0.604 |
| 20I | 106,584 | 660 | 0.619 |
| 20J | 24,032 | 86 | 0.358 |
| 21B | 1,800 | 9 | 0.500 |
| 21C | 8,783 | 49 | 0.558 |
| 21D | 2,061 | 17 | 0.825 |
| 21E | 191 | 0 | 0.000 |
| 21F | 5,511 | 15 | 0.272 |
| 21G | 2,641 | 22 | 0.833 |
| 21H | 3,755 | 65 | 1.731 |
| 21I | 46,825 | 250 | 0.534 |
| 21J | 409,797 | 1,840 | 0.449 |
| 21K | 167,451 | 2,412 | 1.440 |
| 21L | 169,543 | 1,382 | 0.815 |
| 21M | 4,384 | 60 | 1.369 |
| 22A | 24,117 | 86 | 0.357 |
| 22B | 206,400 | 687 | 0.333 |
| 22C | 27,408 | 133 | 0.485 |
| 22D | 23,835 | 148 | 0.621 |
| 22E | 62,004 | 185 | 0.298 |
| 22F | 21,866 | 76 | 0.348 |
| 23A | 59,531 | 211 | 0.354 |
| 23B | 24,627 | 188 | 0.763 |
| 23C | 11,053 | 58 | 0.525 |
| 23D | 29,698 | 124 | 0.418 |
| 23E | 13,015 | 54 | 0.415 |
| 23F | 36,518 | 150 | 0.411 |
| 23G | 4,524 | 23 | 0.508 |
| 23H | 6,469 | 39 | 0.603 |
| 23I | 5,513 | 39 | 0.707 |
| 24A | 60,348 | 389 | 0.645 |
| 24B | 9,495 | 48 | 0.506 |
| 24C | 11,202 | 83 | 0.741 |
| 24D | 2,310 | 10 | 0.433 |
| 24E | 22,403 | 141 | 0.629 |
| 24F | 12,148 | 59 | 0.486 |
| 24G | 5,342 | 56 | 1.048 |
| 24H | 3,815 | 62 | 1.625 |
| 24I | 458 | 2 | 0.437 |
| 25A | 7,972 | 68 | 0.853 |
| 25B | 13,288 | 62 | 0.467 |
| 25C | 25,633 | 388 | 1.514 |
| 25D | 472 | 1 | 0.212 |
| 25E | 550 | 5 | 0.909 |
| 25F | 312 | 3 | 0.962 |
| 25G | 796 | 7 | 0.879 |
| 25H | 371 | 2 | 0.539 |
| **pooled** | **1,848,095** | **11,272** | **0.61** |

## Real or error? Split by how many tips share the node

Command: `multi_nt_bins.py $R OUT --clades <all 56>` (25 s). Root-path nodes are excluded.
Output: `results/bins56/bins_summary.tsv` (counts) and `spectrum.tsv`.
Two expectations for the number of 2-nt in-codon changes:

- **Chain expectation** (the path-cost model): per node, 1273 codons * 27 two-nt targets * t^2 / 9
  over P(>= 1 spike nt change), where t is the branch's substitutions per site estimated from its
  non-spike nucleotide mutations (n over 26,084 sites; t^2 as n(n-1)/L^2).
- **Coincidence expectation:** pairs of spike changes on a node, C(m,2), times the chance that two
  changes drawn from the clade's own observed per-site frequencies fall in one codon at two different
  positions. It needs no t.

| clade | tips sharing the node | spike-mutating nodes | with a 2-nt change | % | chain expectation % | same-codon pairs observed | coincidence expectation | ratio |
|---|---|---|---|---|---|---|---|---|
| 21J | 1 | 240,908 | 1,351 | 0.561 | 0.0049 | 2,682 | 45.1 | 59.41 |
| 21J | 2-9 | 136,349 | 312 | 0.229 | 0.0030 | 474 | 13.0 | 36.55 |
| 21J | 10+ | 32,535 | 54 | 0.166 | 0.0012 | 83 | 1.8 | 46.05 |
| 21K | 1 | 106,809 | 1,800 | 1.685 | 0.0041 | 3,509 | 53.8 | 65.27 |
| 21K | 2-9 | 52,042 | 403 | 0.774 | 0.0020 | 860 | 16.7 | 51.54 |
| 21K | 10+ | 8,585 | 83 | 0.967 | 0.0005 | 181 | 1.9 | 95.11 |
| 23A | 1 | 36,926 | 154 | 0.417 | 0.0050 | 242 | 6.1 | 39.66 |
| 23A | 2-9 | 18,800 | 36 | 0.191 | 0.0030 | 60 | 2.2 | 27.00 |
| 23A | 10+ | 3,771 | 5 | 0.133 | 0.0009 | 5 | 0.1 | 38.55 |
| 24E | 1 | 14,811 | 105 | 0.709 | 0.0048 | 147 | 3.0 | 48.46 |
| 24E | 2-9 | 6,283 | 20 | 0.318 | 0.0026 | 34 | 0.7 | 48.37 |
| 24E | 10+ | 1,267 | 4 | 0.316 | 0.0011 | 4 | 0.1 | 56.91 |
| POOLED | 1 | 1,117,562 | 8,107 | 0.725 | 0.0052 | 14,199 | 306.4 | 46.34 |
| POOLED | 2-9 | 605,498 | 2,113 | 0.349 | 0.0030 | 3,381 | 91.4 | 37.01 |
| POOLED | 10+ | 124,023 | 365 | 0.294 | 0.0012 | 592 | 10.6 | 55.87 |

The per-node rate is 2.1 to 2.5 times lower in shared nodes than on singletons. The excess over the
coincidence expectation is about the same in every bin (37 to 56 times pooled), so it is not confined
to singletons. Spectrum, pooled over 56 clades (singleton / 2-9 / 10+ tips): adjacent codon positions
80.5 / 79.5 / 83.5% of the 2-nt events; both changes transversions 33 / 35 / 32%; both C>T 6.4 / 6.2 / 3.3%;
both A>G 1.6 / 2.1 / 1.6%. The most common pair in 2-9 tips is C>T+C>T (161), then G>T+G>T (141).
The APOBEC context (TC) is known only for C>T at codon positions 2 and 3, so it is not a full test.
Not done: the background single-change spectrum for comparison, an adjacent-pair control across a
codon boundary, and a check for artifacts that many tips share.

## DMS join: are events with two deleterious intermediates depleted?

Command: `dms_path_check.py results/four_clades/events.tsv ~/re/viral-dasm/data/dms results/dms_path_check.tsv`
(events.tsv is local; the DMS files are in this repository). 2-nt events outside the root path whose parent
amino acid equals the DMS wildtype at the site. "Closed route" means both intermediate amino acids have DMS
effect below the threshold (a stop codon counts). Null: a target chosen uniformly among the possible 2-nt targets of
the same parent codon with a tolerated endpoint, complete DMS data, and the same number of transitions.

| clade | threshold | events analyzed | closed route, observed | closed route, expected | z | better-route effect, observed | expected |
|---|---|---|---|---|---|---|---|

Few events have a closed route (about 1 to 6 expected per clade), so the test has almost no power. Where there
is a signal it goes the other way: more closed routes than expected in Delta and BA.1 (z 1.4 and 2.9). The
better-route effect differs from the null by 0.01 to 0.1 in DMS units, which is small. 1,127 of 2,273 Delta events
have a missing DMS cell, so the analyzed set is a subset. This does not support a cost for intermediates. It does not rule one out.

## Why the 24E percentages differ between sessions

`pct_nodes_with_2nt` is the share of spike-mutating nodes that carry at least one 2-nt codon change.
Counting 2-nt codon changes instead gives 108 / 22 / 4 changes in 24E (singleton / 2-9 / 10+ tips), which is
0.729 / 0.350 / 0.316% of 14,811 / 6,283 / 1,267 nodes. A few nodes carry two such changes (105 / 20 / 4 nodes).
The root-path rule and the denominators are the same. `bins_summary.tsv` has both columns (`nodes_with_2nt`, `entries_2nt`).
The 10+ bin in the earlier message is 430 entries on 365 nodes in all 56 clades.

## Control: adjacent pairs across codon boundaries

Command: `multi_nt_controls.py $R OUT --clades <all 56> --detail 21J` (20 s). Output: `results/controls56/`.
For each node, pairs of spike nucleotide changes at positions p and p+g, split by whether both lie in one codon.
Observed pairs / expected pairs = ratio. The expectation is C(m,2) per node times 2 * sum r_p r_(p+g), with r_p the
clade's per-position change frequency (root-path nodes excluded).

| clade | tips sharing the node | adjacent, within codon | adjacent, across a codon boundary | 2 apart, within codon | 2 apart, across a boundary |
|---|---|---|---|---|---|
| POOLED | 1 | 10,902 / 219.8 = 49.60x | 5,693 / 77.1 = 73.86x | 3,297 / 86.6 = 38.06x | 7,605 / 224.7 = 33.85x |
| POOLED | 2-9 | 2,584 / 65.4 = 39.51x | 1,565 / 23.1 = 67.60x | 797 / 26.0 = 30.70x | 1,728 / 66.5 = 25.98x |
| POOLED | 10+ | 467 / 7.6 = 61.63x | 281 / 2.7 = 104.88x | 125 / 3.0 = 41.42x | 303 / 7.8 = 38.90x |
| 21J | 1 | 1,997 / 30.1 = 66.43x | 1,142 / 12.7 = 89.67x | 685 / 15.1 = 45.43x | 1,586 / 33.8 = 46.96x |
| 21J | 2-9 | 362 / 8.6 = 41.91x | 280 / 3.7 = 76.52x | 112 / 4.3 = 25.85x | 239 / 9.7 = 24.63x |
| 21J | 10+ | 66 / 1.2 = 54.98x | 53 / 0.5 = 104.22x | 17 / 0.6 = 28.23x | 49 / 1.4 = 36.33x |
| 21K | 1 | 2,704 / 37.5 = 72.06x | 1,180 / 12.2 = 96.64x | 805 / 16.2 = 49.58x | 1,729 / 37.0 = 46.74x |
| 21K | 2-9 | 627 / 11.7 = 53.83x | 325 / 3.8 = 85.75x | 233 / 5.0 = 46.23x | 449 / 11.5 = 39.10x |
| 21K | 10+ | 139 / 1.3 = 104.64x | 66 / 0.4 = 152.70x | 42 / 0.6 = 73.08x | 94 / 1.3 = 71.78x |
| 23A | 1 | 189 / 4.2 = 45.60x | 143 / 2.0 = 72.84x | 53 / 2.0 = 27.08x | 99 / 4.2 = 23.74x |
| 23A | 2-9 | 39 / 1.5 = 25.83x | 42 / 0.7 = 58.74x | 21 / 0.7 = 29.46x | 24 / 1.5 = 15.80x |
| 23A | 10+ | 2 / 0.1 = 22.70x | 5 / 0.0 = 119.82x | 3 / 0.0 = 72.11x | 0 / 0.1 = 0.00x |
| 24E | 1 | 126 / 2.2 = 56.11x | 48 / 0.7 = 74.09x | 21 / 0.8 = 26.66x | 52 / 2.0 = 25.57x |
| 24E | 2-9 | 24 / 0.5 = 46.12x | 11 / 0.1 = 73.27x | 10 / 0.2 = 54.78x | 5 / 0.5 = 10.61x |
| 24E | 10+ | 3 / 0.1 = 57.66x | 3 / 0.0 = 199.84x | 1 / 0.0 = 54.78x | 1 / 0.1 = 21.22x |

Pairs across a codon boundary are enriched at least as much as pairs inside a codon (adjacent: 74x against 50x
on singletons, 105x against 62x in nodes shared by 10+ tips). Pairs two apart are enriched 26 to 41 times, pooled, on
both sides. So the clustering follows nucleotide distance and does not follow codon structure.
Taking the frequencies r only from single-nt entries, so the multi-nt events do not feed their own expectation,
changes the pooled same-codon ratio from 46 / 37 / 56 to 48 / 38 / 58 (`results/bins56_rsingle/`, option `--r-single-only`).
A pair of changes at one site in two lineages counts once for each node, because each node is one draw.
A node with m changes contributes C(m,2) distinct pairs, each at most once. A 3-nt codon change counts as 3 pairs.

## Control: do the events recur at the same site pairs?

`results/controls56/pair_clade_bin.tsv` and `recurrent_pairs.tsv` (2-nt entries keyed by positions and substitutions).
In the 10+ bin there are 430 entries, 306 distinct pairs and 252 pairs seen once; the 10 most common pairs cover
83 entries (19%) and 35 clades contribute. In 2-9 tips: 2,580 entries, 1,489 pairs, 1,201 seen once. On singletons:
10,344 entries, 5,271 pairs, 3,843 seen once. The most recurrent pair in the whole run is C23018T,C23019T (713 entries,
18 clades; codon 486 CCT to TTT). So there is a hotspot tail, but most pairs are distinct.
The five most recurrent pairs within 21J alone (21J has 1,501 distinct pairs in 2,273 entries; 1,157 are seen once):

| pair | spike site | change | 2-nt events | nodes shared by 2+ tips | events with another nt change within 15 nt on the branch | median nt changes on branch |
|---|---|---|---|---|---|---|
| G22886T,A22887T | 442 | GAT>TTT (D442F) | 27 | 4 | 25 | 8 |
| T22673C,C22674T | 371 | TCC>CTC (S371L) | 27 | 4 | 18 | 7 |
| A21996G,C21997T | 145 | TAC>TGT (Y145C) | 26 | 2 | 26 | 5 |
| G23072A,G23073A | 504 | GGT>AAT (G504N) | 14 | 4 | 14 | 5 |
| G25352T,G25354T | 1264 | GTG>TTT (V1264F) | 13 | 5 | 0 | 3 |

Four of the five pairs sit on branches that carry another nucleotide change within 15 nt (25 of 27, 18 of 27,
26 of 26, 14 of 14 events). Sites 442, 371 and 504 lie in the receptor-binding region that many lineages change,
so nearby changes are expected there. Site 145 lies next to the 142 to 145 deletion region. The tables list
substitutions only (every entry matches `[ACGT]<pos>[ACGT]`), so a gap or indel next to a pair cannot be seen in
them. The alignment is not in the run directory. Testing the alignment-error explanation needs the raw sequences.

## Do a few big clades drive the 10+ bin?

Command: read `results/bins56/bins_summary.tsv`, rows with `bin == 10+`, no new run.
In the 10+ bin the 56 clades hold 124,023 nodes and 430 2-nt entries (0.347%). Among the 32 clades with at least 500
nodes in the bin the rate runs from 0.00% (24F, 24C, 24B, 23C, 21C) to 1.30% (21K, 112 entries on 8,585 nodes), then 23B
1.14% (16 on 1,402) and 25C 0.72% (9 on 1,248). 21K holds 6.9% of the nodes and 26.0% of the entries. 21J holds 26.2% of
the nodes and 14.4% of the entries; 20I 7.4% and 12.1%; 21L 8.9% and 12.1%. So the spread is not only clade size: BA.1 has
about four times the pooled rate. Only 21J, 21K and 21L have at least 1 expected coincidence pair in the bin; their ratios are
46x, 95x and 69x.
