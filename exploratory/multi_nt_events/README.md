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
