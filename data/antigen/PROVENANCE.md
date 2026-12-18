# Where these two files came from

`fig:dms`'s predictor comparison sets the DASM against antiGen, so this directory carries the antiGen checkpoint that row is scored by and the sequences it is fed. `config.yaml`'s `antigen` block pins each one's md5 and declares how `scripts/dms_antigen.py` uses them; this file records where the bytes came from, under what terms, and the two facts about them that no digest can state — what the model is handed, since the committed sequences are not fed as they stand, and that each is one the model trained on.

Separate from `data/dms/PROVENANCE.md`, which documents the four published DMS datasets. These are a model and its inputs, not measurements.

## `fitness_simple_d128_n2_lr0.0001_20261215_171206_best.pt`

| | |
|---|---|
| model | antiGen `fitness_simple`, `d_model` 128, 2 layers, trained `seq_len` 1273, fixed coordinate frame |
| source | `/fh/fast/matsen_e/shared/specht-antigen/v0.3.0/runs/cv10-member_256ep_cutoff-2024-01-01_split-4_init-104_orca03/series/2024-01-01/valsel/antigen_vs_s4/` |
| run manifest | `.../cv10-member_256ep_cutoff-2024-01-01_split-4_init-104_orca03/manifest.txt`, which ties checkpoint, framework commit and corpus md5 together |
| trained with | [`evo-design/antiGen`](https://github.com/evo-design/antiGen) 0.3.0 at `7865692`, checked out at `/fh/fast/matsen_e/shared/specht-antigen/repo-0.3.0` with nothing modified |
| trained on | `/fh/fast/matsen_e/shared/specht-antigen/v0.2.1-regen/rundir/output/sc2-2024-01-01/train/examples_2024-01-01_cur.txt`, 99,349,492 bytes, md5 `becc456fdb638802980a9ee7a691fe5b`. `v0.2.1-regen` is the regenerated **data** directory, reused unchanged by the 0.3.0 training run |
| licence | MIT, `LICENSE`, `Copyright (c) 2026 Ivan Specht` |
| taken on | 2026-12-16 |
| size | 2,274,633 bytes |
| md5 | `b4d1838dac065c9de4e6a7368936405b` |
| sha256 | `77f1bafa00151f0f63e356d15e0176670b2e217b756a44ffac80cade305f9ae2` |
| byte-identical to the source | yes |
| recipe | the checkpoint's own `train_args`: 256 epochs, batch 64, lr 1e-4, `split_seed` 4, `seed` 104, `val_mode` random, `val_frac` 0.1. Best pooled validation NLL 7.6033 at epoch 247, `global_step` 238,576; 17,797 s on an L40S |

**The cutoff is 2024-01-01 because it is the only one that has all four parents, and that is read rather than argued.** The comparison asks what antiGen predicts about a scan that has **already been performed**, so every DMS parent sequence must be one the model trained on; the earlier rungs predate the later lineages. Each gap-filled parent (see `scripts/dms_antigen.py`'s `fill_gaps`, and the table below) was searched for as an exact 1,273-column string in every rung's dumped examples:

| rung | Delta | BA.1 | XBB.1.5 | KP.3.1.1 |
|---|---:|---:|---:|---:|
| 2021-04-01 … 2021-10-01 | 1–4 | 0 | 0 | 0 |
| 2022-01-01 | 36 | 0 | 0 | 0 |
| 2022-04-01 | 15 | 2 | 1 | 0 |
| 2022-07-01 … 2023-10-01 | 11–29 | 1–2 | 0 | 0 |
| **2024-01-01** | **26** | **3** | **1** | **1** |

KP.3.1.1 occurs at this rung and at no other, as `EXAMPLE_ID 31112`: reached from its parent `31111` by `Q,492,E` — KP.3's hallmark Q493E in the authors' zero-based site numbering — and carrying `82,A` as a mutation to children, so antiGen's `ignore_dead_ends` keeps it. XBB.1.5 is `21476` and BA.1 is `7491`, `8221` and `9110`. Delta's spike is carried by 26 nodes that differ elsewhere in the genome, which is unsurprising for a background that circulated widely before the cutoff.

**The in-sample property is weaker than the one it replaces.** The corpus this checkpoint's predecessor trained on carried its own `TRAINING` / `TESTING` labels — 143,066 and 2,260 — and all nine matching records were labelled `TRAINING`. The 0.3.0 corpus carries **no labels at all**: 68,342 records, zero `TRAINING` lines, because the 90/10 split happens inside `antiGen/train.py`'s `split_examples` at training time, from a seeded draw over the records in file order. Reproducing that draw with

```python
rng = np.random.default_rng([4, zlib.crc32(b"examples_2024-01-01_cur")])
perm = rng.permutation(68342)
val = set(perm[: round(0.1 * 68342)].tolist())   # 6,834 held out, 61,508 trained
```

gives the 61,508 / 6,834 the run manifest reports, and puts **28 of the 31 matching records in train**: 24 of Delta's 26, 2 of BA.1's 3, and the only XBB.1.5 and only KP.3.1.1 records. So the claim this file makes is no longer *every occurrence of every parent trained*, but **each parent occurs, and at least one occurrence of each is in the training half** — and for XBB.1.5 and KP.3.1.1 the only occurrence is.

`tests/test_dms_antigen.py` holds the robust half of that: each filled query occurs verbatim, with a non-empty `MUTATIONS_TO_CHILDREN`. It does **not** reproduce the split. Asserting a property of someone else's training script inside pytest would break on any upstream change to `split_examples` while catching nothing the occurrence check misses; the regression that matters is a parent the model never saw.

Three caveats a reader of the antiGen row needs, none of which this file can fix:

- **One member, not an ensemble, and that costs about 0.016.** 0.3.0 ships a ten-member CV ensemble, but only at the 2023-01-01 cutoff (`antiGen/pretrained/sc2_2023-01-01/` is the only shipped arm); this is a single member retrained at 2024-01-01, and the sibling run failed on an sm_120 kernel mismatch, so it is the only one that exists. It is tempting to note that it scores 0.5416 mean single-nucleotide Pearson *r* against that ensemble's 0.5425 and call the difference negligible — but those two numbers differ in **two** ways, member count and cutoff, so the near-equality is two effects cancelling rather than evidence about either. Held at one cutoff, the shipped members score 0.5232 / 0.5262 / 0.5418 (min / median / max) against the ensemble's 0.5425, so ensembling is worth roughly +0.016 mean *r* over the median member and the member spread is about 0.019. The antiGen row is therefore a single-member point estimate with no error bar, and most likely **understates** a fully specified antiGen by about that much.
- **The previous row was the undertrained one.** The run manifest records upstream's own `reproduce/slurm/train_valsel_seed.sh 2024-01-01` against a clean checkout at the release commit, with `EPOCHS=256` — the budget `REPRODUCE.md:167` records for the published 2023-01-01 arm. The checkpoint this replaces ran 16 epochs capped at 10,000 batches over a 143,066-record corpus, which is about 4.5 epochs. So the swap moves the comparator *onto* the authors' published recipe rather than off it, and a gain of 0.05 to 0.12 is unremarkable once that is seen: the old number was the anomaly.
- **The epoch was chosen on the validation set it is reported on.** `antiGen/train.py:383` says so itself: `--val-mode random` yields no selection-free set. That bears on antiGen's own forecasting metrics, not on a correlation against a DMS the model never saw, but it is what `_best` in the filename means.
- **The 0.3.0 reproduction has not been re-established.** `v0.3.0/reports/` holds a BA.2.86 score dump and a load check, not the recall-AUC agreement the earlier grid's write-up reported.

**The fill does not account for the gain; it runs against it.** The swap changes two things at once — the checkpoint and the query, which is now gap-filled — so the two were separated by scoring the *old* checkpoint on the *filled* query, which its 22-token alphabet accepts. Single-nucleotide Pearson *r* for Delta / BA.1 / XBB.1.5 / KP.3.1.1:

| | Delta | BA.1 | XBB.1.5 | KP.3.1.1 |
|---|---:|---:|---:|---:|
| old checkpoint, gapped query (what this replaces) | 0.3883 | 0.4702 | 0.4451 | 0.5251 |
| old checkpoint, filled query | 0.3700 | 0.4052 | 0.4083 | 0.4729 |
| new checkpoint, filled query | 0.4652 | 0.5187 | 0.5640 | 0.6185 |

The fill costs the old checkpoint 0.018 to 0.065. Holding the query fixed at the filled string, the checkpoint alone is worth 0.095 to 0.156 — more than the end-to-end change. One caveat on the middle row: the filled string is out of the *old* corpus, which holds the gapped spelling, so part of that cost may be an out-of-sample penalty rather than a context penalty. Either way the fill cannot manufacture the gain.

**Why a 24E background sits in a corpus cut at 2024-01-01**, when mat-pcp records no 24E sample collected before that date. The corpus carries no post-cutoff leakage — the maximum node date tracks every rung exactly, and is 2023.9986 at this one — so the matching record is a *reconstructed internal state* that the tree dates before the cutoff, not an observed pre-cutoff sample of a designated 24E genome. The two sources are counting different things: mat-pcp counts assigned samples, the corpus counts ancestral states.

The checkpoint's own `cutoff` and `cutoff_years` fields read `1.0`. That is a stale default in the framework's config, **not** this model's cutoff: what sets the cutoff is the corpus the run was given, which is the one named above.

The code is reached through `config.yaml`'s `antigen.checkout` rather than committed or taken as a dependency; that entry records why.

## `dms_parents.fasta`

| | |
|---|---|
| source repository | [`matsengrp/dasm2-experiments`](https://github.com/matsengrp/dasm2-experiments), issue #1962, branch `1939-dms-parent-sequences` |
| path there | `experiments/2026-10-30-external-dms-benchmarks/dms_parents.json`, each homolog's `model_input.sequence` |
| source commit | `4972e582` |
| taken on | 2026-11-12 |
| md5 | `ed52ae34f4178f34e5acdb237d893cf4` |
| format | four records, wrapped at 60 columns, named by homolog as `config.yaml` names them |

Delta's record was added later than the other three and not taken from #1962, which had no 1,273-column projection for it. It was built by the recipe that issue records, and the implementation was validated by reproducing BA.1's committed record byte for byte, including its sha256, before being run on Delta.

Each record is the **WH1 projection of the construct that assay expressed**, 1,273 columns, carrying the lineage's real deletions as `-`. **The model is not fed these strings.** 0.3.0's alphabet is the twenty standard residues, so `score_batch` raises on a `-`; `scripts/dms_antigen.py`'s `fill_gaps` fills every deletion column from the 19A (Wuhan-Hu-1) founder before the forward pass, and the filled string is what the manifest declares:

| homolog | clade | deletion columns | sha256, as committed | sha256, as scored |
|---|---|---:|---|---|
| Delta | 21J | 2 | `bbe63422d31d251ec9e4646dea5c99ab1b6a761d7d79a1992665de47c0537634` | `9dd4bb92fb78bc9f43288444c608592e4c74e13a465ecf90b6292d706b5a6582` |
| BA.1 | 21K | 6 | `5f3398d44f945d0b62bed6f8bb602243007a02f0e666696f2aa2ed5cba053140` | `3e85b86b20fc14594b39a54df4672e8dfaa5367117c4e9d62efa6212749d998f` |
| XBB.1.5 | 23A | 4 | `92622b76bd6b5fb70b81e26e0d0778b48e9ce8e7bd173cf7c9757f20f3d134ae` | `8c8e0a486ad24a0598776b4d2f8ce2ce142d4dfc2c4f10e0e6e175d6293b9cde` |
| KP.3.1.1 | 24E | 9 | `de144a5e5047addeb4d788aae2dc3fffc07cf66a767106d61c12b7dc2c01818d` | `36eeec0750e96db1ecbe7b534bfff95b2cea66d384087db6d28899eac6c6bf6f` |

**Filling from the reference is filling from the ancestor.** `TUTORIAL.md:192` tells a user to fill from a recent ancestor; here the two coincide, because at every one of the 21 gap columns across the four parents the homolog's own clade founder carries exactly the 19A residue — a deletion is a column the lineage lost, not one it changed. That is asserted against the founders rather than stated, so a projection that gapped a column the lineage really did substitute would fail rather than hand the model a background the virus never had. No measured cell sits at a filled column: `load_dms` has already dropped every cell whose site the construct deleted.

**Still not the clade founder**, which is what BLOSUM62, the leaf frequency predictor and the DASM all score against. After the fill the two declarations differ at only 1 / 2 / 2 / 2 columns (Delta / BA.1 / XBB.1.5 / KP.3.1.1), down from 3 / 8 / 6 / 11 — so what now justifies the choice is not the deletions but the training corpus: the filled projection occurs verbatim in the examples this checkpoint trained on, and the clade founder does not. Under a founder query KP.3.1.1 matches nothing at any rung, which would give up the in-sample property the cutoff was chosen for; the cost of keeping it is at most 0.0065 Pearson *r* per background. `scripts/dms.py`'s masked-site and founder-disagreement filters have already removed every disagreeing column, so the choice moves no measured cell — it moves only the 1,273-residue context the transformer conditions on. Nothing in `scripts/dms_models.py`'s contract can distinguish the two, which is why the gap counts and both sets of hashes above are asserted in `tests/test_dms_antigen.py`; they are the only live guard.

**BA.1's deletion convention is not the DMS site map's.** #1962's `training_frame_adjustment` records it: the site map places the three-residue NTD deletion at WH1 143–145 and keeps `D` at 142, while Nextclade and antiGen's own reconstruction place it at 142–144 and keep `D` at 145. The protein is identical either way and nothing raises; these sequences use the training convention, which is what the model was fitted in.

**Delta needs the same reconciliation, and the fill makes it matter more.** Its `E156G` with `del157/158` can be written `G--` at WH1 156–158, which is the frame the DMS site map uses, or `--G`, which is the training convention. Ungapped the protein is the same either way; **filled it is not**, because the two spellings put the gaps at different columns: `--G` fills to `EFG` and `G--` to `GFR`. So this is no longer a bookkeeping choice between two spellings of one sequence but a choice between two 1,273-residue contexts. The 2024-01-01 corpus settles it the same way the old dump did: the filled `--G` string occurs 26 times as a whole record and the filled `G--` string 0 times, and across the whole corpus the local context `SWMESEFGVYSS` that `--G` produces occurs 13,515 times against 6 for `GFR`'s. The DMS measures site 156 with wildtype `G` and has no rows at 157 or 158, and `load_dms` drops all eleven site-156 cells, so `cell_scores`'s `rows = sites - 1` never indexes one of these columns.

#1962 also stores an `antigen_training_residue` counterfactual for XBB.1.5 — the same string with every column that departs from its nearest antiGen training example set to that example's residue. It differs at exactly one column, site 490 (`F` against `S`), and site 490 is dropped by `load_dms`'s founder-mismatch filter, so it cannot move a single measured cell. It is not carried here for that reason.

## The shipped weights this checkpoint is checked against

antiGen 0.3.0 does ship trained weights, which 0.2.1 did not: `antiGen/pretrained/sc2_2023-01-01/` holds `base.pt` and a `cv10/` directory of ten cross-validation members. Nothing from it is copied here, so this section records only what the reproduction check reaches for and why that is not what the figures score.

| | |
|---|---|
| registry name | `sc2-2023-01-01`, the ten members combined by the published mean of log-probabilities (`antiGen/pretrained/__init__.py`, `MeanLogProbEnsemble`) |
| in the checkout | `/fh/fast/matsen_e/shared/specht-antigen/repo-0.3.0/antiGen/pretrained/sc2_2023-01-01/` |
| cutoff | 2023-01-01, the twelfth of the grid's 24 quarterly rungs (2020-04-01 … 2026-01-01) |
| trained on | not released. The authors ship 2.3 MB of code and one example FASTA, and no corpus |

**Why it is not the model the figures score.** Its cutoff holds neither the XBB.1.5 nor the KP.3.1.1 parent, so two of the four backgrounds would be scored by a model that never saw them. That is read, not assumed: searching each gap-filled parent as an exact 1,273-column string gives Delta and BA.1 present at 2023-01-01 and the other two absent there. The search is over *our* regeneration of that rung, since the authors release no corpus — a stand-in roughly half the size of their GISAID one, so for XBB.1.5, which was circulating by late 2022, absence here is weaker evidence than it is for KP.3.1.1, whose lineage did not yet exist.

**What the check is for.** `rule antigen_reproduction` scores both models on the DMS benchmark and writes `results/panels/dms/antigen_reproduction.csv`. The two are deliberately unmatched — the shipped model has a year less data but was trained on a corpus about twice the size — so agreement between them is evidence that neither difference is what the benchmark reads, and therefore that training our own at a cutoff the authors publish no weights for did not change what the antiGen row reports. Both models go through `score_batch`, so they meet the same whole-map softmax, wild-type mask, `1e-8` clamp and renormalisation, and a difference between them is a difference of weights.
