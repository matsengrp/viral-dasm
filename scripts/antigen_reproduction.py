"""Our trained antiGen model against the one its authors ship.

The manuscript scores antiGen with a model we trained ourselves, because the
authors release weights for one cutoff only and that cutoff's corpus does not
hold every DMS parent sequence. This table is the check on that substitution:
it scores **both** models on the same benchmark and asks whether they agree.

**The two models are deliberately not matched.** The shipped model sits three
years earlier on the same quarterly grid, at a cutoff whose corpus holds
53,916 records against the 75,647 ours was trained on, and it is a ten-member
ensemble where ours is one model. That is the point. If a model with three
years less data and a different ensemble rule lands in the same place on this
benchmark, then neither difference is what the benchmark is reading, and our
substitute is a fair stand-in for theirs.
Agreement is the result here; a matched pair would not have been evidence of
anything.

Three readouts per homolog, each per stratum:

``pearson_r`` and the columns beside it
    Each model against the DMS measurements, computed by
    ``within_clade_metrics`` -- the same function behind
    ``predictor_correlations.csv``, so a row here is comparable with a row
    there rather than being a second implementation of Pearson.

``agreement_pearson_r`` and ``agreement_spearman_rho``
    The two models against **each other**, over the same cells. This is the
    sharper of the two readouts: two models can correlate alike with the DMS
    while disagreeing cell by cell, and only this column would show it.

``parent_in_corpus``
    Whether that homolog's parent sequence occurs in the corpus drawn at that
    model's cutoff. Where it is false for the shipped model, that model is
    scoring a background it never saw, and the comparison on that homolog
    answers a different question -- which is why the column is carried beside
    the numbers rather than used to filter them. See ``config.yaml`` for how
    far the 2023-01-01 corpus stands in for the authors' unreleased one.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

# `lib` first, so this repository's root is on `sys.path` before anything
# imports `dasm2` and the vendored fork wins over an editable install.
from lib import (
    antigen_corpora,
    antigen_model,
    antigen_published,
    assert_dasm2_is_this_repo,
    dms_homologs,
)

import dasm2  # noqa: F401  (imported first for its side effects)

assert_dasm2_is_this_repo()

import dms
import dms_antigen
import dms_models
import founders
import lib
import pandas as pd
from panel_spec import (
    DMS_ANTIGEN_REPRODUCTION,
    DMS_SELECTION,
    panel_csv_path,
)

from dasm2.analysis.viral_fitness_eval import within_clade_metrics

#: What the rows call each model. ``OURS`` is the checkpoint `config.yaml`
#: pins and the figures score; ``PUBLISHED`` is the shipped registry entry.
OURS = "ours"
PUBLISHED = "published"

#: The DMS column each model is correlated against, as in `dms_summary`.
DMS_COLUMN = "dms_cell_entry"

#: What ``within_clade_metrics`` requires its predictor column to be called.
METRIC_COLUMN = "log_selection_factor"

#: The CSV's columns, in order.
REPRODUCTION_COLUMNS = (
    "homolog",
    "model",
    "cutoff",
    "parent_in_corpus",
    "stratum",
    "pearson_r",
    "spearman_rho",
    "regression_slope",
    "n_mutations",
    "agreement_pearson_r",
    "agreement_spearman_rho",
    "agreement_slope",
)


def filled_queries() -> dict[str, str]:
    """Each homolog's parent, gap-filled, exactly as the scoring rule builds it.

    Through ``dms_antigen``'s own helpers rather than reimplemented here: the
    check is worthless if the two paths build the query differently, and the
    cheapest way to guarantee they do not is to call the same code.
    """
    spec = antigen_model()
    dms_antigen.assert_pinned(spec)
    parents = dms_antigen.read_parents(spec.parents)
    reference = founders.founder_aa_sequence(dms_antigen.REFERENCE_CLADE, lib.GENE)
    return {
        homolog: dms_antigen.fill_gaps(parents[homolog], reference)
        for homolog in dms_homologs()
    }


def corpus_hits(path: Path, queries: dict[str, str]) -> set[str]:
    """Which of ``queries`` occur verbatim in one antiGen example corpus.

    One streaming pass for all four, because the corpora run to ~100 MB and a
    pass per homolog would read the same file four times. An antiGen record
    carries its node's sequence on a line of its own, so an exact line match is
    the membership test; the length guard is there to skip the ~1.1 million
    lines that cannot match before paying for a string comparison.
    """
    want = {sequence: homolog for homolog, sequence in queries.items()}
    if len(want) != len(queries):
        # Keyed by sequence, so two homologs sharing a filled parent would
        # collapse and one would read as absent from every corpus. Not
        # reachable with the four DMS parents, and loud here rather than a
        # silent `false` in the column the manuscript cites.
        raise ValueError(
            f"{len(queries)} queries share only {len(want)} distinct "
            f"sequences; the in-corpus flag cannot tell them apart"
        )
    width = {len(sequence) for sequence in want}
    found: set[str] = set()
    with path.open() as handle:
        for line in handle:
            line = line.rstrip("\n")
            if len(line) in width and line in want:
                found.add(want[line])
    return found


def _metrics(frame: pd.DataFrame, homolog: str, score: str, against: str):
    """``within_clade_metrics`` on two named columns of one frame.

    It reads a fixed pair of column names, so the pair being compared is
    renamed into them. Both readouts in this table are the same statistic over
    a different second column -- the DMS for the correlation with the
    measurements, the other model's score for the agreement -- so they go
    through one call rather than two code paths that could drift.

    The two columns are **selected** before being renamed, not renamed in
    place: the agreement call renames a model's score to ``dms_cell_entry``,
    and a frame that still carried its own would then hold that name twice and
    hand ``within_clade_metrics`` a DataFrame where it expects a Series.
    """
    renamed = frame[[score, against]].rename(
        columns={score: METRIC_COLUMN, against: DMS_COLUMN}
    )
    return within_clade_metrics({homolog: renamed}, DMS_COLUMN).drop(columns="clade")


def homolog_rows(
    homolog: str,
    scored: pd.DataFrame,
    cutoffs: dict[str, str],
    in_corpus: dict[str, set[str]],
) -> pd.DataFrame:
    """Both models' rows for one homolog, one per stratum.

    ``scored`` carries ``dms_cell_entry``, ``stratum`` and a score column per
    model, all over the same cells -- which is what lets the agreement columns
    be computed over exactly the cells the correlations were.
    """
    rows = []
    for stratum in dms.STRATA:
        subset = scored if stratum == dms.ALL else scored[scored["stratum"] == stratum]
        agreement = _metrics(subset, homolog, OURS, PUBLISHED)
        for model in (OURS, PUBLISHED):
            metrics = _metrics(subset, homolog, model, DMS_COLUMN)
            rows.append(
                metrics.assign(
                    homolog=homolog,
                    model=model,
                    cutoff=cutoffs[model],
                    parent_in_corpus=homolog in in_corpus[model],
                    stratum=stratum,
                    agreement_pearson_r=agreement["pearson_r"].iloc[0],
                    agreement_spearman_rho=agreement["spearman_rho"].iloc[0],
                    # Our score regressed on the shipped model's, so a level or
                    # scale difference between the two shows here. The
                    # correlations above cannot see one: both are invariant to
                    # an affine shift of either axis.
                    agreement_slope=agreement["regression_slope"].iloc[0],
                )
            )
    return pd.concat(rows, ignore_index=True)


def score_homolog(homolog: str, query: str) -> pd.DataFrame:
    """One homolog's measured cells with both models' log probabilities joined.

    Both maps come from ``score_batch`` through ``dms_antigen``, so the shipped
    model meets the same whole-map softmax, wild-type mask, clamp and
    renormalisation ours does, and the two score columns differ only in which
    weights produced them.
    """
    spec = antigen_model()
    cells, _ = dms_models.homolog_cells(homolog)
    sites = cells["aa_site"].to_numpy()
    mutants = cells["mutant_aa"]

    maps = {
        OURS: dms_antigen.substitution_probabilities(
            spec.checkout, spec.checkpoint, query
        ),
        PUBLISHED: dms_antigen.published_probabilities(
            spec.checkout, antigen_published().name, query
        ),
    }
    scored = cells[[DMS_COLUMN, "stratum"]].copy()
    for model, (probs, alphabet) in maps.items():
        scored[model] = dms_antigen.cell_scores(
            probs, dms_antigen.antigen_columns(alphabet), sites, mutants
        )
    return scored


def summarize() -> pd.DataFrame:
    """The whole table: every homolog, both models, every stratum."""
    spec = antigen_model()
    published = antigen_published()
    cutoffs = {OURS: spec.cutoff, PUBLISHED: published.cutoff}

    queries = filled_queries()
    corpora = antigen_corpora()
    missing = sorted(set(cutoffs.values()) - set(corpora))
    if missing:
        raise KeyError(
            f"`antigen.corpora` has no entry for {missing}; it needs one per "
            f"cutoff being scored, because the in-corpus flag is read from it"
        )
    in_corpus = {
        model: corpus_hits(corpora[cutoff], queries)
        for model, cutoff in cutoffs.items()
    }

    table = pd.concat(
        [
            homolog_rows(
                homolog, score_homolog(homolog, queries[homolog]), cutoffs, in_corpus
            )
            for homolog in dms_homologs()
        ],
        ignore_index=True,
    )
    ordered = pd.Categorical(
        table["stratum"], categories=list(dms.STRATA), ordered=True
    )
    table = table.assign(stratum=ordered).sort_values(["homolog", "stratum", "model"])
    return table[list(REPRODUCTION_COLUMNS)].reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=panel_csv_path(DMS_SELECTION, DMS_ANTIGEN_REPRODUCTION),
        help="where the table goes; defaults to the path the rule declares",
    )
    args = parser.parse_args()

    table = summarize()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    print(f"wrote {args.output}: {len(table)} rows")
    for row in table[table["stratum"] == dms.SINGLE_NT].itertuples():
        print(
            f"  {row.homolog:10s} {row.model:10s} {row.cutoff}  "
            f"in_corpus={row.parent_in_corpus!s:5s} "
            f"pearson={row.pearson_r:+.4f} spearman={row.spearman_rho:+.4f} "
            f"agree={row.agreement_pearson_r:+.4f}"
        )


if __name__ == "__main__":
    main()
