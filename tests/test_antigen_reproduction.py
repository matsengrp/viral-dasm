"""What a wrong reproduction check would report, and what catches it.

`scripts/antigen_reproduction.py` answers one question -- does the model we
trained score this benchmark like the one antiGen ships -- and the ways it
could answer it wrongly are all quiet. A table that correlated each model
against the wrong column would still print four confident decimals; an
agreement column that had silently become a second copy of one model's DMS
correlation would still sit in the range a reader expects; and an in-corpus
flag that matched on a prefix would turn "never saw this background" into
"saw it". Each of those raises here instead.

Everything runs on hand-built frames and a temporary file, so it loads no
model and needs no cluster.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
for _path in (REPO_ROOT, REPO_ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
pearsonr = pytest.importorskip("scipy.stats").pearsonr

import antigen_reproduction as rep
import dms

#: Enough cells per stratum for `within_clade_metrics`, which refuses below three.
_PER_STRATUM = 6

#: What the rows say each model's cutoff is. Only their presence is checked.
_CUTOFFS = {rep.OURS: "2024-01-01", rep.PUBLISHED: "2023-01-01"}


def _scored(ours: list[float], published: list[float]) -> pd.DataFrame:
    """One homolog's cells with both score columns, spread over both strata.

    The two score columns are passed in rather than derived from the
    measurement, because every check below turns on the three columns being
    three different vectors: columns that were affine copies of one another
    would share every coefficient, and a swap between them would then be
    invisible.
    """
    rows = []
    for index in range(_PER_STRATUM):
        for offset, stratum in enumerate((dms.SINGLE_NT, dms.MULTI_NT)):
            at = index + offset * _PER_STRATUM
            rows.append(
                {
                    rep.DMS_COLUMN: float(index) - 2.0,
                    "stratum": stratum,
                    rep.OURS: ours[at],
                    rep.PUBLISHED: published[at],
                }
            )
    return pd.DataFrame(rows)


def _rows(ours: list[float], published: list[float]) -> pd.DataFrame:
    return rep.homolog_rows(
        "BA.1",
        _scored(ours, published),
        _CUTOFFS,
        {rep.OURS: {"BA.1"}, rep.PUBLISHED: set()},
    )


def _one(table: pd.DataFrame, model: str, stratum: str) -> pd.Series:
    picked = table[(table["model"] == model) & (table["stratum"] == stratum)]
    assert len(picked) == 1, f"{model}/{stratum} appears {len(picked)} times"
    return picked.iloc[0]


def test_each_model_is_correlated_against_its_own_column():
    """The swap no row count or column name would catch.

    Both models' scores live in one frame and are told apart only by which
    column a rename points at. If that rename picked the other model's column,
    every row would still be present, every ``n_mutations`` would still be
    right, and the table would simply attribute each model's coefficient to the
    other. So the coefficients are checked against `scipy` directly, computed
    here from the column each row claims to be reading.
    """
    ours = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 9.0, 1.0, 4.0, 0.0, 7.0, 2.0]
    published = [5.0, 1.0, 4.0, 0.0, 3.0, 2.0, 1.0, 8.0, 0.0, 5.0, 2.0, 6.0]
    table = _rows(ours, published)
    scored = _scored(ours, published)

    for stratum in (dms.SINGLE_NT, dms.MULTI_NT):
        subset = scored[scored["stratum"] == stratum]
        for model in (rep.OURS, rep.PUBLISHED):
            expected = pearsonr(subset[model], subset[rep.DMS_COLUMN])[0]
            assert _one(table, model, stratum)["pearson_r"] == pytest.approx(
                expected
            ), f"{model}/{stratum} is not the correlation of its own column"


def test_agreement_is_the_two_models_against_each_other():
    """Not a copy of either model's DMS correlation.

    The column is computed by the same function as the two beside it, with the
    second column swapped for the other model's score, and the frame it is
    handed already carries a ``dms_cell_entry`` of its own. An earlier version
    renamed in place, which left that name on two columns and made the
    statistic read a DataFrame -- the failure this pins the shape against.

    The fixture makes the three numbers mutually distinguishable: ours and
    published are chosen to agree with each other more closely than either
    agrees with the measurement, which is the arrangement the real check
    reports and the one a copied column would flatten.
    """
    # Neither model is linear in the measurement -- the two correlate with it
    # at about 0.85 and 0.21 on the two strata -- while agreeing with each
    # other above 0.99. Had ours been a straight line through the DMS its
    # coefficient would be 1.0 and would collide with the agreement by
    # arithmetic rather than by a bug, and the inequality below would be
    # testing the fixture instead of the code.
    ours = [0.0, 2.0, 1.0, 5.0, 3.0, 6.0, 4.0, 1.0, 7.0, 2.0, 8.0, 3.0]
    published = [0.2, 1.9, 1.3, 4.8, 3.4, 5.7, 4.3, 1.2, 6.6, 2.4, 7.8, 3.3]
    table = _rows(ours, published)
    scored = _scored(ours, published)

    for stratum in (dms.SINGLE_NT, dms.MULTI_NT):
        subset = scored[scored["stratum"] == stratum]
        expected = pearsonr(subset[rep.OURS], subset[rep.PUBLISHED])[0]
        for model in (rep.OURS, rep.PUBLISHED):
            row = _one(table, model, stratum)
            assert row["agreement_pearson_r"] == pytest.approx(expected)
            assert row["agreement_pearson_r"] != pytest.approx(row["pearson_r"])


def test_both_models_are_scored_over_the_same_cells():
    """The comparison's premise, which nothing else here would notice.

    Two models correlated over different cell populations are not comparable,
    however close their coefficients look. They share a frame, so this can only
    break if one column acquires a NaN the other has not -- which is exactly
    what an alphabet or lookup change upstream would do to one model and not
    the other.
    """
    ours = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 9.0, 1.0, 4.0, 0.0, 7.0, 2.0]
    published = [5.0, 1.0, 4.0, 0.0, 3.0, 2.0, 1.0, 8.0, 0.0, 5.0, 2.0, 6.0]
    table = _rows(ours, published)
    for stratum in dms.STRATA:
        counts = {
            model: _one(table, model, stratum)["n_mutations"]
            for model in (rep.OURS, rep.PUBLISHED)
        }
        assert counts[rep.OURS] == counts[rep.PUBLISHED], (
            f"{stratum}: the two models were scored over "
            f"{counts[rep.OURS]} and {counts[rep.PUBLISHED]} cells"
        )
    assert _one(table, rep.OURS, dms.ALL)["n_mutations"] == 2 * _PER_STRATUM


def test_the_in_corpus_flag_follows_the_model_not_the_row():
    """Each model's own cutoff decides it.

    A flag taken from the wrong model would be the most misleading cell in the
    table: it is the column that says whether a coefficient was produced by a
    model that had ever seen the background, and a reader comparing two rows
    would draw the opposite conclusion from a swapped one.
    """
    ours = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 9.0, 1.0, 4.0, 0.0, 7.0, 2.0]
    table = _rows(ours, list(reversed(ours)))
    assert _one(table, rep.OURS, dms.SINGLE_NT)["parent_in_corpus"]
    assert not _one(table, rep.PUBLISHED, dms.SINGLE_NT)["parent_in_corpus"]


def test_corpus_membership_is_a_whole_line_not_a_substring(tmp_path):
    """A prefix match would report a background the model never saw.

    antiGen's corpus carries one sequence per line, and a query is a member
    only if a whole line equals it. A containment test would match the query
    inside a longer record, and a startswith test would match a record the
    query is a prefix of -- both turning "absent" into "present", which is the
    direction that would wrongly make our substitute look unnecessary.
    """
    present = "MKV" * 5
    corpus = tmp_path / "examples.txt"
    corpus.write_text(
        "EXAMPLE_ID: 0\n"
        f"{present}\n"
        "MUTATIONS_TO_CHILDREN:\n"
        "317,Y\n"
        "\n"
        "EXAMPLE_ID: 1\n"
        f"{present}EXTRA\n"
    )
    hits = rep.corpus_hits(
        corpus,
        {
            "exact": present,
            "longer": present + "EXTRA",
            "prefix": present[:-3],
            "absent": "W" * len(present),
        },
    )
    assert hits == {"exact", "longer"}


def test_the_table_carries_the_columns_it_declares():
    """``REPRODUCTION_COLUMNS`` is what the CSV's readers index by name."""
    ours = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 9.0, 1.0, 4.0, 0.0, 7.0, 2.0]
    table = _rows(ours, list(reversed(ours)))
    missing = set(rep.REPRODUCTION_COLUMNS) - set(table.columns)
    assert not missing, f"homolog_rows produces no {sorted(missing)}"
