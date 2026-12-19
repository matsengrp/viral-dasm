"""What a wrong antiGen column would report, and what catches it.

Three failure modes here reach the predictor table as a correlation of the
wrong magnitude and raise nothing. The ``(position, amino-acid)`` axes can be transposed, or
the alphabet misordered, and every row count, key check and hash in
`scripts/dms_models.py`'s contract still passes. The model can be fed the clade
founder instead of the construct the assay expressed, and **nothing in that
contract can tell**: ``homolog_cells`` takes ``parent_aa`` from the founder and
every column where the two disagree has already been dropped, so the declared
sequence agrees with ``parent_aa`` either way. And the probability map can be
un-normalised, which moves every score by a constant and so is invisible to a
correlation but not to a reported ``log p``.

So the guards are a value assertion on the lookup, the committed query's gap
count and sha256 together with the sha256 of the filled string the model is
actually handed, and the map's sum. The last is also what makes the choice of
background safe rather than lucky: the invariant that no measured cell sits at
a column where founder and construct differ is asserted here, per homolog,
rather than taken from the issue that found it.

The fill is why there are two digests rather than one. This checkpoint's
alphabet is the twenty standard residues, so the committed projections cannot
be fed to it as they stand; `dms_antigen.fill_gaps` fills their deletion
columns from the Wuhan-Hu-1 reference. The gap count still guards the committed
file against a rule repointed at a founder, and the filled digest guards what
the manifest declares.
"""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import lib

import dasm2  # noqa: F401

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")

import dms_antigen
import dms_models
import dms_published
from founders import founder_aa_sequence
from lib import GENE

from dasm2.sequence.constants import AA_STR_SORTED

#: The construct projections `config.yaml` points at, as
#: ``dasm2-experiments`` #1962 records them: the number of deletion columns in
#: each, and the sha256 of the whole string. With :data:`EXPECTED_FILLED`,
#: **the only live guard on which background was scored** -- the clade founders
#: carry no gaps at all, so a rule quietly repointed at them fails the first
#: number here, and a projection rebuilt on a different deletion convention
#: fails the second.
EXPECTED_QUERIES = {
    "Delta": (
        2,
        "bbe63422d31d251ec9e4646dea5c99ab1b6a761d7d79a1992665de47c0537634",
    ),
    "BA.1": (
        6,
        "5f3398d44f945d0b62bed6f8bb602243007a02f0e666696f2aa2ed5cba053140",
    ),
    "XBB.1.5": (
        4,
        "92622b76bd6b5fb70b81e26e0d0778b48e9ce8e7bd173cf7c9757f20f3d134ae",
    ),
    "KP.3.1.1": (
        9,
        "de144a5e5047addeb4d788aae2dc3fffc07cf66a767106d61c12b7dc2c01818d",
    ),
}

#: The sha256 of each **filled** query -- what `dms_antigen.antigen_scores`
#: hands the model and what its manifest declares. Pinned separately from
#: :data:`EXPECTED_QUERIES` rather than derived from it at assert time, so a
#: change to :func:`dms_antigen.fill_gaps` that still produced a gap-free
#: string of the right length would have to move a number here.
EXPECTED_FILLED = {
    "Delta": "9dd4bb92fb78bc9f43288444c608592e4c74e13a465ecf90b6292d706b5a6582",
    "BA.1": "3e85b86b20fc14594b39a54df4672e8dfaa5367117c4e9d62efa6212749d998f",
    "XBB.1.5": "8c8e0a486ad24a0598776b4d2f8ce2ce142d4dfc2c4f10e0e6e175d6293b9cde",
    "KP.3.1.1": "36eeec0750e96db1ecbe7b534bfff95b2cea66d384087db6d28899eac6c6bf6f",
}

#: The homolog the slow checks run on, and the one `scripts/panel_spec.py`
#: names as :data:`panel_spec.SCATTER_HOMOLOG`. One forward pass rather
#: than three: the lookup, the alphabet and the normalisation are per-model
#: facts, not per-homolog ones, and the per-homolog fact is the query, which
#: every homolog is checked on above.
SCORED_HOMOLOG = "KP.3.1.1"

#: The floor the antiGen row at :data:`SCORED_HOMOLOG` must clear, stratum
#: ``all``. **One-sided, deliberately.** The defects this guards against all
#: push the coefficient *down*: a transposed axis and a founder background
#: score near zero, and a one-site misjoin lands around +0.24. An upper bound
#: would guard nothing and would fail on a better model or a cleaner release,
#: which says nothing about correctness. Measured at +0.4095 when this landed
#: and +0.4918 under the 0.3.0 checkpoint, so the floor sits well below both
#: and well above the misjoin.
MINIMUM_SPEARMAN = 0.30

_SPEC = lib.antigen_model()

#: The corpus this checkpoint was trained on, read from `config.yaml`'s
#: `corpora` map so that repinning the cutoff repoints this check with it. The
#: path is given rather than derived because the rungs do not share one layout:
#: the regenerated grid and the 2026 rung sit under different run directories,
#: and a derived path would silently miss and turn this check into a skip.
#: Outside the repository and ~110 MB, so :func:`corpus_records` skips where it
#: is unreadable and caches the read across the four homologs.
TRAINING_CORPUS = lib.antigen_corpora()[_SPEC.cutoff]

#: The house convention: on the host that builds the figure a skip is itself
#: the failure, because every check below that reaches the model or the assays
#: is gated on one of these. Raised at collection so the reason is the missing
#: path, not a pile of skip reasons. `tests/test_dms.py` sets the precedent.
REQUIRE_DATA = os.environ.get("VIRAL_DASM_REQUIRE_DATA") == "1"

needs_dms = pytest.mark.skipif(
    not all(lib.dms_dataset(h).path.is_file() for h in lib.dms_homologs()),
    reason="the DMS CSVs are not readable here",
)

needs_antigen = pytest.mark.skipif(
    not (_SPEC.checkout / "antiGen").is_dir(),
    reason=f"the antiGen checkout is not readable at {_SPEC.checkout}",
)


if REQUIRE_DATA:
    _absent = []
    if not all(lib.dms_dataset(h).path.is_file() for h in lib.dms_homologs()):
        _absent.append("the DMS CSVs")
    if not (_SPEC.checkout / "antiGen").is_dir():
        _absent.append(f"the antiGen checkout at {_SPEC.checkout}")
    if not TRAINING_CORPUS.is_file():
        _absent.append(f"antiGen's training corpus at {TRAINING_CORPUS}")
    if _absent:
        raise RuntimeError(
            f"VIRAL_DASM_REQUIRE_DATA=1 but {' and '.join(_absent)} "
            f"cannot be read, so every check that reaches the model or the "
            f"assays would skip and the suite would pass having tested none "
            f"of them."
        )


@pytest.fixture(scope="module")
def filled_queries():
    """Every committed projection, gap-filled as the pipeline fills it.

    Needs the clade founders, so it is gated the way everything else that
    reaches mat-pcp is. The fill is the pipeline's, not a restatement: a test
    that filled from its own reference would pass against a
    :func:`dms_antigen.fill_gaps` that had stopped doing this.
    """
    reference = founder_aa_sequence(dms_antigen.REFERENCE_CLADE, GENE)
    parents = dms_antigen.read_parents(_SPEC.parents)
    return {
        homolog: dms_antigen.fill_gaps(query, reference)
        for homolog, query in parents.items()
    }


@pytest.fixture(scope="module")
def scored(filled_queries):
    """One real forward pass, shared. Loading the model costs about 20 seconds.

    On the **filled** query, because that is what the pipeline scores: this
    checkpoint's alphabet has no ``-`` column, so the committed string as it
    stands raises ``KeyError`` inside ``score_batch``.
    """
    query = filled_queries[SCORED_HOMOLOG]
    probs, alphabet = dms_antigen.substitution_probabilities(
        _SPEC.checkout, _SPEC.checkpoint, query
    )
    return probs, alphabet, query


def test_the_lookup_reads_the_cell_it_says_it_does():
    """The assertion the contract cannot make: the score's own value.

    Built by hand so the expected number is arithmetic rather than another run
    of the code under test. A transposed axis, a misordered alphabet, or a
    lookup that dropped the mutant and read the wild-type column would satisfy
    every row count, key and hash `scripts/dms_models.py` checks, and would
    pass the normalisation check below as well.
    """
    alphabet = "ACDEFGHIKLMNPQRSTVWY*-"
    columns = dms_antigen.antigen_columns(alphabet)
    probs = np.full((5, len(alphabet)), 1e-9)
    # Site 3 (index 2) to W, and site 1 (index 0) to C, at values no other cell
    # carries. The transpose of each is a different cell, so a swapped axis
    # reads 1e-9 and fails.
    probs[2, alphabet.index("W")] = 0.25
    probs[0, alphabet.index("C")] = 0.5
    scores = dms_antigen.cell_scores(
        probs, columns, np.array([3, 1]), pd.Series(["W", "C"])
    )
    assert scores == pytest.approx([np.log(0.25), np.log(0.5)])


def test_the_alphabet_conversion_is_written_down_rather_than_assumed():
    """A reordered alphabet on either side transposes every lookup silently."""
    identity = dms_antigen.antigen_columns("ACDEFGHIKLMNPQRSTVWY*-")
    assert identity == tuple(range(20))
    # Reversed, so every column moves and the mapping has to follow it.
    reversed_20 = "YWVTSRQPNMLKIHGFEDCA"
    assert dms_antigen.antigen_columns(reversed_20) == tuple(range(19, -1, -1))
    with pytest.raises(ValueError, match="no column for"):
        dms_antigen.antigen_columns("ACDEFGHIKLMNPQRSTVW")


def test_a_zero_probability_is_refused_rather_than_logged():
    """``log(0)`` is ``-inf``, which `validate_scores` would report as a NaN count."""
    alphabet = "ACDEFGHIKLMNPQRSTVWY*-"
    columns = dms_antigen.antigen_columns(alphabet)
    probs = np.full((3, len(alphabet)), 0.1)
    probs[1, alphabet.index("K")] = 0.0
    with pytest.raises(ValueError, match="probability 0"):
        dms_antigen.cell_scores(probs, columns, np.array([2]), pd.Series(["K"]))


def test_the_committed_queries_are_the_construct_projections_they_claim():
    """Trap 1's first guard: the gap count and the hash of what is committed.

    The founders carry no gaps, so a rule repointed at them fails the first
    number. Checked on the committed FASTA rather than on the issue that
    recorded the hashes, so a re-exported file has to still be the same string.
    The string the model is *scored* on is the fill of this one, which
    `test_the_filled_queries_are_the_strings_the_manifest_will_declare` pins.
    """
    parents = dms_antigen.read_parents(_SPEC.parents)
    assert sorted(parents) == sorted(lib.dms_homologs())
    for homolog, (gaps, digest) in EXPECTED_QUERIES.items():
        query = parents[homolog]
        assert len(query) == 1273
        assert query.count("-") == gaps
        assert hashlib.sha256(query.encode()).hexdigest() == digest
    assert sorted(EXPECTED_FILLED) == sorted(EXPECTED_QUERIES)


@needs_dms
def test_the_filled_queries_are_the_strings_the_manifest_will_declare(
    filled_queries,
):
    """The second half of trap 1, now that the committed string is not scored.

    `antigen_scores` declares ``sequence_sha256(filled)``, so the digest a
    reader checks is the filled query's. Pinned here against the same numbers
    `data/antigen/PROVENANCE.md` tabulates, and checked to be gap-free and in
    frame, which is what `score_batch` requires of it.

    This pins the string, not the declaring. That `antigen_scores` declares
    *this* string rather than the committed one is held by
    `test_antigen_clears_the_band_the_issue_predicted`, which runs the real
    function: `write_scores` refuses a manifest whose declared sequence
    disagrees with the frame's ``parent_aa``.
    """
    for homolog, digest in EXPECTED_FILLED.items():
        filled = filled_queries[homolog]
        assert len(filled) == 1273
        assert "-" not in filled
        assert dms_models.sequence_sha256(filled) == digest


@needs_dms
def test_no_measured_cell_sits_where_founder_and_construct_disagree():
    """Why feeding the construct cannot move which cells are compared.

    ``homolog_cells`` supplies ``parent_aa`` from the clade founder while the
    model reads the construct projection, so a measured cell at a column where
    the two differ would be scored against one parent and reported against
    another -- and at a deletion column `write_scores` would refuse it, since
    the declared sequence carries ``-`` there and ``parent_aa`` cannot. This
    asserts the premise instead of trusting it: the disagreement is real (the
    counts below are not zero) and disjoint from the cells.
    """
    parents = dms_antigen.read_parents(_SPEC.parents)
    for homolog in lib.dms_homologs():
        cells, founder = dms_models.homolog_cells(homolog)
        query = parents[homolog]
        differing = {
            site
            for site in range(1, len(founder) + 1)
            if founder[site - 1] != query[site - 1]
        }
        assert differing, (
            f"{homolog}: the construct projection and the clade founder agree "
            f"everywhere, so this test has stopped distinguishing them"
        )
        assert not differing & set(cells["aa_site"]), (
            f"{homolog}: measured cells sit at "
            f"{sorted(differing & set(cells['aa_site']))}, where the founder "
            f"and the construct disagree. The background is no longer a free "
            f"choice: those cells are scored against one parent and reported "
            f"against another."
        )


@needs_antigen
@needs_dms
def test_the_zeroed_cell_at_each_position_is_the_querys_own_residue(scored):
    """The model's own output traces the query, which fixes the row axis.

    ``score_batch`` zeroes the wild-type cell at every position. So the pattern
    of zeros in the map *is* the query sequence, read out of the checkpoint's
    own forward pass rather than asserted against the string that was fed in.
    That makes this the check for an off-by-one in the row index and for a
    mis-ordered alphabet at the same time: shift the rows by one, or permute
    the columns, and the zeroed residue stops matching the query almost
    everywhere.
    """
    probs, alphabet, query = scored
    for position, residue in enumerate(query):
        zeroed = {
            alphabet[column]
            for column in range(len(alphabet))
            if probs[position, column] == 0.0
        }
        assert zeroed == {residue}, (
            f"position {position + 1}: the map zeroes {sorted(zeroed)} but "
            f"the query carries {residue!r}. The row axis and the query "
            f"have come apart, which no row count or hash would catch."
        )


@needs_dms
def test_the_published_wildtype_column_pins_the_site_numbering():
    """What actually holds the DMS frame to the founder's, measured both ways.

    It is tempting to check this by comparing the scored query against
    ``parent_aa``. That proves nothing: `dms_models.homolog_cells` builds
    ``parent_aa`` as ``founder[site - 1]``, so both sides are indexed by the
    same ``aa_site`` and a shift in the study's own numbering moves them
    together. `test_no_measured_cell_sits_where_founder_and_construct_disagree`
    already covers what such a comparison does establish.

    The genuinely independent source is the study's own ``wildtype`` column,
    which `dms.load_dms` checks against the clade founder and drops on
    mismatch. This pins that check's discriminating power rather than assuming
    it: in frame the two agree almost everywhere, and one residue either way
    they agree at close to the background rate a random protein would give, so
    a shifted release loses nearly every measurement and `load_dms`'s
    accounting cannot miss it.
    """
    for homolog in lib.dms_homologs():
        dataset = lib.dms_dataset(homolog)
        founder = founder_aa_sequence(dataset.clade, GENE)
        published = dms_published.normalise_published(
            pd.read_csv(dataset.path), dataset
        )
        rates = {}
        for shift in (-1, 0, 1):
            pairs = [
                (founder[site - 1 + shift], wildtype)
                for site, wildtype in zip(published["site"], published["wildtype"])
                if 0 <= site - 1 + shift < len(founder)
            ]
            rates[shift] = sum(a == b for a, b in pairs) / len(pairs)
        assert rates[0] > 0.95, (
            f"{homolog}: the published wildtype column agrees with the "
            f"{dataset.clade} founder at only {rates[0]:.1%} of sites, so the "
            f"two are not in the same frame"
        )
        for shift in (-1, 1):
            assert rates[shift] < 0.25, (
                f"{homolog}: shifting the site index by {shift:+d} still agrees "
                f"at {rates[shift]:.1%}, so this check cannot tell a correct "
                f"frame from a shifted one"
            )


@needs_antigen
@needs_dms
def test_the_probability_map_is_normalised_before_the_log(scored):
    """An un-normalised map shifts every ``log p`` by a constant.

    Invisible to a correlation and visible in a reported number, which is why
    `scripts/dms_antigen.py` pins ``--drop-gap-stop``: that flag renormalises,
    and a reader comparing this column against another run's has to know which
    normalisation it is on.

    Under this checkpoint the flag has nothing to drop, and that is asserted
    here rather than left as a remark: the alphabet is exactly the twenty
    standard residues, so there is no ``*`` or ``-`` column to carry mass. If a
    later checkpoint brings either back, this fails and
    `dms_antigen.DROP_GAP_STOP`'s docstring stops being true at the same
    moment.
    """
    probs, alphabet, _ = scored
    assert set(alphabet) == set(AA_STR_SORTED), (
        f"the model's alphabet is {alphabet!r}, not the twenty standard "
        f"residues; `DROP_GAP_STOP` is no longer a no-op and the filled query "
        f"is no longer the only thing that can be fed to it"
    )
    assert probs.shape == (1273, len(alphabet))
    assert probs.sum() == pytest.approx(1.0, abs=2e-7)


@needs_antigen
@needs_dms
def test_antigen_clears_the_band_the_issue_predicted():
    """The canary, on the pipeline's own cells rather than on the raw CSV.

    A transposed axis or a founder background both score near zero here while
    passing every other check in this file's contract, so this is the one
    assertion that holds the whole path to an answer rather than to a shape.
    """
    stats = pytest.importorskip("scipy.stats")
    frame, manifest, _ = dms_antigen.antigen_scores(SCORED_HOMOLOG)
    cells, _ = dms_models.homolog_cells(SCORED_HOMOLOG)
    merged, _ = dms_models.join_scores(cells, [(frame, manifest)])

    assert merged[dms_antigen.ANTIGEN].notna().all()
    rho = stats.spearmanr(
        merged[dms_antigen.ANTIGEN], merged["dms_cell_entry"]
    ).statistic
    assert rho >= MINIMUM_SPEARMAN, (
        f"antiGen's Spearman against {SCORED_HOMOLOG} is {rho:+.4f}, below "
        f"{MINIMUM_SPEARMAN}. A transposed axis or the clade founder as the "
        f"background both land near zero, and joining each score to the next "
        f"site's measurement lands around +0.24."
    )


@pytest.fixture(scope="module")
def corpus_records():
    """antiGen's training examples for this cutoff, split into records.

    Split on the line, not the substring: ``PARENT_EXAMPLE_ID: `` ends with
    ``EXAMPLE_ID: ``, so splitting on the bare token cuts every record in two
    and the "block" a sequence lands in spans into the record after it.
    """
    if not TRAINING_CORPUS.is_file():
        pytest.skip(f"antiGen's training corpus is not readable at {TRAINING_CORPUS}")
    records, current = [], []
    for line in TRAINING_CORPUS.read_text().splitlines():
        if line.startswith("EXAMPLE_ID:") and current:
            records.append("\n".join(current))
            current = []
        current.append(line)
    if current:
        records.append("\n".join(current))
    return records


@needs_dms
@pytest.mark.parametrize("homolog", sorted(EXPECTED_QUERIES))
def test_each_scored_parent_is_in_antigens_training_corpus(
    homolog: str, filled_queries, corpus_records
):
    """The property the configured cutoff is chosen for.

    antiGen trains one model per time cutoff on the branches whose parent node
    predates it, so a cutoff that predates a DMS parent would score a sequence
    the model never saw. 2026-01-01 is the last of the grid's 24 rungs and
    holds all four; the rungs that hold all four are recorded in
    `data/antigen/PROVENANCE.md`. The sequence looked for is the filled query
    :data:`EXPECTED_FILLED` pins, which is the string the model is handed, so
    this cannot pass against a different one.

    **Occurrence and a live node, not a per-occurrence training label.** The
    corpus this replaced carried its own ``TRAINING`` / ``TESTING`` labels and
    this test held both conditions on every occurrence. The 0.3.0 corpus
    carries no labels at all -- the 90/10 split happens inside
    ``antiGen/train.py`` at training time, from a seeded ``Generator`` over the
    records in file order. Reproducing that draw inside pytest would assert a
    property of someone else's training script and break on any change to
    ``split_examples``, so the split assignment is recorded once in
    `data/antigen/PROVENANCE.md` with the command that produced it, and what
    stays here is the half that catches the real regression: a parent this
    checkpoint never saw. Do not restore the per-occurrence rule without a
    corpus that labels its own records.

    **One node or several.** Delta's spike is carried by many nodes that differ
    elsewhere in the genome; antiGen scores a sequence rather than a node, so a
    parent the tree reaches by several routes is in sample at least as firmly
    as one it reaches by a single route. A parent found nowhere is a hard
    failure.
    """
    query = filled_queries[homolog]
    assert hashlib.sha256(query.encode()).hexdigest() == EXPECTED_FILLED[homolog]

    hits = [record for record in corpus_records if f"\n{query}\n" in record]
    assert hits, (
        f"{homolog}'s scored parent occurs nowhere in antiGen's training "
        f"corpus for the {_SPEC.cutoff} cutoff, so the table would report a "
        f"sequence this checkpoint never saw"
    )
    assert any(
        record.split("MUTATIONS_TO_CHILDREN:\n")[1].strip() for record in hits
    ), (
        f"{homolog}'s scored parent occurs {len(hits)} times and every "
        f"occurrence carries no mutations to children, so antiGen's "
        f"`ignore_dead_ends` drops them all and the node contributes no "
        f"gradient however the split fell"
    )


def test_fill_gaps_takes_the_reference_residue_at_every_gap():
    """The fill is positional, and leaves everything else alone."""
    assert dms_antigen.fill_gaps("A-C-E", "VWXYZ") == "AWCYE"
    assert dms_antigen.fill_gaps("ACE", "VWX") == "ACE"
    # A gap in the reference is only a problem where the query gaps too, so
    # this must pass: rejecting any `-` in the reference would be wrong.
    assert dms_antigen.fill_gaps("AC", "A-") == "AC"
    with pytest.raises(ValueError, match="length mismatch"):
        dms_antigen.fill_gaps("AC", "ACE")
    with pytest.raises(ValueError, match="carries a gap"):
        dms_antigen.fill_gaps("A-C", "A-C")


def test_the_reference_clade_is_the_one_the_config_points_at():
    """`REFERENCE_CLADE` and `config.yaml`'s reference FASTA cannot drift apart.

    The constant's comment says the two "should be visibly the same choice",
    which nothing otherwise enforces: repointing `reference_sequence_file` at
    another founder would leave `fill_gaps` filling from 19A with no
    disagreement anywhere. Asserted against the configured path's stem.
    """
    reference_file = lib.mat_pcp_path("reference_sequence_file")
    assert reference_file.stem == dms_antigen.REFERENCE_CLADE, (
        f"`config.yaml` points at {reference_file.name} while "
        f"`dms_antigen.REFERENCE_CLADE` is {dms_antigen.REFERENCE_CLADE!r}; "
        f"the fill would come from a different founder than the one the rest "
        f"of the pipeline calls the reference"
    )


@needs_dms
def test_the_ancestor_fill_and_the_reference_fill_are_the_same_string():
    """What makes filling from Wuhan-Hu-1 the authors' own recipe.

    ``TUTORIAL.md`` tells a user to fill from a recent ancestor. Filling from
    the reference is only the same thing because at every gap column the
    homolog's own clade founder carries the reference residue -- a deletion is
    a column the lineage lost, not one it changed. Asserted rather than
    believed, and asserted against the founders rather than against a list of
    columns, so a rebuilt projection that gapped a column the lineage really
    did substitute would fail here instead of handing the model a background
    the virus never had.
    """
    reference = founder_aa_sequence(dms_antigen.REFERENCE_CLADE, GENE)
    parents = dms_antigen.read_parents(_SPEC.parents)
    total_gaps = 0
    for homolog in lib.dms_homologs():
        query = parents[homolog]
        founder = founder_aa_sequence(lib.dms_dataset(homolog).clade, GENE)
        dms_antigen.assert_ancestor_fill_agrees(query, reference, founder)
        total_gaps += query.count("-")
    # Read off :data:`EXPECTED_QUERIES` rather than restated, so a re-projection
    # is one edit there and not two. The guard is that there are gap columns to
    # check at all: a projection that lost them would pass the loop vacuously.
    expected = sum(gaps for gaps, _ in EXPECTED_QUERIES.values())
    assert total_gaps == expected > 0, (
        f"the four projections carry {total_gaps} deletion columns between "
        f"them against the {expected} `EXPECTED_QUERIES` pins, so this test "
        f"is no longer checking the set of columns the fill touches"
    )


def test_the_ancestor_fill_check_catches_a_substituted_column():
    """A founder that *differs* at a gap column is refused, not filled over."""
    with pytest.raises(ValueError, match="no longer be filling from the ancestor"):
        dms_antigen.assert_ancestor_fill_agrees("A-C", "AWC", "AYC")
    # Two gap columns with only the second disagreeing, so an implementation
    # that stops at the first gap it finds fails here.
    with pytest.raises(ValueError, match="site 3"):
        dms_antigen.assert_ancestor_fill_agrees("A--C", "AWYC", "AWZC")
    # And agreement at the gap column passes, whatever the rest does.
    dms_antigen.assert_ancestor_fill_agrees("A-C", "AWC", "QWZ")
