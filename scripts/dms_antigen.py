"""antiGen as a predictor of the spike DMS: the comparison's published model.

The paper's Results say the DASM beats antiGen, and this is the arm that has to
earn it. antiGen is a transformer trained on the UShER tree's own branches --
the same evolutionary signal the DASM reads -- so unlike BLOSUM62 and the leaf
frequency it is not a floor to subtract but a competitor at the same task.

**What it reports is a probability, not a fitness effect.** ``score_batch``
returns one softmax over the whole (position x amino-acid) map with the
wild-type cell removed, renormalised over the sequence's candidate
substitutions: a whole-sequence distribution over mutation events, not an
independent per-position categorical. So this column is ``log p``, while the
DASM's is ``log f``. Whatever reports the two together has to say which is
which; nothing here converts between them, because no conversion exists that
does not assume a mutation model.

**The background is the construct, not the clade founder.** The other
predictors score against the clade founder, which is the frame they were
trained in. antiGen is fed the WH1 projection of the sequence each assay
actually expressed. What makes that the right background here is not the
deletions -- see :func:`fill_gaps`, which fills them -- but the training
corpus: the filled projection occurs verbatim in the examples this checkpoint
was trained on, and the clade founder does not. Under a founder query KP.3.1.1
matches no record at any rung of the authors' grid, so taking it would give up
the in-sample property this checkpoint's cutoff was chosen for.

After the fill the two declarations differ at only 1 / 2 / 2 / 2 columns
(Delta / BA.1 / XBB.1.5 / KP.3.1.1), down from 3 / 8 / 6 / 11, and ``load_dms``
has already dropped every measured cell at a disagreeing column -- so this
moves no measured cell: it moves only what the transformer conditions on.
Nothing in the predictor contract can tell the two apart, which is why the
sequence's sha256 is what the manifest declares.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

# `lib` first, so this repository's root is on `sys.path` before anything
# imports `dasm2` and the vendored fork wins over an editable install.
import lib
from lib import antigen_model, assert_dasm2_is_this_repo, dms_dataset, dms_homologs

import dasm2  # noqa: F401  (imported first for its side effects)

assert_dasm2_is_this_repo()

import dms
import dms_models
import founders
import numpy as np
import pandas as pd

from dasm2.sequence.constants import AA_STR_SORTED, AA_STR_TO_IDX

#: This predictor's id, as `results/panels/dms/` carries it and
#: `scripts/panel_spec.py` lists in :data:`panel_spec.DMS_PREDICTORS`.
ANTIGEN = "antigen"

#: The device the forward pass runs on. **Not a default and not an option.**
#: `antiGen/infer.py` takes CUDA whenever a GPU is visible, and this rule runs
#: beside training jobs that own the cards -- `scripts/gpu_slot.py` hands those
#: out and the figure rules hold no slot. The whole pass is a few seconds of CPU
#: work on four 1,273-residue queries, so there is nothing to win by asking.
DEVICE = "cpu"

#: Zero the stop and gap columns and renormalise, as `antiGen/infer.py`'s
#: ``--drop-gap-stop`` does. **Under this checkpoint it is a no-op**, and
#: structurally so: 0.3.0's alphabet is the twenty standard residues, and
#: ``score_batch`` guards the branch with ``if tok in aa_to_idx``, so there is
#: no column for it to zero. Measured max ``|delta log p|`` across all four
#: queries is exactly ``0.000e+00``.
#:
#: Pinned ``True`` rather than dropped, for two reasons. It keeps this call
#: identical to the one `antiGen-infer` makes, so a reader comparing the two
#: finds no difference to explain. And it is the right side of the choice if a
#: later checkpoint carries ``*`` or ``-`` again: a DMS measures substitutions,
#: and leaving probability mass on deletions and stops would put this column on
#: a different normalisation from the quantity it is compared against.
DROP_GAP_STOP = True

#: The clade whose founder is the Wuhan-Hu-1 reference, which is what
#: :func:`fill_gaps` fills from. Named here rather than spelled at the call
#: site because `config.yaml`'s ``reference_sequence_file`` points at this same
#: founder, and the two should be visibly the same choice.
REFERENCE_CLADE = "19A"


def antigen_columns(alphabet: str) -> tuple[int, ...]:
    """For each residue of ``AA_STR_SORTED``, its column in antiGen's alphabet.

    Spelled out rather than assumed to be the identity. It *is* the identity
    today -- this checkpoint's alphabet is ``ACDEFGHIKLMNPQRSTVWY``, exactly
    this repository's twenty -- and that is exactly why it is written down: a
    reordered alphabet on either side would transpose every lookup while
    passing every row count, key check and hash the contract makes, and arrive
    as a correlation of the wrong magnitude. The alphabet has already moved
    once, from the 22 tokens the previous checkpoint carried to these twenty,
    which is the kind of drift this guards against.

    Raises:
        ValueError: If the model's alphabet omits a standard residue, which
            would leave a measured cell unscorable rather than mis-scored.
    """
    index = {residue: column for column, residue in enumerate(alphabet)}
    missing = [residue for residue in AA_STR_SORTED if residue not in index]
    if missing:
        raise ValueError(
            f"antiGen's alphabet {alphabet!r} carries no column for {missing}, "
            f"which this assay measures substitutions to"
        )
    return tuple(index[residue] for residue in AA_STR_SORTED)


def read_parents(path: Path) -> dict[str, str]:
    """The query sequence per homolog, from the committed FASTA.

    Its own reader, for two reasons neither of which is a flaw in the shared
    ones. ``founders.py`` is not a candidate at all: it reads *nucleotide*
    FASTAs and translates them, so it never sees a file like this one. And
    ``dasm2.io.read_fasta_first_sequence`` returns only the first record, while
    this file carries four. What is left is a multi-record amino-acid read
    whose sequences carry ``-`` columns on purpose -- they are projections of a
    construct onto WH1 coordinates, where a deletion is a column rather than a
    missing residue.
    """
    sequences: dict[str, str] = {}
    name: str | None = None
    chunks: list[str] = []
    for line in Path(path).read_text().splitlines():
        if line.startswith(">"):
            if name is not None:
                sequences[name] = "".join(chunks)
            name = line[1:].strip()
            chunks = []
        elif line.strip():
            chunks.append(line.strip())
    if name is not None:
        sequences[name] = "".join(chunks)
    return sequences


def fill_gaps(query: str, reference: str) -> str:
    """The query with its deletion columns filled from a reference residue.

    **Required, not a convention.** This checkpoint's alphabet is the twenty
    standard residues, so ``score_batch`` raises ``KeyError: '-'`` on a query
    that carries one.

    What to fill with is the authors' call, not ours: ``TUTORIAL.md`` tells a
    user to fill from a recent ancestor. Here that choice collapses, because at
    every one of the 21 gap columns across the four parents the homolog's own
    clade founder carries exactly the Wuhan-Hu-1 residue -- a deletion is a
    column the lineage lost, not one it changed. So reference fill and ancestor
    fill are the same string, and :func:`assert_ancestor_fill_agrees` asserts
    that rather than leaving it to be believed.

    No measured cell sits at a filled column: ``load_dms`` has already dropped
    every cell whose site the construct deleted. The fill moves only the
    1,273-residue context the transformer conditions on.

    Raises:
        ValueError: If the two strings differ in length, or if the reference
            carries a gap at a column the query also gaps -- either of which
            would leave a ``-`` in the string handed to the model.
    """
    if len(query) != len(reference):
        raise ValueError(
            f"the query is {len(query)} residues and the reference "
            f"{len(reference)}; both are WH1 projections, so a length "
            f"mismatch means one of the two frames moved"
        )
    filled = "".join(
        residue if residue != "-" else fill for residue, fill in zip(query, reference)
    )
    if "-" in filled:
        columns = [index + 1 for index, aa in enumerate(filled) if aa == "-"]
        raise ValueError(
            f"the reference carries a gap at {columns}, so the filled query "
            f"still does; antiGen's alphabet has no column for it"
        )
    return filled


def assert_ancestor_fill_agrees(query: str, reference: str, founder: str) -> None:
    """At every gap column, the clade founder carries the reference residue.

    The claim :func:`fill_gaps` rests on, checked against the two sequences
    rather than argued. If a lineage ever did *change* a residue at a column it
    elsewhere deletes, filling from the reference would hand the model a
    background the virus never had, and nothing downstream could tell: the
    manifest would declare the filled string's digest and the correlation would
    move by an amount no test pins.

    Raises:
        ValueError: If any gap column's founder residue differs from the
            reference's, which means the fill is no longer the ancestor fill.
    """
    disagree = [
        (index + 1, founder[index], reference[index])
        for index, residue in enumerate(query)
        if residue == "-" and founder[index] != reference[index]
    ]
    if disagree:
        raise ValueError(
            f"the clade founder and the reference disagree at {len(disagree)} "
            f"gap columns, e.g. site {disagree[0][0]}: founder "
            f"{disagree[0][1]!r} against reference {disagree[0][2]!r}. Filling "
            f"from the reference would no longer be filling from the ancestor."
        )


def assert_pinned(spec) -> None:
    """Fail unless the checkpoint and the parent FASTA are the pinned files.

    The digest is a gate: both files are received rather than built, and a
    changed one would move the antiGen row of the predictor table while the
    pipeline kept running. Shared by the scoring entry point and the
    reproduction check so the two cannot come to disagree about which
    checkpoint "ours" means.
    """
    for label, path, pinned in (
        ("checkpoint", spec.checkpoint, spec.checkpoint_md5),
        ("parents", spec.parents, spec.parents_md5),
    ):
        found = lib.file_md5(path)
        if found != pinned:
            raise ValueError(
                f"antigen.{label} at {path} has md5 {found}, but `config.yaml` "
                f"pins {pinned}. The digest is a gate: a changed file moves "
                f"the antiGen row of the predictor table and nothing else "
                f"would notice."
            )


def substitution_probabilities(checkout: Path, checkpoint: Path, query: str):
    """antiGen's ``(L, E)`` probability map for one query, and its alphabet.

    The checkout goes on ``sys.path`` here rather than at module import: it is a
    `config.yaml` path, so it is not known until :func:`lib.antigen_model` has
    been read, and a module-level import would make every test in this file --
    including the ones that check the alphabet conversion with no model at all
    -- depend on a tree outside the checkout.

    Returns:
        ``(probs, alphabet)`` -- the map as a ``(L, E)`` NumPy array and the
        alphabet its second axis is indexed by, taken from the model rather than
        restated so the conversion is checked against the checkpoint that was
        loaded.
    """

    def load():
        from antiGen.models.factory import load_model

        return load_model(str(checkpoint), device=DEVICE)[0]

    return _probabilities(checkout, load, query)


def published_probabilities(checkout: Path, name: str, query: str):
    """The same map, from a model the antiGen package itself ships.

    ``name`` is a key of ``antiGen.pretrained``'s registry rather than a path,
    so the ensemble rule travels with it: ``sc2-2023-01-01`` loads ten members
    and returns them combined by the authors' published mean of
    log-probabilities, which naming the ten files by hand would not.

    Scoring goes through :func:`_probabilities`, so the shipped model and ours
    meet ``score_batch`` on the same terms -- the same whole-map softmax, the
    same wild-type mask, the same ``1e-8`` clamp and the same renormalisation.
    A comparison of the two is then a comparison of weights, which is what the
    reproduction check is for.

    Returns:
        ``(probs, alphabet)``, as :func:`substitution_probabilities` does.
    """

    def load():
        from antiGen import pretrained

        return pretrained.load(name, device=DEVICE)[0]

    return _probabilities(checkout, load, query)


def _probabilities(checkout: Path, load, query: str):
    """One query's ``(L, E)`` map, given something that returns a model.

    The checkout goes on ``sys.path`` here and not in the callers' ``load``
    closures, because it has to be there before the closure's own ``import``
    runs.
    """
    if str(checkout) not in sys.path:
        sys.path.insert(0, str(checkout))
    from antiGen.infer import score_batch

    model = load()
    model.eval()
    alphabet = model.config.alphabet.amino_acids
    if len(query) != model.config.seq_len:
        raise ValueError(
            f"the query is {len(query)} residues and this model predicts on a "
            f"fixed frame of {model.config.seq_len}; the committed parents are "
            f"WH1 projections, so a length mismatch means the projection moved"
        )
    batch = score_batch(model, [query], alphabet, DEVICE, DROP_GAP_STOP)
    return batch[0].numpy().astype(np.float64), alphabet


def cell_scores(
    probs: np.ndarray,
    columns: tuple[int, ...],
    sites: np.ndarray,
    mutants: pd.Series,
) -> np.ndarray:
    """``log p`` for each measured cell, looked out of the dense map.

    A per-cell lookup, as both reference predictors are: ``load_dms`` has
    already removed every cell that would ask for an insertion site, a ``-``, a
    ``*`` or a non-standard residue, so indexing the map by
    ``(aa_site - 1, column)`` makes all of those impossible by construction
    rather than by a filter this would have to keep in step with
    `scripts/dms.py`.

    Raises:
        ValueError: If a cell's probability is zero, which ``log`` would turn
            into ``-inf``. Under this checkpoint's twenty-token alphabet
            ``score_batch`` zeroes the wild-type residue at each position and
            nothing else -- so this fires only if a measured cell's mutant
            residue is the query's own residue there, which would mean the
            parent the model read and the parent the contract supplies have
            come apart.
    """
    rows = sites - 1
    cols = np.array([columns[AA_STR_TO_IDX[aa]] for aa in mutants])
    picked = probs[rows, cols]
    zero = np.flatnonzero(picked == 0.0)
    if zero.size:
        first = int(zero[0])
        raise ValueError(
            f"{zero.size} measured cells carry probability 0, e.g. site "
            f"{int(sites[first])} to {mutants.iloc[first]!r}. `score_batch` "
            f"zeroes the wild-type cell at each position, so this means the "
            f"query's residue there is the mutant the assay measured"
        )
    return np.log(picked)


def antigen_scores(homolog: str) -> tuple[pd.DataFrame, dms_models.Manifest, str]:
    """antiGen's ``log p`` for every cell one homolog's assay measured.

    Returns:
        ``(frame, manifest, sequence)``, where ``sequence`` is the **filled**
        query -- the string the model was handed and the one the manifest's
        digest declares, not the gapped projection the FASTA carries.
    """
    spec = antigen_model()
    assert_pinned(spec)
    parents = read_parents(spec.parents)
    try:
        query = parents[homolog]
    except KeyError:
        raise KeyError(
            f"{spec.parents} carries no record for {homolog!r}; it holds "
            f"{sorted(parents)}"
        ) from None

    reference = founders.founder_aa_sequence(REFERENCE_CLADE, lib.GENE)
    clade = dms_dataset(homolog).clade
    # Fill first: its length check is the one that explains a frame mismatch,
    # and indexing the founder before it would raise a bare `IndexError`.
    filled = fill_gaps(query, reference)
    assert_ancestor_fill_agrees(
        query, reference, founders.founder_aa_sequence(clade, lib.GENE)
    )

    cells, _ = dms_models.homolog_cells(homolog)
    probs, alphabet = substitution_probabilities(spec.checkout, spec.checkpoint, filled)
    columns = antigen_columns(alphabet)
    scores = cell_scores(
        probs, columns, cells["aa_site"].to_numpy(), cells["mutant_aa"]
    )

    frame = cells.assign(model=ANTIGEN, score=scores)
    manifest = dms_models.Manifest(
        model=ANTIGEN,
        strata=dms.STRATA,
        frame=(
            f"WH1 projection of the construct {homolog}'s assay expressed, "
            f"gap-filled from the {REFERENCE_CLADE} (Wuhan-Hu-1) reference at "
            f"{query.count('-')} columns, **not** the {clade} clade founder "
            f"the other predictors score against; scored by antiGen "
            f"{spec.checkpoint.name} (md5 {spec.checkpoint_md5}) trained "
            f"through the {spec.cutoff} cutoff, from the checkout at "
            f"{spec.checkout}, --drop-gap-stop on, on {DEVICE}; log of a "
            f"whole-sequence probability over mutation events, not a selection "
            f"factor"
        ),
        input_sequence_sha256=dms_models.sequence_sha256(filled),
    )
    return frame[list(dms_models.PREDICTOR_COLUMNS)], manifest, filled


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--homolog", required=True, choices=dms_homologs())
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    frame, manifest, sequence = antigen_scores(args.homolog)
    dms_models.write_scores(frame, manifest, sequence, args.output)
    print(f"wrote {args.output}: {len(frame)} cells for {args.homolog}")


if __name__ == "__main__":
    main()
