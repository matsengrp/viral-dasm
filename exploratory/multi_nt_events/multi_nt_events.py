#!/usr/bin/env python3
"""Count multi-nucleotide spike codon changes on the branches of a mat-pcp run.

Standard library only, so it runs on quokka with the system python3. It reads
two kinds of table from a mat-pcp run directory ($RUN/mutations/):

``{clade}_mutations.tsv``
    ``matUtils summary -t`` output: one row per tree node (internal nodes and
    sampled tips). Columns node_id, aa_mutations, nt_mutations, codon_changes,
    leaves_sharing_mutations. ``;`` separates codon changes (overlapping ORFs
    repeat an entry, e.g. ORF1a and ORF1ab; spike does not). A ``,`` inside one
    nt_mutations entry joins the nucleotide changes of ONE codon change, e.g.
    ``G1439A,G1440A`` with codon change ``GGC>AAC``. So a ``,`` marks a
    multi-nucleotide codon change.
``{clade}_nt_mutations.csv``
    node_id, nt_mutations: every nucleotide mutation on the node's branch
    (coding and noncoding), ``,``-separated. Its token count is the MAT
    branch length in mutations.
``{clade}_sample_paths.tsv`` (``--paths`` only)
    One row per sampled tip: the root-to-tip path as ``node:mut,mut`` tokens.

Usage: multi_nt_events.py RUN_DIR OUT_DIR [--clades 21J 21K ...] [--paths]
"""
import argparse
import csv
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

GENOME_LEN = 29903          # NC_045512.2
S_START = 21563             # CDS start in the run's ref/edited_ref.gtf (1-based)
S_END = 25381               # CDS end (stop codon excluded)
MUT_RE = re.compile(r"^([ACGT])(\d+)([ACGT])$")
CLADE_NAMES = {"21J": "Delta", "21K": "BA.1", "23A": "XBB.1.5", "24E": "KP.3.1.1"}


def parse_entry(nt_entry):
    """'G1439A,G1440A' -> [('G', 1439, 'A'), ('G', 1440, 'A')]"""
    out = []
    for m in nt_entry.split(","):
        g = MUT_RE.match(m)
        if g is None:
            raise ValueError(f"unparsable nucleotide mutation {m!r}")
        out.append((g.group(1), int(g.group(2)), g.group(3)))
    return out


def scan_mutations(path, clade):
    """Return (summary dict, list of multi-nt spike events)."""
    s = defaultdict(int)
    events = []
    leaves_s, leaves_multi = defaultdict(int), defaultdict(int)
    max_leaves = 0
    with open(path) as fh:
        header = fh.readline().rstrip("\n").split("\t")
        assert header == ["node_id", "aa_mutations", "nt_mutations",
                          "codon_changes", "leaves_sharing_mutations"], header
        for line in fh:
            node, aa, nt, cc, leaves = line.rstrip("\n").split("\t")
            tip = leaves == "1"
            max_leaves = max(max_leaves, int(leaves))
            s["rows"] += 1
            s["rows_tip" if tip else "rows_internal"] += 1
            if tip != ("|" in node):
                s["tip_flag_disagrees_with_name"] += 1
            if not aa:
                continue
            aas, nts, ccs = aa.split(";"), nt.split(";"), cc.split(";")
            if not (len(aas) == len(nts) == len(ccs)):
                s["rows_unaligned_fields"] += 1
                continue
            kind = "tip" if tip else "internal"
            has_s = has_s_nonsyn = has_multi = has_multi_nonsyn = False
            for a, n, c in zip(aas, nts, ccs):
                if not a.startswith("S:"):
                    continue
                muts = n.count(",") + 1
                nonsyn = a[2] != a[-1]
                s["s_entries"] += 1
                s["s_entries_nonsyn"] += nonsyn
                has_s = True
                has_s_nonsyn |= nonsyn
                if muts >= 2:
                    s[f"s_entries_{min(muts, 3)}nt"] += 1
                    s["s_entries_multi_nonsyn"] += nonsyn
                    has_multi = True
                    has_multi_nonsyn |= nonsyn
                    events.append(dict(clade=clade, node_id=node, kind=kind,
                                       leaves=int(leaves), n_nt=muts, aa=a[2:],
                                       nt=n, codon_change=c))
            if has_s:
                leaves_s[int(leaves)] += 1
                s["s_nodes"] += 1
                s[f"s_nodes_{kind}"] += 1
            if has_s_nonsyn:
                s["s_nodes_nonsyn"] += 1
            if has_multi:
                leaves_multi[int(leaves)] += 1
                s["s_nodes_multi"] += 1
                s[f"s_nodes_multi_{kind}"] += 1
            if has_multi_nonsyn:
                s["s_nodes_multi_nonsyn"] += 1
    # Nodes on the path from the tree root to the clade founder carry every tip
    # of the clade's subtree (leaves == max). They are shared by the subtrees of
    # other clades, so they are ancestral history, not events within the clade.
    s["max_leaves"] = max_leaves
    s["s_nodes_rootpath"] = leaves_s[max_leaves]
    s["s_nodes_multi_rootpath"] = leaves_multi[max_leaves]
    for e in events:
        e["root_path"] = int(e["leaves"] == max_leaves)
    return s, events


def attach_branch_length(path, events):
    """Add n_nt_branch (MAT mutations on the whole branch) to each event."""
    want = {e["node_id"] for e in events}
    count = {}
    with open(path) as fh:
        fh.readline()
        for line in fh:
            node, _, muts = line.rstrip("\n").partition(",")
            if node in want:
                count[node] = len(set(muts.replace(";", ",").split(",")))
    for e in events:
        e["n_nt_branch"] = count.get(e["node_id"], "")
        e["branch_subs_per_site"] = (
            f"{count[e['node_id']] / GENOME_LEN:.3e}" if e["node_id"] in count else "")


def codon_index(pos):
    return (pos - S_START) // 3


def read_founder(path):
    return "".join(l.strip() for l in open(path) if not l.startswith(">"))


def scan_paths(path, founder, events):
    """For each 2-nt event, count tips whose final codon is an intermediate."""
    ev2 = [e for e in events if e["n_nt"] == 2]
    watch = {}                     # position -> codon index
    by_codon = defaultdict(list)
    for e in ev2:
        (r1, p1, a1), (r2, p2, a2) = parse_entry(e["nt"])
        c = codon_index(p1)
        assert c == codon_index(p2) and S_START <= p1 <= S_END, e
        start = S_START + 3 * c
        par, chi = e["codon_change"].split(">")
        off1, off2 = p1 - start, p2 - start
        assert par[off1] == r1 and par[off2] == r2 and chi[off1] == a1, e
        inter = [par[:off1] + a1 + par[off1 + 1:], par[:off2] + a2 + par[off2 + 1:]]
        e["_c"], e["_start"], e["_inter"], e["_child"] = c, start, inter, chi
        e["intermediates"] = ",".join(inter)
        e["founder_codon"] = founder[start - 1:start + 2]
        e["inter_is_founder"] = int(e["founder_codon"] in inter)
        e.update(tips_inter_not_under=0, tips_inter_under=0, tips_child_not_under=0)
        for p in (start, start + 1, start + 2):
            watch[p] = c
        by_codon[c].append(e)
    ev_nodes = {e["node_id"] for e in ev2}
    # Pass 1: the closest ancestor of each event node that carries a mutation, as
    # the path lists it (nodes without mutations are not on the path).
    pred = {}
    with open(path) as fh:
        for line in fh:
            if len(pred) == len(ev_nodes):
                break
            toks = [tk.partition(":")[0] for tk in
                    line.rstrip("\n").partition("\t")[2].split(" ")]
            for i, node in enumerate(toks):
                if node in ev_nodes and node not in pred:
                    pred[node] = toks[i - 1] if i else None
    for e in ev2:
        e["pred_node"] = pred.get(e["node_id"]) or ""
        e["tips_inter_relatives"] = 0
    n_tips = 0
    touched = defaultdict(int)     # codon -> tips whose path touches it
    with open(path) as fh:
        for line in fh:
            _, _, p = line.rstrip("\n").partition("\t")
            n_tips += 1
            under, hits, path_nodes = set(), [], set()
            for tok in p.split(" "):
                node, _, muts = tok.partition(":")
                path_nodes.add(node)
                if node in ev_nodes:
                    under.add(node)
                for m in muts.split(","):
                    if m and int(m[1:-1]) in watch:
                        hits.append(m)
            if not hits:
                continue
            state = {}
            for m in hits:                       # path order = application order
                pos = int(m[1:-1])
                state[pos] = m[-1]
            for c in {watch[int(m[1:-1])] for m in hits}:
                touched[c] += 1
                start = S_START + 3 * c
                codon = "".join(state.get(start + i, founder[start - 1 + i])
                                for i in range(3))
                for e in by_codon[c]:
                    u = e["node_id"] in under
                    if codon in e["_inter"]:
                        e["tips_inter_under" if u else "tips_inter_not_under"] += 1
                        if not u and e["pred_node"] in path_nodes:
                            e["tips_inter_relatives"] += 1
                    if codon == e["_child"] and not u:
                        e["tips_child_not_under"] += 1
    for c, es in by_codon.items():               # untouched tips hold the founder codon
        for e in es:
            if e["inter_is_founder"]:
                e["tips_inter_not_under"] += n_tips - touched[c]
            if e["founder_codon"] == e["_child"]:
                e["tips_child_not_under"] += n_tips - touched[c]
    return n_tips


def pct(a, b):
    return f"{100 * a / b:.3f}" if b else ""


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--clades", nargs="+", default=list(CLADE_NAMES))
    ap.add_argument("--paths", action="store_true",
                    help="also stream {clade}_sample_paths.tsv (slow for big clades)")
    args = ap.parse_args()
    run, out = Path(args.run_dir) / "mutations", Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows, all_events = [], []
    for clade in args.clades:
        s, events = scan_mutations(run / f"{clade}_mutations.tsv", clade)
        attach_branch_length(run / f"{clade}_nt_mutations.csv", events)
        if args.paths:
            s["tips_scanned"] = scan_paths(
                run / f"{clade}_sample_paths.tsv",
                read_founder(Path(args.run_dir) / "clade_founders" / f"{clade}.fa"),
                events)
        nb = [int(e["n_nt_branch"]) for e in events if e["n_nt_branch"] != ""]
        rows.append(dict(
            clade=clade, homolog=CLADE_NAMES.get(clade, ""),
            **{k: s[k] for k in (
                "rows", "rows_internal", "rows_tip", "s_nodes", "s_nodes_internal",
                "s_nodes_tip", "s_nodes_nonsyn", "s_nodes_multi",
                "s_nodes_multi_internal", "s_nodes_multi_tip",
                "s_nodes_multi_nonsyn", "s_entries", "s_entries_nonsyn",
                "s_entries_2nt", "s_entries_3nt", "s_entries_multi_nonsyn",
                "tip_flag_disagrees_with_name", "rows_unaligned_fields",
                "max_leaves", "s_nodes_rootpath", "s_nodes_multi_rootpath")},
            pct_s_nodes_multi_in_clade=pct(
                s["s_nodes_multi"] - s["s_nodes_multi_rootpath"],
                s["s_nodes"] - s["s_nodes_rootpath"]),
            pct_s_nodes_multi=pct(s["s_nodes_multi"], s["s_nodes"]),
            pct_s_entries_multi=pct(s["s_entries_2nt"] + s["s_entries_3nt"],
                                    s["s_entries"]),
            pct_nonsyn_nodes_multi=pct(s["s_nodes_multi_nonsyn"], s["s_nodes_nonsyn"]),
            branch_nt_median=statistics.median(nb) if nb else "",
            branch_nt_min=min(nb) if nb else "", branch_nt_max=max(nb) if nb else "",
            tips_scanned=s["tips_scanned"] if args.paths else ""))
        all_events += events
        print(f"{clade}: {s['s_nodes']} spike nodes, {s['s_nodes_multi']} with a "
              f"multi-nt codon change", file=sys.stderr)
    with open(out / "summary_by_clade.tsv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader(); w.writerows(rows)
    cols = ["clade", "node_id", "kind", "leaves", "root_path", "n_nt", "aa", "nt", "codon_change",
            "n_nt_branch", "branch_subs_per_site"]
    if args.paths:
        cols += ["intermediates", "founder_codon", "inter_is_founder",
                 "tips_inter_not_under", "tips_inter_under", "tips_child_not_under",
                 "pred_node", "tips_inter_relatives"]
    with open(out / "events.tsv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t", extrasaction="ignore")
        w.writeheader(); w.writerows(all_events)


if __name__ == "__main__":
    main()
