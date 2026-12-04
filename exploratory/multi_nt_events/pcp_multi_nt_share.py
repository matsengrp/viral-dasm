#!/usr/bin/env python3
"""Independent check: share of PCPs (spike parent-child pairs) with a multi-nt codon.

Reads $RUN/pcps/S/{clade}_pcps.csv.gz (columns parent_name, child_name, parent,
child, branch_length; in-frame spike CDS) and counts, per pair, the codons that
differ at 2 or 3 nucleotides. It does not use matUtils' translation, so it
cross-checks multi_nt_events.py. Usage: pcp_multi_nt_share.py RUN_DIR CLADE...
"""
import csv
import gzip
import sys

csv.field_size_limit(sys.maxsize)
run, clades = sys.argv[1], sys.argv[2:]
print("clade\tpcps\tpcps_with_coding_change\tpcps_multi_nt\tpct_of_pcps\tpct_of_coding\tcodons_2nt\tcodons_3nt")
for clade in clades:
    n = coding = multi = c2 = c3 = 0
    with gzip.open(f"{run}/pcps/S/{clade}_pcps.csv.gz", "rt") as fh:
        for r in csv.DictReader(fh):
            n += 1
            p, c = r["parent"], r["child"]
            assert len(p) == len(c) and len(p) % 3 == 0
            if p == c:
                continue
            seen = has_multi = False
            for i in range(0, len(p), 3):
                if p[i:i + 3] != c[i:i + 3]:
                    seen = True
                    d = sum(a != b for a, b in zip(p[i:i + 3], c[i:i + 3]))
                    if d == 2:
                        c2 += 1; has_multi = True
                    elif d == 3:
                        c3 += 1; has_multi = True
            coding += seen
            multi += has_multi
    print(f"{clade}\t{n}\t{coding}\t{multi}\t{100*multi/n:.3f}\t{100*multi/coding:.3f}\t{c2}\t{c3}")
