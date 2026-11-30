#!/usr/bin/env python3
"""
21, round 8 -- compare the types of two runs on the SAME brane file (same vertex numbering), type by type.

    python3 21_r8compare.py A B
A, B: a 21_r8cup data directory (types.jsonl) or a round-6 rows file (21_data/r6_*.json, keys rows / new_rows).
A type is identified by its normalised footprint {(v, m - m0, rank)} (a function of the type: Lemma 9.1(a)); the
survivors (h, a, mult) are compared up to one shift of a per type (the probe normalisation of positions).
"""
import os
import sys
import json
from collections import Counter


def load(path):
    if os.path.isdir(path):
        rows = [json.loads(l) for l in open(os.path.join(path, "types.jsonl")) if l.strip()]
    else:
        d = json.load(open(path))
        rows = list(d["rows"]) + list(d.get("new_rows", []))
    out = {}
    for r in rows:
        sp = [(int(x[0]), int(x[1]), int(x[2])) for x in r["spans"]]
        m0 = min(m for (_, m, _) in sp)
        fp = tuple(sorted((v, m - m0, rk) for (v, m, rk) in sp))
        surv = sorted((int(h), int(a) - m0, int(mm)) for (h, a, mm) in r["surviving"])
        if fp in out and out[fp] != surv:
            raise SystemExit("one footprint, two different minimal models in %s" % path)
        out[fp] = surv
    return out


A, B = load(sys.argv[1]), load(sys.argv[2])
common = set(A) & set(B)
same = sum(1 for fp in common if A[fp] == B[fp])
print("A %s: %d types; B %s: %d types; common footprints %d; minimal models equal (positions relative to the footprint) "
      "%d; only in A %d, only in B %d" % (sys.argv[1], len(A), sys.argv[2], len(B), len(common), same,
                                          len(set(A) - set(B)), len(set(B) - set(A))))
