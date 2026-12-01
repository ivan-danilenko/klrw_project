#!/usr/bin/env python3
"""29 -- compare two lists of classes by the full pairing in degrees -E..2: <a_i, b_j> (state combinations with Laurent
coefficients).  Equal classes of types: <a, b> in 1 + qZ[[q]] and <a - b, a - b> = 0 in degrees <= 2.
    python3 29_cmpcls.py CASE A.json B.json   (each: {"classes": [[[state, {exp: coef}] ...], ...]})"""
import os, sys, json, importlib
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
W = importlib.import_module("26_whole"); FM = importlib.import_module("29_fam"); SHm = importlib.import_module("29_shift")
case = W.Case(sys.argv[1])
A = [{case.parse(s): {int(k): int(v) for k, v in p.items()} for s, p in c} for c in json.load(open(sys.argv[2]))["classes"]]
B = [{case.parse(s): {int(k): int(v) for k, v in p.items()} for s, p in c} for c in json.load(open(sys.argv[3]))["classes"]]
F = FM.Family(case, [{s: 1} for s in sorted(set(s for c in A + B for s in c))][:1])
SH = SHm.Shift(F)
M = np.zeros((len(A), len(B)), dtype=np.int64)
for i, a in enumerate(A):
    for j, b in enumerate(B):
        ser = SH.pair_series(a, b, -6, 2)
        assert not ser[:6].any(), "negative degree in <a, b>"
        M[i, j] = ser[6]
        if ser[6] == 1:
            d = {s: dict(p) for s, p in a.items()}
            for s, p in b.items():
                for e, x in p.items():
                    d.setdefault(s, {})[e] = d.get(s, {}).get(e, 0) - x
            d = {s: {e: x for e, x in p.items() if x} for s, p in d.items()}
            d = {s: p for s, p in d.items() if p}
            nd = SH.pair_series(d, d, -6, 2) if d else np.zeros(9, dtype=np.int64)
            print("a%d = b%d: <a-b, a-b> in degrees -6..2: %s" % (i, j, nd.tolist()))
print("[q^0] <a_i, b_j>:")
print(M)
print("permutation matrix:", bool(((M == 0) | (M == 1)).all() and (M.sum(0) == 1).all() and (M.sum(1) == 1).all()))
