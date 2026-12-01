#!/usr/bin/env python3
"""
29 -- the [q^0] Gram matrix of the residuals of candidates with d(s) = 2 (each residual = sum of two unknown types, each
once, in degree 0, by Lemma 26.8): [q^0]<r_s, r_t> = [q^0]<m_s, m_t> - sum_T c_T(s) c_T(t) = number of shared unknown
types.  Prints the graph (vertices = unknown types, edges = candidates) as far as the Gram matrix determines it.

    python3 29_resgraph.py CASE --family PATH --cand PATH(json with "left": [{"source"|"state": ...}]) [--out PATH]
"""
import os, sys, json, gzip, importlib
from collections import Counter
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
W = importlib.import_module("26_whole"); FM = importlib.import_module("29_fam"); log = FM.log


def main():
    a = sys.argv[1:]
    name = a[0]
    case = W.Case(name)
    fam, kind = FM.load_canonfast(case, a[a.index("--family") + 1])
    F = FM.Family(case, fam)
    cj = json.load(gzip.open(a[a.index("--cand") + 1], "rt")) if a[a.index("--cand") + 1].endswith(".gz") else \
        json.load(open(a[a.index("--cand") + 1]))
    cand = [case.parse(r["source"] if "source" in r else r["state"]) for r in cj["left"]]
    n = len(cand)
    KN = F.KN
    enc = KN.encode(cand)
    I, J = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    low, cnt = KN.counts(enc, (I.ravel(), J.ravel()), 0, eoff=0)
    assert (low >= 0).all()
    GA = cnt[:, 0].reshape(n, n)
    G, _ = F.q0(cand)
    G = G.toarray()
    RR = GA - G @ G.T
    d = np.diag(RR)
    log("candidates %d; d = diag: %s" % (n, dict(Counter(d.tolist()))))
    log("off-diagonal values: %s" % dict(Counter(RR[np.triu_indices(n, 1)].tolist())))
    for i in range(n):
        print("%2d %-45s d=%d  shares with: %s" % (i, case.fmt(cand[i]), d[i],
              {j: int(RR[i, j]) for j in range(n) if j != i and RR[i, j]}))
    if "--out" in a:
        json.dump(dict(cand=[case.fmt(s) for s in cand], RR=RR.tolist()), open(a[a.index("--out") + 1], "w"))


if __name__ == "__main__":
    main()
