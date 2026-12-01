#!/usr/bin/env python3
"""
29 -- (F1) to degree 1 and (F4) for a whole family (Theorem 26.12): C'_e = [q^e] <b_T, b_U> for e <= 1 and all pairs.
  (F1): [q^e] C' = 0 for e < 0 (from emin), [q^0] C' = I;  symmetric;  (F4): the graph {[q^1] C'_TU != 0} is connected.
  Also (F5)-type information: max entry of [q^1] C' and the number of arrows.
Classes may have Laurent coefficients: C'_e[T, U] = sum_k sum_s M_k[s, U] [q^{e-k}] <b_T, m_s>.
Computed by 29_fam.Family.series over the family states in blocks (no |S|^2 storage beyond the sparse result).

    python3 29_f4.py CASE --family PATH [--emin -2] [--block 3000] [--out PATH]
"""
import os
import sys
import json
import importlib
from collections import Counter

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
W = importlib.import_module("26_whole")
FM = importlib.import_module("29_fam")
log = FM.log


def main():
    a = sys.argv[1:]
    name = a[0]
    case = W.Case(name)
    fam, kind = FM.load_canonfast(case, a[a.index("--family") + 1])
    emin = int(a[a.index("--emin") + 1]) if "--emin" in a else -2
    block = int(a[a.index("--block") + 1]) if "--block" in a else 3000
    F = FM.Family(case, fam)
    n = len(fam)
    shifts = sorted(F.Ms)
    km = F.kmax
    log("%s: %d classes (%s); %d states; coefficient shifts %s" % (name, n, dict(Counter(kind)), len(F.states), shifts))
    C = {e: sp.csr_matrix((n, n), dtype=np.int64) for e in range(emin, 2)}
    # columns U of integral classes: C'_e[T, U] = sum_s M_0[s, U] [q^e] <b_T, m_s>  (states of integral classes only)
    lau = [U for U, b in enumerate(F.classes) if any(set(p) != {0} for p in b.values())]
    M0 = F.Ms[0].tolil()
    for U in lau:
        M0[:, U] = 0                                        # Laurent columns are done separately below
    M0 = M0.tocsr()
    used = np.unique(M0.nonzero()[0])
    sts = [F.states[i] for i in used]
    for b0 in range(0, len(sts), block):
        part = sts[b0:b0 + block]
        rows_ix = used[b0:b0 + block]
        mats, low, npairs = F.series(part, emin, 1)          # rows: states of the block, cols: classes T
        Mk = M0[rows_ix]
        for e in range(emin, 2):
            C[e] = C[e] + (mats[e - emin].T @ Mk).tocsr()
        log("   states %d-%d of %d: %d pairs" % (b0, b0 + len(part), len(sts), npairs))
    # Laurent columns: the full rows <b_T, b_U> (29_cert.rows_of)
    CE = importlib.import_module("29_cert")
    for U in lau:
        r = CE.rows_of(F, U, emin, 1)
        for e in range(emin, 2):
            if r[e]:
                T = np.array(list(r[e].keys())); v = np.array(list(r[e].values()), dtype=np.int64)
                C[e] = C[e] + sp.csr_matrix((v, (T, np.full(len(T), U))), shape=(n, n))
    log("Laurent columns: %d" % len(lau))
    ok = True
    for e in range(emin, 0):
        nz = C[e].count_nonzero()
        log("(F1) [q^%d] C': non-zero entries %d" % (e, nz))
        ok &= nz == 0
    D0 = (C[0] - sp.identity(n, dtype=np.int64, format="csr")).tocsr()
    D0.eliminate_zeros()
    log("(F1) [q^0] C' - I: non-zero entries %d" % D0.count_nonzero())
    ok &= D0.count_nonzero() == 0
    A1 = C[1].tocsr()
    A1.eliminate_zeros()
    asym = (A1 - A1.T).tocsr()
    asym.eliminate_zeros()
    neg = int((A1.data < 0).sum())
    log("[q^1] C': %d non-zero entries (arrows, ordered pairs), max %d, negative %d, asymmetric entries %d" % (
        A1.count_nonzero(), int(A1.data.max()) if A1.nnz else 0, neg, asym.count_nonzero()))
    ok &= asym.count_nonzero() == 0 and neg == 0
    ncomp, lab = connected_components(A1 != 0, directed=False)
    sizes = Counter(lab.tolist())
    log("(F4) arrow quiver: %d connected component(s); sizes %s" % (ncomp, dict(Counter(sizes.values()))))
    log("RESULT %s: (F1) to degree 1 %s; (F4) %s; [q^1]C' <= 1: %s" % (
        name, "HOLDS" if ok else "FAILS", "HOLDS" if ncomp == 1 else "FAILS", bool(A1.nnz == 0 or A1.data.max() <= 1)))
    if "--out" in a:
        A = A1.tocoo()
        json.dump(dict(case=name, n=n, arrows=[[int(i), int(j), int(v)] for i, j, v in zip(A.row, A.col, A.data) if i < j],
                       components=ncomp), open(a[a.index("--out") + 1], "w"))


if __name__ == "__main__":
    main()
