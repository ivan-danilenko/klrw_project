#!/usr/bin/env python3
"""
26 (round 2) -- Algorithm 26.9' (completion by complements, no block scan) with the C kernel 26_pairs.c (26_kern.py):
same mathematics as 26_canon_dfs.py (round 1), faster exact pair tests.

  * candidates: lexicographic normal forms satisfying H_loc except at 1..MAXDEF pairs of runs missed by exactly one
    (26_canon_dfs.enumerate_near); kept if G_ss has lowest exponent 0 and [q^0] G_ss >= 2 (exact: kernel, threshold 0);
  * summand search: b_T (T a whole class) can be a degree-0 summand of A g_s only if lowest(G_{t_T s}) <= 0; the pairs are
    pre-filtered by the edge bound (a proved lower bound for the lowest exponent, 26_pairs.c) and by the sorted-thick
    invariants (Lemma 26.11), then decided exactly ([q^0] G_{t_T s} = number of bijections of exponent 0, all exponents >= 0
    asserted);
  * the loop of Algorithm 26.9: a candidate with d(s) = 1 gives a new class b_U = m_s - sum c_T b_T; its pairings with the
    remaining candidates are [q^0]<m_s, m_t> - sum c_T [q^0]<b_T, m_t> (kernel), restricted by the invariant filter of b_U.
Output 26_data/canonfast_CASE.json.gz (same format as canondfs_CASE.json).

    python3 26_canon_fast.py CASE [--maxdef 2] [--nref 60] [--threads 4] [--out PATH] [--left PATH]

[after R26b] --out PATH: write the classes to PATH instead of 26_data/canonfast_CASE.json.gz (for a rerun that must not
overwrite the stored result).  --left PATH: also write the candidates that are still active at the end (d(s) != 0 after
the loop), with [q^0]G_ss, d(s) after the whole classes, d(s) at the end, and the number of whole / new classes found as
degree-0 summands of A g_s -- the run's own bookkeeping, no new search.  Nothing else changes.
"""
import sys
import os
import gzip
import json
import time
import importlib
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
W = importlib.import_module("26_whole")
IC = importlib.import_module("26_isocount")
CD = importlib.import_module("26_canon_dfs")
KM = importlib.import_module("26_kern")
T0 = time.time()


def log(*a):
    import resource
    print("[%7.1fs]" % (time.time() - T0), *a, "{maxrss %.2f GB}" % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30),
          flush=True)


def main():
    a = sys.argv[1:]
    name = a[0]
    maxdef = int(a[a.index("--maxdef") + 1]) if "--maxdef" in a else 2
    nref = int(a[a.index("--nref") + 1]) if "--nref" in a else 60
    threads = int(a[a.index("--threads") + 1]) if "--threads" in a else 4
    case = W.Case(name)
    Lb = W.Labels(case)
    KN = KM.Kernel(case, threads=threads)
    iso = json.load(gzip.open(os.path.join(HERE, "26_data", "iso_%s.json.gz" % name), "rt"))
    known = [case.parse(min(v, key=lambda x: (len(W.runlens(case.parse(x))), x))) for v in iso["classes"]]
    pred = W.PREDICTED_TYPES.get(name)
    log("%s: %d whole classes (26_isocount), simples %s, deficit %s" % (name, len(known), pred, pred - len(known)))
    near = CD.enumerate_near(case, maxdef)
    log("normal forms with 1..%d H_loc pairs missed by exactly one: %d" % (maxdef, len(near)))
    encN = KN.encode(near)
    ar = np.arange(len(near))
    low, cnt = KN.counts(encN, (ar, ar), 0, eoff=0)
    q0 = cnt[:, 0]
    keep = np.nonzero((low == 0) & (q0 >= 2))[0]
    cst = [near[i] for i in keep]
    q0s = q0[keep].astype(np.int64)
    log("candidates (lo(G_ss) = 0, [q^0] G_ss >= 2): %d; by q0 %s; self-pairs with negative lowest exponent: %d" % (
        len(cst), dict(Counter(int(x) for x in q0s)), int((low < 0).sum())))
    del encN, near
    encK = KN.encode(known)
    encC = KN.encode(cst)
    widK, widC = KN.wids(encK), KN.wids(encC)
    refs = IC.refs_sorted_thick(case, nref)
    invK = np.concatenate([IC.invariants(case, Lb, known[i:i + 20000], refs).astype(np.int16)
                           for i in range(0, len(known), 20000)])
    invC = np.concatenate([IC.invariants(case, Lb, cst[i:i + 20000], refs).astype(np.int16)
                           for i in range(0, len(cst), 20000)])
    encA = (np.concatenate([encK[0], encC[0]]), np.concatenate([encK[1], encC[1]]), np.concatenate([encK[2], encC[2]]))
    nK = len(known)
    hits_j, hits_t, hits_v = [], [], []
    ntest = nnz = 0
    for r0 in range(0, nK, 400):
        r1 = min(nK, r0 + 400)
        fi, fj = KN.filt(widK[r0:r1], widC, encK[2][r0:r1], encC[2], 0, rows_per_call=100, inv_s=invK[r0:r1], inv_t=invC)
        fi = fi + r0
        if len(fi):
            lowP, cntP = KN.counts(encA, (fi, fj + nK), 0, eoff=0)
            assert (lowP >= 0).all(), "negative exponent between a whole class and a lo = 0 candidate"
            v = cntP[:, 0]
            nzk = np.nonzero(v)[0]
            hits_j.append(fj[nzk].astype(np.int32))
            hits_t.append(fi[nzk].astype(np.int32))
            hits_v.append(v[nzk].astype(np.int32))
            nnz += len(nzk)
        ntest += len(fi)
        if (r0 // 400) % 12 == 11:
            log("   summand search: rows %d / %d, %d exact tests so far" % (r1, nK, ntest))
    hj = np.concatenate(hits_j) if hits_j else np.zeros(0, dtype=np.int32)
    ht = np.concatenate(hits_t) if hits_t else np.zeros(0, dtype=np.int32)
    hv = np.concatenate(hits_v) if hits_v else np.zeros(0, dtype=np.int32)
    del hits_j, hits_t, hits_v
    log("summand search (edge-bound and sorted-thick filters, then exact): %d exact tests of %d pairs, %d non-zero" % (
        ntest, nK * len(cst), nnz))
    sq = np.bincount(hj, weights=hv.astype(np.float64) ** 2, minlength=len(cst))
    dvec = q0s - np.rint(sq).astype(np.int64)
    assert (dvec >= 0).all()
    act = [int(j) for j in np.nonzero(dvec > 0)[0]]
    log("candidates not explained by the whole classes: %d" % len(act))
    # hits of the active candidates as a sparse matrix H (candidates x whole classes); new-class entries in `extra`
    import scipy.sparse as sp
    isact = np.zeros(len(cst), dtype=bool)
    isact[act] = True
    keep = isact[hj]
    H = sp.csr_matrix((hv[keep].astype(np.int32), (hj[keep], ht[keep])), shape=(len(cst), nK))
    del hj, ht, hv, keep
    extra = {}                                   # candidate j -> {new class U: [q^0]<b_U, m_s_j>}
    sidx_k = {s_: T for T, s_ in enumerate(known)}
    sidx_c = {s_: j for j, s_ in enumerate(cst)}

    def dinv(s_):
        if s_ in sidx_c:
            return invC[sidx_c[s_]]
        if s_ in sidx_k:
            return invK[sidx_k[s_]]
        return IC.invariants(case, Lb, [s_], refs)[0]
    rcache = {}

    def rinv(rl, M=24):
        if rl not in rcache:
            den = [1]
            for k in rl:
                den = W.pmul(den, W.Rpoly(k), M)
            rcache[rl] = W.pinv(den + [0] * (M + 1 - len(den)), M)
        return rcache[rl]

    def row(j):
        r = {int(T): int(v) for T, v in zip(H.indices[H.indptr[j]:H.indptr[j + 1]], H.data[H.indptr[j]:H.indptr[j + 1]])}
        r.update(extra.get(j, {}))
        return r
    basis = {}                                   # new classes only; whole class T = {known[T]: 1}
    nid = nK
    new = []
    actarr = np.array(act, dtype=np.int64)
    invCact = invC[actarr] if len(act) else invC[:0]
    dd = dvec.copy()                              # d(s) = [q^0]G_ss - sum of squares of the known multiplicities
    import heapq
    ones = [j for j in act if dd[j] == 1]
    heapq.heapify(ones)
    n = case.nblack
    while ones:
        j = heapq.heappop(ones)
        if dd[j] != 1:
            continue
        s = cst[j]
        rj = row(j)
        comb = Counter({s: 1})
        for T, cv in rj.items():
            for stt, co in (basis[T].items() if T >= nK else [(known[T], 1)]):
                comb[stt] -= cv * co
        comb = {k: x for k, x in comb.items() if x}
        U = nid
        nid += 1
        basis[U] = comb
        new.append((s, U))
        invU = []
        for r in range(len(refs)):
            ser = Counter()
            for stt, co in comb.items():
                dl = int(dinv(stt)[r])
                Sx = rinv(W.runlens(stt))
                for jx, cx in enumerate(Sx):
                    if cx:
                        ser[dl + 2 * jx] += co * cx
            nzs = [e for e, cx in ser.items() if cx]
            invU.append(min(nzs) if nzs else 10 ** 6)
        invU = np.array(invU)
        mask = (invU[None, :] >= invCact).all(axis=1) & (dd[actarr] >= 1) & (actarr != j)
        live = actarr[np.nonzero(mask)[0]]
        if len(live):
            lowL, cntL = KN.counts(encA, (np.full(len(live), nK + j), live + nK), 0, eoff=-8)
            assert (lowL >= -8).all()
            q0v = np.zeros(len(live), dtype=np.int64)
            for x, jj in enumerate(live):
                if lowL[x] > 0:
                    continue
                Sx = W.Sseries(n, W.runlens(s), W.runlens(cst[int(jj)]), 4)
                q0v[x] = sum(int(cntL[x, e + 8]) * Sx[-e // 2] for e in range(-8, 1, 2))
            # subtract sum_T c_T [q^0]<b_T, m_t>: whole classes by a sparse product, new classes from `extra`
            cw = np.zeros(nK, dtype=np.int64)
            cn = {}
            for T, cv in rj.items():
                if T < nK:
                    cw[T] = cv
                else:
                    cn[T] = cv
            sub = H[live] @ cw
            for x, jj in enumerate(live):
                jj = int(jj)
                tot = int(q0v[x]) - int(sub[x])
                if cn and jj in extra:
                    ej = extra[jj]
                    tot -= sum(cv * ej.get(T, 0) for T, cv in cn.items())
                if tot:
                    extra.setdefault(jj, {})[U] = tot
                    dd[jj] -= tot * tot
                    if dd[jj] == 1:
                        heapq.heappush(ones, jj)
        extra.setdefault(j, {})[U] = 1
        dd[j] -= 1
        if len(new) % 500 == 0:
            log("   %d new classes" % len(new))
    left = int((dd[actarr] > 0).sum()) if len(act) else 0
    tot = nK + len(new)
    log("RESULT %s: whole %d + complements %d = %d; simples %s: %s; active candidates with d(s) > 0 left: %d" % (
        name, nK, len(new), tot, pred, "EQUAL" if tot == pred else "DIFFERENT", left))
    if "--left" in a:
        lpath = a[a.index("--left") + 1]
        rows = []
        for j in act:
            if dd[j] == 0:
                continue
            rows.append(dict(state=case.fmt(cst[j]), q0_Gss=int(q0s[j]), d_after_whole=int(dvec[j]), d_final=int(dd[j]),
                             n_whole_summand_classes=int(H.indptr[j + 1] - H.indptr[j]),
                             n_new_summand_classes=len(extra.get(j, {}))))
        rows.sort(key=lambda r: (-r["d_final"], r["state"]))
        with open(lpath, "w") as fh:
            json.dump(dict(case=name, whole=nK, complements=len(new), total=tot, simples=pred,
                           n_active_with_d_nonzero=len(rows), n_negative_d=sum(1 for r in rows if r["d_final"] < 0),
                           left=rows), fh, indent=1)
        log("left candidates written to %s: %d (d(s) by value %s)" % (
            lpath, len(rows), dict(Counter(r["d_final"] for r in rows))))
    opath = a[a.index("--out") + 1] if "--out" in a else os.path.join(HERE, "26_data", "canonfast_%s.json.gz" % name)
    with gzip.open(opath, "wt") as fh:
        json.dump(dict(case=name, nwhole=nK, whole=[case.fmt(s) for s in known],
                       new=[dict(source=case.fmt(s), combination=[[case.fmt(k), int(x)] for k, x in basis[U].items()])
                            for (s, U) in new]), fh)


if __name__ == "__main__":
    main()
