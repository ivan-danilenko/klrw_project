#!/usr/bin/env python3
"""
R26 -- referee: Cartan matrix of the types (whole classes + complements, from R26_block.py's own completion), the Ext
polynomials of (26.6) E_U(t) = [C'(-t)^{-1}]_{U, cover}, and comparisons:
  (a) with front 26's terms/canon data (26_data/terms_CASE.json; classes matched by [q^0]<b_mine, b_theirs> = 1);
  (b) for A5_w3: with front 21's brane computation (21_data/r8_types_A5_w3.json + 22_data/brane_A5_w3.json.gz): every
      vertex state class decomposed into the referee's classes ([P'_v] = sum_U c_U(q) b_U, solved from C'(q) c = h,
      h_U = <b_U, m_v>), footprints compared with front 21's spans (centred by selfdual_shift), Ext compared type by type.

    python3 R26_terms.py CASE PKLDIR [--r8]
"""
import sys
import os
import json
import gzip
import pickle
import importlib
from collections import defaultdict, Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
R = importlib.import_module("R26_gst")
log = R.log


def series_matrix(case, A, B, emax, emin=0):
    """G[i, j, e - emin] = [q^e] G_{A_i B_j}, e in [emin, emax]"""
    D = R.Deg(case)
    width = emax - emin + 1
    G = np.zeros((len(A), len(B), width), dtype=np.int64)
    NB = np.array([R.N_of(s) for s in B], dtype=np.int64)
    pb = [R.runpat(s) for s in B]
    ch = max(1, 3000000 // (len(B) * len(case.perms)))
    lowest = 10 ** 9
    for a0 in range(0, len(A), ch):
        Ac = A[a0:a0 + ch]
        X = D.pair_degrees(Ac, B)
        NA = np.array([R.N_of(s) for s in Ac], dtype=np.int64)
        E = X + NA[:, None, None] + NB[None, :, None]
        lowest = min(lowest, int(E.min()))
        cnt = np.zeros((len(Ac), len(B), width), dtype=np.int64)
        for e in range(emin, emax + 1):
            cnt[:, :, e - emin] = (E == e).sum(axis=2)
        pa = [R.runpat(s) for s in Ac]
        groups = defaultdict(list)
        for i in range(len(Ac)):
            for j in range(len(B)):
                groups[(pa[i], pb[j])].append((i, j))
        for (p1, p2), lst in groups.items():
            S = R.S_series(case.nblack, p1, p2, width // 2 + 1)
            ii = np.array([x[0] for x in lst])
            jj = np.array([x[1] for x in lst])
            src = cnt[ii, jj]
            acc = np.zeros_like(src)
            for k, sk in enumerate(S):
                if 2 * k >= width:
                    break
                if sk:
                    acc[:, 2 * k:] += sk * src[:, :width - 2 * k]
            G[a0 + ii, jj] = acc
    return G, lowest


def ext_from_cartan(Cp, c, hmax):
    nT = Cp.shape[0]
    x = np.zeros((nT, hmax + 1), dtype=np.int64)
    x[c, 0] = 1
    for d in range(1, hmax + 1):
        acc = np.zeros(nT, dtype=np.int64)
        for j in range(1, d + 1):
            acc += Cp[:, :, j] @ x[:, d - j]
        x[:, d] = -acc
    return x * np.array([(-1) ** h for h in range(hmax + 1)])[None, :]


def heap_word(case):
    C = case.C
    n = case.n
    lam = [int(i == case.k - 1) for i in range(n)]
    w = []
    while True:
        cand = [i for i in range(n) if lam[i] == 1]
        if not cand:
            break
        i = cand[-1]                      # any choice gives a linear extension; take the largest (differs from 26)
        w.append(i + 1)
        lam = [lam[j] - int(C[i, j]) for j in range(n)]
    return w


def main():
    a = sys.argv[1:]
    name, pdir = a[0], a[1]
    case = R.Case(name)
    P = pickle.load(open(os.path.join(pdir, "block_%s.pkl" % name), "rb"))
    allc = P["allc"]
    nT = len(allc)
    states = sorted(set(s for cb in allc for s in cb))
    sidx = {s: i for i, s in enumerate(states)}
    M = np.zeros((len(states), nT), dtype=np.int64)
    for U, cb in enumerate(allc):
        for s, co in cb.items():
            M[sidx[s], U] += co
    hw = heap_word(case)
    N = len(hw)
    hmax = 2 * N + 2
    log("%s: %d types, %d states involved, N = dim G/P = %d, hmax %d" % (name, nT, len(states), N, hmax))
    G, lowest = series_matrix(case, states, states, hmax)
    assert lowest >= 0, lowest
    Mf = M.astype(np.float64)
    Cp = np.zeros((nT, nT, hmax + 1), dtype=np.int64)
    for e in range(hmax + 1):
        Cp[:, :, e] = np.rint(Mf.T @ G[:, :, e].astype(np.float64) @ Mf).astype(np.int64)
    log("C'_0 = I: %s; symmetric: %s; negative coefficients: %d; arrows [q^1] (ordered pairs): %d, max %d" % (
        bool((Cp[:, :, 0] == np.eye(nT, dtype=np.int64)).all()), bool((Cp == Cp.transpose(1, 0, 2)).all()),
        int((Cp < 0).sum()), int((Cp[:, :, 1] > 0).sum()), int(Cp[:, :, 1].max())))
    # arrow quiver connectivity
    uf = R.UF(nT)
    for i, j in np.argwhere(Cp[:, :, 1] > 0):
        uf.union(int(i), int(j))
    ncomp = len(set(uf.find(i) for i in range(nT)))
    log("arrow quiver: %d connected component(s)" % ncomp)
    cover = tuple([case.reds[0]] + hw + [case.reds[1]])
    Gc, lc = series_matrix(case, [cover], states, 0, emin=-40)
    hc = np.rint(Gc[0, :, 40].astype(np.float64) @ Mf).astype(np.int64)
    cands = np.nonzero(hc)[0]
    log("cover state %s (own linear extension of the heap): [q^0]<b_U, m_cover> non-zero at %s (values %s); lowest exp %d" % (
        case.fmt(cover), list(cands), list(hc[cands]), lc))
    assert len(cands) == 1 and hc[cands[0]] == 1
    c = int(cands[0])
    X = ext_from_cartan(Cp, c, hmax)
    tot = X.sum(axis=0)
    log("Ext from (26.6): negative coefficients %d; non-zero beyond 2N: %d; types with E = 0: %d" % (
        int((X < 0).sum()), int((X[:, 2 * N + 1:] != 0).sum()), int((X.sum(axis=1) == 0).sum())))
    log("RESULT terms by h: %s; total %d" % ([int(x) for x in tot[:2 * N + 1]], int(tot.sum())))
    # numerical Koszulity: all columns
    # (only for small nT)
    if nT <= 1200 and "--nokoszul" not in sys.argv:
        Y = np.zeros((nT, nT, hmax + 1), dtype=np.int64)
        Y[:, :, 0] = np.eye(nT, dtype=np.int64)
        for d in range(1, hmax + 1):
            acc = np.zeros((nT, nT), dtype=np.int64)
            for j in range(1, d + 1):
                acc += np.rint(Cp[:, :, j].astype(np.float64) @ Y[:, :, d - j].astype(np.float64)).astype(np.int64)
            assert np.abs(acc).max() < 2 ** 50
            Y[:, :, d] = -acc
        Y = Y * np.array([(-1) ** h for h in range(hmax + 1)])[None, None, :]
        log("numerical Koszulity: negative coefficients among all entries of C'(-t)^{-1} up to t^%d: %d; non-zero at "
            "t^%d..t^%d: %d; sum of all entries at t = 1 (up to t^%d): %d" % (
                hmax, int((Y < 0).sum()), 2 * N + 1, hmax, int((Y[:, :, 2 * N + 1:] != 0).sum()), hmax,
                int(Y.sum())))
    out = dict(case=name, ntypes=nT, terms=[int(x) for x in tot], ext=[[int(v) for v in X[U]] for U in range(nT)])
    json.dump(out, open(os.path.join(pdir, "terms_%s.json" % name), "w"))
    # (a) compare with front 26's terms file
    tp = os.path.join(HERE, "26_data", "terms_%s.json" % name)
    if os.path.exists(tp):
        tj = json.load(open(tp))
        theirs = [{case.parse(st): int(co) for st, co in t["combination"]} for t in tj["types"]]
        tstates = sorted(set(s for cb in theirs for s in cb))
        tidx = {s: i for i, s in enumerate(tstates)}
        Mt = np.zeros((len(tstates), len(theirs)), dtype=np.float64)
        for V, cb in enumerate(theirs):
            for s, co in cb.items():
                Mt[tidx[s], V] += co
        G0, lo0 = series_matrix(case, states, tstates, 0, emin=-60)
        assert lo0 >= -60, lo0
        Q = np.rint(Mf.T @ G0[:, :, 60].astype(np.float64) @ Mt).astype(np.int64)
        perm = (Q == 1).sum(axis=1)
        ok = bool((np.sort(Q.reshape(-1)) >= 0).all()) and bool((perm == 1).all()) and bool(((Q == 1).sum(axis=0) == 1).all()) \
            and int(np.abs(Q).sum()) == nT
        log("(a) front 26's %d types vs mine: [q^0]<b_mine, b_theirs> is a permutation matrix: %s" % (len(theirs), ok))
        if ok:
            mp = {int(i): int(j) for i, j in np.argwhere(Q == 1)}
            eq = sum(1 for U in range(nT) if list(X[U][:len(tj["types"][mp[U]]["ext"])]) == tj["types"][mp[U]]["ext"][:hmax + 1])
            log("(a) Ext polynomials equal type by type: %d / %d; front 26's terms %s" % (eq, nT, tj.get("terms_by_h")))
    if "--r8" in a:
        r8compare(case, states, M, Cp, X, hmax)


def r8compare(case, states, M, Cp, X, hmax):
    nT = M.shape[1]
    r8 = json.load(open(os.path.join(HERE, "21_data", "r8_types_A5_w3.json")))
    raw = json.load(gzip.open(os.path.join(HERE, "22_data", "brane_A5_w3.json.gz"), "rt"))
    vst = [case.parse(" ".join(pr["state"])) for pr in raw["projectives"]]
    log("(b) front 21: %d types, %d vertices, %d distinct vertex states; totals %s" % (
        len(r8["rows"]), len(vst), len(set(vst)), r8["totals"]))
    fo = [R.foata(case, s) for s in vst]
    classes = {}
    for v, f in enumerate(fo):
        classes.setdefault(f, vst[v])
    keys = sorted(classes)
    log("(b) Foata classes of vertex states: %d" % len(keys))
    # front 21 footprints, with a consistency check across vertices of the same class
    theirs = []
    incons = 0
    nonek = 0
    for row in r8["rows"]:
        k = row["selfdual_shift"]
        if k is None:
            nonek += 1
            k = 0
        per = defaultdict(lambda: defaultdict(Counter))
        for (v, m, rk) in row["spans"]:
            per[fo[v]][v][m - k] += rk
        fp = {}
        for f, dv in per.items():
            vals = [tuple(sorted(c.items())) for c in dv.values()]
            if len(set(vals)) > 1:
                incons += 1
            fp[f] = vals[0]
        theirs.append(fp)
    log("(b) front 21 types with selfdual_shift None: %d; classes where vertices of one state class disagree: %d" % (
        nonek, incons))
    # my decomposition at one state per class
    Mf = M.astype(np.float64)
    K = 8
    D2 = 2 * K + 2
    mine = [dict() for _ in range(nT)]
    bad = 0
    nonpal = 0
    for c0 in range(0, len(keys), 300):
        part = [classes[f] for f in keys[c0:c0 + 300]]
        Gs, lo = series_matrix(case, states, part, K + 2, emin=-K)
        assert lo >= -K, lo
        H = np.einsum("iU,ijk->Ujk", Mf, Gs.astype(np.float64))
        H = np.rint(H).astype(np.int64)                        # (nT, |part|, 2K+3): exponents -K .. K+2
        Cf = [Cp[:, :, dd].astype(np.float64) for dd in range(hmax + 1)]
        call = np.zeros_like(H)                                   # (nT, |part|, width)
        for e in range(H.shape[2]):                              # c_(e) = h_(e) - sum_{d>=1} C'_d c_(e-d), all states at once
            acc = H[:, :, e].astype(np.float64)
            for dd in range(1, min(e, hmax) + 1):
                acc -= Cf[dd] @ call[:, :, e - dd].astype(np.float64)
            call[:, :, e] = np.rint(acc).astype(np.int64)
        for j, s in enumerate(part):
            c = call[:, j, :]
            # exponents: index e <-> q^{e - K}
            if (c[:, 2 * K + 1:] != 0).any() or (c < 0).any():
                bad += 1
            if (c[:, :2 * K + 1] != c[:, 2 * K::-1]).any():
                nonpal += 1
            F = {0: 1}
            for kk in R.runs_of(s):
                if kk > 1:
                    F = pmul(F, qfact(kk))
            for U in np.nonzero(c.any(axis=1))[0]:
                cp = {e - K: int(c[U, e]) for e in range(2 * K + 1) if c[U, e]}
                full = pmul(cp, F)
                mine[U][keys[c0 + j]] = tuple(sorted((e, v) for e, v in full.items() if v))
    log("(b) decomposition: classes with negative or non-terminating multiplicities: %d; non-palindromic: %d" % (bad, nonpal))

    def key(fp):
        return tuple(sorted(fp.items()))
    mk = Counter(key(f) for f in mine)
    tk = Counter(key(f) for f in theirs)
    log("(b) distinct footprints: mine %d (max multiplicity %d), front 21 %d (max multiplicity %d)" % (
        len(mk), max(mk.values()), len(tk), max(tk.values())))
    mymap = {key(f): U for U, f in enumerate(mine)}
    matched = 0
    exteq = 0
    nonmono = 0
    for T, f in enumerate(theirs):
        kf = key(f)
        if kf not in mymap:
            continue
        matched += 1
        U = mymap[kf]
        h0, lst = r8["rows"][T]["ext"]
        e = [0] * (hmax + 1)
        for dh, mu in lst:
            e[h0 + dh] += mu
        if e == [int(v) for v in X[U]]:
            exteq += 1
    log("(b) RESULT: front-21 types matched by full vertex footprint: %d / %d; equal Ext: %d" % (
        matched, len(theirs), exteq))
    tot = Counter()
    for row in r8["rows"]:
        h0, lst = row["ext"]
        for dh, mu in lst:
            tot[h0 + dh] += mu
    log("(b) front 21 terms by h recomputed from rows: %s; total %d" % ([tot[h] for h in range(hmax + 1)], sum(tot.values())))


def pmul(a, b):
    out = defaultdict(int)
    for i, x in a.items():
        for j, y in b.items():
            out[i + j] += x * y
    return dict(out)


def qfact(n):
    p = {0: 1}
    for k in range(1, n + 1):
        p = pmul(p, {2 * i - (k - 1): 1 for i in range(k)})
    return p


if __name__ == "__main__":
    main()
