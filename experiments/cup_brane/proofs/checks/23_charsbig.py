#!/usr/bin/env python3
"""
23, round 5 -- 23_chars.py for large blocks (D_5 omega_1, sl_6 omega_2: 226800 states), chunked, and without writing the full
characters: it reports, per type, the whole and divided-whole states (23_staterule.py, Definition 18.1 of 23 section 18.2)
and checks the offset rule.  Same mathematics as 23_chars.py (identity (12.1), F21c's exact Cartan matrix of the types);
the evaluation points (and X(q), M_R(q), (X M_R^T)^{-1}) are computed once, the states are processed in chunks.

    python3 23_charsbig.py CASE [--chunk 6000]        CASE in D5_w1, A5_w2 (also A3_w2, D4_w1, A4_w2 as validation)

Checks: extra interpolation points, integrality / non-negativity / window, vertex states = stored multiplicities, identity
(12.1) at 300 x 300 random pairs of block states at a fresh point.  Offset rule: for the representative state (ordinary whole
preferred, then dim K black strands between the reds, then lexicographic; 23_closedD.py's rule), with k_T the generator degree
of the single summand (divided: the centre of the [2]^r pattern): is c_T^{F21c} - k_T constant (validated: = 0 on the three
exact cases, where 23_closedD.py finds the arrow offsets = number of runs, the shift of the nil-Hecke idempotent)?
"""
import sys
import os
import json
import time
import random
import importlib
from collections import defaultdict, Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CH = importlib.import_module("23_chars")
SR = importlib.import_module("23_staterule")
FP = CH.FP
np_mm, np_inv = FP.np_mm, FP.np_inv
T0 = time.time()


def log(*a):
    print("[%6.1fs]" % (time.time() - T0), *a, flush=True)


def main():
    a = sys.argv[1:]
    case = a[0]
    chunk = int(a[a.index("--chunk") + 1]) if "--chunk" in a else 6000
    cfg = CH.CASES[case]
    P = 2147483647
    rnd = random.Random(5)
    spath = os.path.join(HERE, cfg["states"])
    states, ct = FP.load_states(spath)
    if "top" in cfg:
        types, label = FP.load_top(os.path.join(HERE, cfg["top"]), spath)
    else:
        types, label = FP.load_types(os.path.join(HERE, cfg["rows"]))
    wt, kof = CH.weights(spath)
    comps = CH.components(cfg["ct"])
    names = CH.label_types(types, wt, kof, comps, allow_ambiguous=True)
    if CH.AMBIGUOUS:
        log("types with ambiguous model label (labels within each group may be swapped; irrelevant here): %s" % CH.AMBIGUOUS)
    cn = {c["name"]: c for c in comps}
    log("%s: %d types labelled by model components" % (case, len(names)))
    C = FP.Cartan(states, ct, types, P, rnd, case)
    assert C.solve(extra=4) and C.full_rank
    nT = len(types)
    bs = CH.block_states(C.states[0])
    assert set(bs) >= set(C.states)
    allst = list(C.states) + [s for s in bs if s not in C.sid]
    S = len(allst)
    nV = len(C.states)
    B = FP.Block(allst, ct)
    R = C.R
    K = max(abs(C.mlo), abs(C.mhi)) + 6
    W = 2 * K
    extra = 4
    log("block: %d states (%d vertex states); window k in [-%d, %d]; %d bijections" % (S, nV, K, K, len(B.perms)))
    rr = random.Random(99)
    # per-state arithmetic modulo a prime P2 with nT * P2^2 < 2^53, so that float64 BLAS products are exact
    P2 = 3999971
    assert nT * P2 * P2 < 2 ** 53
    lo_min, lo_max = int(C.lo.min()), int(C.lo.max())

    def ppow(q, e):
        return pow(q, e % (P2 - 1), P2)

    def Xq(q):
        pw = np.array([ppow(q, d) for d in range(C.W + 1)], dtype=np.int64)
        Y = np.tensordot(pw, C.coef % P2, axes=(0, 0)) % P2
        qlo = np.vectorize(lambda e: ppow(q, int(e)))(C.lo).astype(np.int64)
        return (Y * qlo) % P2

    def Mrows(q, rws, inv=False):
        Mx = np.zeros((len(rws), nT), dtype=np.int64)
        for i, r in enumerate(rws):
            for T, dct in r.items():
                for m, rk in dct.items():
                    Mx[i, T] = (Mx[i, T] + rk * ppow(q, -m if inv else m)) % P2
        return Mx

    def fmm(Aa, Bb):
        return np.mod(np.rint(Aa.astype(np.float64) @ Bb.astype(np.float64)), P2).astype(np.int64)

    def factq(q):
        f, qk = 0, 1
        for c in C.fact:
            f = (f + c * qk) % P2
            qk = qk * q % P2
        return f
    pts, Gis = [], []
    while len(pts) < W + 1 + extra:
        q = rr.randrange(2, P2 - 1)
        if q in pts:
            continue
        X = Xq(q)
        M = Mrows(q, [C.rowdata[i] for i in R])
        try:
            Gi = np_inv(fmm(X, M.T.copy()), P2)
        except AssertionError:
            continue
        pts.append(q)
        Gis.append((Gi, factq(q)))
    V = np.array([[ppow(q, d) for d in range(W + 1)] for q in pts[:W + 1]], dtype=np.int64)
    Vi = np_inv(V, P2)
    mult = {}
    badx = big = edge = 0
    t1 = time.time()
    for c0 in range(0, S, chunk):
        I = list(range(c0, min(S, c0 + chunk)))
        dg = B.degrees(I, R)
        lo, hi = int(dg.min()), int(dg.max())
        vals = []
        for q, (Gi, f) in zip(pts, Gis):
            pt = FP.powtab(q, lo, hi, P2)
            N = (pt[dg - lo].sum(axis=2) % P2) * f % P2
            vals.append(fmm(N, Gi) * ppow(q, K) % P2)
        Ys = np.stack([v.reshape(-1) for v in vals[:W + 1]])
        coef = fmm(Vi, Ys).reshape(W + 1, len(I), nT)
        for q, Y in zip(pts[W + 1:], vals[W + 1:]):
            pw = np.array([ppow(q, d) for d in range(W + 1)], dtype=np.int64)
            pred = fmm(pw[None, :], coef.reshape(W + 1, -1))[0].reshape(len(I), nT)
            badx += int((pred != Y).sum())
        big += int((coef > 10 ** 6).sum())
        edge += int((coef[0] != 0).sum() + (coef[W] != 0).sum())
        for si, T in np.argwhere(coef.sum(axis=0) > 0):
            mult[(I[si], int(T))] = {K - dd: int(coef[dd, si, T]) for dd in range(W + 1) if coef[dd, si, T]}
        del dg, vals, Ys, coef
        log("   states %d - %d done [%.0fs]" % (c0, I[-1], time.time() - t1))
    log("interpolation over %d states x %d types (mod %d): extra-point mismatches %d; coefficients > 10^6 %d; window edge "
        "%d" % (S, nT, P2, badx, big, edge))
    assert badx == 0 and big == 0 and edge == 0
    badv = 0
    rows = defaultdict(dict)
    for (si, T), dct in mult.items():
        rows[si][T] = dct
    for si in range(nV):
        if rows.get(si, {}) != {T: dict(c) for T, c in C.rowdata[si].items()}:
            badv += 1
    log("(c) vertex states: computed = stored multiplicities at %d of %d" % (nV - badv, nV))
    assert badv == 0
    # (d) identity (12.1) at random pairs of block states, fresh point (mod P2)
    q = rr.randrange(2, P2 - 1)
    X = Xq(q)
    samp = rr.sample(range(S), min(300, S))
    Mq = Mrows(q, [rows.get(si, {}) for si in samp])
    Mbq = Mrows(q, [rows.get(si, {}) for si in samp], inv=True)
    lhs = fmm(fmm(Mbq, X), Mq.T.copy())
    dg = B.degrees(samp, samp)
    lo, hi = int(dg.min()), int(dg.max())
    pt = FP.powtab(q, lo, hi, P2)
    N = (pt[dg - lo].sum(axis=2) % P2) * factq(q) % P2
    bad = int((lhs != N).sum())
    log("(d) identity (12.1) at %d x %d random pairs of block states (fresh point): %d mismatches" % (len(samp), len(samp), bad))
    assert bad == 0

    # whole / divided-whole states
    def fmt(s):
        return " ".join(("W%d" % c) if k == "r" else str(c) for k, c in s)
    wholeO, wholeD = defaultdict(list), defaultdict(list)
    shift = {}
    for si, row in rows.items():
        s = fmt(allst[si])
        f = {0: 1}
        nr = 0
        for (x, m) in SR.runs(s):
            if m > 1:
                nr += 1
                g = SR.qfact(m)
                nf = {}
                for p1, u in f.items():
                    for p2, v in g.items():
                        nf[p1 + p2] = nf.get(p1 + p2, 0) + u * v
                f = nf
        div = {}
        for T, pl in row.items():
            qq = SR.pdiv(pl, f)
            if qq is None:
                div = None
                break
            div[T] = qq
        if div is None or len(div) != 1 or sum(list(div.values())[0].values()) != 1:
            continue
        T = list(div)[0]
        (wholeD if nr else wholeO)[names[T]].append(s)
        shift[(names[T], s)] = (list(div[T])[0], nr)
    have = set(wholeO) | set(wholeD)
    log("RESULT %s: types with an ordinary whole state %d; only divided %d; NONE %d (of %d); whole states: ordinary %d, "
        "divided %d" % (case, len(wholeO), len([x for x in wholeD if x not in wholeO]), nT - len(have), nT,
                        sum(map(len, wholeO.values())), sum(map(len, wholeD.values()))))
    if nT - len(have):
        log("   types without: %s" % sorted(set(names) - have)[:20])
    # offset rule
    def nbetween(s):
        t = s.split()
        r = [i for i, x in enumerate(t) if x[0] == "W"]
        return r[1] - r[0] - 1
    offs = Counter()
    offs2 = Counter()
    nruns = Counter()
    for T, nm in enumerate(names):
        cand = wholeO.get(nm) or wholeD.get(nm)
        if not cand:
            continue
        s = sorted(cand, key=lambda s_: (nbetween(s_) != cn[nm]["dim"], s_))[0]
        k, nr = shift[(nm, s)]
        offs[(types[T]["c"] + k - nr)] += 1
        offs2[(types[T]["c"] - k)] += 1
        nruns[nr] += 1
    log("offset rule: c_T(F21c) + k_T - (runs of s_T) over the representatives: %s (constant: %s); c_T(F21c) - k_T: %s "
        "(constant: %s); runs %s" % (dict(offs), len(offs) == 1, dict(offs2), len(offs2) == 1, dict(nruns)))
    json.dump(dict(case=case, ordinary=wholeO, divided=wholeD), open(os.path.join(HERE, "23_data", "wholebig_%s.json" % case),
                                                                     "w"))


if __name__ == "__main__":
    main()
