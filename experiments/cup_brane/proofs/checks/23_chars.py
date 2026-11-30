#!/usr/bin/env python3
"""
23, round 5 -- graded characters of all simples L_T on ALL states of the block, from the exact graded Cartan matrix of the
types (F21c_positivity.Cartan, 21 section 12.1) and the vertex-state multiplicities.  Plain python3 + numpy; no klrw.

    python3 23_chars.py CASE [--out 23_data/chars_CASE.json]
    CASE in A3_w2, D4_w1, A4_w2 (types and multiplicities from 21_data/top_CASE.json, vertex states from the 22 brane)
         or D5_w1, A5_w2 (from 21_data/r6_missing_*_s23.json)

Method.  For every state s of the block (all arrangements of the black strands, reds in their fixed order) let
M_sT(q) = sum_k m_{T,k}(s) q^k, m_{T,k}(s) = multiplicity of P_T<k> in A e_s (= graded dimension of e_s L_T, up to the
convention q <-> 1/q).  By (12.1) (21 Lemma 12.1(a), proved)
        N_{s s'}(q) = sum_{T,T'} M_sT(1/q) X_TT'(q) M_s'T'(q)        for all states s, s' of the block,
where N is combinatorial (basis theorem) and X = D C is the generator series of the Cartan matrix of the types, computed
exactly by F21c from the vertex states (unique because M_vertex has full column rank).  With R = a set of vertex states
with M_R(q) invertible:   M_s(1/q) = N_{s R}(q) (X(q) M_R(q)^T)^{-1}   -- unique.  Evaluated mod P at W+1+extra points and
interpolated in the window k in [-K, K]; lifted to integers in [0, bound].
Checks: (a) extra points reproduced; (b) all coefficients integral in [0, bound]; (c) at the vertex states the result equals
the stored multiplicities; (d) identity (12.1) at random pairs of block states (not used in the solve) at a fresh point;
(e) sum over T of m_{T,0}-type count: dim_q (e_s A e_s) recomputed from M_s, X (consequence of (d)).
Type labels: the model component of each type (fixed set + Ext polynomial, as 23_fixed / 23_ihmod).
"""
import sys
import os
import json
import gzip
import time
import random
import itertools
import importlib
from collections import defaultdict, Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
FP = importlib.import_module("F21c_positivity")
FX = importlib.import_module("23_fixed")
RC = FP.RC
np_mm, np_inv = FP.np_mm, FP.np_inv

T0 = time.time()


def log(*a):
    print("[%6.1fs]" % (time.time() - T0), *a, flush=True)


CASES = {
    "A3_w2": dict(states="22_data/brane_A3_w2_stored.json.gz", top="21_data/top_A3_w2.json", ct=("A", 4)),
    "D4_w1": dict(states="22_data/brane_D4_w1_stored.json.gz", top="21_data/top_D4_w1.json", ct=("D", 4)),
    "A4_w2": dict(states="22_data/brane_A4_w2_dump.json.gz", top="21_data/top_A4_w2.json", ct=("A", 5)),
    "D5_w1": dict(states="22_data/brane_D5_w1.json.gz", rows="21_data/r6_missing_D5_w1_s23.json", ct=("D", 5)),
    "A5_w2": dict(states="22_data/brane_A5_w2.json.gz", rows="21_data/r6_missing_A5_w2_s23.json", ct=("A", 6)),
}


def components(ct):
    t, n = ct
    if t == "A":
        R2 = importlib.import_module("23_rank2")
        out = []
        for c in R2.model(n):
            blocks = [tuple(i + 1 for i in b) for b in c["blocks"]]
            fixed = sorted("%d%d" % tuple(sorted((a, b))) for B1, B2 in itertools.combinations(blocks, 2)
                           for a in B1 for b in B2)
            nm = "K[" + "|".join("".join(str(i) for i in b) for b in blocks) + "]"
            out.append(dict(name=nm, blocks=blocks, loops=[i + 1 for i in c["loops"]], codim=c["codim"], dim=c["dimK"],
                            ip=c["ip"], fixed=fixed))
        return out
    MD = importlib.import_module("23_modelD")
    out = []
    for c in MD.model(n):
        H = [(j, s) for (j, s) in c["H"]]
        blocks = [tuple(b) for b in c["blocks"]]
        nm = "K[F%s|H%s|%s]" % ("".join(map(str, c["F"])), "".join(("+" if s > 0 else "-") + str(j) for j, s in H),
                                 "|".join("".join(map(str, b)) for b in blocks))
        out.append(dict(name=nm, F=c["F"], H=H, blocks=blocks, codim=c["codim"], dim=c["dimK"], ip=c["ip"],
                        fixed=c["fixed"]))
    return out


def weights(branep):
    raw = json.load(gzip.open(branep, "rt") if branep.endswith(".gz") else open(branep))
    ct = raw["cartan"]
    import ast
    ct = ast.literal_eval(ct) if isinstance(ct, str) else ct
    ct = [ct[0], int(ct[1])]
    elements = {a: int(c) for a, c in raw["elements"]}
    kL = int(raw["kL"])
    ideals = raw["ideals"]
    wt = {int(k): FX.wlabel(FX.weight_of_ideal(ct, kL, [elements[p] for p in J]), ct) for k, J in ideals.items()}
    kof = {i: int(p["k"]) for i, p in enumerate(raw["projectives"])}
    return wt, kof


def label_types(types, wt, kof, comps, allow_ambiguous=False):
    """model component of each type: fixed set = weights of the envelopes where the type occurs; Ext = survivors.
    allow_ambiguous: types whose (fixed set, Ext) fits several components (the two joins of Q^8, 23 section 4, E3) get the
    candidates in order (labels of such a pair may be swapped; recorded in AMBIGUOUS)"""
    byk = defaultdict(list)
    for c in comps:
        byk[(tuple(sorted(c["fixed"])), c["codim"], tuple(c["ip"]))].append(c["name"])
    names = []
    for ty in types:
        fixed = tuple(sorted(set(wt[kof[vi]] for (vi, m, rk) in ty["spans"] if rk > 0)))
        hs = [x[0] for x in ty["surv"]]
        h0 = min(hs)
        co = [0] * ((max(hs) - h0) // 2 + 1)
        for (hh, a, mm) in ty["surv"]:
            co[(hh - h0) // 2] += mm
        cand = byk.get((fixed, h0, tuple(co)), [])
        if allow_ambiguous and len(cand) > 1:
            used = [c_ for c_ in cand if c_ not in names]
            AMBIGUOUS.append(tuple(cand))
            names.append(used[0])
            continue
        assert len(cand) == 1, (ty["probe"], fixed, h0, co, cand)
        names.append(cand[0])
    assert len(set(names)) == len(names) == len(comps)
    return names


AMBIGUOUS = []


def block_states(s0):
    blacks = sorted(x for x in s0 if x[0] == "b")
    reds = [x for x in s0 if x[0] == "r"]
    n = len(s0)
    words = sorted(set(itertools.permutations(blacks)))
    out = []
    for rp in itertools.combinations(range(n), len(reds)):
        for w in words:
            s, wi, ri = [], 0, 0
            for p in range(n):
                if p in rp:
                    s.append(reds[ri]); ri += 1
                else:
                    s.append(w[wi]); wi += 1
            out.append(tuple(s))
    return out


def main():
    a = sys.argv[1:]
    case = a[0]
    cfg = CASES[case]
    out = a[a.index("--out") + 1] if "--out" in a else os.path.join(HERE, "23_data", "chars_%s.json" % case)
    P = 2147483647
    rnd = random.Random(5)
    spath = os.path.join(HERE, cfg["states"])
    states, ct = FP.load_states(spath)
    if "top" in cfg:
        types, label = FP.load_top(os.path.join(HERE, cfg["top"]), spath)
    else:
        types, label = FP.load_types(os.path.join(HERE, cfg["rows"]))
    wt, kof = weights(spath)
    comps = components(cfg["ct"])
    names = label_types(types, wt, kof, comps)
    cn = {c["name"]: c for c in comps}
    log("%s: %d types labelled by model components (fixed set + Ext)" % (case, len(names)))
    C = FP.Cartan(states, ct, types, P, rnd, case)
    assert C.solve(extra=4) and C.full_rank
    assert C.verify(npts=1)
    nT = len(types)
    # block states
    bs = block_states(C.states[0])
    allst = list(C.states) + [s for s in bs if s not in C.sid]
    assert set(bs) >= set(C.states)
    log("block: %d states (%d vertex states)" % (len(bs), len(C.states)))
    B = FP.Block(allst, ct)
    nV = len(C.states)
    R = C.R
    # window for k
    K = max(abs(C.mlo), abs(C.mhi)) + 6
    W = 2 * K
    extra = 4
    bound = 10 ** 6
    degsR = B.degrees(list(range(len(allst))), R)            # S x |R| x nbij
    pts, vals = [], []
    rr = random.Random(99)
    fact = C.fact
    while len(pts) < W + 1 + extra:
        q = rr.randrange(2, P - 1)
        if q in pts:
            continue
        X = C.X_at(q)
        M, Mb = C.Mmat(q, R)
        G = np_mm(X, M.T.copy(), P)                         # nT x |R|
        try:
            Gi = np_inv(G, P)
        except AssertionError:
            continue
        lo, hi = int(degsR.min()), int(degsR.max())
        pt = FP.powtab(q, lo, hi, P)
        tot = pt[degsR - lo].sum(axis=2) % P
        f, qk = 0, 1
        for c in fact:
            f = (f + c * qk) % P
            qk = qk * q % P
        N = (tot * f) % P                                    # S x |R|
        Ms_inv = np_mm(N, Gi, P)                             # S x nT : M_s(1/q)
        # polynomial in q: q^K M_s(1/q) = sum_k m_k q^{K-k}
        vals.append(Ms_inv * pow(q, K, P) % P)
        pts.append(q)
    V = np.array([[pow(q, d, P) for d in range(W + 1)] for q in pts[:W + 1]], dtype=np.int64)
    Vi = np_inv(V, P)
    S = len(allst)
    Ys = np.stack([v.reshape(-1) for v in vals[:W + 1]])
    coef = np_mm(Vi, Ys, P).reshape(W + 1, S, nT)           # coef[d] = m_{K-d}
    badx = 0
    for q, Y in zip(pts[W + 1:], vals[W + 1:]):
        pw = np.array([pow(q, d, P) for d in range(W + 1)], dtype=np.int64)
        pred = np_mm(pw[None, :], coef.reshape(W + 1, -1), P)[0].reshape(S, nT)
        badx += int((pred != Y).sum())
    big = int((coef > bound).sum())
    edge = int((coef[0] != 0).sum() + (coef[W] != 0).sum())
    log("interpolation over %d states x %d types: extra-point mismatches %d; coefficients > %d (non-integral or negative): "
        "%d; non-zero at the window edge %d" % (S, nT, badx, bound, big, edge))
    assert badx == 0 and big == 0 and edge == 0
    mult = {}                                                # (state index, T) -> {k: m}
    nz = np.argwhere(coef.sum(axis=0) > 0)
    for si, T in nz:
        d = {K - dd: int(coef[dd, si, T]) for dd in range(W + 1) if coef[dd, si, T]}
        mult[(int(si), int(T))] = d
    # (c) vertex states
    badv = 0
    for si in range(nV):
        mine = {T: d for (s_, T), d in mult.items() if s_ == si}
        if mine != {T: dict(c) for T, c in C.rowdata[si].items()}:
            badv += 1
    log("(c) vertex states: computed multiplicities = stored ones at %d of %d states" % (nV - badv, nV))
    assert badv == 0
    # (d) identity (12.1) at random pairs of block states, fresh point
    q = rr.randrange(2, P - 1)
    X = C.X_at(q)
    samp = rr.sample(range(S), min(400, S))
    Mq = np.zeros((len(samp), nT), dtype=np.int64)
    Mbq = np.zeros((len(samp), nT), dtype=np.int64)
    for i, si in enumerate(samp):
        for T in range(nT):
            d = mult.get((si, T))
            if d:
                for k, m in d.items():
                    Mq[i, T] = (Mq[i, T] + m * pow(q, k % (P - 1), P)) % P
                    Mbq[i, T] = (Mbq[i, T] + m * pow(q, (-k) % (P - 1), P)) % P
    lhs = np_mm(np_mm(Mbq, X, P), Mq.T.copy(), P)
    dg = B.degrees(samp, samp)
    lo, hi = int(dg.min()), int(dg.max())
    pt = FP.powtab(q, lo, hi, P)
    f, qk = 0, 1
    for c in fact:
        f = (f + c * qk) % P
        qk = qk * q % P
    N = (pt[dg - lo].sum(axis=2) % P) * f % P
    bad = int((lhs != N).sum())
    log("(d) identity (12.1) at %d x %d random pairs of block states (fresh point, not used in the solve): %d mismatches" % (
        len(samp), len(samp), bad))
    assert bad == 0
    # summary
    def fmt(s):
        return " ".join(("W%d" % c) if k == "r" else str(c) for k, c in s)
    chars = defaultdict(dict)
    for (si, T), d in mult.items():
        chars[names[T]][fmt(allst[si])] = {str(k): m for k, m in sorted(d.items())}
    whole = defaultdict(list)                                 # states s with A e_s = P_T<k> (one summand)
    for si in range(S):
        row = [(T, d) for (s_, T), d in mult.items() if s_ == si] if False else None
    rows = defaultdict(list)
    for (si, T), d in mult.items():
        rows[si].append((T, d))
    for si, lst in rows.items():
        if len(lst) == 1 and sum(lst[0][1].values()) == 1:
            whole[names[lst[0][0]]].append(fmt(allst[si]))
    log("states with A e_s indecomposable: %d of %d; types with such a state: %d of %d" % (
        sum(len(v) for v in whole.values()), S, len(whole), nT))
    supp = Counter(len(v) for v in chars.values())
    log("support sizes of the characters (number of states with e_s L_T != 0): min %d, max %d" % (
        min(len(v) for v in chars.values()), max(len(v) for v in chars.values())))
    json.dump(dict(case=case, ct=list(cfg["ct"]), prime=P, nstates=S, components={c["name"]: c for c in comps},
                   type_probe={names[T]: types[T]["probe"] for T in range(nT)},
                   offsets={names[T]: types[T]["c"] for T in range(nT)},
                   chars=chars, whole=whole), open(out, "w"))
    log("written %s" % out)


if __name__ == "__main__":
    main()
