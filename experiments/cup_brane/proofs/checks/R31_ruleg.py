#!/usr/bin/env python3
"""
R31 -- referee's own implementation of 31's "Rule G" (31 §§3.3-3.3''): are the off-diagonal signs of R determined, up to
the diagonal-preserving arrow-sign gauge, by the degree-3 numbers dim A_3(T,W) (= [q^3]C'_TW), given the diagonal
relations?  Imports nothing from 31_*; input = R31_data/rel_CASE.json.gz (R31_rel.py, from R26b's products).

Sign bits (as in 31): for a (P) block of pair (T,V) with middle vertices U_0 < U_1 < ...: one bit per U_i, i >= 1
(p_{U_i} = sigma_i p_{U_0}, flipped -> -sigma_i); for a (C) block: one bit per U_i, i >= 1 (coefficient c_i -> -c_i).
Diagonal relation spaces D(T) and (Z) monomials fixed.  x in GF(2)^bits; x = 0 is the true R.

Gauge: arrow flips eps with, at every T, eps_TU + eps_UT constant on each connected component of the matroid of the
2-cycle vectors at T (these flips, and only these, preserve every D(T)); image G on the bits.  EXACT invariance: the
system with bits x + G(eps) is the image of the system with bits x under the tensor-algebra automorphism alpha -> (-1)^eps
alpha, so every local admissible set A_TW = {x|inv : dim A_3(T,W) = c3(T,W)} is invariant under translation by the
projected gauge Gp.  Hence A_TW = Gp + (A_TW cap C) for any complement C of Gp: enumerating C is EXACT (no linearity
assumption; 31 §3.3'' says its gauge-quotient mode "uses linearity" -- it does not need it).

Robust conclusion: every equation used is satisfied by every globally admissible x, so X_true <= X(any subset of pairs);
G <= X_true always.  If dim X = dim G for the equations collected, then X_true = G -- even if some pairs are never
enumerated.

Ranks: the true rank r0 exactly over Q (Fractions); for the enumeration ranks mod p = 2^31-1 in batches (numpy int64);
rank_p <= rank_Q, so rank_p > r0 => inadmissible (certain); rank_p < r0 => recomputed exactly over Q; rank_p = r0 =>
counted admissible (if wrong, X only gets BIGGER: conservative for "X = G").  Option --exact-all: every admissible
verdict re-checked over Q (slow; for validation).

    python3 R31_ruleg.py CASE [--e1 16] [--rounds 6] [--cap 18] [--control-flip] [--pairflip-gauge]
"""
import os
import sys
import json
import gzip
import time
import random
from fractions import Fraction
from collections import defaultdict, Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from R31_lib import rank as qrank, GF2, log  # noqa: E402

P = 2147483647
P2 = 2147483629


def modinv_vec(a, P=P):
    a = a.astype(np.int64) % P
    res = np.ones_like(a)
    base = a.copy()
    e = P - 2
    while e:
        if e & 1:
            res = (res * base) % P
        base = (base * base) % P
        e >>= 1
    return res


def fmod(q, P=P):
    q = Fraction(q)
    return (q.numerator % P) * pow(q.denominator % P, P - 2, P) % P


def batch_rank(M, P=P):
    """M: int64 (B, r, c) entries in [0, P); rank mod P of each slice"""
    B, r, c = M.shape
    M = M.copy()
    rk = np.zeros(B, dtype=np.int64)
    ar = np.arange(r)
    for j in range(c):
        col = M[:, :, j]
        cand = (col != 0) & (ar[None, :] >= rk[:, None])
        has = cand.any(axis=1)
        if not has.any():
            continue
        idx = np.nonzero(has)[0]
        piv = np.argmax(cand[idx], axis=1)
        rb = rk[idx]
        rp = M[idx, piv, :].copy()
        rr = M[idx, rb, :].copy()
        M[idx, rb, :] = rp
        M[idx, piv, :] = rr
        inv = modinv_vec(rp[:, j], P)
        prow = (rp * inv[:, None]) % P
        M[idx, rb, :] = prow
        f = M[idx, :, j].copy()
        f = f * (ar[None, :] > rb[:, None])
        sub = M[idx]
        sub = (sub - (f[:, :, None] * prow[:, None, :]) % P) % P
        M[idx] = sub
        rk[idx] += 1
    return rk


# ------------------------------------------------------------------------- small GF(2) helpers (vectors = python ints)
def span_basis(vecs):
    piv = {}
    for v in vecs:
        while v:
            h = v.bit_length() - 1
            if h in piv:
                v ^= piv[h]
            else:
                piv[h] = v
                break
    return list(piv.values())


def annihilator(basis, n):
    """all h in GF(2)^n with parity(h & b) = 0 for b in basis: returns a basis"""
    # solve via elimination on the n x len(basis) system: unknown h; equations h.b = 0
    rows = []      # each row = an equation b (as int over n vars)
    piv = {}
    for b in basis:
        v = b
        while v:
            hb = v.bit_length() - 1
            if hb in piv:
                v ^= piv[hb]
            else:
                piv[hb] = v
                break
    # full reduce
    for hb in sorted(piv):
        for hb2 in list(piv):
            if hb2 != hb and (piv[hb2] >> hb) & 1:
                piv[hb2] ^= piv[hb]
    free = [i for i in range(n) if i not in piv]
    out = []
    for f in free:
        h = 1 << f
        for hb, row in piv.items():
            if (row >> f) & 1:
                h |= 1 << hb
        out.append(h)
    return out


def parity(x):
    return bin(x).count("1") & 1


# ------------------------------------------------------------------------- the system
def load(case):
    with gzip.open(os.path.join(HERE, "R31_data", "rel_%s.json.gz" % case), "rt") as f:
        d = json.load(f)
    arrows = [tuple(a) for a in d["arrows"]]
    mids = {tuple(int(x) for x in k.split(",")): v for k, v in d["mids"].items()}
    rel = {tuple(int(x) for x in k.split(",")): [{int(U): Fraction(a) for U, a in r} for r in v]
           for k, v in d["rel"].items()}
    return arrows, mids, rel


def build(case):
    arrows, mids, rel = load(case)
    Rel = {}          # (T,V) -> list of (dict U -> Fraction, bitmap dict U -> bit index for flippable coefficient)
    bits = []         # (pair, U, U0)
    for (T, V), Us in mids.items():
        R = rel[(T, V)]
        k = len(Us)
        if T == V or not R:
            Rel[(T, V)] = [(r, {}) for r in R]
            continue
        b = k - len(R)
        if b == 0:
            Rel[(T, V)] = [({U: Fraction(1)}, {}) for U in Us]
            continue
        U0 = Us[0]
        if b == 1:
            # R = RREF rows e_i + a_i e_last; p_i = -a_i p_last; p_U = (a_U / a_U0) p_U0 with a_last = -1
            a = {}
            for r in R:
                piv = min(r)
                others = [U for U in r if U != piv]
                assert len(others) == 1 and others[0] == Us[-1]
                a[piv] = (r[others[0]] / r[piv], others[0])
            last = Us[-1]
            coef = {}
            for U in Us:
                coef[U] = Fraction(-1) if U == last else a[U][0]
            out = []
            for U in Us[1:]:
                sig = coef[U] / coef[U0]
                j = len(bits)
                bits.append(((T, V), U, U0))
                out.append(({U: Fraction(1), U0: -sig}, {U0: j}))   # bit negates the U0 entry of this binomial
            Rel[(T, V)] = out
        else:
            assert len(R) == 1 and len(R[0]) == k
            r = R[0]
            bm = {}
            for U in Us[1:]:
                bm[U] = len(bits)
                bits.append(((T, V), U, U0))
            Rel[(T, V)] = [(r, bm)]
    return arrows, mids, Rel, bits


def components_2cycles(Rel, T, NT):
    """connected components (matroid) of the 2-cycles at T: union-find over the supports of the RREF rows of D(T)"""
    parent = {u: u for u in NT}

    def find(u):
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u
    for (r, _) in Rel.get((T, T), []):
        us = list(r)
        for u in us[1:]:
            a, b = find(us[0]), find(u)
            if a != b:
                parent[a] = b
    comp = defaultdict(list)
    for u in NT:
        comp[find(u)].append(u)
    return list(comp.values())


def gauge(arrows, Rel, bits, pairflip_only=False):
    aidx = {a: i for i, a in enumerate(arrows)}
    na = len(arrows)
    out = defaultdict(list)
    for (T, U) in arrows:
        out[T].append(U)
    eqs = GF2(na)
    if pairflip_only:
        for (T, U) in arrows:
            if T < U and (U, T) in aidx:
                eqs.add((1 << aidx[(T, U)]) ^ (1 << aidx[(U, T)]))
    else:
        for T in sorted(out):
            NT = sorted(U for U in out[T] if (U, T) in aidx)
            for c in components_2cycles(Rel, T, NT):
                for u in c[1:]:
                    row = 0
                    for e in ((T, c[0]), (c[0], T), (T, u), (u, T)):
                        row ^= 1 << aidx[e]
                    eqs.add(row)
    # kernel basis of eqs (arrow flips preserving every D(T))
    piv = dict(eqs.piv)
    for hb in sorted(piv):
        for hb2 in list(piv):
            if hb2 != hb and (piv[hb2] >> hb) & 1:
                piv[hb2] ^= piv[hb]
    free = [i for i in range(na) if i not in piv]
    E = []
    for f in free:
        h = 1 << f
        for hb, row in piv.items():
            if (row >> f) & 1:
                h |= 1 << hb
        E.append(h)
    # image on the bits
    G = []
    for e in E:
        g = 0
        for j, ((T, V), U, U0) in enumerate(bits):
            s = 0
            for a in ((T, U), (U, V), (T, U0), (U0, V)):
                s ^= (e >> aidx[a]) & 1
            if s:
                g |= 1 << j
        G.append(g)
    Gb = span_basis(G)
    return len(E), Gb


class Pair:
    __slots__ = ("T", "W", "paths", "rows", "inv", "ent", "r0", "c3")


def make_pairs(arrows, Rel, bits):
    return list(iter_pairs(arrows, Rel, bits))


def iter_pairs(arrows, Rel, bits):
    out = defaultdict(list)
    for (T, U) in arrows:
        out[T].append(U)
    pairs = defaultdict(set)
    for T in sorted(out):
        for U in out[T]:
            for V in out[U]:
                for W in out[V]:
                    pairs[(T, W)].add((U, V))
    res = []
    for (T, W), ps in pairs.items():
        ps = sorted(ps)
        idx = {p: i for i, p in enumerate(ps)}
        rows = []          # list of dict col -> Fraction
        ent = defaultdict(list)     # bit -> [(row, col)]
        for V in sorted(set(v for _, v in ps)):
            for (r, bm) in Rel.get((T, V), []):
                row = {idx[(U, V)]: c for U, c in r.items() if (U, V) in idx}
                if row:
                    for U, j in bm.items():
                        if (U, V) in idx:
                            ent[j].append((len(rows), idx[(U, V)]))
                    rows.append(row)
        for U in sorted(set(u for u, _ in ps)):
            for (r, bm) in Rel.get((U, W), []):
                row = {idx[(U, V)]: c for V, c in r.items() if (U, V) in idx}
                if row:
                    for V, j in bm.items():
                        if (U, V) in idx:
                            ent[j].append((len(rows), idx[(U, V)]))
                    rows.append(row)
        p = Pair()
        p.T, p.W, p.paths, p.rows = T, W, len(ps), rows
        p.inv = sorted(ent)
        p.ent = dict(ent)
        p.r0 = qrank(rows)
        p.c3 = len(ps) - p.r0
        yield p


EXACT_LOW = False


def admissible_batch(p, X01, exact_all=False, stats=None):
    """X01: (B, len(inv)) 0/1 array -> boolean array (dim A_3 = c3)"""
    r, c = len(p.rows), p.paths
    B = X01.shape[0]
    if r == 0:
        return np.ones(B, dtype=bool)
    M0 = np.zeros((r, c), dtype=np.int64)
    M02 = np.zeros((r, c), dtype=np.int64)
    for i, row in enumerate(p.rows):
        for j, v in row.items():
            M0[i, j] = fmod(v)
            M02[i, j] = fmod(v, P2)
    res = np.zeros(B, dtype=bool)
    CH = max(1, 2000000 // max(1, r * c))
    for s in range(0, B, CH):
        Xb = X01[s:s + CH]
        Bb = Xb.shape[0]
        sign = np.ones((Bb, r, c), dtype=np.int64)
        for t, j in enumerate(p.inv):
            neg = Xb[:, t].astype(bool)
            for (i, k) in p.ent[j]:
                sign[neg, i, k] = -1
        M = (M0[None, :, :] * sign) % P
        rk = batch_rank(M)
        ok = rk == p.r0
        low = np.nonzero(rk < p.r0)[0]
        if len(low):
            # second prime; a rank below r0 modulo BOTH primes is counted as inadmissible ("two primes"),
            # unless --exact-low, where it is decided over Q
            M2 = (M02[None, :, :] * sign[low]) % P2
            rk2 = batch_rank(M2, P2)
            for t, i in enumerate(low):
                if rk2[t] == p.r0:
                    stats["second prime: rank r0 (counted admissible)"] += 1
                    ok[i] = True
                elif rk2[t] > p.r0:
                    stats["second prime: rank > r0 (inadmissible, certain)"] += 1
                elif EXACT_LOW:
                    stats["exact rechecks (rank below r0 mod both primes)"] += 1
                    if exact_qrank(p, Xb[i]) == p.r0:
                        ok[i] = True
                        stats["exact: admissible after all"] += 1
                else:
                    stats["rank below r0 mod both primes (inadmissible)"] += 1
        if exact_all:
            for i in np.nonzero(ok)[0]:
                stats["exact rechecks (all admissible)"] += 1
                if exact_qrank(p, Xb[i]) != p.r0:
                    ok[i] = False
                    stats["mod-p false positive"] += 1
        res[s:s + Bb] = ok
    return res


def exact_qrank(p, x):
    flip = set()
    for t, j in enumerate(p.inv):
        if x[t]:
            for e in p.ent[j]:
                flip.add(e)
    rows = [{k: (-v if (i, k) in flip else v) for k, v in row.items()} for i, row in enumerate(p.rows)]
    return qrank(rows)


def proj(vec_bits, inv):
    """global bit-int -> int over positions of inv"""
    y = 0
    for t, j in enumerate(inv):
        if (vec_bits >> j) & 1:
            y |= 1 << t
    return y


def ints_to01(vs, n):
    return np.array([[(v >> t) & 1 for t in range(n)] for v in vs], dtype=np.int8)


def enumerate_space(basis, n):
    """all 2^len(basis) elements of span(basis) as a (2^e, n) 0/1 array"""
    e = len(basis)
    if e == 0:
        return np.zeros((1, n), dtype=np.int8), [0]
    B01 = ints_to01(basis, n).astype(np.int64)
    m = np.arange(2 ** e, dtype=np.int64)
    coeffs = ((m[:, None] >> np.arange(e)[None, :]) & 1)
    X = (coeffs @ B01) % 2
    return X.astype(np.int8), None


def solve_pair(p, Gb_loc, Pbasis, cap, exact_all, stats, check_gauge=True):
    """admissible set of p restricted to span(Pbasis) (a subspace containing Gp); returns
    ('ok', equations over inv as ints) | ('big', e) | ('nonlinear', None) | ('gauge-bad', None)"""
    n = len(p.inv)
    Gp = span_basis(Gb_loc)
    # complement of Gp in span(Pbasis)
    piv = {}
    for g in Gp:
        v = g
        while v:
            h = v.bit_length() - 1
            if h in piv:
                v ^= piv[h]
            else:
                piv[h] = v
                break
    comp = []
    for b in Pbasis:
        v = b
        while v:
            h = v.bit_length() - 1
            if h in piv:
                v ^= piv[h]
            else:
                piv[h] = v
                comp.append(b)
                break
    e = len(comp)
    if e > cap:
        return "big", e
    if check_gauge and Gp:
        okg = admissible_batch(p, ints_to01(Gp, n), exact_all, stats)
        if not okg.all():
            return "gauge-bad", None
    X01, _ = enumerate_space(comp, n)
    ok = admissible_batch(p, X01, exact_all, stats)
    adm = [int("".join(str(int(b)) for b in row[::-1]), 2) if n else 0 for row in X01[ok]]
    # linearity of adm within span(comp): |adm| = 2^dim span(adm)
    sb = span_basis(adm)
    if len(adm) != 2 ** len(sb):
        return "nonlinear", None
    if 0 not in adm:
        return "zero-inadmissible", None
    stats["admissible: %d of 2^%d" % (len(adm), e)] += 1
    S = span_basis(Gp + sb)
    if len(S) == len(span_basis(Gp + comp)):
        return "ok", []                    # no constraint
    eqs = annihilator(S, n)
    # keep only those not vanishing on all of span(Pbasis) -- harmless either way; keep all
    return "ok", eqs


def main():
    a = sys.argv[1:]
    case = a[0]
    e1 = int(a[a.index("--e1") + 1]) if "--e1" in a else 16
    cap = int(a[a.index("--cap") + 1]) if "--cap" in a else 18
    rounds = int(a[a.index("--rounds") + 1]) if "--rounds" in a else 6
    exact_all = "--exact-all" in a
    global EXACT_LOW
    EXACT_LOW = exact_all or "--exact-low" in a
    arrows, mids, Rel, bits = build(case)
    nb = len(bits)
    log("%s: %d arrows, %d sign bits" % (case, len(arrows), nb))
    ndim_E, Gb = gauge(arrows, Rel, bits, pairflip_only="--pairflip-gauge" in a)
    dimG = len(Gb)
    log("gauge: %d-dim group of %s arrow flips; image on the bits: dim G = %d" % (
        ndim_E, "pair-flip" if "--pairflip-gauge" in a else "diagonal-preserving", dimG))
    t0 = time.time()
    if "--control-flip" in a:
        rng = random.Random(5)
        jflip = rng.randrange(nb)
        log("CONTROL: every pair using bit %d %s is corrupted (that coefficient negated; targets unchanged)" % (
            jflip, bits[jflip]))
    else:
        jflip = None
    # G columns per bit for projections
    Gcol = defaultdict(int)
    for i, g in enumerate(Gb):
        v = g
        while v:
            lb = v & (-v)
            Gcol[lb.bit_length() - 1] |= 1 << i
            v ^= lb

    def gauge_local(p):
        cols = [Gcol.get(j, 0) for j in p.inv]
        vecs = defaultdict(int)
        for t, cmask in enumerate(cols):
            v = cmask
            while v:
                lb = v & (-v)
                vecs[lb.bit_length() - 1] |= 1 << t
                v ^= lb
        return span_basis(list(vecs.values()))
    X = GF2(nb)
    stats = Counter()
    neq = 0
    still = []
    c3 = {}
    npairs = nwith = 0
    for p in iter_pairs(arrows, Rel, bits):
        npairs += 1
        c3["%d,%d" % (p.T, p.W)] = p.c3
        if not p.inv:
            continue
        nwith += 1
        if jflip is not None and jflip in p.ent:
            fl = set(p.ent[jflip])
            p.rows = [{k: (-v if (i, k) in fl else v) for k, v in row.items()} for i, row in enumerate(p.rows)]
            stats["control: corrupted pairs"] += 1
        Gl = gauge_local(p)
        e = len(p.inv) - len(Gl)
        if e > e1:
            still.append(p)
            stats["pass 1: big"] += 1
            continue
        t1 = time.time()
        st, res = solve_pair(p, Gl, [1 << t for t in range(len(p.inv))], e1, exact_all, stats)
        if time.time() - t1 > 5:
            log("   slow pair (%d,%d): bits %d, dim Gp %d, e %d, rows %d, paths %d: %.1f s" % (
                p.T, p.W, len(p.inv), len(Gl), e, len(p.rows), p.paths, time.time() - t1))
        stats["pass 1: " + st] += 1
        if st != "ok":
            log("   pair (%d,%d): %s" % (p.T, p.W, st))
            continue
        for h in res:
            row = 0
            for t, j in enumerate(p.inv):
                if (h >> t) & 1:
                    row |= 1 << j
            neq += 1
            X.add(row)
        if nwith % 5000 == 0:
            log("   pass 1: %d pairs with bits, dim X = %d, %.0f s" % (nwith, nb - X.rank(), time.time() - t0))
    log("pairs joined by 3-paths: %d; with bits: %d; sum c3 = %d" % (npairs, nwith, sum(c3.values())))
    json.dump(c3, gzip.open(os.path.join(HERE, "R31_data", "dimA3_%s.json.gz" % case), "wt"))
    dimX = nb - X.rank()
    log("pass 1 (complement of the projected gauge in GF(2)^inv, up to 2^%d): %s" % (e1, dict(stats)))
    log("pass 1 result: equations %d, rank %d, dim X = %d, dim G = %d, pairs left (complement > 2^%d): %d" % (
        neq, X.rank(), dimX, dimG, e1, len(still)))
    # rounds: projections of X.  The full RREF of X's equations is maintained incrementally, the pairs are processed in
    # order of increasing size of the enumeration, each projection is taken with the CURRENT X, and the run stops as soon
    # as dim X = dim G (then X_true = G by the robust argument; the remaining pairs are not needed).
    piv = dict(X.piv)
    pivmask = 0
    for hb in piv:
        pivmask |= 1 << hb
    for hb in sorted(piv):
        row = piv[hb]
        m = row & ((1 << hb) - 1) & pivmask
        while m:
            b = m.bit_length() - 1
            row ^= piv[b]          # piv[b] is fully reduced: bit b plus free bits only
            m &= ~(1 << b)
        piv[hb] = row
    state = {"mask": pivmask}

    def add_full(row):
        m = row & state["mask"]
        while m:
            b = m.bit_length() - 1
            row ^= piv[b]
            m &= ~(1 << b)
        if not row:
            return False
        h = row.bit_length() - 1
        for k in list(piv):
            if (piv[k] >> h) & 1:
                piv[k] ^= row
        piv[h] = row
        state["mask"] |= 1 << h
        return True

    def proj_basis(p):
        forms = [(piv[j] & ~(1 << j)) if j in piv else (1 << j) for j in p.inv]
        dep = []
        pv = {}
        for t, f in enumerate(forms):
            v, tag = f, 1 << t
            while v:
                h = v.bit_length() - 1
                if h in pv:
                    v ^= pv[h][0]
                    tag ^= pv[h][1]
                else:
                    pv[h] = (v, tag)
                    break
            if not v:
                dep.append(tag)
        return annihilator(dep, len(p.inv)) if dep else [1 << t for t in range(len(p.inv))]

    def esize(p):
        Pb = proj_basis(p)
        Gl = gauge_local(p)
        return len(span_basis(Gl + Pb)) - len(span_basis(Gl))
    for rnd in range(rounds):
        if dimX == dimG or not still:
            break
        t1 = time.time()
        still.sort(key=esize)
        log("round %d: %d pairs sorted by enumeration size (%.0f s)" % (rnd, len(still), time.time() - t1))
        rstat = Counter()
        nxt = []
        for cnt, p in enumerate(still):
            if nb - len(piv) == dimG:
                rstat["not needed (dim X = dim G reached)"] += len(still) - cnt
                break
            st, res = solve_pair(p, gauge_local(p), proj_basis(p), cap, exact_all, stats)
            rstat[st] += 1
            if st == "big":
                nxt.append(p)
                continue
            if st != "ok":
                log("   round %d pair (%d,%d): %s" % (rnd, p.T, p.W, st))
                continue
            for h in res:
                row = 0
                for t, j in enumerate(p.inv):
                    if (h >> t) & 1:
                        row |= 1 << j
                neq += 1
                X.add(row)
                add_full(row)
            if (cnt + 1) % 100 == 0:
                log("   round %d: %d / %d pairs, dim X = %d (dim G = %d), %.0f s" % (
                    rnd, cnt + 1, len(still), nb - len(piv), dimG, time.time() - t1))
        still = nxt
        dimX = nb - X.rank()
        assert dimX == nb - len(piv)
        log("round %d (projections of X, cap 2^%d): %s; dim X = %d (dim G = %d); pairs left %d" % (
            rnd, cap, dict(rstat), dimX, dimG, len(still)))
    # G <= X ?
    bad = 0
    rows = list(X.piv.values())
    for g in Gb:
        if any(parity(h & g) for h in rows):
            bad += 1
    log("gauge basis vectors violating some equation: %d of %d" % (bad, dimG))
    log("RESULT %s: bits %d, equations %d of rank %d, dim X = %d, dim G = %d, excess %d, pairs never enumerated %d; "
        "stats %s" % (case, nb, neq, X.rank(), dimX, dimG, dimX - dimG, len(still), dict(stats)))
    tag = "_control" if "--control-flip" in a else ("_pairflip" if "--pairflip-gauge" in a else "")
    json.dump(dict(case=case, nbits=nb, dimX=dimX, dimG=dimG, neq=neq, rank=X.rank(), left=len(still),
                   stats=dict(stats), eqs=[str(h) for h in rows] if nb < 5000 else None),
              open(os.path.join(HERE, "R31_data", "ruleg_%s%s.json" % (case, tag)), "w"))


if __name__ == "__main__":
    main()
