#!/usr/bin/env python3
"""
R34 (referee of 34) -- independent determination of the off-diagonal signs in an all-whole case (task B2), with the
STORED diagonal spaces (R31_data, canonical arrows) at every type:

  X = { b in GF(2)^{bits} : dim A_3(T,W) = [q^3]C'_TW at every pair joined by 3-paths }   (shapes of Conj. 31.3, +-1).

Method (own code, not 34_lib / 34_prop):
  1. at every pair p: Gamma_p = image on p's bits of the arrow sign changes preserving D(T), D(W) (when T -> W) --
     the admissible set Adm_p is Gamma_p-invariant [proved: the rows at p change by row and column signs];
     enumerate ALL 2^q coset representatives of GF(2)^{bits(p)} / Gamma_p (q <= QMAX; the FULL local space, not a
     projection of a current solution set); Adm_p = admissible representatives + Gamma_p;
     admissibility: rank mod p1 > r0 -> no (certain); rank mod p1 = r0 -> yes (may err only towards yes = weaker);
     rank mod p1 < r0 -> exact rank over Q (sage);
  2. X_hull = intersection of the affine hulls (valid: X subset X_hull); pairs with q > QMAX are enumerated afterwards
     inside the projection of X_hull (still valid);
  3. G_0 = arrow sign changes preserving every stored D(T) (matroid components computed from the RREF in REVERSED column
     order -- the components do not depend on the order); its image on the bits; the stored bits b*.
  Conclusion "X is one G_0-orbit" iff b* in X_hull, dim X_hull = dim image(G_0), image(G_0) inside dir(X_hull), and
  b* admissible at every pair (then X = b* + image(G_0) exactly: X subset X_hull = orbit subset X).

    sage -python R34_brute.py CASE [--qmax 16]
"""
import os
import sys
import time
from fractions import Fraction
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R34_lib as RL  # noqa: E402

PR = 2147483647
T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


# ------------------------------------------------------------------------------------------ small GF(2) (python ints)
def reduce_basis(vecs):
    piv = {}
    for v in vecs:
        while v:
            h = v.bit_length() - 1
            if h in piv:
                v ^= piv[h]
            else:
                piv[h] = v
                break
    return piv


def complement(gens, n):
    """basis of a complement of span(gens) in GF(2)^n (unit vectors at non-pivot positions of a full RREF)"""
    piv = reduce_basis(gens)
    return [1 << i for i in range(n) if i not in piv]


def orth(L, n):
    """basis of {h : h.l = 0 for l in L}"""
    piv = reduce_basis(L)
    # full reduction
    for h in sorted(piv):
        for h2 in list(piv):
            if h2 != h and (piv[h2] >> h) & 1:
                piv[h2] ^= piv[h]
    out = []
    for f in range(n):
        if f in piv:
            continue
        v = 1 << f
        for h, row in piv.items():
            if (row >> f) & 1:
                v |= 1 << h
        out.append(v)
    return out


def par(x):
    return bin(x).count("1") & 1


# ------------------------------------------------------------------------------------------ modular batch rank
def inv_mod(a):
    return pow(int(a), PR - 2, PR)


def batch_rank_mod(M):
    """M: (B, r, c) int64 in [0, PR): ranks mod PR (plain Gaussian elimination, one column at a time)"""
    M = M.copy()
    B, r, c = M.shape
    rk = np.zeros(B, dtype=np.int64)
    rows = np.arange(r)
    for j in range(c):
        if r == 0:
            break
        col = M[:, :, j]
        avail = rows[None, :] >= rk[:, None]
        cand = (col != 0) & avail
        has = cand.any(axis=1)
        if not has.any():
            continue
        bi = np.nonzero(has)[0]
        pi = np.argmax(cand[bi], axis=1)
        tgt = rk[bi]
        prow = M[bi, pi, :].copy()
        M[bi, pi, :] = M[bi, tgt, :]
        M[bi, tgt, :] = prow
        invs = np.array([inv_mod(x) for x in prow[:, j]], dtype=np.int64)
        prow = (prow * invs[:, None]) % PR
        M[bi, tgt, :] = prow
        f = M[bi, :, j].copy()
        f[np.arange(len(bi)), tgt] = 0
        f = f * (rows[None, :] > tgt[:, None])
        M[bi] = (M[bi] - (f[:, :, None] * prow[:, None, :]) % PR) % PR
        rk[bi] += 1
    return rk


def fmod(q):
    q = Fraction(q)
    return (q.numerator % PR) * pow(q.denominator % PR, PR - 2, PR) % PR


# ------------------------------------------------------------------------------------------ the pair template
class PairT:
    pass


def template(M, T, W, D):
    """rows at (T,W) with every bit-dependent entry recorded: base (bits = 0) and (row, col, local bit index)"""
    bl = M.bits_of_pair(T, W)
    loc = {j: t for t, j in enumerate(bl)}
    ps, rows0, miss = M.pair_rows(T, W, lambda j: 0, D)
    assert not miss
    ps1, rows1, _ = M.pair_rows(T, W, lambda j: 1, D)
    # entries that change when ALL bits are 1: attribute each to its bit by flipping one bit at a time
    flips = []
    for j in bl:
        _, rj, _ = M.pair_rows(T, W, lambda x, j=j: 1 if x == j else 0, D)
        for i, (a, b) in enumerate(zip(rows0, rj)):
            for k in set(a) | set(b):
                if a.get(k, 0) != b.get(k, 0):
                    assert b.get(k, 0) == -a.get(k, 0)
                    flips.append((i, k, loc[j]))
    p = PairT()
    p.T, p.W, p.bits, p.paths, p.rows0, p.flips = T, W, bl, len(ps), rows0, flips
    p.r0 = len(ps) - M.c3.get((T, W), 0)
    return p


def admissible(p, X):
    """X: (B, e) 0/1 -> bool array; see the module doc for the one-sided use of the modular rank"""
    r, c = len(p.rows0), p.paths
    B = X.shape[0]
    if r == 0:
        return np.array([p.r0 == 0] * B)
    base = np.zeros((r, c), dtype=np.int64)
    for i, row in enumerate(p.rows0):
        for k, v in row.items():
            base[i, k] = fmod(v)
    out = np.zeros(B, dtype=bool)
    CH = max(1, 3000000 // max(1, r * c))
    for s0 in range(0, B, CH):
        Xb = X[s0:s0 + CH]
        sg = np.ones((Xb.shape[0], r, c), dtype=np.int64)
        for (i, k, t) in p.flips:
            sg[Xb[:, t] == 1, i, k] *= -1
        Mb = (base[None] * sg) % PR
        rk = batch_rank_mod(Mb)
        ok = rk == p.r0
        for b in np.nonzero(rk < p.r0)[0]:
            rows = [dict(rw) for rw in p.rows0]
            for (i, k, t) in p.flips:
                if Xb[b, t]:
                    rows[i][k] = -rows[i][k]
            ok[b] = RL.qrank(rows, c) == p.r0
        out[s0:s0 + Xb.shape[0]] = ok
    return out


def comps(rows, NT):
    """matroid components of the row space over NT: union of RREF supports, RREF in REVERSED column order"""
    E = RL.qrref(rows, list(reversed(NT))) if rows else []
    parent = {u: u for u in NT}

    def f(u):
        while parent[u] != u:
            u = parent[u]
        return u
    for r in E:
        us = list(r)
        for u in us[1:]:
            a, b = f(us[0]), f(u)
            if a != b:
                parent[a] = b
    cc = defaultdict(list)
    for u in NT:
        cc[f(u)].append(u)
    return list(cc.values())


def main():
    case = sys.argv[1]
    QMAX = int(sys.argv[sys.argv.index("--qmax") + 1]) if "--qmax" in sys.argv else 16
    M = RL.Model(case)
    rel, _ = M.read_stored()
    D = {T: rel.get((T, T), []) for T in range(M.n)}
    A = M.aidx
    log("%s: %d types, %d arrows, %d bits; outside %d; stored D at every type" % (case, M.n, len(M.arrows), M.nb,
                                                                                len(M.outside)))
    assert not M.outside and all(len(D[T]) == M.dimD[T] for T in range(M.n))
    if "--ctl-c3" in sys.argv:              # negative control: [q^3]C' + 1 at one pair
        T, W = (int(x) for x in sys.argv[sys.argv.index("--ctl-c3") + 1].split(","))
        M.c3[(T, W)] = M.c3.get((T, W), 0) + 1
        log("CONTROL: [q^3]C'_(%d,%d) increased by 1" % (T, W))
    if "--ctl-D" in sys.argv:               # negative control: the sign of coordinate U flipped in the stored D(T)
        T, U = (int(x) for x in sys.argv[sys.argv.index("--ctl-D") + 1].split(","))
        D[T] = [{u: (-c if u == U else c) for u, c in r.items()} for r in D[T]]
        log("CONTROL: coordinate %d of D(%d) negated" % (U, T))
    # stored bits
    bstar = [None] * M.nb
    for j, (T, V, U, U0) in enumerate(M.bits):
        R = rel[(T, V)]
        if M.shape[(T, V)] == "P":
            # the relation supported on {U, U0}: p_U - sigma p_U0
            E = RL.qrref(R, M.mids[(T, V)][1:] + [M.mids[(T, V)][0]])
            r = [x for x in E if U in x][0]
            assert set(r) == {U, U0} and abs(r[U0]) == 1
            bstar[j] = 0 if r[U0] == -1 else 1
        else:
            c = R[0][U] / R[0][U0]
            assert abs(c) == 1
            bstar[j] = 0 if c == 1 else 1
    # components and G_0
    C = {T: comps(D[T], M.N[T]) for T in range(M.n)}
    cons = []
    for T in range(M.n):
        for c in C[T]:
            for u, u2 in zip(c, c[1:]):
                cons.append([A[(T, u)], A[(u, T)], A[(T, u2)], A[(u2, T)]])
    from sage.all import matrix, GF
    F2 = GF(2)
    na = len(M.arrows)
    K = matrix(F2, len(cons), na, sparse=False)
    for i, vs in enumerate(cons):
        for v in vs:
            K[i, v] += 1
    kerK = K.right_kernel_matrix() if cons else matrix.identity(F2, na)
    Mb = matrix(F2, M.nb, na, sparse=False)
    for j, (T, V, U, U0) in enumerate(M.bits):
        for a in (A[(T, U)], A[(U, V)], A[(T, U0)], A[(U0, V)]):
            Mb[j, a] += 1
    Img = (Mb * kerK.transpose()).transpose()          # rows = images of a basis of G_0
    dimG = Img.rank()
    log("G_0 (sign changes preserving every stored D): dim %d; image on the bits: dim %d" % (kerK.nrows(), dimG))
    # pairs
    pairs = [pq for pq in M.pairs3()]
    eqs = []
    st = Counter()
    later = []
    t1 = time.time()
    for k, (T, W) in enumerate(pairs):
        p = template(M, T, W, D)
        e = len(p.bits)
        if e == 0:
            st["pairs without bits"] += 1
            continue
        # local gauge
        needs = [T, W] if W in M.out[T] else []
        loc_arrows = {}
        for j in p.bits:
            (a, b, c0, d0) = M.bits[j]
            for ar in ((a, c0), (c0, b), (a, d0), (d0, b)):
                loc_arrows.setdefault(A[ar], len(loc_arrows))
        lcons = []
        for X in needs:
            for cc in C[X]:
                for u, u2 in zip(cc, cc[1:]):
                    row = 0
                    for ar in ((X, u), (u, X), (X, u2), (u2, X)):
                        loc_arrows.setdefault(A[ar], len(loc_arrows))
                        row ^= 1 << loc_arrows[A[ar]]
                    lcons.append(row)
        nv = len(loc_arrows)
        gens = orth(lcons, nv) if lcons else [1 << i for i in range(nv)]
        bitarr = []
        for j in p.bits:
            (a, b, c0, d0) = M.bits[j]
            bitarr.append([loc_arrows[A[ar]] for ar in ((a, c0), (c0, b), (a, d0), (d0, b))])
        Gp = []
        for g in gens:
            y = 0
            for t, vs in enumerate(bitarr):
                if sum((g >> v) & 1 for v in vs) & 1:
                    y |= 1 << t
            if y:
                Gp.append(y)
        Gp = list(reduce_basis(Gp).values())
        comp = complement(Gp, e)
        q = len(comp)
        st["q=%d" % q] += 1
        if q > QMAX:
            later.append((T, W))
            continue
        res = enum(p, Gp, comp, e, 0)
        if res is None:
            st["EMPTY"] += 1
            continue
        eq, aff = res
        st["affine" if aff else "NOT affine"] += 1
        for (h, rhs) in eq:
            eqs.append(([p.bits[t] for t in range(e) if (h >> t) & 1], rhs))
        if k % 2000 == 0:
            log("   pair %d / %d; %s (%.0f s)" % (k, len(pairs), dict(st), time.time() - t1))
    log("pairs done: %s; deferred (q > %d): %d; equations %d" % (dict(st), QMAX, len(later), len(eqs)))
    cons_ok, sol, rk = RL.gf2_solve(eqs, M.nb)
    log("hull system: consistent %s, rank %d, dim X_hull = %d" % (cons_ok, rk, M.nb - rk))
    if later:
        log("deferred pairs not handled in this version: %d" % len(later))
    # b* in X_hull ?
    bad = sum(1 for (vs, rhs) in eqs if (sum(bstar[v] for v in vs) & 1) != rhs)
    log("stored bits b*: violate %d hull equations" % bad)
    # image(G_0) inside dir(X_hull) ?
    badg = 0
    for i in range(Img.nrows()):
        row = Img.row(i)
        nz = set(int(x) for x in row.nonzero_positions())
        for (vs, rhs) in eqs:
            if len(nz.intersection(vs)) & 1:
                badg += 1
                break
    log("generators of image(G_0) violating a homogeneous hull equation: %d of %d" % (badg, Img.nrows()))
    # b* admissible at every pair (exact)
    nb_bad = 0
    for (T, W) in pairs:
        ps, rows, _ = M.pair_rows(T, W, lambda j: bstar[j], D)
        if RL.qrank(rows, len(ps)) != len(ps) - M.c3.get((T, W), 0):
            nb_bad += 1
    log("stored R: dim A_3 = [q^3]C' fails at %d of %d pairs (exact)" % (nb_bad, len(pairs)))
    one = cons_ok and bad == 0 and badg == 0 and nb_bad == 0 and (M.nb - rk) == dimG and not later
    log("RESULT %s: X %s (dim X_hull %d, dim image(G_0) %d)" % (
        case, "IS ONE G_0-ORBIT, the orbit of the stored R" if one else "is NOT shown to be one orbit",
        M.nb - rk, dimG))


def enum(p, Gp, comp, e, y0):
    q = len(comp)
    m = np.arange(2 ** q, dtype=np.int64)
    co = ((m[:, None] >> np.arange(q)[None, :]) & 1) if q else np.zeros((1, 0), dtype=np.int64)
    B01 = np.array([[(v >> t) & 1 for t in range(e)] for v in comp], dtype=np.int64).reshape(q, e)
    X = (co @ B01) % 2 if q else np.zeros((1, e), dtype=np.int64)
    X = (X + np.array([(y0 >> t) & 1 for t in range(e)])[None, :]) % 2
    ok = admissible(p, X)
    adm = [int(sum(int(X[i, t]) << t for t in range(e))) for i in np.nonzero(ok)[0]]
    if not adm:
        return None
    a0 = adm[0]
    diffs = list(reduce_basis([a ^ a0 for a in adm]).values())
    L = list(reduce_basis(list(Gp) + diffs).values())
    # affine iff the admissible representatives (a coset section) number 2^(dim span(diffs mod Gp))
    dd = len(L) - len(Gp)
    aff = (len(adm) == 2 ** dd)
    eq = [(h, par(h & a0)) for h in orth(L, e)]
    return eq, aff


if __name__ == "__main__":
    main()
