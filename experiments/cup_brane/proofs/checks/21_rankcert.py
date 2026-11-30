"""
21, round 6 -- a SHARP completeness certificate for the probe types, through the coinvariant module.

    (used from 21_probe.py:  ... --tracecert  [--rows-from PROBES.json]  [--lamrank])

Setting (21 section 11.1).  V = (+)_s V_s, V_s = k[y_p : p black in s], the polynomial representation (right action);
Lambda = (x)_c Sym(colour-c variables) acts on every V_s and commutes with the action of A (dots, swaps, Q*swaps,
Demazure operators of equal colours and u*y*swaps are all Lambda-linear), so Lambda_+ V is an A-submodule and
    Vbar = V / Lambda_+ V,   Vbar_s = (x)_c (coinvariant algebra of S_{n_c})   (dim prod_c n_c!, Artin basis)
is a finite-dimensional graded right A-module.  For a state s, E_0(s) = (e_s A e_s)_0 acts on Vbar_s (degree by degree).

Lemma 11.1 [proved in 21 section 11.1].  Every simple E_0(s)-module occurs in Vbar_s.  Hence, with
Ebar(s) = image of E_0(s) in End(Vbar_s) and tau(a, b) = tr_{Vbar_s}(a b),
    rank tau = dim Ebar(s)/rad = dim E_0(s)/rad E_0(s) = sum_{(T,k)} m_{T,k}(s)^2 f_T
(m_{T,k}(s) = multiplicity of P_T<k> in P_s, f_T = degree of the residue field of T).  The probe types found carry
sum_found m^2 <= rank tau, with equality iff no type is missing at s ("trace certificate").

Second, independent certificate (--lamrank): V_t g_T is a free Lambda-module of rank r_T = [Vbar_t : kappa_chi_t] >= 1
(computed at the probe state with a primitive idempotent of the small algebra Ebar_d, primitivity checked by the trace
form), and   prod_c n_c! = dim Vbar_v = sum_{(T,m)} m_T(v, m) r_T   for a complete decomposition ("rank certificate").

All arithmetic is exact mod p (the prime and parameter values of the probe run).
"""
import os
import sys
import time
import random
import itertools
import importlib
from collections import defaultdict, Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def _log(msg):
    print(msg, flush=True)


# ------------------------------------------------------------------------------------------------ linear algebra mod p
def rowbasis_modp(M, p):
    """M: 2-d int64 array (entries in [0, p)); returns (list of pivot-row indices of a row basis, rank).
    Gaussian elimination on a copy, products < 2^62 (p < 2^31)."""
    A = np.array(M, dtype=np.int64) % p
    nr, nc = A.shape
    if nr == 0 or nc == 0:
        return [], 0
    # work on the transpose so that the pivot rows of M are found greedily in order: column-echelon of A^T
    # simpler: incremental basis in the order of the rows
    piv_rows = []
    basis = np.zeros((0, nc), dtype=np.int64)
    pivcols = []
    for i in range(nr):
        v = A[i].copy()
        for k, c in enumerate(pivcols):
            if v[c]:
                v = (v - v[c] * basis[k]) % p
        nz = np.nonzero(v)[0]
        if len(nz) == 0:
            continue
        c = int(nz[0])
        inv = pow(int(v[c]), p - 2, p)
        v = (v * inv) % p
        # keep the basis reduced in column c
        for k in range(len(pivcols)):
            if basis[k][c]:
                basis[k] = (basis[k] - basis[k][c] * v) % p
        basis = np.vstack([basis, v])
        pivcols.append(c)
        piv_rows.append(i)
        if len(pivcols) == nc:
            break
    return piv_rows, len(pivcols)


def rank_modp(M, p):
    """rank of a 2-d integer array mod p (column-pivoted elimination, vectorised)"""
    A = np.array(M, dtype=np.int64) % p
    if A.size == 0:
        return 0
    nr, nc = A.shape
    r = 0
    for c in range(nc):
        if r == nr:
            break
        col = A[r:, c]
        nz = np.nonzero(col)[0]
        if len(nz) == 0:
            continue
        k = r + int(nz[0])
        if k != r:
            A[[r, k]] = A[[k, r]]
        inv = pow(int(A[r, c]), p - 2, p)
        A[r] = (A[r] * inv) % p
        f = A[:, c].copy()
        f[r] = 0
        nzr = np.nonzero(f)[0]
        if len(nzr):
            A[nzr] = (A[nzr] - (f[nzr, None] * A[r][None, :]) % p) % p
        r += 1
    return r


def matmul_modp(X, Y, p):
    """X (a x L) times Y (L x b) mod p without int64 overflow (split X into 14-bit halves; needs L < 2^20)"""
    X = np.array(X, dtype=np.int64) % p
    Y = np.array(Y, dtype=np.int64) % p
    X1, X0 = X >> 14, X & ((1 << 14) - 1)
    # entries of Y < 2^28 (p < 2^28) or < 2^31: X0 * Y < 2^45, sum of L terms < 2^63 for L < 2^18
    out = (((X1 @ Y) % p) * (1 << 14) + (X0 @ Y)) % p
    return out


# ------------------------------------------------------------------------------------------------ the coinvariant module
class Vbar:
    """Vbar = V / Lambda_+ V on top of a PR instance of 21_probe (same prime, same parameter values)"""

    def __init__(self, P):
        self.P = P
        self.p = P.p
        self._tab = {}
        self._groups = {}
        self._artin = {}

    # ---- normal forms in the coinvariant algebra of S_r (Artin basis z^a, a_k <= k-1, positions in increasing order)
    def table(self, r):
        if r in self._tab:
            return self._tab[r]
        p = self.p
        top = r * (r - 1) // 2
        tab = {}
        for d in range(0, top + 3):
            mons = [e for e in itertools.product(range(d + 1), repeat=r) if sum(e) == d]
            idx = {e: i for i, e in enumerate(mons)}
            art = [e for e in mons if all(e[k] <= k for k in range(r))]
            # ideal in degree d: e_i(z) * z^b, |b| = d - i
            gens = []
            for i in range(1, r + 1):
                if i > d:
                    break
                ei = [e for e in itertools.product((0, 1), repeat=r) if sum(e) == i]
                for b in (e for e in itertools.product(range(d - i + 1), repeat=r) if sum(e) == d - i):
                    row = [0] * len(mons)
                    for a in ei:
                        row[idx[tuple(x + y for x, y in zip(a, b))]] += 1
                    gens.append(row)
            if gens:
                pr, rk = rowbasis_modp(np.array(gens, dtype=np.int64), p)
                Ib = [gens[i] for i in pr]
            else:
                Ib, rk = [], 0
            assert rk == len(mons) - len(art), "coinvariant dimension wrong: r=%d d=%d" % (r, d)
            if d > top:
                assert not art
            B = [[1 if e == a else 0 for e in mons] for a in art] + Ib
            if not B:
                for e in mons:
                    tab[e] = {}
                continue
            from sage.all import matrix, GF
            Bm = matrix(GF(p), B)
            assert Bm.is_square() and Bm.rank() == len(mons)
            Binv = Bm.inverse()
            na = len(art)
            for e in mons:
                rowv = Binv.row(idx[e])         # unit vector e = rowv * B
                tab[e] = {art[j]: int(rowv[j]) for j in range(na) if rowv[j]}
        self._tab[r] = (tab, top)
        return self._tab[r]

    def groups(self, s):
        if s not in self._groups:
            g = defaultdict(list)
            for i, a in enumerate(s):
                if not isinstance(a, str):
                    g[a].append(i)
            self._groups[s] = tuple(tuple(v) for _, v in sorted(g.items()))
        return self._groups[s]

    def reduce(self, s, f):
        """normal form of f in V_s modulo Lambda_+ V_s (a polynomial supported on Artin monomials)"""
        p = self.p
        out = {}
        G = self.groups(s)
        for e, v in f.items():
            terms = [(list(e), v)]
            for pos in G:
                tab, top = self.table(len(pos))
                sub = tuple(e[q] for q in pos)
                if sum(sub) > top:
                    terms = None
                    break
                nf = tab[sub]
                if not nf:
                    terms = None
                    break
                new = []
                for (ee, vv) in terms:
                    for se, c in nf.items():
                        l2 = list(ee)
                        for q, a in zip(pos, se):
                            l2[q] = a
                        new.append((l2, vv * c % p))
                terms = new
            if not terms:
                continue
            for ee, vv in terms:
                t = tuple(ee)
                w = (out.get(t, 0) + vv) % p
                if w:
                    out[t] = w
                else:
                    out.pop(t, None)
        return out

    def act(self, s, comp, f):
        """f in Vbar_s (normal form), comp a compiled element of e_s A e_*; result in Vbar of the right state"""
        P = self.P
        tot = {}
        for mult, word in comp:
            if len(mult) == 1:
                (e, c), = mult.items()
                g = P.mono_mul(f, e, c)
            else:
                g = P.mul(mult, f)
            st = s
            g = self.reduce(st, g)
            for i in word:
                if not g:
                    break
                st, g = P.psi(st, i, g)
                g = self.reduce(st, g)
            if g:
                P.add_into(tot, g)
        return tot

    def artin(self, s):
        """Artin basis of Vbar_s by y-degree: dict d -> list of exponent tuples"""
        if s in self._artin:
            return self._artin[s]
        n = len(s)
        G = self.groups(s)
        per = []
        for pos in G:
            r = len(pos)
            per.append([(pos, a) for a in itertools.product(*[range(k + 1) for k in range(r)])])
        out = defaultdict(list)
        for combo in itertools.product(*per):
            e = [0] * n
            for pos, a in combo:
                for q, x in zip(pos, a):
                    e[q] = x
            out[sum(e)].append(tuple(e))
        for d in out:
            out[d].sort()
        self._artin[s] = dict(out)
        return self._artin[s]


# ------------------------------------------------------------------------------------------------ Ebar(s)
def ebar_mats(pb, VB, s, with_chi=False):
    """for every basis element x of (e_s A e_s)_0 the matrices of x on Vbar_s^{(d)} (row convention: f -> f.x);
    returns (dict d -> list of matrices (numpy n_d x n_d), number of basis elements)"""
    art = VB.artin(s)
    idx = {d: {e: i for i, e in enumerate(L)} for d, L in art.items()}
    mats = {d: [] for d in art}
    nb = 0
    # a spanning set of the image of E_0(s) in End(Vbar_s): Artin monomials as dots (Lemma 11.0); nb counts it
    for x in basis_bar(pb, VB, s, s, 0):
        nb += 1
        for d, L in art.items():
            M = np.zeros((len(L), len(L)), dtype=np.int64)
            for i, b in enumerate(L):
                g = VB.act(s, x, {b: 1})
                for e, c in g.items():
                    j = idx[d].get(e)
                    assert j is not None, "E_0 did not preserve the degree / normal form"
                    M[i, j] = c
            mats[d].append(M)
    return mats, nb


def trace_rank(mats, p):
    """rank of tau(a, b) = tr(a b) on the span of the given block-diagonal matrices (dict d -> list)"""
    ds = sorted(mats)
    nx = len(mats[ds[0]])
    if nx == 0:
        return 0, 0
    vecs = np.concatenate([np.stack([m.reshape(-1) for m in mats[d]]) for d in ds], axis=1)
    piv, dimE = rowbasis_modp(vecs, p)
    basis = [{d: mats[d][i] for d in ds} for i in piv]
    X = np.stack([np.concatenate([b[d].reshape(-1) for d in ds]) for b in basis])
    Y = np.stack([np.concatenate([b[d].T.reshape(-1) for d in ds]) for b in basis])
    G = matmul_modp(X, Y.T, p)
    return rank_modp(G, p), dimE


# ------------------------------------------------------------------------------------------------ certificates
def fp_reps(rows):
    """one representative probe row per footprint (the footprint is determined by the type)"""
    rep = {}
    for r in rows:
        if r.get("spans") is None:
            raise SystemExit("probe rows without spans: rerun the probes with --cert")
        rep.setdefault(r["footprint"], r)
    return rep


def found_squares(pb, rows):
    """per vertex index: sum over found (type, position) of mult^2, and of mult"""
    sq, lin = defaultdict(int), defaultdict(int)
    for fp, r in fp_reps(rows).items():
        for (vi, m, rk, S) in r["spans"]:
            sq[vi] += rk * rk
            lin[vi] += rk
    return sq, lin


_G = {}


def _trace_work(s):
    pb, VB = _G["pb"], _G["VB"]
    t0 = time.time()
    mats, nb = ebar_mats(pb, VB, s)
    rk, dimE = trace_rank(mats, pb.P.p)
    return s, rk, dimE, nb, time.time() - t0


def trace_certificate(pb, rows, workers=1, canon=None, label=""):
    """for every vertex state (one per commutation class): rank tau = dim E_0/rad; compare with sum_found m^2"""
    VB = Vbar(pb.P)
    # warm the tables (shared by forked workers)
    for v in pb.verts:
        for pos in VB.groups(pb.st[v]):
            VB.table(len(pos))
    _G["pb"], _G["VB"] = pb, VB
    cls = {}
    ch = getattr(pb, "cert_hmax", None)
    cverts = [v for v in pb.verts if ch is None or pb.h[v] <= ch]
    for v in cverts:
        s = pb.st[v]
        c = canon(s, pb.P.adj) if canon else s
        cls.setdefault(c, s)
    reps = sorted(set(cls.values()), key=str)
    _log("trace certificate: %d vertex states, %d commutation classes; dim Vbar = %d" % (
        len(set(pb.st.values())), len(reps), sum(len(L) for L in VB.artin(reps[0]).values())))
    t0 = time.time()
    res = {}
    if workers > 1:
        import multiprocessing as mp
        pool = mp.get_context("fork").Pool(workers, maxtasksperchild=50)
        it = pool.imap_unordered(_trace_work, reps)
    else:
        it = map(_trace_work, reps)
    for k, (s, rk, dimE, nb, dt) in enumerate(it):
        res[s] = (rk, dimE, nb)
        if k % 50 == 0 or dt > 30:
            _log("  state %d/%d %s: spanning elements %d, dim Ebar %d, dim E_0/rad = rank tau = %d  [%.1fs, total %.0fs]" % (
                k + 1, len(reps), " ".join(map(str, s)), nb, dimE, rk, dt, time.time() - t0))
    if workers > 1:
        pool.close()
        pool.join()
    sq, lin = found_squares(pb, rows)
    eq = 0
    bad = []
    over = []
    tot_def = 0
    for vi, v in enumerate(pb.verts):
        if ch is not None and pb.h[v] > ch:
            continue
        s = pb.st[v]
        c = canon(s, pb.P.adj) if canon else s
        rk = res[cls[c]][0]
        if sq[vi] == rk:
            eq += 1
        elif sq[vi] < rk:
            bad.append((rk - sq[vi], rk, sq[vi], lin[vi], " ".join(map(str, s))))
            tot_def += rk - sq[vi]
        else:
            over.append((vi, " ".join(map(str, s)), rk, sq[vi]))
    bad.sort(reverse=True)
    _log("TRACE CERTIFICATE %s: sum_found m^2 = dim E_0/rad at %d of %d vertices%s; vertices with a deficit %d "
         "(total deficit %d); inconsistent (found > rank) %d" % (label, eq, len(cverts),
                                                                 "" if ch is None else " (those with h <= %d)" % ch,
                                                                 len(bad), tot_def, len(over)))
    if bad:
        _log("  largest deficits (deficit, dim E_0/rad, found sum m^2, found summands, state): %s" % bad[:12])
    if over:
        _log("  INCONSISTENT: %s" % over[:12])
    return res, bad, over


# ------------------------------------------------------------------------------------------------ small exact linear algebra
# (pure Python mod p, for matrices of size <= ~30; no Sage/PARI calls, so safe in forked workers)
def _mm(A, B, p):
    Bt = list(zip(*B))
    return [[sum(a * b for a, b in zip(r, c)) % p for c in Bt] for r in A]


def _rref(M, p):
    """reduced row echelon form of a list of rows; returns (nonzero rows, pivot columns)"""
    R = [list(r) for r in M]
    piv = []
    r = 0
    ncol = len(R[0]) if R else 0
    for c in range(ncol):
        k = next((i for i in range(r, len(R)) if R[i][c] % p), None)
        if k is None:
            continue
        R[r], R[k] = R[k], R[r]
        inv = pow(R[r][c], p - 2, p)
        R[r] = [(a * inv) % p for a in R[r]]
        for i in range(len(R)):
            if i != r and R[i][c] % p:
                f = R[i][c]
                R[i] = [(a - f * b) % p for a, b in zip(R[i], R[r])]
        piv.append(c)
        r += 1
        if r == len(R):
            break
    return R[:r], piv


def _left_kernel(N, p):
    """basis of {f : f N = 0} (row vectors)"""
    n = len(N)
    Nt = [list(c) for c in zip(*N)]          # N^T f^T = 0
    R, piv = _rref(Nt, p) if Nt else ([], [])
    free = [j for j in range(n) if j not in piv]
    out = []
    for fj in free:
        v = [0] * n
        v[fj] = 1
        for row, pc in zip(R, piv):
            v[pc] = (-row[fj]) % p
        out.append(v)
    return out


def _inv(M, p):
    n = len(M)
    A = [list(M[i]) + [1 if j == i else 0 for j in range(n)] for i in range(n)]
    R, piv = _rref(A, p)
    assert piv[:n] == list(range(n)), "singular matrix"
    return [row[n:] for row in R]


def _matpow(A, k, p):
    n = len(A)
    R = [[1 if i == j else 0 for j in range(n)] for i in range(n)]
    B = A
    while k:
        if k & 1:
            R = _mm(R, B, p)
        B = _mm(B, B, p)
        k >>= 1
    return R


def fitting(Zl, lam, p):
    """Fitting idempotent of the square matrix Zl (list of rows, row convention) for the eigenvalue lam:
    projection onto the generalised lam-eigenspace along the image of (Z - lam)^n; returns (e, k)"""
    n = len(Zl)
    Zs = [[(Zl[i][j] - (lam if i == j else 0)) % p for j in range(n)] for i in range(n)]
    N = _matpow(Zs, n, p)
    K = _left_kernel(N, p)
    k = len(K)
    if k == 0:
        return [[0] * n for _ in range(n)], 0
    Im, _ = _rref(N, p)
    Bc = K + Im
    assert len(Bc) == n
    D = [[1 if (i == j and i < k) else 0 for j in range(n)] for i in range(n)]
    return _mm(_mm(_inv(Bc, p), D, p), Bc, p), k


def char_mult(Md, chi, p, rnd, tries=6):
    """[M : kappa_chi] for the module M = Vbar^{(d)} of the algebra spanned by the matrices Md (row convention),
    chi the character (values on the same basis elements).  Rigorous: e = Fitting idempotent of a random z for the
    eigenvalue chi(z), accepted only if the trace form on e Ebar e has rank 1 (e primitive, residue field kappa);
    then [M : kappa_chi] = rank e if tr(e x e) = chi(x) tr(e) for all x, else 0.  Returns None if no try succeeded."""
    n = Md[0].shape[0]
    vecs = np.stack([m.reshape(-1) for m in Md])
    piv, dimE = rowbasis_modp(vecs, p)
    Bs = [Md[i].tolist() for i in piv]
    for _ in range(tries):
        cs = [rnd.randint(1, p - 1) for _ in range(len(Md))]
        Z = np.zeros((n, n), dtype=np.int64)
        lam = 0
        for c, m, ch in zip(cs, Md, chi):
            Z = (Z + c * m) % p
            lam = (lam + c * ch) % p
        Zs = [[(int(Z[i][j]) - (lam if i == j else 0)) % p for j in range(n)] for i in range(n)]
        N = _matpow(Zs, n, p)
        K = _left_kernel(N, p)
        k = len(K)
        if k == 0:
            return 0
        Im, _ = _rref(N, p)
        Bc = K + Im
        assert len(Bc) == n
        D = [[1 if (i == j and i < k) else 0 for j in range(n)] for i in range(n)]
        e = _mm(_mm(_inv(Bc, p), D, p), Bc, p)
        corner = [_mm(_mm(e, B, p), e, p) for B in Bs]
        X = np.array([[a for r in C for a in r] for C in corner], dtype=np.int64)
        Y = np.array([[a for r in zip(*C) for a in r] for C in corner], dtype=np.int64)
        G = matmul_modp(X, Y.T, p)
        if rank_modp(G, p) != 1:
            continue
        tre = sum(e[i][i] for i in range(n)) % p
        # tr(e x e) = tr(x e) = vec(x) . vec(e^T), for every basis element x at once
        eT = np.array([[a for r in zip(*e) for a in r]], dtype=np.int64)
        trs = matmul_modp(vecs, eT.T, p).reshape(-1)
        ok = all(int(a) == (ch * tre) % p for a, ch in zip(trs, chi))
        return k if ok else 0
    return None


def lam_rank(pb, VB, t, rnd):
    """graded Lambda-rank of V g_T for the probe type T(t): dict d -> [Vbar_t^{(d)} : kappa_chi_t]"""
    mats, nb = ebar_mats(pb, VB, t)
    chi = [int(m[0, 0]) for m in mats[0]]
    out = {0: 1}
    for d in sorted(mats):
        if d == 0:
            continue
        out[d] = char_mult(mats[d], chi, pb.P.p, rnd)
    return out, nb


def _lam_work(args):
    fp, t = args
    pb, VB = _G["pb"], _G["VB"]
    t0 = time.time()
    rnd = random.Random(hash(t) & 0xffffffff)
    H, nb = lam_rank(pb, VB, t, rnd)
    return fp, t, H, nb, time.time() - t0


def lam_certificate(pb, rows, workers=1, label=""):
    VB = Vbar(pb.P)
    for v in pb.verts:
        for pos in VB.groups(pb.st[v]):
            VB.table(len(pos))
    _G["pb"], _G["VB"] = pb, VB
    from math import factorial
    reps = fp_reps(rows)
    # per footprint: the probe with the smallest E_0
    best = {}
    BR = importlib.import_module("21_branes")
    from importlib import import_module
    PRB = import_module("21_probe")
    fixed = {}
    for r in rows:
        fp = r["footprint"]
        if r.get("block"):
            # a type found from a block of Ebar(s) (section 11.4): its Lambda-rank is the rank of the block idempotent
            fixed.setdefault(fp, ({0: r["block"]["k"]}, r))
            continue
        t = tuple(a if a.startswith("W") else int(a) for a in r["probe"].split())
        dim0 = BR.hom_dims(pb.E, PRB.colst_of(t), PRB.colst_of(t), 0)[0]
        if fp not in best or dim0 < best[fp][0]:
            best[fp] = (dim0, t, r)
    for fp in fixed:
        assert fp not in best, "a block type with the footprint of a probe type"
    jobs = [(fp, best[fp][1]) for fp in sorted(best)]
    _log("Lambda-rank certificate: %d types; E_0 dims at the chosen probes: max %d, total %d" % (
        len(jobs), max(b[0] for b in best.values()), sum(b[0] for b in best.values())))
    t0 = time.time()
    if workers > 1:
        import multiprocessing as mp
        pool = mp.get_context("fork").Pool(workers, maxtasksperchild=50)
        it = pool.imap_unordered(_lam_work, jobs)
    else:
        it = map(_lam_work, jobs)
    H = {}
    undec = 0
    for k, (fp, t, Hd, nb, dt) in enumerate(it):
        H[fp] = Hd
        if any(v is None for v in Hd.values()):
            undec += 1
        if k % 50 == 0 or dt > 30:
            _log("  type %d/%d (probe %s, dim E_0 %d): graded Lambda-rank %s  [%.1fs, total %.0fs]" % (
                k + 1, len(jobs), " ".join(map(str, t)), nb, Hd, dt, time.time() - t0))
    if workers > 1:
        pool.close()
        pool.join()
    s0 = pb.st[pb.verts[0]]
    VB0 = Vbar(pb.P)
    total = sum(len(L) for L in VB0.artin(s0).values())
    # vertex identity sum_{T, m} m_T(v, m) r_T = dim Vbar_v, with the spans of the chosen probe of each type
    tot = defaultdict(int)
    for fp, (Hd, r) in fixed.items():
        H[fp] = Hd
        best[fp] = (0, None, r)
    for fp in best:
        r = best[fp][2]
        rT = sum(v for v in H[fp].values() if v is not None)
        for (vi, m, rk, S) in r["spans"]:
            tot[vi] += rk * rT
    eq = sum(1 for vi in range(len(pb.verts)) if tot[vi] == total)
    over = [(vi, tot[vi]) for vi in range(len(pb.verts)) if tot[vi] > total]
    dfc = sorted(((total - tot[vi], " ".join(map(str, pb.st[v]))) for vi, v in enumerate(pb.verts)
                  if tot[vi] < total), reverse=True)
    _log("LAMBDA-RANK CERTIFICATE %s: dim Vbar_v = %d; sum_found mult * rank = dim Vbar_v at %d of %d vertices; "
         "deficits at %d (total %d); inconsistent %d; types with an undecided degree %d" % (
             label, total, eq, len(pb.verts), len(dfc), sum(d for d, _ in dfc), len(over), undec))
    if dfc:
        _log("  largest deficits: %s" % dfc[:12])
    if over:
        _log("  INCONSISTENT: %s" % over[:12])
    rk_hist = Counter(sum(v for v in H[fp].values() if v is not None) for fp in H)
    _log("  Lambda-ranks of the types: %s" % dict(sorted(rk_hist.items())))
    return H, dfc, over


# ------------------------------------------------------------------------------------------------ self-checks
def selfcheck(pb, N=30, seed=7):
    """(1) reduce(act_V(f)) = act_Vbar(reduce(f)) for random basis elements and polynomials (Lambda_+ V is A-stable);
    (2) Lambda-linearity: act(h f) = h act(f) for a colour-symmetric h; (3) coinvariant tables: dimensions"""
    rnd = random.Random(seed)
    P = pb.P
    VB = Vbar(P)
    sts = sorted(set(pb.st.values()), key=str)
    bad1 = bad2 = n = 0
    tries = 0
    while n < N and tries < 40 * N:
        tries += 1
        a, b = rnd.choice(sts), rnd.choice(sts)
        m = pb.mbd(a, b) + 2 * rnd.randint(0, 1)
        X = list(itertools.islice(pb.basis_iter(a, b, m), 400))
        if not X:
            continue
        x = rnd.choice(X)
        blacks = [q for q in range(len(a)) if not isinstance(a[q], str)]
        f = {}
        for _ in range(4):
            e = [0] * len(a)
            for _ in range(rnd.randint(0, 3)):
                e[rnd.choice(blacks)] += 1
            P.add_into(f, {tuple(e): rnd.randint(1, 50)})
        lhs = VB.reduce(b, P.act(a, x, f))
        rhs = VB.act(a, x, VB.reduce(a, f))
        n += 1
        if lhs != rhs:
            bad1 += 1
        # Lambda-linearity with h = e_1 of one colour
        G = VB.groups(a)
        pos = rnd.choice(G)
        h = {}
        for q in pos:
            e = [0] * len(a)
            e[q] = 1
            h[tuple(e)] = 1
        hf = P.mul(h, f)
        out1 = P.act(a, x, hf)
        Gb = VB.groups(b)
        col = a[pos[0]]
        posb = [q for q in range(len(b)) if b[q] == col]
        hb = {}
        for q in posb:
            e = [0] * len(b)
            e[q] = 1
            hb[tuple(e)] = 1
        out2 = P.mul(hb, P.act(a, x, f))
        if out1 != out2:
            bad2 += 1
    _log("  Vbar self-check: %d random (element, polynomial) pairs; reduce(f.x) != reduce(f).x: %d; "
         "Lambda-linearity failures: %d" % (n, bad1, bad2))
    return bad1 == 0 and bad2 == 0


# ------------------------------------------------------------------------------------------------ q-degree of 1_s in V_s
_DELTA = {}


def delta(pb, s):
    """q-degree of the constant 1_s (the grading of V: deg y = 2, deg 1_s = delta(s)); as 21_probe.vtest"""
    if s in _DELTA:
        return _DELTA[s]
    _DELTA[s] = _delta(pb, s)
    return _DELTA[s]


def _delta(pb, s):
    BR = importlib.import_module("21_branes")
    PRB = importlib.import_module("21_probe")
    d = 0
    for i in range(len(s)):
        for j in range(i + 1, len(s)):
            a, b = s[i], s[j]
            if isinstance(a, str) and isinstance(b, str):
                continue
            c = BR.cross_q(pb.E, PRB.colst_of((a,))[0], PRB.colst_of((b,))[0])
            if c == 1 and PRB.key(a) > PRB.key(b):
                d += 1
    return d


def degree_check(pb, VB, N=40, seed=3):
    """the grading: x in (e_s A e_t)_m maps a monomial of y-degree k in V_s (q-degree 2k + delta(s)) to q-degree
    2k + delta(s) + m in V_t; returns the number of violations"""
    rnd = random.Random(seed)
    sts = sorted(set(pb.st.values()), key=str)
    bad = n = 0
    while n < N:
        a, b = rnd.choice(sts), rnd.choice(sts)
        m = pb.mbd(a, b) + 2 * rnd.randint(0, 2)
        X = list(itertools.islice(pb.basis_iter(a, b, m), 200))
        if not X:
            continue
        x = rnd.choice(X)
        blacks = [q for q in range(len(a)) if not isinstance(a[q], str)]
        e = [0] * len(a)
        for _ in range(rnd.randint(0, 3)):
            e[rnd.choice(blacks)] += 1
        g = pb.P.act(a, x, {tuple(e): 1})
        n += 1
        for e2 in g:
            if 2 * sum(e2) + delta(pb, b) != 2 * sum(e) + delta(pb, a) + m:
                bad += 1
                break
    _log("  grading check (q-degree of y^a in V_s = 2|a| + delta(s)): %d elements, %d violations" % (n, bad))
    return bad


# ------------------------------------------------------------------------------------------------ blocks of Ebar(s)
def mm3(X, Y, p):
    """batched matrix product mod p (numpy broadcasting, entries < 2^28, inner dimension < 2^16)"""
    X = np.asarray(X, dtype=np.int64) % p
    Y = np.asarray(Y, dtype=np.int64) % p
    X1, X0 = X >> 14, X & ((1 << 14) - 1)
    return ((np.matmul(X1, Y) % p) * (1 << 14) + np.matmul(X0, Y)) % p


def ebar_blocks(pb, VB, s, rnd, tries=25):
    """a complete set of primitive orthogonal idempotents of Ebar(s) (acting on Vbar_s, block-diagonal in the y-degree),
    each checked primitive with residue field kappa (trace form on e Ebar e of rank 1), grouped into classes of
    equivalent idempotents (= the summands P_T<k> of P_s with their multiplicities).  Bulk products in numpy; Sage
    (parent process only) for characteristic polynomials, kernels and inverses.
    Returns dict(classes=[dict(size, U, Cf, k, degs)], rank_tau, dimE, nb, ok, fails)."""
    from sage.all import matrix
    p = pb.P.p
    F = pb.P.F
    mats, nb = ebar_mats(pb, VB, s)
    ds = sorted(mats)
    vecs = np.concatenate([np.stack([m.reshape(-1) for m in mats[d]]) for d in ds], axis=1)
    piv, dimE = rowbasis_modp(vecs, p)
    sizes = [mats[d][0].shape[0] for d in ds]
    n = sum(sizes)
    Bk = np.zeros((len(piv), n, n), dtype=np.int64)
    for j, i in enumerate(piv):
        o = 0
        for d, sz in zip(ds, sizes):
            Bk[j, o:o + sz, o:o + sz] = mats[d][i]
            o += sz
    rk_tau, _ = trace_rank(mats, p)

    def tr_rank(C):
        X = C.reshape(C.shape[0], -1)
        Y = np.transpose(C, (0, 2, 1)).reshape(C.shape[0], -1)
        return rank_modp(matmul_modp(X, Y.T, p), p)

    def to_np(M):
        return np.array([[int(a) for a in row] for row in M.rows()], dtype=np.int64)

    def fit(Z, f):
        g = f(Z) ** n
        K = g.left_kernel().basis_matrix()
        if K.nrows() == 0:
            return None
        Im = g.row_space().basis_matrix()
        Bc = K.stack(Im)
        D = matrix(F, n, n, {(i, i): 1 for i in range(K.nrows())})
        return to_np(Bc.inverse() * D * Bc)

    prims = []
    fails = []

    def split(e):
        corner = mm3(mm3(e[None], Bk, p), e[None], p)
        r = tr_rank(corner)
        if r == 1:
            prims.append(e)
            return
        for _ in range(tries):
            cs = np.array([rnd.randint(1, p - 1) for _ in range(corner.shape[0])], dtype=np.int64)
            z = np.zeros((n, n), dtype=np.int64)
            for c, C in zip(cs, corner):
                z = (z + int(c) * C) % p
            Z = matrix(F, z.tolist())
            parts = []
            for f, mlt in Z.charpoly().factor():
                ef = fit(Z, f)
                if ef is None:
                    continue
                if f.degree() == 1 and f(0) == 0:
                    ef = mm3(e, ef, p)          # remove (1 - e) Vbar from the generalised kernel
                if not ef.any():
                    continue
                parts.append(ef)
            if len(parts) > 1:
                for ef in parts:
                    split(ef)
                return
        fails.append((r, int(matrix(F, e.tolist()).rank())))

    split(np.eye(n, dtype=np.int64))
    # classes: e ~ f iff the trace pairing e Ebar f x f Ebar e is non-zero
    cls = []
    for e in prims:
        for c in cls:
            f = c[0]
            A = mm3(mm3(e[None], Bk, p), f[None], p)
            Bm = mm3(mm3(f[None], Bk, p), e[None], p)
            X = A.reshape(A.shape[0], -1)
            Y = np.transpose(Bm, (0, 2, 1)).reshape(Bm.shape[0], -1)
            if matmul_modp(X, Y.T, p).any():
                c.append(e)
                break
        else:
            cls.append([e])
    art = VB.artin(s)
    mons = [mm for d in ds for mm in art[d]]
    out = []
    for c in cls:
        e = matrix(F, c[0].tolist())
        R = e.row_space().basis_matrix()
        # e = C R  with R C = I
        C = matrix(F, [R.solve_left(e.row(j)) for j in range(n)])
        U = [{mons[j]: int(R[i, j]) for j in range(n) if R[i, j]} for i in range(R.nrows())]
        Cf = [{mons[j]: int(C[j, i]) for j in range(n) if C[j, i]} for i in range(R.nrows())]
        degs = sorted(set(sum(mm) for u in U for mm in u))
        out.append(dict(size=len(c), U=U, Cf=Cf, k=R.nrows(), degs=degs))
    ok = not fails and sum(c["size"] ** 2 for c in out) == rk_tau
    return dict(classes=out, rank_tau=rk_tau, dimE=dimE, nb=nb, ok=ok, fails=fails)


# ------------------------------------------------------------------------------------------------ generalised probes in Vbar
def basis_bar(pb, VB, a, b, m):
    """a spanning set of the operators Vbar_a -> Vbar_b induced by (e_a A e_b)_m: x^alpha psi_w with x^alpha running over
    the Artin monomials of the source a only (the action on Vbar depends on x^alpha modulo Lambda_+, Lemma 11.0)"""
    BR = importlib.import_module("21_branes")
    PRB = importlib.import_module("21_probe")
    from klrw.stable_envelopes import braid_from_marked_state
    ca, cb = PRB.colst_of(a), PRB.colst_of(b)
    n = len(ca)
    art = VB.artin(a)
    for img in BR.bijections(ca, cb):
        d0 = BR.braid_q(pb.E, ca, img)
        if d0 > m or (m - d0) % 2:
            continue
        k = (m - d0) // 2
        if k not in art:
            continue
        right = [None] * n
        for i, j in enumerate(img):
            right[j] = i
        word = tuple(braid_from_marked_state(list(range(n)), right))
        for e in art[k]:
            yield [({e: 1}, word)]


def vprobe_run(pb, VB, s, U, Cf, N0):
    """the probe of 21 section 9.1 for the residue functional phi(z) = sum_i Cf_i(U_i . z) of a primitive idempotent of
    Ebar(s) (U_i a basis of its image in Vbar_s, Cf the dual functionals), computed in Vbar.  The degree window of m is
    bounded by the support of Vbar: U_i . x lies in Vbar_v, whose q-degrees are delta(v) .. delta(v) + 2 N0.
    Returns (res as in Probe.run, footprint, spans)."""
    P = pb.P
    p = P.p
    F = P.F
    from sage.all import matrix
    ds_ = sorted(set(sum(mm) for u in U for mm in u))
    dlo, dhi = 2 * min(ds_) + delta(pb, s), 2 * max(ds_) + delta(pb, s)

    def pair(fs, y, sv):
        tot = 0
        for f, c in zip(fs, Cf):
            if not f:
                continue
            g = VB.act(sv, y, f)
            for e, v in g.items():
                w = c.get(e)
                if w:
                    tot += v * w
        return tot % p

    def vec_of(fs):
        """concatenated coordinates of a tuple of polynomials in Vbar_v (keys (i, monomial))"""
        out = {}
        for i, f in enumerate(fs):
            for e, c in f.items():
                out[(i, e)] = c
        return out

    data = {}
    for v in pb.verts:
        sv = pb.st[v]
        dv = delta(pb, sv)
        lo, hi = pb.mbd(s, sv), -pb.mbd(sv, s)
        lo2, hi2 = max(lo, dv - dhi), min(hi, dv + 2 * N0 - dlo)
        for m in range(lo2, hi2 + 1):
            if (m - lo) % 2:
                continue
            # (1) a basis of span{(U_1.x, ..., U_k.x) : x in (e_s A e_v)_m}: the pairing depends on x only through it
            ech = {}            # leading key -> (reduced vector, fs)
            basis = []
            for x in basis_bar(pb, VB, s, sv, m):
                fs = [VB.act(s, x, u) for u in U]
                if not any(fs):
                    continue
                vct = vec_of(fs)
                comb = list(fs)
                while vct:
                    lead = max(vct)
                    if lead not in ech:
                        break
                    rv, rf = ech[lead]
                    c = vct[lead]
                    vct = dict(vct)
                    for kk, a in rv.items():
                        w = (vct.get(kk, 0) - c * a) % p
                        if w:
                            vct[kk] = w
                        else:
                            vct.pop(kk, None)
                    comb = [P.add_into(dict(f1), f2, -c) for f1, f2 in zip(comb, rf)]
                if not vct:
                    continue
                lead = max(vct)
                inv = pow(vct[lead], p - 2, p)
                rv = {kk: (a * inv) % p for kk, a in vct.items()}
                rf = [{e: (c2 * inv) % p for e, c2 in f.items()} for f in comb]
                ech[lead] = (rv, rf)
                basis.append(rf)
            if not basis:
                continue
            nb_ = len(basis)
            # (2) stream the y side: columns [pair(b, y)]_b, keep the independent ones (stop at full rank)
            cols, ys = [], []
            cpiv = {}           # pivot row index -> reduced column
            for y in basis_bar(pb, VB, sv, s, -m):
                col = [pair(b, y, sv) for b in basis]
                if not any(col):
                    continue
                cc = list(col)
                for r_, pc in cpiv.items():
                    if cc[r_]:
                        lam = cc[r_]
                        cc = [(a - lam * b2) % p for a, b2 in zip(cc, pc)]
                lead = next((j for j in range(nb_) if cc[j]), None)
                if lead is None:
                    continue
                inv = pow(cc[lead], p - 2, p)
                cc = [(a * inv) % p for a in cc]
                for r_ in list(cpiv):
                    if cpiv[r_][lead]:
                        lam = cpiv[r_][lead]
                        cpiv[r_] = [(a - lam * b2) % p for a, b2 in zip(cpiv[r_], cc)]
                cpiv[lead] = cc
                cols.append(col)
                ys.append(y)
                if len(cpiv) == nb_:
                    break
            r = len(cpiv)
            if r:
                # a row basis of the nb_ x r matrix [cols]: those rows (elements of span{U.x}) are kept
                M = [[cols[j][i] for j in range(r)] for i in range(nb_)]
                rows_keep = []
                rp = {}
                for i in range(nb_):
                    rr = list(M[i])
                    for c_, pr in rp.items():
                        if rr[c_]:
                            lam = rr[c_]
                            rr = [(a - lam * b2) % p for a, b2 in zip(rr, pr)]
                    lead = next((j for j in range(r) if rr[j]), None)
                    if lead is None:
                        continue
                    inv = pow(rr[lead], p - 2, p)
                    rr = [(a * inv) % p for a in rr]
                    for c_ in list(rp):
                        if rp[c_][lead]:
                            lam = rp[c_][lead]
                            rp[c_] = [(a - lam * b2) % p for a, b2 in zip(rp[c_], rr)]
                    rp[lead] = rr
                    rows_keep.append(basis[i])
                assert len(rows_keep) == r
                data[(v, m)] = (rows_keep, ys, r)
    blocks = defaultdict(lambda: defaultdict(list))
    for (v, m), (_, _, r) in data.items():
        blocks[pb.dq[v] + m][pb.h[v]].append((v, m))
    res = {}
    for a, byh in blocks.items():
        rk = {}
        for hh in byh:
            if hh - 1 not in byh:
                continue
            src, tgt = byh[hh], byh[hh - 1]
            tset = {w: mw for (w, mw) in tgt}
            cidx, c0 = {}, 0
            for (w, mw) in tgt:
                cidx[w] = c0
                c0 += data[(w, mw)][2]
            rows = []
            for (v, mv) in src:
                for fs in data[(v, mv)][0]:
                    row = [0] * c0
                    for (w, x) in pb.out[v]:
                        if w not in tset:
                            continue
                        comp = pb.dcomp(v, w, x)
                        gs = [VB.act(pb.st[v], comp, f) if f else {} for f in fs]
                        if not any(gs):
                            continue
                        for j, y in enumerate(data[(w, tset[w])][1]):
                            row[cidx[w] + j] = (row[cidx[w] + j] + pair(gs, y, pb.st[w])) % p
                    rows.append(row)
            rk[hh] = matrix(F, rows).rank() if rows and c0 else 0
        for hh, lst in byh.items():
            n0 = sum(data[k][2] for k in lst)
            mult = n0 - rk.get(hh, 0) - rk.get(hh + 1, 0)
            assert mult >= 0
            res[(hh, a)] = (n0, mult)
    m0 = min(m for (v, m) in data) if data else 0
    fpt = tuple(sorted((repr(v), m - m0, data[(v, m)][2]) for (v, m) in data))
    import hashlib
    fp = hashlib.md5(repr(fpt).encode()).hexdigest()[:16]
    vidx = {v: i for i, v in enumerate(pb.verts)}
    spans = [(vidx[v], m, data[(v, m)][2], 0) for (v, m) in data]
    return res, fp, spans


def _vp_work(args):
    t, ci, U, Cf = args
    pb, VB, N0 = _G["pb"], _G["VB"], _G["N0"]
    t0 = time.time()
    res, fp, spans = vprobe_run(pb, VB, t, U, Cf, N0)
    return t, ci, res, fp, spans, time.time() - t0


def missing_types(pb, rows, label="", seed=17, validate=3, workers=1):
    """find the types missing from the probe rows (21 section 11.4).  The vertex states with a trace-certificate deficit
    are processed in order of decreasing current deficit; at each, Ebar(s) is decomposed (certified), the generalised
    probe of every summand class is run (in parallel), the classes with a new footprint are added, and the deficits of
    ALL vertices are updated at once from their spans; states whose deficit has become 0 are skipped.  At the end the
    trace certificate is recomputed from scratch."""
    PRB = importlib.import_module("21_probe")
    VB = Vbar(pb.P)
    for v in pb.verts:
        for pos in VB.groups(pb.st[v]):
            VB.table(len(pos))
    s0 = pb.st[pb.verts[0]]
    N0 = max(sum(mm) for L in VB.artin(s0).values() for mm in L)
    _G["pb"], _G["VB"], _G["N0"] = pb, VB, N0
    rnd = random.Random(seed)
    degree_check(pb, VB)
    if validate:
        vs = [r for r in rows if r["probe"] in {" ".join(map(str, pb.st[v])) for v in pb.verts}][:validate]
        for r in vs:
            t = tuple(a if a.startswith("W") else int(a) for a in r["probe"].split())
            res, fp, spans = vprobe_run(pb, VB, t, [{(0,) * len(t): 1}], [{(0,) * len(t): 1}], N0)
            surv = sorted((hh, a, mm) for (hh, a), (n0, mm) in res.items() if mm)
            hc = getattr(pb, "hcut", None)
            if hc is not None:
                surv = [x for x in surv if x[0] < hc]
            same = (fp == r["footprint"]) and [list(x) for x in surv] == [list(x) for x in r["surviving"]]
            _log("  validation: Vbar probe of %s reproduces footprint and survivors of the stored V probe: %s" % (
                r["probe"], same))
    res0, bad, over = trace_certificate(pb, rows, workers=1, canon=PRB.canon_class, label="%s (start)" % label)
    rank_of = {}
    cls_of = {}
    ch = getattr(pb, "cert_hmax", None)
    cvi = [vi for vi, v in enumerate(pb.verts) if ch is None or pb.h[v] <= ch]
    for vi in cvi:
        cls_of[vi] = PRB.canon_class(pb.st[pb.verts[vi]], pb.P.adj)
    reps = {}
    for vi in cvi:
        v = pb.verts[vi]
        reps.setdefault(PRB.canon_class(pb.st[v], pb.P.adj), pb.st[v])
    for c, srep in reps.items():
        rank_of[c] = res0[srep][0]
    sq, _ = found_squares(pb, rows)
    known = {r["footprint"] for r in rows}
    rows = list(rows)
    new_rows = []
    done = set()
    pool = None
    if workers > 1:
        import multiprocessing as mp
        pool = mp.get_context("fork").Pool(workers, maxtasksperchild=20)
    t0 = time.time()
    it = 0
    while True:
        dfc = defaultdict(int)
        for vi in cvi:
            d = rank_of[cls_of[vi]] - sq[vi]
            assert d >= 0, "found sum m^2 exceeds dim E_0/rad at vertex %d" % vi
            if d:
                dfc[cls_of[vi]] += d
        todo = [c for c in dfc if c not in done]
        if not todo:
            break
        c = max(todo, key=lambda c: (dfc[c], str(c)))
        done.add(c)
        t = reps[c]
        it += 1
        B = ebar_blocks(pb, VB, t, rnd)
        _log("  [%d] state %s (deficit %d at its vertices; %d deficit classes left): spanning elements %d, dim Ebar %d, rank tau %d, "
             "classes %s, decomposition complete %s %s  [%.0fs]" % (
                 it, " ".join(map(str, t)), dfc[c], len(todo), B["nb"], B["dimE"], B["rank_tau"],
                 [(cc["size"], cc["k"], cc["degs"]) for cc in B["classes"]], B["ok"], B["fails"] or "",
                 time.time() - t0))
        jobs = [(t, ci, cc["U"], cc["Cf"]) for ci, cc in enumerate(B["classes"])]
        outs = pool.map(_vp_work, jobs) if pool else [_vp_work(j) for j in jobs]
        for (t_, ci, res2, fp, spans, dt) in outs:
            cc = B["classes"][ci]
            hc = getattr(pb, "hcut", None)
            if hc is not None:
                res2 = {kk: vv for kk, vv in res2.items() if kk[0] < hc}
            if fp in known:
                continue
            known.add(fp)
            surv = sorted((hh, a, mm) for (hh, a), (n0, mm) in res2.items() if mm)
            offs = Counter(a - hh for (hh, a, mm) in surv for _ in range(mm))
            allo = Counter(a - hh for (hh, a), (n0, mm) in res2.items() for _ in range(n0))
            lin = len(offs) <= 1
            row = dict(probe=" ".join(map(str, t)), linear=lin, offsets=dict(offs), all_offsets=dict(allo),
                       surviving=surv, summands_in_brane=sum(n0 for (n0, mm) in res2.values()), footprint=fp,
                       spans=spans, block=dict(size=cc["size"], k=cc["k"], degs=cc["degs"]))
            rows.append(row)
            new_rows.append(row)
            for (vi, m, rk, S) in spans:
                sq[vi] += rk * rk
            _log("    NEW TYPE from block (mult %d at s, image dim %d in Vbar degrees %s): brane summands %d "
                 "(offsets a-h %s) -> minimal %s; offsets %s %s  [%.0fs]" % (
                     cc["size"], cc["k"], cc["degs"], row["summands_in_brane"], dict(allo), surv, dict(offs),
                     "LINEAR" if lin else "NOT LINEAR", dt))
    if pool:
        pool.close()
        pool.join()
    trace_certificate(pb, rows, workers=1, canon=PRB.canon_class, label="%s (final, from scratch)" % label)
    summary(rows, label + " (all types)")
    nl = [r for r in new_rows if not r["linear"]]
    _log("MISSING TYPES %s: %d states decomposed, %d new types found, %d of them non-linear; their summands in the brane "
         "%d, in the minimal model %d" % (label, it, len(new_rows), len(nl), sum(r["summands_in_brane"] for r in new_rows),
                                          sum(mm for r in new_rows for (_, _, mm) in r["surviving"])))
    return rows, new_rows


def summary(rows, label=""):
    """the minimal model from one row per footprint: types, summands, terms by h, linearity, Ext polynomials"""
    byfp = {}
    for r in rows:
        byfp.setdefault(r["footprint"], r)
    nl = sum(1 for r in byfp.values() if not r["linear"])
    tot = sum(mm for r in byfp.values() for (_, _, mm) in r["surviving"])
    totb = sum(r["summands_in_brane"] for r in byfp.values())
    byh = Counter()
    for r in byfp.values():
        for (hh, a, mm) in r["surviving"]:
            byh[hh] += mm
    hs = sorted(byh)
    seq = [byh[h] for h in range(hs[0], hs[-1] + 1)] if hs else []
    ext = Counter()
    for r in byfp.values():
        if r["surviving"]:
            h0 = min(x[0] for x in r["surviving"])
            ext[(h0, tuple((hh - h0, mm) for (hh, a, mm) in r["surviving"]))] += 1
    _log("SUMMARY %s: %d types (%d non-linear), brane summands %d, minimal model %d summands; by h from %s: %s; "
         "palindromic %s" % (label, len(byfp), nl, totb, tot, hs[0] if hs else None, seq, seq == seq[::-1]))
    _log("  Ext polynomials t^h0 [(h - h0, mult)] : count")
    for k, c in sorted(ext.items()):
        _log("     t^%d %s : %d" % (k[0], list(k[1]), c))
    return byfp
