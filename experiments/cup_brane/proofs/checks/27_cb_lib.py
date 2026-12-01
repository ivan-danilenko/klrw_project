"""
27 round 2 (after R27) -- library: Lusztig's canonical basis of  VV_0 = (f (x) V(omega) (x) V(omega*))_0  from the quantum
group alone.  No input from fronts 21, 23, 26, 29; no KLRW algebra.

Provenance.  Root data and the minuscule modules (`cartan`, `Minuscule`) follow R27_cb.py (the referee's code) closely;
the conventions (Lusztig, Introduction to quantum groups: (theta_i,theta_i) = 1/(1-v^-2), the form via the derivations
_i r, Delta(F_i) = F_i (x) K~_{-i} + 1 (x) F_i, Delta(E_i) = E_i (x) 1 + K~_i (x) E_i, f acting on itself by left
multiplication, K~ never acting on f, the monomial vector m_s of a state) are R27_cb.py's, which the referee tested
(Psi^2 = 1, Psi F = F Psi, Psi(m_s) = m_s).  Everything else is new:

 (1) B(infinity)_beta for every beta <= nu, EXACTLY, also when it contains non-monomial elements (R27_cb.py assumes all
     of B(infinity)_beta are divided-power monomials and stops otherwise).  Method: Lusztig's characterisation
     +-B = {x in _A f : xbar = x, (x,x) in 1 + v^-1 Z[[v^-1]]} together with almost orthonormality of B; level algorithm
     over the divided-power monomials (which are bar-invariant and span _A f): a monomial m with (m,m) in Z[[q]]
     (q = v^-1) is sum_b c_b b with c_b in Z (constants); c_b = [q^0](b, m); if [q^0](m,m) - sum_{b found} c_b^2 = 1, then
     m - sum c_b b is a new canonical basis element (sign + by Lusztig's positivity for symmetric Cartan data).
     Pairings are exact power series in q: (m_u, m_w) = q^{N_u+N_w} sum_sigma q^{-e(sigma)} / ((1-q^2)^n R_u(q^2) R_w(q^2)),
     sigma over colour-preserving bijections of the two words, e(sigma) = sum over inverted pairs of (alpha_x, alpha_y).
 (2) Everything else NUMERICALLY at points v = t of GF(p), p < 2^21 (so that float64 BLAS products of matrices of
     size <= 2048 are exact before reduction), and exact Laurent polynomials are recovered by interpolation with a
     window and checked at extra points:
     * L_i^beta(t): left multiplication by theta_i in B(infinity)-coordinates (from the form: Gram^-1 * pairings);
     * the monomial vector m_s of a state s (F's applied from left to right, iota = "tensor with the highest weight
       vector" at a red letter, divided powers on maximal runs), in the e-basis  e = b (x) v_a (x) v'_b,
       b in B(infinity);
     * the matrix of Psi in the e-basis:  A(t) = M(t) M(1/t)^{-1}, M = e-coordinates of the m_s of a set of states whose
       m_s form a basis (Psi(m_s) = m_s, and Psi is antilinear; at a point, "bar" = evaluation at 1/t, since the
       e-coordinates of m_s are Laurent polynomials with integer coefficients);
     * the canonical basis (Lusztig 27.3): b_k in e_k + sum_j v^-1 Z[v^-1] e_j with Psi(b_k) = b_k, by the triangular
       solve P - Pbar = sum_{lower} A Pbar, level by level in the key (ht beta, -ht(omega* - lambda'_b)); the right side
       is computed at the points and interpolated exactly, P = its negative-degree part.

    sage -python 27_cb_run.py CASE        (driver; this file is the library)
"""
import itertools
import math
import random
from collections import defaultdict
from functools import lru_cache

import numpy as np

PRIME = 2097143          # previous_prime(2^21); p^2 * 2048 < 2^53


# ----------------------------------------------------------------------------------------------------- root data
def cartan(t, n):
    C = [[0] * n for _ in range(n)]
    for i in range(n):
        C[i][i] = 2
    if t == "A":
        edges = [(i, i + 1) for i in range(n - 1)]
    elif t == "D":
        edges = [(i, i + 1) for i in range(n - 2)] + [(n - 3, n - 1)]
    else:
        raise ValueError(t)
    for a, b in edges:
        C[a][b] = C[b][a] = -1
    return C


def positive_roots(C):
    n = len(C)
    roots = [tuple(1 if j == i else 0 for j in range(n)) for i in range(n)]
    k = 0
    while k < len(roots):
        r = roots[k]
        for i in range(n):
            ip = sum(r[j] * C[j][i] for j in range(n))
            if ip == -1:
                nr = tuple(r[j] + (1 if j == i else 0) for j in range(n))
                if nr not in roots:
                    roots.append(nr)
        k += 1
    return roots


def kostant(roots, beta):
    @lru_cache(None)
    def rec(b, s):
        if all(x == 0 for x in b):
            return 1
        tot = 0
        for i in range(s, len(roots)):
            nb = tuple(b[j] - roots[i][j] for j in range(len(b)))
            if all(x >= 0 for x in nb):
                tot += rec(nb, i)
        return tot
    return rec(tuple(beta), 0)


class Minuscule:
    """V(omega_k) with its 0/1 weight basis (BFS from the highest weight).  lam[j] = weight in fundamental coordinates,
    d[j] = omega - lam[j] in root coordinates, Fm[j][i] / Em[j][i] = index of F_i v_j / E_i v_j or None.
    (as in R27_cb.py)"""

    def __init__(self, C, k):
        n = len(C)
        top = tuple(1 if i == k else 0 for i in range(n))
        self.lam, self.d = [top], [tuple([0] * n)]
        idx = {top: 0}
        q = [0]
        while q:
            j = q.pop(0)
            for i in range(n):
                if self.lam[j][i] == 1:
                    nl = tuple(self.lam[j][x] - C[i][x] for x in range(n))
                    if nl not in idx:
                        idx[nl] = len(self.lam)
                        self.lam.append(nl)
                        self.d.append(tuple(self.d[j][x] + (1 if x == i else 0) for x in range(n)))
                        q.append(idx[nl])
        self.idx = idx
        self.dim = len(self.lam)
        self.Fm = [[idx.get(tuple(self.lam[j][x] - C[i][x] for x in range(n))) if self.lam[j][i] == 1 else None
                    for i in range(n)] for j in range(self.dim)]
        self.Em = [[idx.get(tuple(self.lam[j][x] + C[i][x] for x in range(n))) if self.lam[j][i] == -1 else None
                    for i in range(n)] for j in range(self.dim)]
        self.low = max(range(self.dim), key=lambda j: sum(self.d[j]))
        self.k = k

    def path(self, j):
        """a word w (letters applied left to right) with F_w v_top = v_j"""
        n = len(self.lam[0])
        word = []
        cur = j
        while cur != 0:
            for i in range(n):
                prev = self.Em[cur][i]
                if prev is not None:
                    word.append(i)
                    cur = prev
                    break
        return word[::-1]


CASES = {"A1_w1": ("A", 1, 0), "A3_w2": ("A", 3, 1), "D4_w1": ("D", 4, 0), "A4_w2": ("A", 4, 1),
         "A5_w2": ("A", 5, 1), "A5_w3": ("A", 5, 2), "D5_w1": ("D", 5, 0), "D5_w5": ("D", 5, 4)}


class Case:
    def __init__(self, case):
        t, n, k = CASES[case]
        self.case, self.n, self.k = case, n, k
        self.C = cartan(t, n)
        self.V = Minuscule(self.C, k)
        lowlam = self.V.lam[self.V.low]
        ks = [i for i in range(n) if -lowlam[i] == 1]
        assert len(ks) == 1 and all(-lowlam[i] in (0, 1) for i in range(n))
        self.ks = ks[0]
        self.W = Minuscule(self.C, self.ks)
        self.nu = self.V.d[self.V.low]
        self.N = sum(self.nu)
        assert self.nu == self.W.d[self.W.low]
        self.roots = positive_roots(self.C)
        self.betas = sorted(itertools.product(*[range(x + 1) for x in self.nu]), key=lambda b: (sum(b), b))
        self.Pb = {b: kostant(self.roots, b) for b in self.betas}
        self.red_left, self.red_right = "W%d" % (k + 1), "W%d" % (self.ks + 1)

    def sub(self, a, b):
        return tuple(x - y for x, y in zip(a, b))

    def add(self, a, b):
        return tuple(x + y for x, y in zip(a, b))


# ----------------------------------------------------------------------------------------------------- words, pairings
def runs_of(w):
    out = []
    for x in w:
        if out and out[-1][0] == x:
            out[-1][1] += 1
        else:
            out.append([x, 1])
    return tuple((x, a) for x, a in out)


def words_of(beta):
    letters = [i for i, c in enumerate(beta) for _ in range(c)]
    return sorted(set(itertools.permutations(letters)))


class Content:
    """data for the words of one content beta: slots, colour-preserving bijection patterns, vectorised exponents"""

    def __init__(self, C, beta):
        self.beta = tuple(beta)
        self.n = sum(beta)
        self.slotcol = np.array([i for i, c in enumerate(beta) for _ in range(c)], dtype=np.int64)
        self.offs = np.cumsum([0] + list(beta))[:-1]
        perms = []
        for i, c in enumerate(beta):
            o = int(self.offs[i])
            perms.append([tuple(o + x for x in p) for p in itertools.permutations(range(c))])
        pats = []
        for combo in itertools.product(*perms):
            pats.append(tuple(x for blk in combo for x in blk))
        self.pats = np.array(pats, dtype=np.int64).reshape(len(pats), self.n)
        Cn = np.array(C, dtype=np.int64)
        self.Ccol = Cn[self.slotcol][:, self.slotcol] if self.n else np.zeros((0, 0), dtype=np.int64)

    def slots(self, w):
        """slot s = (colour i, occurrence k) -> position in w"""
        cnt = [0] * len(self.beta)
        pos = [0] * self.n
        for p, x in enumerate(w):
            pos[int(self.offs[x]) + cnt[x]] = p
            cnt[x] += 1
        return pos

    def exps(self, U, Wd, chunk=4000):
        """U, Wd: int arrays (npairs, n) of slot positions of the two words.  Returns (npairs, npat) array of
        e(sigma) for sigma: slot s of w -> slot pat[s] of u;  e = sum over pairs s, s' with pos_w(s) < pos_w(s') and
        pos_u(pat s) > pos_u(pat s') of (alpha_col(s), alpha_col(s'))."""
        U = np.asarray(U, dtype=np.int64)
        Wd = np.asarray(Wd, dtype=np.int64)
        npairs = U.shape[0]
        out = np.zeros((npairs, self.pats.shape[0]), dtype=np.int64)
        if self.n == 0:
            return out
        for s0 in range(0, npairs, chunk):
            u = U[s0:s0 + chunk]
            w = Wd[s0:s0 + chunk]
            PU = u[:, self.pats]                                       # (c, npat, n)
            ltw = (w[:, :, None] < w[:, None, :])                      # (c, n, n)
            gtu = (PU[:, :, :, None] > PU[:, :, None, :])              # (c, npat, n, n)
            inv = gtu & ltw[:, None, :, :]
            out[s0:s0 + chunk] = (inv * self.Ccol[None, None, :, :]).sum(axis=(2, 3))
        return out


# ----------------------------------------------------------------------------------------------------- exact series in q
HI = 2   # series are kept up to q^HI


class SeriesCtx:
    """power series in q = v^-1 with finitely many negative powers, truncated above q^HI; stored as dict deg -> int"""

    def __init__(self):
        self.invcache = {}

    def inv_den(self, n, runlens, order):
        """1 / ((1-q^2)^n * prod_{runs a} prod_{k=1}^a [k]_{q^2})  up to q^order (list of coefficients)"""
        key = (n, tuple(sorted(runlens)), order)
        if key in self.invcache:
            return self.invcache[key]
        den = [1]
        for _ in range(n):
            den = _pmul(den, [1, 0, -1])
        for a in runlens:
            for k in range(2, a + 1):
                den = _pmul(den, [1 if (j % 2 == 0) else 0 for j in range(2 * k - 1)])
        inv = [0] * (order + 1)
        inv[0] = 1
        for j in range(1, order + 1):
            s = 0
            for i in range(1, min(j, len(den) - 1) + 1):
                s += den[i] * inv[j - i]
            inv[j] = -s
        self.invcache[key] = inv
        return inv

    def pair(self, nb, Nu, Nw, runs_u, runs_w, exps):
        """series of (m_u, m_w) given the exponents e(sigma)"""
        num = defaultdict(int)
        for e in exps:
            num[Nu + Nw - int(e)] += 1
        lo = min(num)
        order = HI - lo
        if order < 0:
            return {}
        inv = self.inv_den(nb, [a for _, a in runs_u if a > 1] + [a for _, a in runs_w if a > 1], order)
        out = defaultdict(int)
        for d, c in num.items():
            for j in range(0, HI - d + 1):
                out[d + j] += c * inv[j]
        return {d: c for d, c in out.items() if c}


def _pmul(a, b):
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                out[i + j] += x * y
    return out


def sadd(a, b, cb=1):
    out = dict(a)
    for d, c in b.items():
        out[d] = out.get(d, 0) + cb * c
    return {d: c for d, c in out.items() if c}


# ----------------------------------------------------------------------------------------------------- B(infinity)
class BInf:
    """B(infinity)_beta for all beta <= nu, exactly, as integer combinations of divided-power monomials
    (monomial = word w with its maximal runs as divided powers: theta_w / prod [a]!)."""

    def __init__(self, case, log=print):
        self.cs = case
        self.C = case.C
        self.ser = SeriesCtx()
        self.B = {}           # beta -> list of dict word -> int
        self.lead = {}        # beta -> list of the extraction words (their monomials are a basis of f_beta)
        self.content = {}
        self.log = log
        self.stats = {}

    def cont(self, beta):
        beta = tuple(beta)
        if beta not in self.content:
            self.content[beta] = Content(self.C, beta)
        return self.content[beta]

    def pair_series_many(self, beta, pairs):
        """pairs: list of (u, w) words of content beta -> list of series"""
        ct = self.cont(beta)
        if not pairs:
            return []
        U = [ct.slots(u) for u, _ in pairs]
        Wd = [ct.slots(w) for _, w in pairs]
        E = ct.exps(U, Wd)
        out = []
        for (u, w), ex in zip(pairs, E):
            ru, rw = runs_of(u), runs_of(w)
            Nu = sum(a * (a - 1) // 2 for _, a in ru)
            Nw = sum(a * (a - 1) // 2 for _, a in rw)
            out.append(self.ser.pair(ct.n, Nu, Nw, ru, rw, ex))
        return out

    def compute(self, beta):
        beta = tuple(beta)
        need = self.cs.Pb[beta]
        if sum(beta) == 0:
            self.B[beta] = [{(): 1}]
            self.lead[beta] = [()]
            return
        lead = []
        words = words_of(beta)
        ct = self.cont(beta)
        S = [ct.slots(w) for w in words]
        E = ct.exps(S, S)
        norms = []
        for w, ex in zip(words, E):
            r = runs_of(w)
            Nw = sum(a * (a - 1) // 2 for _, a in r)
            norms.append(self.ser.pair(ct.n, Nw, Nw, r, r, ex))
        cand = [k for k, s in enumerate(norms) if s and min(s) >= 0]
        cand.sort(key=lambda k: (norms[k].get(0, 0), words[k]))
        B = []
        Bser_cache = {}
        tested = 0
        for k in cand:
            if len(B) == need:
                break
            tested += 1
            w = words[k]
            # pairings (b, m_w) for b in B: (b, m_w) = sum_u b[u] (m_u, m_w)
            pairs = []
            for b in B:
                for u in b:
                    pairs.append((u, w))
            sers = self.pair_series_many(beta, pairs)
            cs = []
            pos = 0
            for b in B:
                s = {}
                for u, cu in b.items():
                    s = sadd(s, sers[pos], cu)
                    pos += 1
                assert not s or min(s) >= 0, ("(b, m) has a negative q-power although (m,m) has none", beta, w)
                cs.append(s.get(0, 0))
            d = norms[k].get(0, 0) - sum(c * c for c in cs)
            if d < 0:
                raise RuntimeError("negative defect: B(infinity) not almost orthonormal? %s %s" % (beta, w))
            if d == 1:
                nb = {w: 1}
                for b, c in zip(B, cs):
                    if c:
                        for u, cu in b.items():
                            nb[u] = nb.get(u, 0) - c * cu
                nb = {u: c for u, c in nb.items() if c}
                B.append(nb)
                lead.append(w)
        if len(B) != need:
            raise RuntimeError("beta %s: level algorithm found %d of P(beta) = %d" % (beta, len(B), need))
        # verification: Gram in delta + q Z[[q]]
        G = self.gram(beta, B)
        for i in range(need):
            for j in range(need):
                s = G[i][j]
                low = {d: c for d, c in s.items() if d <= 0}
                if low != ({0: 1} if i == j else {}):
                    raise RuntimeError("Gram not in delta + qZ[[q]] at beta %s (%d,%d): %s" % (beta, i, j, low))
        self.B[beta] = B
        self.lead[beta] = lead
        self.stats[beta] = (need, tested, sum(1 for b in B if len(b) > 1))

    def gram(self, beta, B):
        pairs = []
        for b1 in B:
            for b2 in B:
                for u in b1:
                    for w in b2:
                        pairs.append((u, w))
        sers = self.pair_series_many(beta, pairs)
        G = []
        pos = 0
        for b1 in B:
            row = []
            for b2 in B:
                s = {}
                for u, c1 in b1.items():
                    for w, c2 in b2.items():
                        s = sadd(s, sers[pos], c1 * c2)
                        pos += 1
                row.append(s)
            G.append(row)
        return G

    def compute_all(self):
        for beta in self.cs.betas:
            if self.cs.Pb[beta] > 0:
                self.compute(beta)


# ----------------------------------------------------------------------------------------------------- arithmetic mod p
def inv_mod(x, p=PRIME):
    return pow(int(x) % p, p - 2, p)


def modinv_vec(x, p=PRIME):
    x = np.asarray(x, dtype=np.int64) % p
    out = np.ones_like(x)
    base = x.copy()
    e = p - 2
    while e:
        if e & 1:
            out = (out * base) % p
        base = (base * base) % p
        e >>= 1
    return out


def solve_mod(A, B, p=PRIME):
    """A (m x m), B (m x r) int64 mod p -> X with A X = B; raises if singular"""
    A = np.array(A, dtype=np.int64) % p
    B = np.array(B, dtype=np.int64) % p
    m = A.shape[0]
    M = np.concatenate([A, B], axis=1)
    for c in range(m):
        piv = None
        nz = np.nonzero(M[c:, c])[0]
        if len(nz) == 0:
            raise ZeroDivisionError("singular")
        piv = c + nz[0]
        if piv != c:
            M[[c, piv]] = M[[piv, c]]
        M[c] = (M[c] * inv_mod(M[c, c], p)) % p
        col = M[:, c].copy()
        col[c] = 0
        nzr = np.nonzero(col)[0]
        if len(nzr):
            M[nzr] = (M[nzr] - (col[nzr, None] * M[c][None, :]) % p) % p
    return M[:, m:]


def matmul_mod(A, B, p=PRIME):
    """exact for inner dimension <= 2048 (values < 2^21)"""
    A = np.asarray(A)
    B = np.asarray(B)
    k = A.shape[-1]
    if k <= 2048:
        return np.fmod(A.astype(np.float64) @ B.astype(np.float64), p).astype(np.int64)
    out = None
    for s in range(0, k, 2048):
        part = np.fmod(A[..., s:s + 2048].astype(np.float64) @ B[s:s + 2048].astype(np.float64), p).astype(np.int64)
        out = part if out is None else (out + part) % p
    return out


def choose_points(K, seed=12345, p=PRIME):
    rnd = random.Random(seed)
    pts = []
    while len(pts) < K:
        t = rnd.randrange(3, p - 3)
        ok = True
        for k in range(1, 12):          # [k](t) != 0, t^2 != 1
            if (pow(t, 2 * k, p) - 1) % p == 0:
                ok = False
        if ok and t not in pts and inv_mod(t, p) not in pts:
            pts.append(t)
    return pts


def qint_at(k, t, p=PRIME):
    """balanced [k] at v = t"""
    ti = inv_mod(t, p)
    num = (pow(t, k, p) - pow(ti, k, p)) % p
    den = (t - ti) % p
    return num * inv_mod(den, p) % p


def qfact_at(a, t, p=PRIME):
    r = 1
    for k in range(1, a + 1):
        r = r * qint_at(k, t, p) % p
    return r


def laurent_interp(vals, pts, W, p=PRIME):
    """vals: array (K, ...) of values of Laurent polynomials with exponents in [-W, W] at the points pts (K >= 2W+1).
    Returns coefficients (2W+1, ...) as symmetric integers (index d + W), and the number of failures at the extra
    points (entries inconsistent there)."""
    K = len(pts)
    D = 2 * W + 1
    assert K >= D
    vals = np.asarray(vals, dtype=np.int64)
    shp = vals.shape[1:]
    V = vals.reshape(K, -1)
    # f(t) t^W = poly of degree 2W
    tw = np.array([pow(int(t), W, p) for t in pts], dtype=np.int64)
    Y = (V * tw[:, None]) % p
    Vand = np.array([[pow(int(t), j, p) for j in range(D)] for t in pts[:D]], dtype=np.int64)
    Vinv = solve_mod(Vand, np.eye(D, dtype=np.int64), p)
    coef = matmul_mod(Vinv, Y[:D], p)
    bad = np.zeros(V.shape[1], dtype=bool)
    if K > D:
        Vx = np.array([[pow(int(t), j, p) for j in range(D)] for t in pts[D:]], dtype=np.int64)
        chk = matmul_mod(Vx, coef, p)
        bad = np.any(chk != Y[D:], axis=0)
    coef = np.where(coef > p // 2, coef - p, coef)
    return coef.reshape((D,) + shp), int(bad.sum())


# ----------------------------------------------------------------------------------------------------- numeric layer
class Numeric:
    """B(infinity)-coordinates at a set of points; the spaces f (stage 0), f(x)V (stage 1), f(x)V(x)V* (stage 2) by
    content gamma (total black content applied so far); the operators F_i; monomial vectors of states."""

    def __init__(self, cs, binf, points, p=PRIME, log=print):
        self.cs, self.bi, self.p, self.log = cs, binf, p, log
        self.pts = list(points)
        K = self.K = len(self.pts)
        self.tarr = np.array(self.pts, dtype=np.int64)
        self.tinv = modinv_vec(self.tarr, p)
        self.n = cs.n
        self.B = binf.B
        # powers t^e for e in [-EMAX, EMAX]
        self.EMAX = 200
        pw = np.ones((2 * self.EMAX + 1, K), dtype=np.int64)
        for e in range(1, self.EMAX + 1):
            pw[self.EMAX + e] = (pw[self.EMAX + e - 1] * self.tarr) % p
            pw[self.EMAX - e] = (pw[self.EMAX - e + 1] * self.tinv) % p
        self.pw = pw
        one = np.ones(K, dtype=np.int64)
        self.c = modinv_vec((one - pw[self.EMAX - 2]) % p, p)           # 1/(1 - t^-2)
        self.qf = {0: one.copy()}
        for a in range(1, 12):
            qa = np.array([qint_at(a, int(t), p) for t in self.pts], dtype=np.int64)
            self.qf[a] = (self.qf[a - 1] * qa) % p
        self.qfinv = {a: modinv_vec(v, p) for a, v in self.qf.items()}
        self._gram_and_L()

    def tpow(self, e):
        return self.pw[self.EMAX + e]

    def pair_vals(self, beta, pairs):
        """values at all points of (m_u, m_w) (u, w words; divided powers on maximal runs of u and of w), shape
        (len(pairs), K)"""
        if not pairs:
            return np.zeros((0, self.K), dtype=np.int64)
        ct = self.bi.cont(beta)
        U = [ct.slots(u) for u, _ in pairs]
        Wd = [ct.slots(w) for _, w in pairs]
        E = ct.exps(U, Wd)
        p = self.p
        out = np.zeros((len(pairs), self.K), dtype=np.int64)
        for j in range(E.shape[1]):
            out = (out + self.pw[self.EMAX + E[:, j]]) % p
        cn = np.ones(self.K, dtype=np.int64)
        for _ in range(ct.n):
            cn = cn * self.c % p
        out = out * cn[None, :] % p
        for idx, (u, w) in enumerate(pairs):
            f = None
            for _, a in runs_of(u) + runs_of(w):
                if a > 1:
                    f = self.qfinv[a] if f is None else f * self.qfinv[a] % p
            if f is not None:
                out[idx] = out[idx] * f % p
        return out

    def pair_raw_vals(self, beta, pairs, div_u=True):
        """(m_u, theta_w / [runs w]!) where w is an arbitrary word (not divided by the runs it forms with a prefix):
        pairs = (u, w, w_runs) with w_runs the run structure used for the normalisation of w"""
        ct = self.bi.cont(beta)
        U = [ct.slots(u) for u, _, _ in pairs]
        Wd = [ct.slots(w) for _, w, _ in pairs]
        E = ct.exps(U, Wd)
        p = self.p
        out = np.zeros((len(pairs), self.K), dtype=np.int64)
        for j in range(E.shape[1]):
            out = (out + self.pw[self.EMAX + E[:, j]]) % p
        cn = np.ones(self.K, dtype=np.int64)
        for _ in range(ct.n):
            cn = cn * self.c % p
        out = out * cn[None, :] % p
        for idx, (u, w, wr) in enumerate(pairs):
            f = None
            for _, a in (runs_of(u) if div_u else ()) + tuple(wr):
                if a > 1:
                    f = self.qfinv[a] if f is None else f * self.qfinv[a] % p
            if f is not None:
                out[idx] = out[idx] * f % p
        return out

    def _gram_and_L(self):
        cs, p, K = self.cs, self.p, self.K
        self.G, self.Ginv = {}, {}
        for beta in cs.betas:
            Bb = self.B.get(beta)
            if not Bb:
                continue
            m = len(Bb)
            if sum(beta) == 0:
                self.G[beta] = np.ones((1, 1, K), dtype=np.int64)
                self.Ginv[beta] = np.ones((1, 1, K), dtype=np.int64)
                continue
            pairs, where = [], []
            for i, b1 in enumerate(Bb):
                for j, b2 in enumerate(Bb):
                    if j < i:
                        continue
                    for u, c1 in b1.items():
                        for w, c2 in b2.items():
                            pairs.append((u, w))
                            where.append((i, j, c1 * c2))
            vals = self.pair_vals(beta, pairs)
            G = np.zeros((m, m, K), dtype=np.int64)
            for (i, j, cc), v in zip(where, vals):
                G[i, j] = (G[i, j] + cc * v) % p
            for i in range(m):
                for j in range(i):
                    G[i, j] = G[j, i]
            self.G[beta] = G
            Gi = np.zeros_like(G)
            for k in range(K):
                Gi[:, :, k] = solve_mod(G[:, :, k], np.eye(m, dtype=np.int64), p)
            self.Ginv[beta] = Gi
        # L_i^beta: coordinates of theta_i b_l in B(beta + alpha_i)
        self.L = {}
        for beta in cs.betas:
            Bb = self.B.get(beta)
            if not Bb:
                continue
            for i in range(self.n):
                tgt = tuple(beta[x] + (1 if x == i else 0) for x in range(self.n))
                if tgt not in self.B or not self.B[tgt]:
                    continue
                Bt = self.B[tgt]
                pairs, where = [], []
                for k, b1 in enumerate(Bt):
                    for l, b2 in enumerate(Bb):
                        for u, c1 in b1.items():
                            for w, c2 in b2.items():
                                pairs.append((u, (i,) + w, runs_of(w)))
                                where.append((k, l, c1 * c2))
                vals = self.pair_raw_vals(tgt, pairs)
                H = np.zeros((len(Bt), len(Bb), K), dtype=np.int64)
                for (k, l, cc), v in zip(where, vals):
                    H[k, l] = (H[k, l] + cc * v) % p
                Lm = np.zeros_like(H)
                Gi = self.Ginv[tgt]
                for kk in range(K):
                    Lm[:, :, kk] = matmul_mod(Gi[:, :, kk], H[:, :, kk], p)
                self.L[(i, beta)] = Lm

    def mono_coords(self, beta, words):
        """B(infinity)_beta-coordinates of the monomials theta_w^{(runs)}, shape (P, len(words), K)"""
        Bb = self.B[beta]
        pairs, where = [], []
        for k, b in enumerate(Bb):
            for wi, w in enumerate(words):
                for u, c in b.items():
                    pairs.append((u, w))
                    where.append((k, wi, c))
        vals = self.pair_vals(beta, pairs)
        H = np.zeros((len(Bb), len(words), self.K), dtype=np.int64)
        for (k, wi, c), v in zip(where, vals):
            H[k, wi] = (H[k, wi] + c * v) % self.p
        out = np.zeros_like(H)
        for kk in range(self.K):
            out[:, :, kk] = matmul_mod(self.Ginv[beta][:, :, kk], H[:, :, kk], self.p)
        return out


class Spaces:
    """block layout of the spaces (stage, gamma).  stage 0: f_gamma; stage 1: (+)_a f_{gamma-d_a} (x) v_a;
    stage 2: (+)_{a,b} f_{gamma-d_a-d_b} (x) v_a (x) v'_b"""

    def __init__(self, cs, Pb):
        self.cs, self.Pb = cs, Pb
        self.cache = {}

    def get(self, stage, gamma):
        key = (stage, tuple(gamma))
        if key in self.cache:
            return self.cache[key]
        cs = self.cs
        V, W = cs.V, cs.W
        blocks = []
        if stage == 0:
            if self.Pb.get(tuple(gamma), 0):
                blocks.append((None, None, tuple(gamma)))
        elif stage == 1:
            for a in range(V.dim):
                beta = cs.sub(gamma, V.d[a])
                if min(beta) >= 0 and self.Pb.get(beta, 0):
                    blocks.append((a, None, beta))
        else:
            for a in range(V.dim):
                for b in range(W.dim):
                    beta = tuple(g - x - y for g, x, y in zip(gamma, V.d[a], W.d[b]))
                    if min(beta) >= 0 and self.Pb.get(beta, 0):
                        blocks.append((a, b, beta))
        offs, pos, o = [], {}, 0
        for blk in blocks:
            offs.append(o)
            pos[(blk[0], blk[1])] = len(offs) - 1
            o += self.Pb[blk[2]]
        sp = {"blocks": blocks, "offs": offs, "pos": pos, "dim": o}
        self.cache[key] = sp
        return sp


class Engine:
    """monomial vectors of states at all points of a Numeric object"""

    def __init__(self, nm, spaces):
        self.nm, self.sp = nm, spaces
        self.cs = nm.cs
        self.ops = {}
        # flat L data: index of (i, beta) blocks
        self.Loff = {}
        tot = 0
        for key, Lm in nm.L.items():
            self.Loff[key] = tot
            tot += Lm.shape[0] * Lm.shape[1]
        self.Lflat = np.zeros((tot, nm.K), dtype=np.int64)
        for key, Lm in nm.L.items():
            o = self.Loff[key]
            self.Lflat[o:o + Lm.shape[0] * Lm.shape[1]] = Lm.reshape(-1, nm.K)

    def op_struct(self, stage, gamma, i):
        key = (stage, tuple(gamma), i)
        if key in self.ops:
            return self.ops[key]
        cs = self.cs
        V, W = cs.V, cs.W
        src = self.sp.get(stage, gamma)
        tg = tuple(g + (1 if x == i else 0) for x, g in enumerate(gamma))
        dst = self.sp.get(stage, tg)
        rows, cols, lidx, expo = [], [], [], []
        Pb = self.sp.Pb
        for bi_, (a, b, beta) in enumerate(src["blocks"]):
            o = src["offs"][bi_]
            P0 = Pb[beta]
            # f-term
            bt = tuple(x + (1 if y == i else 0) for y, x in enumerate(beta))
            if (i, beta) in self.Loff and (a, b) in dst["pos"]:
                tj = dst["pos"][(a, b)]
                assert dst["blocks"][tj][2] == bt
                to = dst["offs"][tj]
                P1 = Pb[bt]
                e = 0
                if stage >= 1:
                    e -= V.lam[a][i]
                if stage == 2:
                    e -= W.lam[b][i]
                rr, cc = np.meshgrid(np.arange(P1), np.arange(P0), indexing="ij")
                rows.append((to + rr).ravel())
                cols.append((o + cc).ravel())
                lidx.append(self.Loff[(i, beta)] + np.arange(P1 * P0))
                expo.append(np.full(P1 * P0, e))
            if stage >= 1:
                a2 = V.Fm[a][i]
                if a2 is not None and (a2, b) in dst["pos"]:
                    tj = dst["pos"][(a2, b)]
                    assert dst["blocks"][tj][2] == beta
                    to = dst["offs"][tj]
                    e = -W.lam[b][i] if stage == 2 else 0
                    rows.append(to + np.arange(P0))
                    cols.append(o + np.arange(P0))
                    lidx.append(np.full(P0, -1))
                    expo.append(np.full(P0, e))
            if stage == 2:
                b2 = W.Fm[b][i]
                if b2 is not None and (a, b2) in dst["pos"]:
                    tj = dst["pos"][(a, b2)]
                    assert dst["blocks"][tj][2] == beta
                    to = dst["offs"][tj]
                    rows.append(to + np.arange(P0))
                    cols.append(o + np.arange(P0))
                    lidx.append(np.full(P0, -1))
                    expo.append(np.full(P0, 0))
        st = {"rows": np.concatenate(rows) if rows else np.zeros(0, np.int64),
              "cols": np.concatenate(cols) if cols else np.zeros(0, np.int64),
              "lidx": np.concatenate(lidx) if lidx else np.zeros(0, np.int64),
              "expo": np.concatenate(expo) if expo else np.zeros(0, np.int64),
              "shape": (dst["dim"], src["dim"]), "dst": tg}
        self.ops[key] = st
        return st

    def iota_struct(self, stage, gamma):
        """stage 0 -> 1 (tensor v_omega) or 1 -> 2 (tensor v'_omega*): block embedding"""
        src = self.sp.get(stage, gamma)
        dst = self.sp.get(stage + 1, gamma)
        idx = np.zeros(src["dim"], dtype=np.int64)
        for bi_, (a, b, beta) in enumerate(src["blocks"]):
            key = (0, None) if stage == 0 else (a, 0)
            tj = dst["pos"][key]
            P0 = self.sp.Pb[beta]
            idx[src["offs"][bi_]:src["offs"][bi_] + P0] = dst["offs"][tj] + np.arange(P0)
        return idx, dst["dim"]

    def apply_op(self, st, X, k):
        """X: (src_dim, batch) int64 values at point k -> (dst_dim, batch)"""
        import scipy.sparse as sps
        p = self.nm.p
        if len(st["rows"]) == 0:
            return np.zeros((st["shape"][0], X.shape[1]), dtype=np.int64)
        lv = np.where(st["lidx"] >= 0, self.Lflat[np.maximum(st["lidx"], 0), k], 1)
        data = lv * self.nm.pw[self.nm.EMAX + st["expo"], k] % p
        Mx = sps.csr_matrix((data.astype(np.float64), (st["rows"], st["cols"])), shape=st["shape"])
        out = Mx @ X.astype(np.float64)
        return np.fmod(out, p).astype(np.int64)

    def evectors(self, states, k, perm):
        """monomial vectors of state strings in e-order at point index k"""
        parsed = [self.parse(s, self.cs) for s in states]
        return self.vectors(parsed, k)[perm]

    @staticmethod
    def parse(state, cs):
        toks = state.split()
        out = []
        for tk in toks:
            if tk.startswith("W"):
                out.append("R")
            else:
                out.append(int(tk) - 1)
        assert out.count("R") == 2
        return tuple(out)

    def vectors(self, states, k):
        """monomial vectors of the parsed states (tuples of letters 0..n-1 and 'R') at point index k, in the stage-2
        space of content nu (block layout of Spaces).  Returns array (dim, len(states)).  Uses a prefix trie; the
        division by [a]! of a run is applied when the run is closed."""
        p = self.nm.p
        cs = self.cs
        nst = len(states)
        out = np.zeros((self.sp.get(2, cs.nu)["dim"], nst), dtype=np.int64)
        # prefix trie, processed depth by depth, batching the prefixes by (stage, gamma, next token)
        L = max(len(s) for s in states)
        root = ()
        prefixes_by_depth = [list(dict.fromkeys(s[:d] for s in states if len(s) >= d)) for d in range(L + 1)]

        def closerun(vec, lastrun):
            if lastrun is not None and lastrun[1] > 1:
                return vec * self.nm.qfinv[lastrun[1]][k] % p
            return vec

        # store: dict prefix -> (stage, gamma, lastrun, vector)
        store = {root: (0, tuple([0] * cs.n), None, np.ones(1, dtype=np.int64))}
        for d in range(1, L + 1):
            groups = defaultdict(list)          # (stage, gamma, token, needs_close_info) -> list of prefixes
            for pre in prefixes_by_depth[d]:
                par = pre[:-1]
                tok = pre[-1]
                stage, gamma, lastrun, _ = store[par]
                groups[(stage, gamma, tok)].append(pre)
            newstore = {}
            for (stage, gamma, tok), pres in groups.items():
                cols = []
                for pre in pres:
                    par = pre[:-1]
                    st_, g_, lr, vec = store[par]
                    if tok == "R" or lr is None or lr[0] != tok:
                        vec = closerun(vec, lr)
                    cols.append(vec)
                X = np.stack(cols, axis=1)
                if tok == "R":
                    idx, ddim = self.iota_struct(stage, gamma)
                    Y = np.zeros((ddim, X.shape[1]), dtype=np.int64)
                    Y[idx] = X
                    nstage, ngamma = stage + 1, gamma
                else:
                    st = self.op_struct(stage, gamma, tok)
                    Y = self.apply_op(st, X, k)
                    nstage, ngamma = stage, st["dst"]
                for j, pre in enumerate(pres):
                    par = pre[:-1]
                    lr = store[par][2]
                    if tok == "R":
                        nlr = None
                    elif lr is not None and lr[0] == tok:
                        nlr = (tok, lr[1] + 1)
                    else:
                        nlr = (tok, 1)
                    newstore[pre] = (nstage, ngamma, nlr, Y[:, j])
            # keep only prefixes needed further, plus completed states
            store = newstore
            for si, s in enumerate(states):
                if len(s) == d:
                    stage, gamma, lr, vec = store[s]
                    assert stage == 2 and gamma == cs.nu, (s, stage, gamma)
                    out[:, si] = closerun(vec, lr)
        return out


# ----------------------------------------------------------------------------------------------------- loading results
class Loaded:
    """a stored canonical basis (27_data/cb_CASE.json.gz) with the machinery to expand vectors in it at new points"""

    def __init__(self, case, here, npts_W=12, extra=4, seed=4242, log=print):
        import gzip
        import json
        self.case = case
        with gzip.open("%s/27_data/cb_%s.json.gz" % (here, case), "rt") as f:
            d = json.load(f)
        self.d = d
        cs = self.cs = Case(case)
        bi = self.bi = BInf(cs)
        for key, Bb in d["binf"].items():
            beta = tuple(int(x) for x in key.split(",")) if key else tuple([0] * cs.n)
            bi.B[beta] = [{tuple(w): c for w, c in b} for b in Bb]
        if tuple([0] * cs.n) not in bi.B:
            bi.B[tuple([0] * cs.n)] = [{(): 1}]
        self.dim = d["dim"]
        self.Wp = d["W"]
        self.elab = [(e[0], e[1], tuple(e[2]), e[3]) for e in d["elabels"]]
        dim = self.dim
        self.Pc = np.zeros((dim, dim, self.Wp), dtype=np.int64)
        for i, j, cd in d["P_offdiag"]:
            for e, c in cd.items():
                self.Pc[i, j, -int(e) - 1] = c
        keyf = lambda e: (sum(e[2]), -sum(cs.W.d[e[1]]))
        keys = [keyf(e) for e in self.elab]
        self.levels = sorted(set(keys))
        self.lev_of = np.array([self.levels.index(k) for k in keys])
        # numeric machinery at fresh points
        self.Wx = npts_W
        K = 2 * npts_W + 1 + extra
        self.pts = choose_points(K, seed=seed)
        self.nm = Numeric(cs, bi, self.pts, log=log)
        self.sp = Spaces(cs, cs.Pb)
        self.eng = Engine(self.nm, self.sp)
        top = self.sp.get(2, cs.nu)
        assert top["dim"] == dim
        pos = {}
        for bidx, (a, b, beta) in enumerate(top["blocks"]):
            for j in range(cs.Pb[beta]):
                pos[(a, b, beta, j)] = top["offs"][bidx] + j
        self.perm = np.array([pos[e] for e in self.elab], dtype=np.int64)

    def P_at(self, k):
        t = self.pts[k]
        pw = np.array([inv_mod(pow(int(t), dd, PRIME)) for dd in range(1, self.Wp + 1)], dtype=np.int64)
        out = np.tensordot(self.Pc, pw, axes=([2], [0])) % PRIME
        out[np.arange(self.dim), np.arange(self.dim)] = 1
        return out

    def solve_P(self, Pk, X):
        Y = np.zeros_like(X)
        for li in range(len(self.levels)):
            J = np.nonzero(self.lev_of == li)[0]
            Cc = np.nonzero(self.lev_of < li)[0]
            if len(Cc):
                Y[J] = (X[J] - matmul_mod(Pk[np.ix_(J, Cc)], Y[Cc])) % PRIME
            else:
                Y[J] = X[J] % PRIME
        return Y

    def expand_states(self, states, combos=None):
        """B-coordinates (exact Laurent, dict index -> {exp: coeff}) of the monomial vectors of the given state
        strings, or of integer combinations of them (combos: list of list of (state, coeff)).  Returns (list of
        dicts, number of inconsistent interpolations, values at the points (K, dim, ncols))."""
        K = len(self.pts)
        if combos is None:
            combos = [[(s, 1)] for s in states]
        allst = list(dict.fromkeys(s for cb in combos for s, _ in cb))
        sidx = {s: i for i, s in enumerate(allst)}
        vals = np.zeros((K, self.dim, len(combos)), dtype=np.int64)
        for k in range(K):
            Vk = self.eng.evectors(allst, k, self.perm)
            X = np.zeros((self.dim, len(combos)), dtype=np.int64)
            for ci, cb in enumerate(combos):
                for s, c in cb:
                    X[:, ci] = (X[:, ci] + c * Vk[:, sidx[s]]) % PRIME
            vals[k] = self.solve_P(self.P_at(k), X)
        coef, bad = laurent_interp(vals, self.pts, self.Wx)
        out = []
        for ci in range(len(combos)):
            dct = {}
            nz = np.nonzero(np.any(coef[:, :, ci] != 0, axis=0))[0]
            for kk in nz:
                dct[int(kk)] = {int(e - self.Wx): int(coef[e, kk, ci]) for e in range(coef.shape[0])
                                if coef[e, kk, ci]}
            out.append(dct)
        return out, bad, vals

    def evals(self, combos):
        """e-coordinates at the points of integer combinations of states: (K, dim, ncols)"""
        K = len(self.pts)
        allst = list(dict.fromkeys(s for cb in combos for s, _ in cb))
        sidx = {s: i for i, s in enumerate(allst)}
        vals = np.zeros((K, self.dim, len(combos)), dtype=np.int64)
        for k in range(K):
            Vk = self.eng.evectors(allst, k, self.perm)
            for ci, cb in enumerate(combos):
                for s, c in cb:
                    vals[k, :, ci] = (vals[k, :, ci] + c * Vk[:, sidx[s]]) % PRIME
        return vals


# ----------------------------------------------------------------------------------------------------- Euler form on states
class StatePairing:
    """<m_s, m_t> for states s, t (words with two red letters): Lusztig's form of the diagram extended by the two red
    vertices, (R_L, alpha_j) = -<omega, alpha_j^v>, (R_R, alpha_j) = -<omega*, alpha_j^v>, reds without the factor
    1/(1-v^-2) and never inverted (they keep their order); black runs (maximal, not across reds) as divided powers.
    With q = 1/v this is the basis-theorem formula dim_q Hom(P'_s, P'_t) of the KLRW algebra; here it is only used as
    a bilinear form on words, evaluated at points."""

    def __init__(self, cs):
        self.cs = cs
        n = cs.n
        self.nb = cs.N
        beta = list(cs.nu)
        self.slotcol = [i for i, c in enumerate(beta) for _ in range(c)] + [n, n + 1]
        offs = list(np.cumsum([0] + beta)[:-1]) + [cs.N, cs.N + 1]
        self.offs = offs
        perms = []
        for i, c in enumerate(beta):
            o = int(offs[i])
            perms.append([tuple(o + x for x in pp) for pp in itertools.permutations(range(c))])
        pats = []
        for combo in itertools.product(*perms):
            pats.append(tuple(x for blk in combo for x in blk) + (cs.N, cs.N + 1))
        self.pats = np.array(pats, dtype=np.int64)
        Cx = np.zeros((n + 2, n + 2), dtype=np.int64)
        Cx[:n, :n] = np.array(cs.C)
        for j in range(n):
            Cx[n, j] = Cx[j, n] = -cs.V.lam[0][j]
            Cx[n + 1, j] = Cx[j, n + 1] = -cs.W.lam[0][j]
        sc = np.array(self.slotcol)
        self.Ccol = Cx[sc][:, sc]

    def slots(self, st):
        """st: parsed state (letters, 'R') -> slot positions"""
        n = self.cs.n
        cnt = [0] * (n + 2)
        pos = [0] * (self.nb + 2)
        reds = 0
        for p_, x in enumerate(st):
            if x == "R":
                col = n + reds
                reds += 1
                pos[self.offs[col]] = p_
            else:
                pos[int(self.offs[x]) + cnt[x]] = p_
                cnt[x] += 1
        return pos

    @staticmethod
    def runs(st):
        out = []
        prev = None
        for x in st:
            if x == "R":
                prev = None
                continue
            if prev is not None and out and out[-1][0] == x and prev == x:
                out[-1][1] += 1
            else:
                out.append([x, 1])
            prev = x
        return [a for _, a in out]

    def gram_at(self, states_a, states_b, nm_pw, EMAX, cpow_n, qfinv, p=PRIME, chunk=2000):
        """matrix (len a, len b) of <m_s, m_t> at ONE point: nm_pw = powers table column for that point (array
        index EMAX + e), cpow_n = c^N at the point, qfinv = dict a -> 1/[a]! at the point"""
        Sa = np.array([self.slots(s) for s in states_a], dtype=np.int64)
        Sb = np.array([self.slots(s) for s in states_b], dtype=np.int64)
        fa = np.array([_prod_mod([qfinv[a] for a in self.runs(s) if a > 1], p) for s in states_a], dtype=np.int64)
        fb = np.array([_prod_mod([qfinv[a] for a in self.runs(s) if a > 1], p) for s in states_b], dtype=np.int64)
        out = np.zeros((len(states_a), len(states_b)), dtype=np.int64)
        npat = self.pats.shape[0]
        ns = Sa.shape[1]
        # pairs (a, b): exponent e(sigma) with sigma: slot s of b -> slot pat[s] of a
        for i in range(len(states_a)):
            PU = Sa[i][self.pats]                                    # (npat, ns)
            gtu = (PU[:, :, None] > PU[:, None, :])                  # (npat, ns, ns)
            ltw = (Sb[:, :, None] < Sb[:, None, :])                  # (nb, ns, ns)
            # e[b, pat] = sum_{s,s'} ltw[b,s,s'] * gtu[pat,s,s'] * C[s,s']
            G1 = (gtu * self.Ccol[None]).reshape(npat, ns * ns).astype(np.float64)
            E = (ltw.reshape(len(states_b), ns * ns).astype(np.float64) @ G1.T).astype(np.int64)   # (nb, npat)
            val = nm_pw[EMAX + E].sum(axis=1) % p
            out[i] = val * cpow_n % p * fa[i] % p * fb % p
        return out


def _prod_mod(xs, p=PRIME):
    r = 1
    for x in xs:
        r = r * int(x) % p
    return r
