#!/usr/bin/env python3
"""
R29 (referee of front 29) -- own library.  Pure python3 + numpy.  Nothing is imported from fronts 26/27/29 except the
JSON data files (read only).  Written from the definitions in 26 §1.1 (Lemma 26.1), 27 §5.1 / 30 §1.3 (state vectors) and
Lusztig's conventions as restated in 30 §1.2-1.5.

(1) ROOT DATA.  Bourbaki labelling; D_n: chain 1-...-(n-1) and n-2 -- n (as 26_whole.cartan); E_n: 1-3-4-5-6(-7-8), 2-4.

(2) GRAM SERIES BY BRUTE FORCE (Lemma 26.1).  For states s, t (tuples; black colour c >= 1, red W_k = -k):
      G_st(q) = q^{N_s+N_t} sum_w q^{deg psi_w} / ((1-q^2)^n R_s(q^2) R_t(q^2)),
    w over all colour-preserving bijections (reds to reds in order), deg psi_w = sum over the pairs of strands whose order
    is inverted of d(x, y): -2 same black colour, +1 adjacent black colours, +1 red W_k / black k, else 0;
    N_s = sum over runs (maximal blocks of equal adjacent black letters; reds break runs) of k(k-1)/2,
    R_s(u) = prod_runs prod_{j<=k} (1-u^j)/(1-u).   Every bijection is enumerated explicitly (no DP, no C kernel).

(3) QUANTUM SIDE.  Minuscule modules V(omega_k) with the 0/1 weight basis; Lusztig's coproduct
      Delta(F_i) = F_i (x) K~_{-i} + 1 (x) F_i,  K~_{-i} v_mu = v^{-<alpha_i^vee, mu>} v_mu;
    the state vector of s in V(lam0) (x) V(omega) (x) V(omega*): start from the highest weight vector of V(lam0) (lam0 = 0:
    the trivial module, killed by every F_i), read s left to right, a black letter i applies F_i to everything built so far,
    a red letter tensors the highest weight vector on the right; a maximal run i^a applies F_i^a / [a]_v!.
    This is q_{lam0}(m_s) of 30 §§3-4 (the image of 27's m_s under y (x) w |-> y v_{lam0} (x) w).
    Laurent polynomials in v are dicts {exponent: int}.
"""
import gzip
import itertools
import json
import math
from collections import Counter, defaultdict

import numpy as np


# ------------------------------------------------------------------------------------------------------- root data
CASES = {"A3_w2": ("A", 3, 2, 2), "A4_w2": ("A", 4, 2, 3), "A5_w2": ("A", 5, 2, 4), "D4_w1": ("D", 4, 1, 1),
         "D5_w1": ("D", 5, 1, 1), "D6_w1": ("D", 6, 1, 1), "A5_w3": ("A", 5, 3, 3), "A6_w3": ("A", 6, 3, 4),
         "A7_w4": ("A", 7, 4, 4), "D5_w5": ("D", 5, 5, 4), "D6_w6": ("D", 6, 6, 6), "E6_w1": ("E", 6, 1, 6),
         "E7_w7": ("E", 7, 7, 7)}


def cartan(t, n):
    if t == "A":
        E = [(i, i + 1) for i in range(1, n)]
    elif t == "D":
        E = [(i, i + 1) for i in range(1, n - 1)] + [(n - 2, n)]
    elif t == "E":
        E = [(1, 3), (3, 4), (4, 5), (5, 6), (2, 4)] + [(6, 7)] * (n >= 7) + [(7, 8)] * (n >= 8)
    C = [[2 if i == j else 0 for j in range(n)] for i in range(n)]
    for a, b in E:
        C[a - 1][b - 1] = C[b - 1][a - 1] = -1
    return C


class Minuscule:
    """V(omega_k): weights omega_k - gamma (gamma in simple-root coordinates); F_i v_gamma = v_{gamma+alpha_i} iff
    <omega_k - gamma, alpha_i^vee> = 1.  k = 0: the trivial module."""

    def __init__(self, C, k):
        self.C, self.k, self.n = C, k, len(C)
        n = self.n
        g0 = tuple([0] * n)
        self.gammas = [g0]
        self.idx = {g0: 0}
        fr = [g0]
        while fr and k > 0:
            new = []
            for g in fr:
                for i in range(1, n + 1):
                    if self.pair(g, i) == 1:
                        ng = tuple(g[j] + (j == i - 1) for j in range(n))
                        if ng not in self.idx:
                            self.idx[ng] = len(self.gammas)
                            self.gammas.append(ng)
                            new.append(ng)
            fr = new
        # F[i][a] = b or None
        self.F = {i: [self.idx.get(tuple(g[j] + (j == i - 1) for j in range(n))) if self.pair(g, i) == 1 else None
                      for g in self.gammas] for i in range(1, n + 1)}
        self.h = {i: [self.pair(g, i) for g in self.gammas] for i in range(1, n + 1)}    # <wt, alpha_i^vee>

    def pair(self, g, i):
        return (1 if i == self.k else 0) - sum(g[j] * self.C[j][i - 1] for j in range(self.n))

    def lowest(self):
        return max(range(len(self.gammas)), key=lambda a: sum(self.gammas[a]))


class Case:
    def __init__(self, name):
        self.name = name
        t, n, k, ks = CASES[name]
        self.t, self.n, self.k, self.ks = t, n, k, ks
        self.C = cartan(t, n)
        self.V1, self.V2 = Minuscule(self.C, k), Minuscule(self.C, ks)
        top = self.V1.gammas[self.V1.lowest()]
        assert self.V2.gammas[self.V2.lowest()] == top, "k* not dual to k"
        self.nu = top                                       # omega + omega* in simple roots
        self.ncol = {c + 1: m for c, m in enumerate(top) if m}
        self.nblack = sum(top)
        self.reds = (-k, -ks)

    def d(self, a, b):
        if a < 0 and b < 0:
            return 0
        if a < 0 or b < 0:
            r, c = (a, b) if a < 0 else (b, a)
            return 1 if c == -r else 0
        if a == b:
            return -2
        return 1 if self.C[a - 1][b - 1] == -1 else 0

    def parse(self, text):
        return tuple(-int(x[1:]) if x[0] == "W" else int(x) for x in text.split())

    def fmt(self, s):
        return " ".join(("W%d" % -x) if x < 0 else str(x) for x in s)


def runs(s):
    out, i = [], 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i] and s[i] > 0:
            j += 1
        if s[i] > 0:
            out.append(j - i + 1)
        i = j + 1
    return out


def Nruns(s):
    return sum(k * (k - 1) // 2 for k in runs(s))


# ------------------------------------------------------------------------------------------------------- Gram series
class Gram:
    """brute-force G_st (Lemma 26.1).  Series are numpy int64 arrays indexed by exponent - OFF."""
    OFF = -64

    def __init__(self, case, maxdeg=12):
        self.case = case
        self.maxdeg = maxdeg                     # highest exponent kept
        cols = sorted(case.ncol)
        self.cols = cols
        perms = {c: np.array(list(itertools.permutations(range(case.ncol[c]))), dtype=np.int16) for c in cols}
        sizes = [len(perms[c]) for c in cols]
        B = int(np.prod(sizes))
        self.B = B
        grid = np.indices(sizes).reshape(len(cols), -1)            # (ncol, B)
        self.sel = {c: perms[c][grid[ci]] for ci, c in enumerate(cols)}   # (B, m_c): target index of the i-th strand
        self._ser = {}

    def _series_den(self, rs, rt):
        """coefficients of 1/((1-u)^n R_s(u) R_t(u)) in u, up to the needed length"""
        key = (tuple(sorted(rs)), tuple(sorted(rt)))
        key = min(key, key[::-1])
        if key not in self._ser:
            M = (self.maxdeg - self.OFF) // 2 + 2
            den = np.zeros(M, dtype=object)
            den[0] = 1

            def mul(a, f):
                out = np.zeros(M, dtype=object)
                for i, x in enumerate(f):
                    if x and i < M:
                        out[i:] += x * a[:M - i]
                return out
            for _ in range(self.case.nblack):
                den = mul(den, [1, -1])
            for k in list(rs) + list(rt):
                for j in range(1, k + 1):
                    den = mul(den, [1] * j)            # (1-u^j)/(1-u) = 1 + u + ... + u^{j-1}
            inv = [0] * M
            inv[0] = 1
            for m in range(1, M):
                inv[m] = -sum(int(den[j]) * inv[m - j] for j in range(1, m + 1))
            self._ser[key] = np.array(inv, dtype=object)
        return self._ser[key]

    def counts(self, s, t):
        """dict exponent -> number of bijections w: s -> t with deg psi_w + N_s + N_t = exponent"""
        case = self.case
        L = len(s)
        assert len(t) == L
        TP = np.empty((self.B, L), dtype=np.int16)
        for c in self.cols:
            sp = [p for p, x in enumerate(s) if x == c]
            tp = np.array([p for p, x in enumerate(t) if x == c], dtype=np.int16)
            assert len(sp) == len(tp) == case.ncol[c], (s, t, c)
            TP[:, sp] = tp[self.sel[c]]
        rs = [p for p, x in enumerate(s) if x < 0]
        rt = [p for p, x in enumerate(t) if x < 0]
        assert [s[p] for p in rs] == [t[p] for p in rt]
        TP[:, rs] = np.array(rt, dtype=np.int16)
        A, Bi, D = [], [], []
        for a in range(L):
            for b in range(a + 1, L):
                dd = case.d(s[a], s[b])
                if dd:
                    A.append(a)
                    Bi.append(b)
                    D.append(dd)
        inv = TP[:, A] > TP[:, Bi]
        deg = inv.astype(np.int16) @ np.array(D, dtype=np.int16)
        e = deg.astype(np.int64) + Nruns(s) + Nruns(t)
        return Counter(e.tolist())

    def series(self, s, t):
        """G_st as (array over exponents OFF..maxdeg) -- exact for every exponent <= maxdeg"""
        cnt = self.counts(s, t)
        assert min(cnt) >= self.OFF + 2
        S = self._series_den(runs(s), runs(t))
        out = np.zeros(self.maxdeg - self.OFF + 1, dtype=object)
        for e, m in cnt.items():
            for j, sj in enumerate(S):
                ee = e + 2 * j
                if ee > self.maxdeg:
                    break
                out[ee - self.OFF] += m * sj
        return out


def lau_mul_series(rho, ser, off, maxdeg):
    """rho = {shift: coeff} (Laurent in q), ser = series array with offset off; returns rho * ser truncated at maxdeg"""
    out = np.zeros_like(ser)
    n = len(ser)
    for k, c in rho.items():
        if k >= 0:
            out[k:] += c * ser[:n - k]
        else:
            out[:n + k] += c * ser[-k:]
    return out


def class_pair(G, x, y):
    """<x, y> for classes x, y = {state: {shift: coeff}} (palindromic coefficients), exact for exponents <= maxdeg - 2K
    (K = largest |shift| in y); returned with the window that is exact"""
    Kx = max(abs(k) for r in x.values() for k in r)
    Ky = max(abs(k) for r in y.values() for k in r)
    tot = np.zeros(G.maxdeg - G.OFF + 1, dtype=object)
    for s, rs in x.items():
        for t, rt in y.items():
            ser = G.series(s, t)
            ser = lau_mul_series(rs, ser, G.OFF, G.maxdeg)
            ser = lau_mul_series(rt, ser, G.OFF, G.maxdeg)
            tot += ser
    hi = G.maxdeg - Kx - Ky                   # shifting up by k > 0 loses the top k exponents
    return tot, hi


def load_family(case, path):
    d = json.load(gzip.open(path, "rt")) if path.endswith(".gz") else json.load(open(path))
    fam, kind = [], []
    for s in d["whole"]:
        fam.append({case.parse(s): {0: 1}})
        kind.append("whole")
    for e in d["new"]:
        fam.append({case.parse(s): {0: int(c)} for s, c in e["combination"]})
        kind.append("compl")
    for e in d.get("new_laurent", []):
        fam.append({case.parse(s): {int(k): int(v) for k, v in p.items() if int(v)} for s, p in e["combination"]})
        kind.append("laurent")
    return fam, kind


# ------------------------------------------------------------------------------------------------------- Laurent in v
def padd(a, b, c=1):
    out = dict(a)
    for k, x in b.items():
        out[k] = out.get(k, 0) + c * x
        if out[k] == 0:
            del out[k]
    return out


def pmul(a, b):
    out = {}
    for i, x in a.items():
        for j, y in b.items():
            out[i + j] = out.get(i + j, 0) + x * y
    return {k: v for k, v in out.items() if v}


def pshift(a, k):
    return {e + k: c for e, c in a.items()}


def qint(m):
    """[m]_v = (v^m - v^-m)/(v - v^-1)"""
    return {m - 1 - 2 * j: 1 for j in range(m)}


def qfact(a):
    out = {0: 1}
    for m in range(1, a + 1):
        out = pmul(out, qint(m))
    return out


def pdiv_exact(a, b):
    """exact division of Laurent polynomials a / b (b non-zero), asserting no remainder"""
    if not a:
        return {}
    a = dict(a)
    bt = max(b)
    bc = b[bt]
    kmin = min(a) - min(b)
    out = {}
    while a:
        at = max(a)
        c, r = divmod(a[at], bc)
        assert r == 0, "inexact division"
        k = at - bt
        assert k >= kmin, "inexact division"
        out[k] = c
        for e, x in b.items():
            a[e + k] = a.get(e + k, 0) - c * x
            if a[e + k] == 0:
                del a[e + k]
        assert not a or max(a) < at
    return out


class Quantum:
    """state vectors in V(lam0) (x) V(omega) (x) V(omega*); basis tuples of indices; coefficients Laurent in v"""

    def __init__(self, case, k0):
        """k0: an int (one left red W_{k0}; 0 = trivial module) or a tuple of ints (several left reds, left to right)"""
        self.case = case
        self.k0s = tuple(k0) if isinstance(k0, (tuple, list)) else (k0,)
        self.V0s = [Minuscule(case.C, k) for k in self.k0s]
        self.V0 = self.V0s[0]
        self._memo = {}

    def apply_F(self, vec, i, facs):
        out = defaultdict(dict)
        for basis, coef in vec.items():
            # weight pairings of the factors to the right
            hs = [facs[j].h[i][basis[j]] for j in range(len(basis))]
            suffix = 0
            for j in range(len(basis) - 1, -1, -1):
                tgt = facs[j].F[i][basis[j]]
                if tgt is not None:
                    nb = basis[:j] + (tgt,) + basis[j + 1:]
                    out[nb] = padd(out[nb], pshift(coef, -suffix))
                suffix += hs[j]
        return {b: c for b, c in out.items() if c}

    def state_vector(self, s):
        if s in self._memo:
            return self._memo[s]
        case = self.case
        vec = {tuple(0 for _ in self.V0s): {0: 1}}
        facs = list(self.V0s)
        rj = 0
        p = 0
        while p < len(s):
            x = s[p]
            if x < 0:
                m = case.V1 if rj == 0 else case.V2
                rj += 1
                facs = facs + [m]
                vec = {b + (0,): c for b, c in vec.items()}
                p += 1
                continue
            a = 1
            while p + a < len(s) and s[p + a] == x:
                a += 1
            for _ in range(a):
                vec = self.apply_F(vec, x, facs)
                if not vec:
                    break
            if a > 1 and vec:
                f = qfact(a)
                vec = {b: pdiv_exact(c, f) for b, c in vec.items()}
            p += a
            if not vec:
                break
        self._memo[s] = vec
        return vec

    def class_vector(self, x):
        """x = {state: {shift_q: coeff}}; q = v^-1, so q^k = v^-k"""
        out = {}
        for s, rho in x.items():
            sv = self.state_vector(s)
            if not sv:
                continue
            r = {-k: c for k, c in rho.items()}
            for b, c in sv.items():
                out[b] = padd(out.get(b, {}), pmul(c, r))
                if not out[b]:
                    del out[b]
        return out

    def target_basis(self):
        """pure tensors of the weight of every state vector (sum of the gammas = nu)"""
        mods = list(self.V0s) + [self.case.V1, self.case.V2]
        nu = self.case.nu
        out = []
        def rec(j, acc, idx):
            if j == len(mods):
                if tuple(acc) == tuple(nu):
                    out.append(tuple(idx))
                return
            for a, g in enumerate(mods[j].gammas):
                na = [acc[i] + g[i] for i in range(len(nu))]
                if all(na[i] <= nu[i] for i in range(len(nu))):
                    rec(j + 1, na, idx + [a])
        rec(0, [0] * len(nu), [])
        return out


def cb_check(vec):
    """vec in pure tensors with Laurent coefficients in v.  Returns (status, lead):
       'zero'; 'cb' if every coefficient lies in Z[v^-1], exactly one has constant term, equal to 1 (lead = that tensor);
       otherwise a failure string.  Also reports whether all coefficients are >= 0 ('cb+')."""
    if not vec:
        return "zero", None
    lead = []
    pos = True
    for b, c in vec.items():
        if max(c) > 0:
            return "fail:positive v-power", b
        if 0 in c:
            lead.append((b, c[0]))
        if min(c.values()) < 0:
            pos = False
    if len(lead) != 1:
        return "fail:%d constant terms" % len(lead), lead[:3]
    if lead[0][1] != 1:
        return "fail:constant %d" % lead[0][1], lead[0][0]
    return ("cb+" if pos else "cb-"), lead[0][0]
