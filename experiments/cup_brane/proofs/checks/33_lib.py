#!/usr/bin/env python3
"""
33 -- library: good Lyndon words, cuspidal characters and the root-power unit test for Conjecture 29.A.
Pure python3, no project imports (independent of 26/27/29 code).  Read-only use of nothing.

Conventions.
  * Cartan data: Bourbaki labels 1..n, as R29_lib.cartan (A: chain; D: chain 1-..-(n-1) and n attached to n-2;
    E: 1-3-4-5-6(-7-8), 2 attached to 4).  Pairing (alpha_i, alpha_j) = C[i][j].
  * A word is a tuple of letters 1..n; an alphabet order is a tuple listing the letters from smallest to largest.
  * Good Lyndon words l(beta): Leclerc math/0209133v3, Prop. in 4.5 ("LyndCover"):
        l(beta) = max{ l(b1) l(b2) : b1 + b2 = beta, l(b1) < l(b2) }.
  * Quantum shuffle: Leclerc (1.4):  wa (sh) xb = (w (sh) xb) a + q^{-(|wa|,|b|)} (wa (sh) x) b.
  * r_l = r_{l1} (sh) r_{l2} - q^{(|l1|,|l2|)} r_{l2} (sh) r_{l1}, l = l1 l2 the co-standard factorisation
    (l1 the longest proper Lyndon left factor); Leclerc 4.2 and 5.5.2:  kappa_l E*_l = r_l / (q - q^-1)^{ht-1}
    for simply-laced types ((E_l,E_l) = (1-q^2)^{ht-1}, N = 1-ht), and E*_l = b*_l = ch L_beta (KR Lemma 6.4), with
    kappa_l = the coefficient of l in E*_l.  We work with the normalised E*'s:
        Z = E*_{l1} (sh) E*_{l2} - q^{(.,.)} E*_{l2} (sh) E*_{l1},  Y = kappa_{l1} kappa_{l2} Z / (q - q^-1),
        kappa_l^2 = Y[l],  E*_l = Y / kappa_l.
    Every result is checked: exact divisions, kappa_l^2 a square, coefficients palindromic and >= 0, max word = l.
  Laurent polynomials: dict exponent -> int.
"""
import itertools
from functools import lru_cache
from collections import defaultdict
from math import factorial


# ----------------------------------------------------------------------------------------------------- root data
def cartan(t, n):
    if t == "A":
        E = [(i, i + 1) for i in range(1, n)]
    elif t == "D":
        E = [(i, i + 1) for i in range(1, n - 1)] + [(n - 2, n)]
    elif t == "E":
        E = [(1, 3), (3, 4), (4, 5), (5, 6), (2, 4)] + [(6, 7)] * (n >= 7) + [(7, 8)] * (n >= 8)
    else:
        raise ValueError(t)
    C = [[2 if i == j else 0 for j in range(n + 1)] for i in range(n + 1)]   # 1-based, row/col 0 unused
    for a, b in E:
        C[a][b] = C[b][a] = -1
    return C


def positive_roots(C):
    n = len(C) - 1
    simple = [tuple(1 if j == i else 0 for j in range(n)) for i in range(n)]
    roots = set(simple)
    fr = list(simple)
    while fr:
        new = []
        for r in fr:
            for i in range(1, n + 1):
                p = sum(r[j - 1] * C[j][i] for j in range(1, n + 1))
                if p == -1:
                    nr = tuple(r[j] + (1 if j == i - 1 else 0) for j in range(n))
                    if nr not in roots:
                        roots.add(nr)
                        new.append(nr)
        fr = new
    return sorted(roots, key=lambda r: (sum(r), r))


def content(w, n):
    c = [0] * n
    for x in w:
        c[x - 1] += 1
    return tuple(c)


# ----------------------------------------------------------------------------------------------------- Laurent polys
def padd(a, b, s=1):
    out = dict(a)
    for e, c in b.items():
        out[e] = out.get(e, 0) + s * c
    return {e: c for e, c in out.items() if c}


def pmul(a, b):
    out = defaultdict(int)
    for e1, c1 in a.items():
        for e2, c2 in b.items():
            out[e1 + e2] += c1 * c2
    return {e: c for e, c in out.items() if c}


def pshift(a, k):
    return {e + k: c for e, c in a.items()}


def pdiv(a, b):
    """exact division of Laurent polynomials; raises if not exact"""
    a = {e: c for e, c in a.items() if c}
    if not a:
        return {}
    bl, bh = min(b), max(b)
    lead = b[bh]
    q = {}
    while a:
        ah, al = max(a), min(a)
        if ah - bh < al - bl:
            raise ArithmeticError("inexact division (degrees)")
        c = a[ah]
        if c % lead:
            raise ArithmeticError("inexact division (coefficient)")
        k = ah - bh
        qc = c // lead
        q[k] = qc
        for e, cb in b.items():
            a[e + k] = a.get(e + k, 0) - qc * cb
            if a[e + k] == 0:
                del a[e + k]
    return q


def psqrt(a):
    """square root of a Laurent polynomial with positive leading coefficient, if it is a square"""
    hi = max(a)
    if hi % 2 or (min(a) % 2):
        raise ArithmeticError("not a square (degrees)")
    lead = a[hi]
    r = int(round(lead ** 0.5))
    if r * r != lead:
        raise ArithmeticError("not a square (lead)")
    # Newton-free: guess palindromic s from top coefficients
    s = {hi // 2: r}
    rem = padd(a, pmul(s, s), -1)
    k = hi // 2 - 1
    lo = min(a) // 2
    while k >= lo:
        top = hi // 2 + k                      # coefficient of q^{hi/2 + k} in rem determines s_k
        c = rem.get(top, 0)
        if c % (2 * r):
            raise ArithmeticError("not a square")
        sk = c // (2 * r)
        if sk:
            s[k] = sk
            rem = padd(a, pmul(s, s), -1)
        k -= 1
    if rem:
        raise ArithmeticError("not a square (remainder)")
    return s


def is_palindromic(a):
    return all(a.get(-e, 0) == c for e, c in a.items())


def at1(a):
    return sum(a.values())


# ----------------------------------------------------------------------------------------------------- words
class Alphabet:
    def __init__(self, order):
        self.order = tuple(order)
        self.rank = {x: i for i, x in enumerate(order)}

    def key(self, w):
        return tuple(self.rank[x] for x in w)

    def lt(self, u, v):
        return self.key(u) < self.key(v)

    def is_lyndon(self, w):
        k = self.key(w)
        return len(w) > 0 and all(k < k[j:] for j in range(1, len(w)))

    def costandard(self, l):
        """l = l1 l2 with l1 the longest proper Lyndon left factor"""
        for j in range(len(l) - 1, 0, -1):
            if self.is_lyndon(l[:j]):
                assert self.is_lyndon(l[j:]), ("co-standard right factor not Lyndon", l, j)
                return l[:j], l[j:]
        raise ValueError(l)

    def canonical_factorisation(self, w):
        """Chen-Fox-Lyndon factorisation w = l_1 ... l_k, l_1 >= ... >= l_k Lyndon (Duval)"""
        k = self.key(w)
        out = []
        i, n = 0, len(w)
        while i < n:
            j, kk = i + 1, i
            while j < n and k[kk] <= k[j]:
                kk = i if k[kk] < k[j] else kk + 1
                j += 1
            while i <= kk:
                out.append(w[i:i + j - kk])
                i += j - kk
        return out


def runs(w):
    out = []
    for x in w:
        if out and out[-1][0] == x:
            out[-1][1] += 1
        else:
            out.append([x, 1])
    return [(x, a) for x, a in out]


def letterwise(w, m):
    return tuple(x for x in w for _ in range(m))


def fact_runs(w):
    p = 1
    for _, a in runs(w):
        p *= factorial(a)
    return p


def qint(k):
    return {k - 1 - 2 * j: 1 for j in range(k)}


def qfact(k):
    out = {0: 1}
    for j in range(2, k + 1):
        out = pmul(out, qint(j))
    return out


def qfact_runs(w):
    out = {0: 1}
    for _, a in runs(w):
        out = pmul(out, qfact(a))
    return out


# ----------------------------------------------------------------------------------------------------- root system + order
class System:
    def __init__(self, t, n, order):
        self.t, self.n = t, n
        self.C = cartan(t, n)
        self.roots = positive_roots(self.C)
        self.A = Alphabet(order)
        self.lyn = {}
        for r in self.roots:
            if sum(r) == 1:
                self.lyn[r] = (r.index(1) + 1,)
                continue
            best = None
            for b1 in self.roots:
                b2 = tuple(r[j] - b1[j] for j in range(n))
                if b2 in self.lyn and b1 in self.lyn and self.A.lt(self.lyn[b1], self.lyn[b2]):
                    w = self.lyn[b1] + self.lyn[b2]
                    if best is None or self.A.lt(best, w):
                        best = w
            self.lyn[r] = best
        self.root_of = {w: r for r, w in self.lyn.items()}
        self.cusp = {}          # root -> dict word -> Laurent poly  (= ch L_beta = b*_{l(beta)})
        self.kappa = {}

    def pair(self, u, v):
        """(|u|, |v|) for words"""
        return sum(self.C[x][y] for x in u for y in v)

    # quantum shuffle (Leclerc (1.4)), with a per-instance memo on word pairs
    def shuffle_words(self, u, v):
        memo = self.__dict__.setdefault("_shmemo", {})
        key = (u, v)
        if key in memo:
            return memo[key]
        res = self._shuffle_words(u, v)
        memo[key] = res
        return res

    def _shuffle_words(self, u, v):
        if not u:
            return ((v, ((0, 1),)),)
        if not v:
            return ((u, ((0, 1),)),)
        a, b = u[-1], v[-1]
        out = defaultdict(lambda: defaultdict(int))
        for w, pol in self.shuffle_words(u[:-1], v):
            for e, c in pol:
                out[w + (a,)][e] += c
        s = -self.pair(u, (b,))
        for w, pol in self.shuffle_words(u, v[:-1]):
            for e, c in pol:
                out[w + (b,)][e + s] += c
        return tuple((w, tuple((e, c) for e, c in p.items() if c)) for w, p in out.items())

    def shuffle(self, X, Y):
        out = defaultdict(lambda: defaultdict(int))
        for u, pu in X.items():
            for v, pv in Y.items():
                puv = pmul(pu, pv)
                for w, pol in self.shuffle_words(u, v):
                    for e, c in pol:
                        for e2, c2 in puv.items():
                            out[w][e + e2] += c * c2
        return {w: {e: c for e, c in p.items() if c} for w, p in out.items() if any(p.values())}

    def compute_cuspidal(self, r):
        if r in self.cusp:
            return self.cusp[r]
        l = self.lyn[r]
        if len(l) == 1:
            self.cusp[r] = {l: {0: 1}}
            self.kappa[r] = {0: 1}
            return self.cusp[r]
        l1, l2 = self.A.costandard(l)
        r1, r2 = self.root_of[l1], self.root_of[l2]
        E1, E2 = self.compute_cuspidal(r1), self.compute_cuspidal(r2)
        k12 = pmul(self.kappa[r1], self.kappa[r2])
        S12 = self.shuffle(E1, E2)
        S21 = self.shuffle(E2, E1)
        p = self.pair(l1, l2)
        Z = dict(S12)
        for w, pol in S21.items():
            Z[w] = padd(Z.get(w, {}), pshift(pol, p), -1)
        Z = {w: pol for w, pol in Z.items() if pol}
        den = {1: 1, -1: -1}                     # q - q^-1
        Y = {w: pdiv(pmul(k12, pol), den) for w, pol in Z.items()}
        Y = {w: pol for w, pol in Y.items() if pol}
        kap2 = Y[l]
        kap = psqrt(kap2)
        if at1(kap) < 0:
            kap = {e: -c for e, c in kap.items()}
        E = {w: pdiv(pol, kap) for w, pol in Y.items()}
        # checks
        for w, pol in E.items():
            assert is_palindromic(pol), ("not palindromic", l, w, pol)
            assert all(c > 0 for c in pol.values()), ("negative coefficient", l, w, pol)
        mx = max(E, key=self.A.key)
        assert mx == l, ("max word is not l", l, mx)
        assert all(content(w, self.n) == r for w in E)
        self.cusp[r] = E
        self.kappa[r] = kap
        return E

    def compute_all(self, roots=None):
        for r in (roots or self.roots):
            self.compute_cuspidal(r)


# ----------------------------------------------------------------------------------------------------- tests on one root
def extremal_right(ch, w):
    """w extremal from the right for the module with character ch (dict word -> poly): for each run k (from the right),
    no word of ch ends with x_k^{a_k+1} x_{k+1}^{a_{k+1}} ... ; and dim e(w) = prod a_k!.  Returns (ok, reason)."""
    R = runs(w)
    for k in range(len(R)):
        x, a = R[k]
        suf = tuple(y for y, b in R[k + 1:] for _ in range(b))
        bad = (x,) * (a + 1) + suf
        for u in ch:
            if len(u) >= len(bad) and u[len(u) - len(bad):] == bad:
                return False, ("ends with", bad, u)
    if at1(ch.get(w, {})) != fact_runs(w):
        return False, ("dim e(w)", at1(ch.get(w, {})), fact_runs(w))
    return True, None


def extremal_left(ch, w):
    R = runs(w)
    for k in range(len(R)):
        x, a = R[k]
        pre = tuple(y for y, b in R[:k] for _ in range(b))
        bad = pre + (x,) * (a + 1)
        for u in ch:
            if u[:len(bad)] == bad:
                return False, ("starts with", bad, u)
    if at1(ch.get(w, {})) != fact_runs(w):
        return False, ("dim e(w)", at1(ch.get(w, {})), fact_runs(w))
    return True, None


def word_power_count(ch, v, m):
    """ungraded dim e(v) (L^{circ m}) for the module L with character ch: number of ordered m-tuples of position sets
    partitioning the positions of v, the subwords being words of L, weighted by the product of their multiplicities
    (KR Cor. 4.? (CChSh) at q = 1).  DP over positions with a trie of the words of L."""
    mult = {u: at1(p) for u, p in ch.items()}
    # trie: node = prefix tuple; children via dict
    prefixes = set()
    for u in mult:
        for j in range(len(u) + 1):
            prefixes.add(u[:j])
    h = len(next(iter(mult)))
    states = {tuple(() for _ in range(m)): 1}
    for x in v:
        new = defaultdict(int)
        for st, c in states.items():
            for j in range(m):
                p = st[j] + (x,)
                if len(p) <= h and p in prefixes:
                    nst = st[:j] + (p,) + st[j + 1:]
                    new[nst] += c
        states = new
    tot = 0
    for st, c in states.items():
        pr = c
        for p in st:
            pr *= mult.get(p, 0)
        tot += pr
    return tot


# ----------------------------------------------------------------------------------------------------- certification
def serre_check(S, E):
    """E (dict word -> Laurent poly) lies in f* (KR 4.2: the annihilator of the quantum Serre ideal): for words u, v
    and i != j:  E(u ij v) = E(u ji v) if (alpha_i, alpha_j) = 0;  E(u iij v) - [2] E(u iji v) + E(u jii v) = 0 if
    (alpha_i, alpha_j) = -1.  Returns the number of relations checked (raises on failure)."""
    two = {1: 1, -1: 1}
    get = lambda w: E.get(w, {})
    nrel = 0
    for w in list(E):
        h = len(w)
        for p in range(h - 1):
            a, b = w[p], w[p + 1]
            if a != b and S.C[a][b] == 0:
                w2 = w[:p] + (b, a) + w[p + 2:]
                if get(w) != get(w2):
                    raise AssertionError(("commutation", w, w2))
                nrel += 1
        for p in range(h - 2):
            t = w[p:p + 3]
            for i, j in itertools.permutations(set(t), 2):
                if sorted(t) == sorted((i, i, j)) and S.C[i][j] == -1:
                    A = get(w[:p] + (i, i, j) + w[p + 3:])
                    B = get(w[:p] + (i, j, i) + w[p + 3:])
                    Cc = get(w[:p] + (j, i, i) + w[p + 3:])
                    tot = padd(padd(A, Cc), pmul(two, B), -1)
                    if tot:
                        raise AssertionError(("Serre", w, p, i, j, A, B, Cc))
                    nrel += 1
    return nrel


def integrality_unit_check(E):
    """E(u)/[u]! in Z[q,q^-1] for all words u of the support (so E lies in f*_A), and returns the list of words u with
    E(u) = [u]! exactly (a unit value on a divided-power monomial: then E = b*, KR Lemma 6.3 argument)."""
    units = []
    for u, pol in E.items():
        qf = qfact_runs(u)
        quo = pdiv(pol, qf)                    # raises if not integral
        if quo == {0: 1}:
            units.append(u)
    return units


# ----------------------------------------------------------------------------------------------------- pattern vectors
def pattern_vectors(ch, w):
    """Pat = { c in N^b : x_1^{c_1} ... x_b^{c_b} is a word of the module }, where w = x_1^{a_1} ... x_b^{a_b} (maximal
    runs).  ALL parses are enumerated (a word can have several when some c_k = 0 and x_{k-1} = x_{k+1}).
    Returns (a, Pat) with a the run vector of w."""
    R = runs(w)
    xs = [x for x, _ in R]
    b = len(xs)
    a = tuple(k for _, k in R)
    pat = set()

    def parse(u, k, acc):
        if k == b:
            if not u:
                pat.add(tuple(acc))
            return
        j = 0
        while True:
            acc.append(j)
            parse(u[j:], k + 1, acc)
            acc.pop()
            if j < len(u) and u[j] == xs[k]:
                j += 1
            else:
                break
    for u in ch:
        parse(u, 0, [])
    return a, pat


def peel_certificate(pat, a):
    """Iteratively fix coordinates: with F the fixed set and P' = {c in Pat : c_F = a_F}, a coordinate k is fixed if
    min_{P'} c_k = a_k or max_{P'} c_k = a_k.  Success (all fixed) implies: the only m-tuples in Pat with sum m*a are
    (a, ..., a), for every m (column-sum argument).  Returns (ok, list of (k, 'min'|'max'))."""
    b = len(a)
    fixed = []
    F = set()
    while len(F) < b:
        P = [c for c in pat if all(c[k] == a[k] for k in F)]
        step = None
        for k in range(b):
            if k in F:
                continue
            vals = [c[k] for c in P]
            if min(vals) == a[k]:
                step = (k, "min")
                break
            if max(vals) == a[k]:
                step = (k, "max")
                break
        if step is None:
            return False, fixed
        fixed.append(step)
        F.add(step[0])
    return True, fixed


def is_vertex_lp(pat, a):
    """a is an extreme point of conv(Pat) (LP: a is not a convex combination of Pat minus {a})."""
    from scipy.optimize import linprog
    import numpy as np
    others = [c for c in pat if c != a]
    if not others:
        return True
    A = np.array(others, dtype=float).T          # b x n
    n = A.shape[1]
    Aeq = np.vstack([A, np.ones((1, n))])
    beq = np.concatenate([np.array(a, dtype=float), [1.0]])
    res = linprog(np.zeros(n), A_eq=Aeq, b_eq=beq, bounds=[(0, None)] * n, method="highs")
    return not res.success
