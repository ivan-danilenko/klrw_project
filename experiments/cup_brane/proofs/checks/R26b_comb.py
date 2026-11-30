#!/usr/bin/env python3
"""
R26b -- referee's own combinatorics (no 26_* / 23_* import): crossing degrees, colour-preserving bijections, the series
G_st(q) = q^{N_s+N_t} sum_w q^{deg psi_w} / ((1-q^2)^n R_s(q^2) R_t(q^2))   (26 Lemma 26.1, balanced projectives
P'_s = A g_s <N_s>), low coefficients only; reduced words of bijections (for KLRW basis elements built with klrw).

States are token lists: black colours as ints, red strands as ('W', k).
"""
import itertools
from collections import defaultdict


def parse_state(text):
    out = []
    for tok in text.split():
        tok = tok.replace("V", "")
        out.append(("W", int(tok[1:])) if tok.startswith("W") else int(tok))
    return tuple(out)


def fmt_state(s):
    return " ".join(("W%d" % x[1]) if isinstance(x, tuple) else str(x) for x in s)


def edges(ct, rank):
    if ct == "A":
        return {(i, i + 1) for i in range(1, rank)}
    if ct == "D":
        return {(i, i + 1) for i in range(1, rank - 1)} | {(rank - 2, rank)}
    if ct == "E":
        return {(1, 3), (3, 4), (4, 5), (5, 6), (2, 4)} | ({(6, 7)} if rank >= 7 else set()) | (
            {(7, 8)} if rank >= 8 else set())
    raise ValueError(ct)


class Comb:
    def __init__(self, ct, rank):
        E = edges(ct, rank)
        self.adj = E | {(b, a) for a, b in E}

    def d(self, x, y):
        xr, yr = isinstance(x, tuple), isinstance(y, tuple)
        if xr and yr:
            return 0
        if xr or yr:
            k = x[1] if xr else y[1]
            c = y if xr else x
            return 1 if c == k else 0
        if x == y:
            return -2
        return 1 if (x, y) in self.adj else 0

    @staticmethod
    def runs(s):
        out = []
        i = 0
        while i < len(s):
            j = i
            while j + 1 < len(s) and s[j + 1] == s[i] and not isinstance(s[i], tuple):
                j += 1
            if not isinstance(s[i], tuple):
                out.append(j - i + 1)
            i = j + 1
        return out

    def N(self, s):
        return sum(k * (k - 1) // 2 for k in self.runs(s))

    def bijections(self, s, t):
        """colour-preserving bijections (reds in order) as position maps pi: pos in s -> pos in t"""
        cols = sorted(set(x for x in s), key=str)
        ps = {c: [i for i, x in enumerate(s) if x == c] for c in cols}
        pt = {c: [i for i, x in enumerate(t) if x == c] for c in cols}
        assert all(len(ps[c]) == len(pt.get(c, [])) for c in cols), (s, t)
        choices = []
        for c in cols:
            if isinstance(c, tuple):
                choices.append([tuple(pt[c])])
            else:
                choices.append(list(itertools.permutations(pt[c])))
        for combo in itertools.product(*choices):
            pi = [None] * len(s)
            for c, img in zip(cols, combo):
                for i, j in zip(ps[c], img):
                    pi[i] = j
            yield tuple(pi)

    def deg(self, s, pi):
        n = len(s)
        return sum(self.d(s[i], s[j]) for i in range(n) for j in range(i + 1, n) if pi[i] > pi[j])

    @staticmethod
    def reduced_word(pi):
        """1-based crossing positions, first letter first, from the identity arrangement to pi (bubble sort)"""
        cur = list(range(len(pi)))          # cur[p] = source strand at position p
        target = {i: pi[i] for i in range(len(pi))}
        word = []
        changed = True
        while changed:
            changed = False
            for p in range(len(cur) - 1):
                if target[cur[p]] > target[cur[p + 1]]:
                    cur[p], cur[p + 1] = cur[p + 1], cur[p]
                    word.append(p + 1)
                    changed = True
        return tuple(word)

    @staticmethod
    def fact_poly(k, K):
        """[k]!_u as a list of coefficients in u (degree <= K)"""
        P = [1]
        for j in range(1, k + 1):
            q = [1] * j                     # (1 - u^j)/(1 - u) = 1 + u + ... + u^{j-1}
            R = [0] * (len(P) + len(q) - 1)
            for a, x in enumerate(P):
                for b, y in enumerate(q):
                    R[a + b] += x * y
            P = R
        return P[:K + 1] + [0] * max(0, K + 1 - len(P))

    @staticmethod
    def inv_series(P, K):
        """1/P as power series to degree K (P[0] = 1)"""
        out = [0] * (K + 1)
        out[0] = 1
        for m in range(1, K + 1):
            out[m] = -sum(P[j] * out[m - j] for j in range(1, min(m, len(P) - 1) + 1))
        return out

    def H(self, s, t, K):
        """1/((1-u)^n R_s(u) R_t(u)) in u = q^2, to degree K in u"""
        n = sum(1 for x in s if not isinstance(x, tuple))
        P = [1]
        for k in self.runs(s) + self.runs(t):
            f = self.fact_poly(k, K)
            R = [0] * (K + 1)
            for a, x in enumerate(P):
                for b, y in enumerate(f):
                    if a + b <= K:
                        R[a + b] += x * y
            P = R
        for _ in range(n):
            R = [0] * (K + 1)
            for a in range(K + 1):
                R[a] = (P[a] if a < len(P) else 0) - (P[a - 1] if a >= 1 and a - 1 < len(P) else 0)
            P = R
        return self.inv_series(P, K)

    def G(self, s, t, kmax):
        """{k: [q^k] G_st} for k <= kmax (all exponents; negative ones included)"""
        degs = [self.deg(s, pi) for pi in self.bijections(s, t)]
        base = self.N(s) + self.N(t)
        lo = min(degs) + base
        K = max(0, (kmax - lo) // 2 + 1)
        Hs = self.H(s, t, K)
        out = defaultdict(int)
        for dg in degs:
            e0 = dg + base
            for m in range(K + 1):
                if e0 + 2 * m > kmax:
                    break
                out[e0 + 2 * m] += Hs[m]
        return dict(out)

    def Cprime(self, comboA, comboB, kmax):
        """<b_A, b_B> for b = sum coeff * m_state (combinations of balanced state classes)"""
        out = defaultdict(int)
        for s, a in comboA:
            for t, b in comboB:
                for k, v in self.G(s, t, kmax).items():
                    out[k] += a * b * v
        return {k: v for k, v in out.items() if v}
