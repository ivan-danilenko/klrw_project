"""
11_br.py -- maps on the cube in the labelled (bracket) basis of 06 §3, over the fraction field of the
labelled dots and parameters (07_lab.Lab.F).  No klrw needed except for conversions.

A map is a dict  I -> {J: {tau: f}}  meaning  e_I -> sum_J sum_tau f * [tau]_{I->J}, where tau is a
colour-preserving bijection of the slots (tuple, tau[s-1] = slot of J at which the strand starting
in slot s of I ends; W fixed) and f is written in the labelled dots x_s (s = slot of I) at the
source.  Composition (first f, then g), 06 (6.1):
    [sigma]_{I->J} [rho]_{J->K} = prod_{doubly inverted pairs} q_ab * [rho sigma]_{I->K},
the coefficient of the second factor transported to I by x_s -> x_{sigma^{-1}(s)}.

    B = Br(Lb)                       Lb = 07_lab.Lab(...)
    B.compose(f, g), B.add(f, g, c), B.inverse_triangular(G), B.dPhi(), B.from_klrw(C, M)
"""
import itertools
from collections import defaultdict


class Br:
    def __init__(self, Lb):
        self.Lb = Lb
        self.m = Lb.m
        self.F = Lb.F
        self.P = Lb.P
        self._sub = {}

    # ---------------------------------------------------------------- basics
    @staticmethod
    def pos(I, s):
        return 0 if s == "W" else (s if s in I else -s)

    def qab(self, a, b):
        return self.Lb.q(a, b)

    def transport(self, f, sigma):
        """coefficient written in the slots of J -> written in the labels of I (x_s -> x_{sigma^{-1}(s)})."""
        key = sigma
        if key not in self._sub:
            inv = {sigma[s - 1]: s for s in range(1, self.m + 1)}
            self._sub[key] = {self.Lb.x(s): self.Lb.x(inv[s]) for s in range(1, self.m + 1)}
        sub = self._sub[key]
        num = f.numerator().subs(sub)
        den = f.denominator().subs(sub)
        return self.F(num) / self.F(den)

    def mult_brackets(self, I, J, K, sigma, rho):
        """[sigma]_{I->J}[rho]_{J->K} = q * [rho sigma]_{I->K}; returns (q (labels of I), rho sigma)."""
        m = self.m
        labs = list(range(1, m + 1)) + ["W"]
        p0 = {s: self.pos(I, s) for s in labs}
        p1 = {s: (0 if s == "W" else self.pos(J, sigma[s - 1])) for s in labs}
        p2 = {s: (0 if s == "W" else self.pos(K, rho[sigma[s - 1] - 1])) for s in labs}
        q = self.P.one()
        for a, b in itertools.combinations(labs, 2):
            if (p0[a] - p0[b]) * (p1[a] - p1[b]) < 0 and (p1[a] - p1[b]) * (p2[a] - p2[b]) < 0:
                q *= self.qab(a, b)
        comp = tuple(rho[sigma[s - 1] - 1] for s in range(1, m + 1))
        return q, comp

    # ---------------------------------------------------------------- maps
    def compose(self, f, g, rows=None):
        out = {}
        for I in (f if rows is None else rows):
            acc = defaultdict(lambda: defaultdict(lambda: self.F.zero()))
            for J, terms in f.get(I, {}).items():
                gJ = g.get(J, {})
                for sigma, a in terms.items():
                    for K, terms2 in gJ.items():
                        for rho, b in terms2.items():
                            q, comp = self.mult_brackets(I, J, K, sigma, rho)
                            acc[K][comp] += a * self.transport(b, sigma) * q
            out[I] = {K: {t: v for t, v in row.items() if v != 0} for K, row in acc.items()}
            out[I] = {K: row for K, row in out[I].items() if row}
        return out

    def add(self, f, g, c=1):
        out = {}
        for I in set(f) | set(g):
            acc = defaultdict(lambda: defaultdict(lambda: self.F.zero()))
            for J, terms in f.get(I, {}).items():
                for t, v in terms.items():
                    acc[J][t] += v
            for J, terms in g.get(I, {}).items():
                for t, v in terms.items():
                    acc[J][t] += c * v
            out[I] = {J: {t: v for t, v in row.items() if v != 0} for J, row in acc.items()}
            out[I] = {J: row for J, row in out[I].items() if row}
        return out

    def is_zero(self, f):
        return all(not row for row in f.values())

    def ident(self):
        return tuple(range(1, self.m + 1))

    def dPhi(self, verts):
        out = {}
        for I in verts:
            I = frozenset(I)
            out[I] = {}
            for j in sorted(I):
                s = -1 if sum(1 for i in I if i > j) % 2 else 1
                out[I][I - {j}] = {self.ident(): self.F(s)}
        return out

    def from_klrw(self, C, M):
        """klrw map (dict I -> dict J -> element) -> bracket map; C = 11_lib.Ctx."""
        return {I: {J: C.brackets(I, J, el) for J, el in row.items()} for I, row in M.items()}

    def diag(self, G, I):
        return G[I][I][self.ident()]

    def inverse_triangular(self, G, order):
        """G^{-1} for G triangular w.r.t. the total order ``order`` (list of vertices, G_{IK} = 0 unless
        K = I or K before I in the order) with G_{II} = zeta_I [id]."""
        X = {}
        idx = {I: n for n, I in enumerate(order)}
        for I in order:
            zI = self.diag(G, I)
            row = defaultdict(lambda: defaultdict(lambda: self.F.zero()))
            row[I][self.ident()] += 1 / zI
            # X_{IJ} = zeta_I^{-1} (delta_IJ - sum_{K != I} G_{IK} X_{KJ})
            for K, terms in G[I].items():
                if K == I:
                    continue
                assert idx[K] < idx[I], ("not triangular", I, K)
                part = self.compose({I: {K: terms}}, {K: X[K]}, rows=[I])[I]
                for J, t2 in part.items():
                    for t, v in t2.items():
                        row[J][t] -= v / zI
            X[I] = {J: {t: v for t, v in r.items() if v != 0} for J, r in row.items()}
            X[I] = {J: r for J, r in X[I].items() if r}
        return X


def colex_order(m):
    verts = [frozenset(c) for k in range(m + 1) for c in itertools.combinations(range(1, m + 1), k)]
    return sorted(verts, key=lambda I: (len(I), sum(2 ** x for x in I)))
