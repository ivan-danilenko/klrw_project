"""
R19 (referee of 19_div_star_F1.md) -- own implementation, from the TEXT of 16 Sec. 3.1/3.2 (Rule D, Rule X), 14 Def. 3.2 /
18 Def. 2.0 (division edge), 19 Prop. 2.4 (closed form of R), 06 Def. 6.2 (comparison map), 18 Def. 3.0 (h_H) and the
tree formula (06_lib.Setup.d).  Only the algebra primitives of 06_lib are used (Setup: states, dot variables, the tree
differential, term_element = klrw basis braid, bracket = D(std I -> tau^{-1} std J) with phi at same-colour letters).
No code of 19_*.py, 16_*.py, 18_*.py, F18_*.py is imported.

Conventions: maps are dicts  I -> {J: element of e_I A e_J}; products first-then (06_lib.Setup.compose).
"""
import sys, os, importlib, itertools
from collections import defaultdict, Counter
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("06_lib")
from degree_model import edges as dynkin_edges  # noqa


def fs(*a):
    return frozenset(a)


class F1Word:
    """One stack u = u'.n with a twin a of n.  z := innermost free linker, z' := the other linker (16 Sec. 3.1)."""

    def __init__(self, ct, red, word, z=None, zp=None):
        self.ct, self.red, self.word = list(ct), red, tuple(word)
        self.S = S = L.Setup(ct, red, word)
        self.m = self.n = n = len(word)
        self.E = dynkin_edges(ct)
        self.c = c = word[-1]
        same = [s for s in range(1, n) if word[s - 1] == c]
        assert len(same) == 1, "not one twin"
        self.a = a = same[0]
        adj = lambda c1, c2: frozenset((c1, c2)) in self.E
        self.adj = adj
        lk = [y for y in range(a + 1, n) if adj(word[y - 1], c)]
        self.linkers = lk

        def free(y):
            if word[y - 1] == red:
                return False
            return not any(s != a and (word[s - 1] == word[y - 1] or adj(word[s - 1], word[y - 1])) for s in range(1, y))
        self.free = {y: free(y) for y in lk}
        if z is None:
            fr = [y for y in lk if self.free[y]]
            z = fr[0] if fr else None
        if zp is None:
            others = [y for y in lk if y != z]
            zp = others[0] if len(others) == 1 else None
        self.z, self.zp = z, zp
        self.r = S.r(c)
        self.t = S.t(c, word[z - 1]) if z else None
        self.tp = S.t(c, word[zp - 1]) if zp else None
        # lambda = lc_a : x_a-coefficient of the inner bigon P_a of a (labelled, at the empty vertex)
        lab0 = S.labels(frozenset())
        Pa = S.D.one()
        for l in ["W"] + list(range(1, a)):
            Pa *= L.qfactor(S, lab0, a, l)
        xa0 = self.X(frozenset(), a)
        self.Pa_deg = Pa.degree(xa0)
        self.lam = Pa.coefficient({xa0: 1}) if self.Pa_deg == 1 else None
        self._cache = {}
        self.ID = tuple(range(1, n + 1))
        sw = list(range(1, n + 1)); sw[a - 1], sw[n - 1] = n, a
        self.SW = tuple(sw)

    # ---------------------------------------------------------------- basics
    def X(self, I, l):
        lab = self.S.labels(I)
        return self.S.dotvar(lab, list(lab).index(l) + 1)

    @staticmethod
    def eps(I, s):
        return -1 if sum(1 for i in I if i > s) % 2 else 1

    def q(self, I, s, y):
        """q(s,y) = t_{c(s)c(y)} x_s + t_{c(y)c(s)} x_y (labelled at I) -- 16's q; also the bigon of two adjacent strands."""
        return L.qfactor(self.S, self.S.labels(I), s, y)

    def beta(self, I, J, sigma):
        return self.S.term_element(frozenset(I), frozenset(J), sigma)

    def br(self, I, J, sigma):
        return L.bracket(self.S, frozenset(I), frozenset(J), sigma)

    def zero(self):
        return self.S.KLRW.zero()

    def verts(self):
        return list(L.subsets(self.m))

    def CL(self):
        return [I for I in self.verts() if self.n not in I]

    def CR(self):
        return [I for I in self.verts() if self.n in I]

    # ---------------------------------------------------------------- bigons, Q, e, delta Q
    def P(self, I):
        S, lab = self.S, self.S.labels(I)
        out = S.D.one()
        for l in ["W"] + list(range(1, self.n)):
            out *= L.qfactor(S, lab, self.n, l)
        return out

    def Q(self, I):
        key = ("Q", I)
        if key not in self._cache:
            S = self.S
            xn, xa = self.X(I, self.n), self.X(I, self.a)
            P = self.P(I)
            Pn = P.polynomial(xn)
            R = Pn.parent()
            T = R.gen()
            div = (T - R(xa)) ** 2
            quo, rem = Pn.quo_rem(div)
            Q = -quo(xn)
            assert P == -(xn - xa) ** 2 * Q + rem(xn)
            self._cache[key] = Q
        return self._cache[key]

    def e_coef(self, I=frozenset()):
        """x_n-coefficient of Q (16 Def. 1.2 as repaired)."""
        I = frozenset(I)
        xn = self.X(I, self.n)
        Q = self.Q(I)
        return Q.coefficient({xn: 1})

    def deltaQ(self, I):
        xn, xa = self.X(I, self.n), self.X(I, self.a)
        Q = self.Q(I)
        Qt = Q.subs({xn: xa, xa: xn})
        num = Q - Qt
        quo, rem = num.quo_rem(xa - xn)
        assert rem == 0
        return quo

    # ---------------------------------------------------------------- the cube
    def d(self, I):
        return self.S.d(frozenset(I))

    def dmap(self, verts=None):
        return {I: self.d(I) for I in (verts or self.verts())}

    # ---------------------------------------------------------------- the edge (14 Def 3.2 / 18 Def 2.0; 19 Prop 2.4)
    def Psi(self, I):
        I = frozenset(I)
        return {I | {self.n}: L.Dlab(self.S, self.S.labels(I), self.S.labels(I | {self.n}))}

    def kappa_z(self, I):
        I = frozenset(I)
        z, n = self.z, self.n
        if z in I:
            return {}
        J = I | {z, n}
        return {J: self.eps(I, z) * self.br(I, J, self.SW)}

    def R_closed(self, I, with_R1=True):
        I = frozenset(I)
        n, a, z = self.n, self.a, self.z
        out = {I | {n}: self.beta(I, I | {n}, self.ID)}
        if with_R1 and a in I and z not in I:
            J = (I - {a}) | {z, n}
            coef = -self.r * self.lam * self.eps(I, a) * self.eps(I, z)
            out[J] = out.get(J, self.zero()) + coef * self.br(I, J, self.SW)
        return out

    # ---------------------------------------------------------------- Rule D (16 Sec 3.1, table of primary terms; no completion in F1)
    def ruleD(self, I, flip=(), drop=()):
        I = frozenset(I)
        S, n, a, z, zp = self.S, self.n, self.a, self.z, self.zp
        r, lam, t, tp = self.r, self.lam, self.t, self.tp
        e = self.e_coef(I)
        A, Z, Zp = a in I, z in I, zp in I
        out = defaultdict(lambda: self.zero())
        sg = lambda nm: (-1 if nm in flip else 1) * (0 if nm in drop else 1)
        if not A:
            out[I | {a}] += sg("D1") * (e // lam) * self.eps(I, a) * self.beta(I, I | {a}, self.ID)
        if not Z and not Zp:
            out[I | {z}] += sg("D2") * (e // t) * self.eps(I, z) * self.beta(I, I | {z}, self.ID)
        if not A and not Z:
            f = S.D.one() if not Zp else self.q(I, a, zp)
            out[I | {z}] += sg("D3") * r * lam * f * self.eps(I, z) * self.beta(I, I | {z}, self.SW)
        if not A and (Z or Zp):
            if Z and Zp:
                q4 = tp * self.q(I, n, z) + t * self.q(I, a, zp)
            elif Z:
                q4 = t
            else:
                q4 = tp
            out[I | {a}] += sg("D4") * r * q4 * self.eps(I, a) * self.beta(I, I | {a}, self.SW)
        return {J: v for J, v in out.items() if not v.is_zero()}

    # ---------------------------------------------------------------- Rule X (16 Sec 3.2)
    def ruleX(self, I, flip=(), drop=()):
        I = frozenset(I)
        S, n, a, z, zp = self.S, self.n, self.a, self.z, self.zp
        r, lam, t, tp = self.r, self.lam, self.t, self.tp
        e = self.e_coef(I)
        A, Z, Zp = a in I, z in I, zp in I
        out = defaultdict(lambda: self.zero())
        sg = lambda nm: (-1 if nm in flip else 1) * (0 if nm in drop else 1)
        if not A and Z == Zp:
            out[I | {a}] += sg("X1") * (e // lam) * self.eps(I, a) * self.beta(I, I | {a}, self.ID)
        if not Z and A != Zp:
            out[I | {z}] += sg("X2") * (e // t) * self.eps(I, z) * self.beta(I, I | {z}, self.ID)
        if not A and not (Z and Zp):
            if not Z and not Zp:
                q3 = tp * self.q(I, n, z) + t * self.q(I, a, zp)
            elif not Z:
                q3 = t
            else:
                q3 = tp
            out[I | {a}] += sg("X3") * (-r) * q3 * self.eps(I, a) * self.beta(I, I | {a}, self.SW)
        if A and not Z:
            f = self.q(I, n, zp) if not Zp else S.D.one()
            out[I | {z}] += sg("X4") * (-r) * lam * f * self.eps(I, z) * self.beta(I, I | {z}, self.SW)
        return {J: v for J, v in out.items() if not v.is_zero()}

    # ---------------------------------------------------------------- h
    def h_E(self, I):
        """-r_c * Ehat(I) (18 Def 3.0(i)): eps_a(I - n) [(a n)]_{I -> (I-n)+a}, a not in I."""
        I = frozenset(I)
        n, a = self.n, self.a
        if n not in I or a in I:
            return {}
        J = (I - {n}) | {a}
        return {J: -self.r * self.eps(I - {n}, a) * self.br(I, J, self.SW)}

    def h_G(self, I):
        """the C_R -> C_L block of 06 Def 6.2 for u (06_lib.G_formula_row)."""
        I = frozenset(I)
        row = L.G_formula_row(self.S, I)
        return {J: v for J, v in row.items() if self.n not in J and not v.is_zero()}


# ---------------------------------------------------------------- map algebra
def compose(W, A, B, verts):
    """(A B)(I) = sum_J A(I)_J B(J)  for I in verts; A, B functions I -> dict."""
    out = {}
    for I in verts:
        acc = defaultdict(lambda: W.zero())
        for J, x in A(I).items():
            for K, y in B(J).items():
                acc[K] += x * y
        out[I] = {K: v for K, v in acc.items() if not v.is_zero()}
    return out


def add(W, *rows):
    acc = defaultdict(lambda: W.zero())
    for c, row in rows:
        for K, v in row.items():
            acc[K] += c * v
    return {K: v for K, v in acc.items() if not v.is_zero()}


def restrict(row, pred):
    return {K: v for K, v in row.items() if pred(K)}
