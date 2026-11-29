"""
19 -- library for proofs/19_div_star_F1.md: (Div*) in the family F1 (one twin pair (a, n) in all, n the last slot).

Closed forms of every ingredient in F1, written from the text of 19 (not from 16/18's code), and access to the
reference implementations (16_rules.OneTwin = Rule D, 16_sigma1.OneTwinXsigma = Rule X', 14_rdiv = the division edge,
11_transport = h, the tree formula), so that every closed form can be compared with them.

    import importlib; L19 = importlib.import_module("19_lib")
    W = L19.F1(["A", 3], 2, (2, 1, 3, 2))

Conventions (README_FOR_PROVERS; 06 section 6.1): a map is a function I -> {K: element of e_I A e_K}, products
first-then; brackets [tau]_{I->J} = D(std I -> tau^{-1} std J) (06_lib.bracket); "x" = the bijection (a n).
"""
import os, sys, importlib
from collections import defaultdict, Counter
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L6 = importlib.import_module("06_lib")
T = importlib.import_module("16_lib")
RU = importlib.import_module("16_rules")
SG = importlib.import_module("16_sigma1")


def log(*a):
    print(*a, flush=True)


def is_F1(word):
    cnt = Counter(word)
    reps = [c for c, v in cnt.items() if v >= 2]
    return len(reps) == 1 and cnt[reps[0]] == 2 and word[-1] == reps[0]


def eps(I, s):
    return -1 if sum(1 for i in I if i > s) % 2 else 1


class F1:
    def __init__(self, ct, red, word, reference=True):
        word = tuple(word)
        assert is_F1(word), ("not an F1 word", word)
        self.ct, self.red, self.word = ct, red, word
        self.O = T.onestack(ct, red, list(word))
        O = self.O
        self.S = S = O.S
        self.n = n = O.m
        self.c = c = O.c
        (self.a,) = O.same
        a = self.a
        lk = [y for y in range(a + 1, n) if L6.adjacent(S, S.col(y), c)]
        assert len(lk) == 2, ("linkers", lk)
        self.z, self.zp = lk                       # in F1 both are free; z = the innermost
        self.B = T.Bigons(ct, red, list(word))
        self.e, self.c0 = self.B.e_c0(n)
        Pa = self.B.P(a)
        self.lca = Pa.coefficient({self.B.X[a]: 1})
        self.zero = O.zero
        sig = list(range(1, n + 1))
        sig[a - 1], sig[n - 1] = n, a
        self.x = tuple(sig)
        self.one = tuple(range(1, n + 1))
        self.r = S.r(c)
        if reference:
            self.WY = RU.OneTwin(ct, red, list(word))
            assert (self.WY.z, self.WY.zp) == (self.z, self.zp)
        self._c = {}

    # ------------------------------------------------------------------ helpers
    def CL(self):
        return self.O.CL()

    def CR(self):
        return self.O.CR()

    def dotI(self, f, I):
        """labelled polynomial f (16_lib.Bigons ring, X_s = dot of the strand of slot s) at the source I"""
        S = self.S
        return self.B.to_dot(self.B.Rg(f), S, S.labels(frozenset(I)))

    def t(self, c1, c2):
        return self.B.Rg("t_%d_%d" % (c1, c2))

    def q(self, s, y):
        B = self.B
        return self.t(B.col(s), B.col(y)) * B.X[s] + self.t(B.col(y), B.col(s)) * B.X[y]

    def basis(self, I, J, sigma):
        return self.S.term_element(frozenset(I), frozenset(J), tuple(sigma))

    def br(self, I, J, sigma):
        return L6.bracket(self.S, frozenset(I), frozenset(J), tuple(sigma))

    def compose(self, A, B, I):
        acc = defaultdict(lambda: self.zero)
        for J, x in A(I).items():
            for K, y in B(J).items():
                acc[K] += x * y
        return {K: v for K, v in acc.items() if not v.is_zero()}

    @staticmethod
    def add(*rows, coeffs=None):
        return T.addrows(*rows, coeffs=coeffs)

    def diff(self, A, B, I):
        """rows A(I), B(I) differ?"""
        return bool(T.addrows(A, B, coeffs=[1, -1]))

    # ------------------------------------------------------------------ the cube (tree formula; reference)
    def dL(self, I):
        return self.O.dL(I)

    def dR(self, I):
        return self.O.dR(I)

    def F(self, I):
        return self.O.F(I)

    # ------------------------------------------------------------------ closed forms of 19 section 2
    def dL_closed(self, I):
        """19 (2.1): d_L(I) = sum_{j in I} eps_j(I) [1]_{I -> I-j}"""
        I = frozenset(I)
        return {I - {j}: eps(I, j) * self.br(I, I - {j}, self.one) for j in I}

    def dR_closed(self, I):
        I = frozenset(I)
        return {I - {j}: eps(I, j) * self.br(I, I - {j}, self.one) for j in I if j != self.n}

    def R_closed(self, I):
        """19 Prop. 2.3: R(I) = beta(I -> I+n; id) - r_c lc_a eps_a(I) eps_z(I) [x]_{I -> I-a+{z,n}}  (a in I, z not in I)"""
        I = frozenset(I)
        a, z, n = self.a, self.z, self.n
        out = {I | {n}: self.basis(I, I | {n}, self.one)}
        if a in I and z not in I:
            K = (I - {a}) | {z, n}
            out[K] = -eps(I, a) * eps(I, z) * self.r * self.dotI(self.lca, I) * self.basis(I, K, self.x)
        return out

    def F_closed(self, I):
        """19 (2.3): F(I) = beta(I -> I-n; id) + sum_{j in {z,z'} cap I, a not in I} c_j(I) beta(I -> I-{j,n}+a; x),
        c_j(I) = - r_c t_{c,c(j)} eps_a(I-n) eps_j(I-n)"""
        I = frozenset(I)
        a, n = self.a, self.n
        out = {I - {n}: self.basis(I, I - {n}, self.one)}
        if a not in I:
            for j in (self.z, self.zp):
                if j in I:
                    K = (I - {j, n}) | {a}
                    cj = -eps(I - {n}, a) * eps(I - {n}, j) * self.r * self.S.t(self.c, self.S.col(j))
                    out[K] = out.get(K, self.zero) + cj * self.basis(I, K, self.x)
        return out

    def h_closed(self, I):
        """19 (2.4) = 18 Prop. 4.5: h(I) = - r_c eps_a(I-n) [x]_{I -> I-n+a}  (I in C_R, a not in I)"""
        I = frozenset(I)
        a, n = self.a, self.n
        if a in I:
            return {}
        K = (I - {n}) | {a}
        return {K: -eps(I - {n}, a) * self.r * self.br(I, K, self.x)}

    def h_ref(self, I):
        return self.O.h(frozenset(I))

    def Rref(self, I):
        return self.WY.R(frozenset(I))

    # ------------------------------------------------------------------ Rule D (19 section 2.4, = 16 section 3.1 in F1)
    def ruleD(self, I, flip=None):
        """the four terms of Rule D at I in C_L, as (name, target, sigma, labelled coefficient)"""
        I = frozenset(I)
        a, z, zp, n, c, B = self.a, self.z, self.zp, self.n, self.c, self.B
        Rg = B.Rg
        r = Rg("r_%d" % c)
        tz, tzp = self.t(c, B.col(z)), self.t(c, B.col(zp))
        out = []
        if a not in I:
            out.append(("D1", I | {a}, self.one, Rg(self.e / self.lca) * eps(I, a)))
        if z not in I and zp not in I:
            out.append(("D2", I | {z}, self.one, Rg(self.e / tz) * eps(I, z)))
        if a not in I and z not in I:
            qd = Rg.one() if zp not in I else self.q(a, zp)
            out.append(("D3", I | {z}, self.x, r * self.lca * qd * eps(I, z)))
        if a not in I and (z in I or zp in I):
            if z in I and zp in I:
                qd = tzp * self.q(n, z) + tz * self.q(a, zp)
            elif z in I:
                qd = tz
            else:
                qd = tzp
            out.append(("D4", I | {a}, self.x, r * qd * eps(I, a)))
        if flip:
            out = [(nm, J, s, -f if nm in flip else f) for nm, J, s, f in out]
        return out

    def HY(self, I, flip=None):
        acc = defaultdict(lambda: self.zero)
        for nm, J, s, f in self.ruleD(I, flip):
            acc[J] += self.dotI(f, I) * self.basis(I, J, s)
        return {J: v for J, v in acc.items() if not v.is_zero()}

    # ------------------------------------------------------------------ Rule X (19 section 4, = 16 Rule X in F1)
    def ruleX(self, I, flip=None):
        """the four terms of Rule X at I in C_R (16 section 3.2 with its signs SX = (1, 1, -1, -1))"""
        I = frozenset(I)
        a, z, zp, n, c, B = self.a, self.z, self.zp, self.n, self.c, self.B
        Rg = B.Rg
        r = Rg("r_%d" % c)
        tz, tzp = self.t(c, B.col(z)), self.t(c, B.col(zp))
        inz, inzp, ina = z in I, zp in I, a in I
        out = []
        if not ina and inz == inzp:
            out.append(("X1", I | {a}, self.one, Rg(self.e / self.lca) * eps(I, a)))
        if not inz and ina != inzp:
            out.append(("X2", I | {z}, self.one, Rg(self.e / tz) * eps(I, z)))
        if not ina and not (inz and inzp):
            if not inz and not inzp:
                qd = tzp * self.q(n, z) + tz * self.q(a, zp)
            elif not inz:
                qd = tz
            else:
                qd = tzp
            out.append(("X3", I | {a}, self.x, -r * qd * eps(I, a)))
        if ina and not inz:
            qd = self.q(n, zp) if not inzp else Rg.one()
            out.append(("X4", I | {z}, self.x, -r * self.lca * qd * eps(I, z)))
        if flip:
            out = [(nm, J, s, -f if nm in flip else f) for nm, J, s, f in out]
        return out

    def HX(self, I, flip=None):
        acc = defaultdict(lambda: self.zero)
        for nm, J, s, f in self.ruleX(I, flip):
            acc[J] += self.dotI(f, I) * self.basis(I, J, s)
        return {J: v for J, v in acc.items() if not v.is_zero()}

    def HXsigma(self):
        """Rule X' = eps sigma(Rule D) eps (16_sigma1.OneTwinXsigma), reference"""
        if "Xs" not in self._c:
            self._c["Xs"] = SG.OneTwinXsigma(self.ct, self.red, list(self.word))
        return self._c["Xs"]

    def Qrow(self, I):
        Qn, _ = self.B.Q(self.n)
        return {frozenset(I): self.dotI(Qn, I) * self.S.eI(frozenset(I))}

    def eh(self, I):
        ed = self.dotI(self.e, I)
        return {K: ed * x for K, x in self.h_closed(I).items()}
