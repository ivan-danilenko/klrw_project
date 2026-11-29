"""
R18 -- referee's own library for checking proofs/18_gluing_mult2.md.

Only the algebra primitives of 06_lib are used (Setup: klrw cube of one stack, labelled states, brackets
D(s -> s') via Dlab/bracket, tree differential S.d, intertwiner moves S.Phi, qfactor, ChainMapSystem).
Everything specific to 18 (Psi, hand-over X, kappa_z, k, G', h, Q, Q~, the homotopies, the recursion) is
implemented here from the definitions in the text of 18 / 06, independently of 18_lib.

    sage -python R18_xxx.py ...

Conventions: products first-then; a map is a function I -> dict K -> element of e_I A e_K; polynomial
coefficients of klrw elements are at the source (checked: x_1 * psi = x_{1,1} E s1 E, psi * x_target pulled back).
"""
import os, sys, importlib, itertools
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L6 = importlib.import_module("06_lib")
from sage.rings.rational_field import QQ  # noqa: E402


def log(*a):
    print(*a, flush=True)


def fs(I):
    return "{" + ",".join(map(str, sorted(I))) + "}"


class One:
    """one stack word w = w'.m (red colour `red`)"""

    def __init__(self, ct, red, word):
        self.ct, self.red, self.word = list(ct), red, tuple(word)
        self.S = S = L6.Setup(ct, red, tuple(word), base=QQ)
        self.D = S.D
        self.m = m = S.m
        self.c = S.col(m)
        self.same = [a for a in range(1, m) if S.col(a) == self.c]
        self.N = len(self.same)
        self.a = self.same[0] if self.N == 1 else None
        self.zero = S.KLRW.zero()
        self.V = list(L6.subsets(m))
        self.CL = [I for I in self.V if m not in I]
        self.CR = [I for I in self.V if m in I]
        # prefix pairs (y, b), y < b < m, equal colour
        self.ppairs = [(y, b) for y in range(1, m) for b in range(y + 1, m) if S.col(y) == S.col(b)]
        self._c = {}

    # ------------------------------------------------------------------ basics
    def col(self, s):
        return self.S.col(s)

    def adj(self, c1, c2):
        return L6.adjacent(self.S, c1, c2)

    def lab(self, I):
        return self.S.labels(frozenset(I))

    def xv(self, I, s):
        """dot variable (element of D) of the strand labelled s at the source vertex I"""
        lab = self.lab(I)
        return self.S.dotvar(lab, list(lab).index(s) + 1)

    def r(self, c=None):
        return self.S.r(self.c if c is None else c)

    @staticmethod
    def eps(I, z):
        return -1 if sum(1 for i in I if i > z) % 2 else 1

    def sig(self, *transp):
        s = list(range(1, self.m + 1))
        for (u, v) in transp:
            s[u - 1], s[v - 1] = v, u
        return tuple(s)

    def br(self, I, J, sigma):
        """[sigma]_{I -> J}  (labelled calculus, 06 section 6.1)"""
        return L6.bracket(self.S, frozenset(I), frozenset(J), sigma)

    def basis_braid(self, I, J, sigma):
        return self.S.term_element(frozenset(I), frozenset(J), sigma)

    # ------------------------------------------------------------------ map algebra
    def mul(self, A, B, I):
        acc = defaultdict(lambda: self.zero)
        for J, a in A(I).items():
            for K, b in B(J).items():
                acc[K] += a * b
        return {K: v for K, v in acc.items() if not v.is_zero()}

    @staticmethod
    def add(*pairs):
        """pairs (coeff, row)"""
        acc = {}
        for s, row in pairs:
            for K, el in row.items():
                acc[K] = acc[K] + s * el if K in acc else s * el
        return {K: v for K, v in acc.items() if not v.is_zero()}

    def comb(self, *pairs):
        """linear combination of maps: pairs (coeff, map) -> map"""
        return lambda I: self.add(*[(s, M(I)) for s, M in pairs])

    def prod(self, A, B):
        return lambda I: self.mul(A, B, I)

    def lpoly(self, poly_of_I, M):
        """polynomial (labelled, at the source) times M"""
        return lambda I: {K: poly_of_I(I) * el for K, el in M(I).items()}

    def rpoly(self, M, poly_of_I):
        """M times polynomial at the target"""
        return lambda I: self.add(*[(1, {K: el * (poly_of_I(K) * self.S.eI(K))}) for K, el in M(I).items()])

    def divide_row(self, row, q):
        """divide every coefficient (klrw basis, dots at the source) by the polynomial q; None if not exact"""
        out = {}
        for K, el in row.items():
            acc = self.zero
            for braid, coeff in el:
                if coeff % q != 0:
                    return None
                acc += self.S.KLRW.term(braid, coeff // q)
            out[K] = acc
        return out

    @staticmethod
    def nz(row):
        return {K: v for K, v in row.items() if not v.is_zero()}

    # ------------------------------------------------------------------ the cube of w
    def d(self, I):
        return self.S.d(frozenset(I))

    def dL(self, I):
        return dict(self.S.d(frozenset(I))) if self.m not in I else {}

    def dR(self, I):
        return {J: el for J, el in self.S.d(frozenset(I)).items() if self.m in J} if self.m in I else {}

    def F(self, I):
        return {J: el for J, el in self.S.d(frozenset(I)).items() if self.m not in J} if self.m in I else {}

    def dPhiL(self, I):
        return dict(self.S.dPhi(frozenset(I))) if self.m not in I else {}

    def dPhiR(self, I):
        if self.m not in I:
            return {}
        return {J: el for J, el in self.S.dPhi(frozenset(I)).items() if self.m in J}

    def Phi(self, I):
        """leftward natural move of m, I in C_R (06 Def. 4.1; sign (-1)^{#i>m} = 1)"""
        return {frozenset(I) - {self.m}: self.S.Phi(frozenset(I), self.m)} if self.m in I else {}

    def Psi(self, I):
        """rightward natural move of m, I in C_L"""
        if self.m in I:
            return {}
        J = frozenset(I) | {self.m}
        return {J: self.br(I, J, self.sig())}

    def Xh(self, I):
        """hand-over X(I) = [(a m)]_{I -> I u m}"""
        if self.m in I:
            return {}
        J = frozenset(I) | {self.m}
        return {J: self.br(I, J, self.sig((self.a, self.m)))}

    def kappa(self, z, basis=False):
        def f(I):
            if self.m in I or z in I:
                return {}
            J = frozenset(I) | {z, self.m}
            el = self.basis_braid(I, J, self.sig((self.a, self.m))) if basis else self.br(I, J, self.sig((self.a, self.m)))
            return {J: self.eps(I, z) * el}
        return f

    def kmap(self, z, sign=1, basis=False):
        kz = self.kappa(z, basis)
        r = self.r()
        return lambda I: {K: -sign * r * el for K, el in kz(I).items()}

    def zetap(self, I):
        """zeta' = prod (x_m - x_a) at the source I"""
        p = self.D.one()
        for a in self.same:
            p *= self.xv(I, self.m) - self.xv(I, a)
        return p

    def zeta(self, I):
        p = self.D.one()
        for a in self.same:
            p *= self.xv(I, a) - self.xv(I, self.m)
        return p

    # ------------------------------------------------------------------ linkers
    def linkers(self):
        return [z for z in range(self.a + 1, self.m) if self.adj(self.col(z), self.c)]

    def is_free(self, z):
        cz = self.col(z)
        if cz == self.red:
            return False
        return not any(self.col(y) == cz or self.adj(self.col(y), cz) for y in range(1, z) if y != self.a)

    def pairing(self, j):
        """delta_{c(j),k} + A_j - 2 N_j"""
        cj = self.col(j)
        A = sum(1 for y in range(1, j) if self.adj(self.col(y), cj))
        N = sum(1 for y in range(1, j) if self.col(y) == cj)
        return (1 if cj == self.red else 0) + A - 2 * N

    # ------------------------------------------------------------------ the edge
    def edge_numerator(self, z, world="tree", sign=1):
        """Psi - d_L k + k d_R  on C_L (world = tree or phi)"""
        k = self.kmap(z, sign)
        dL, dR = (self.dL, self.dR) if world == "tree" else (self.dPhiL, self.dPhiR)
        return lambda I: self.add((1, self.Psi(I)), (-1, self.mul(dL, k, I)), (1, self.mul(k, dR, I)))

    def edge(self, z, world="tree", sign=1):
        """R = zeta'^{-1}(Psi - d_L k + k d_R); returns (R as dict over C_L, list of non-divisible sources)"""
        num = self.edge_numerator(z, world, sign)
        R, bad = {}, []
        for I in self.CL:
            q = self.divide_row(num(I), self.zetap(I))
            if q is None:
                bad.append(I)
            else:
                R[I] = q
        return R, bad

    # ------------------------------------------------------------------ comparison map G' of the prefix (06 Def. 6.2)
    def Gp(self, I):
        """(1 x G') on C_L / (G' x 1) on C_R: 06 Def. 6.2 for the prefix pairs only"""
        I = frozenset(I)
        avail = [(y, b) for (y, b) in self.ppairs if y not in I and b in I]
        out = defaultdict(lambda: self.zero)
        for k in range(len(avail) + 1):
            for F in itertools.combinations(avail, k):
                img = {b: y for (y, b) in F}
                J = frozenset(img.get(x, x) for x in I)
                eps = L6.perm_sign([img.get(s, s) for s in sorted(I)])
                coeff = self.D(eps)
                for (y, b) in F:
                    coeff *= -self.r(self.col(y))
                for (y, b) in self.ppairs:
                    if b in I and (y, b) not in F:
                        coeff *= self.xv(I, y) - self.xv(I, b)
                for (y, b), (y2, b2) in itertools.combinations(sorted(F), 2):
                    if y < y2 < b < b2 and self.adj(self.col(y), self.col(y2)):
                        c1, c2 = self.col(y), self.col(y2)
                        coeff *= self.S.t(c1, c2) * self.xv(I, b) + self.S.t(c2, c1) * self.xv(I, y2)
                sigma = self.sig(*F)
                out[J] += coeff * self.br(I, J, sigma)
        return self.nz(dict(out))

    # ------------------------------------------------------------------ bigon, Q
    def P(self, I, slot=None):
        """labelled bigon of `slot` (default m) at the vertex I: prod over all other strands (W included)"""
        s = self.m if slot is None else slot
        lab = self.lab(I)
        p = self.D.one()
        for y in list(range(1, self.m + 1)) + ["W"]:
            if y == s:
                continue
            p *= L6.qfactor(self.S, lab, s, y)
        return p

    def Qparts(self, I):
        """(Q, rho, e) at vertex I: Q = floor(P / zeta zeta')_{x_m}, rho = remainder, e = x_m-coefficient of Q"""
        key = ("Q", frozenset(I))
        if key in self._c:
            return self._c[key]
        xm = self.xv(I, self.m)
        P = self.P(I)
        dd = self.zeta(I) * self.zetap(I)
        Pu, du = P.polynomial(xm), dd.polynomial(xm)
        q, rem = Pu.quo_rem(du)
        Q = sum((self.D(cf) * xm ** i for i, cf in enumerate(q.list())), self.D.zero())
        rho = sum((self.D(cf) * xm ** i for i, cf in enumerate(rem.list())), self.D.zero())
        assert P == Q * dd + rho
        e = self.D(q.list()[1]) if len(q.list()) > 1 else self.D.zero()
        self._c[key] = (Q, rho, e)
        return Q, rho, e

    # ------------------------------------------------------------------ h
    def h_F1(self, sign=1):
        """h = -r_c E^, E^(I) = eps_a(I - m) [(a m)]_{I -> (I - m) u a}, I in C_R, a not in I"""
        a, m = self.a, self.m

        def f(I):
            if m not in I or a in I:
                return {}
            I = frozenset(I)
            J = (I - {m}) | {a}
            return {J: -sign * self.r() * self.eps(I - {m}, a) * self.br(I, J, self.sig((a, m)))}
        return f

    def h_H(self):
        """h of 06 Conjecture H (06_lib.step_formula_row without its diagonal)"""
        def f(I):
            if self.m not in I:
                return {}
            row = L6.step_formula_row(self.S, frozenset(I))
            return {J: el for J, el in row.items() if J != frozenset(I)}
        return f

    def star_defect(self, h):
        """(star): Phi - zeta F - h d_L + d_R h on C_R; returns list of failing sources"""
        bad = []
        for I in self.CR:
            row = self.add((1, self.Phi(I)), (-1, {K: self.zeta(I) * el for K, el in self.F(I).items()}),
                           (-1, self.mul(h, self.dL, I)), (1, self.mul(self.dR, h, I)))
            if row:
                bad.append(I)
        return bad

    # ------------------------------------------------------------------ chain-map tests on the whole cube
    def commutator_even(self, M, verts=None):
        """D M - M D (M even); failing sources"""
        bad = []
        for I in (self.V if verts is None else verts):
            row = self.add((1, self.mul(self.d, M, I)), (-1, self.mul(M, self.d, I)))
            if row:
                bad.append(I)
        return bad

    def scalar_map(self, poly_of_I):
        return lambda I: {frozenset(I): poly_of_I(I) * self.S.eI(I)}


def cartan(t, n):
    return [t, n]


def parse_word(s):
    s = s.strip()
    if "," in s:
        return tuple(int(x) for x in s.split(","))
    return tuple(int(ch) for ch in s)
