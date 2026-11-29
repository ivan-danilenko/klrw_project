"""
18 -- library for proofs/18_gluing_mult2.md (one stack, every colour at most twice).

Own implementation of the objects of 18 from their definitions in the text; only the algebra primitives of
06_lib (Setup: klrw cube, labelled states, psi/phi, brackets D(s -> s'), tree differential) are used.

    import importlib; L18 = importlib.import_module("18_lib")
    O = L18.Stack(["A", 3], 2, (2, 3, 1, 2))

Conventions: a map is a function I -> dict K -> element of e_I A e_K (first-then);  C_L = vertices without m,
C_R = vertices with m.
"""
import os, sys, importlib, itertools
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L6 = importlib.import_module("06_lib")


def log(*a):
    print(*a, flush=True)


class Stack:
    def __init__(self, ct, red, word, base=None):
        if base is None:
            from sage.rings.rational_field import QQ
            base = QQ
        self.S = S = L6.Setup(ct, red, tuple(word), base=base)
        self.ct, self.red, self.word = ct, red, tuple(word)
        self.m = m = S.m
        self.c = S.col(m)
        self.same = [a for a in range(1, m) if S.col(a) == self.c]
        self.zero = S.KLRW.zero()
        self._cache = {}
        # prefix pairs (y, b): equal colour, both < m
        self.ppairs = [(y, b) for y in range(1, m) for b in range(y + 1, m) if S.col(y) == S.col(b)]
        cnt = defaultdict(int)
        for x in self.word:
            cnt[x] += 1
        self.mult2 = all(v <= 2 for v in cnt.values())

    # ---------------------------------------------------------------- vertices
    def CL(self):
        return [I for I in L6.subsets(self.m) if self.m not in I]

    def CR(self):
        return [I for I in L6.subsets(self.m) if self.m in I]

    def adj(self, c1, c2):
        return L6.adjacent(self.S, c1, c2)

    # ---------------------------------------------------------------- linkers
    def linkers(self):
        """slots strictly between a and m of colour adjacent to c"""
        (a,) = self.same
        return [z for z in range(a + 1, self.m) if self.adj(self.S.col(z), self.c)]

    def is_free(self, z):
        """free linker: c(z) != k and no slot y < z, y != a, of colour equal or adjacent to c(z)"""
        (a,) = self.same
        S = self.S
        cz = S.col(z)
        if cz == self.red:
            return False
        for y in range(1, z):
            if y == a:
                continue
            if S.col(y) == cz or self.adj(S.col(y), cz):
                return False
        return True

    # ---------------------------------------------------------------- algebra helpers
    def add(self, *rows, coeffs=None):
        out = defaultdict(lambda: self.zero)
        coeffs = coeffs or [1] * len(rows)
        for row, s in zip(rows, coeffs):
            for K, el in row.items():
                out[K] += s * el
        return {K: v for K, v in out.items() if not v.is_zero()}

    def compose(self, A, B, I):
        """(A then B) at the source I; A, B functions I -> dict."""
        acc = defaultdict(lambda: self.zero)
        for J, a in A(I).items():
            for K, b in B(J).items():
                acc[K] += a * b
        return {K: v for K, v in acc.items() if not v.is_zero()}

    def scal(self, poly, row):
        """left multiplication by a polynomial (in the dot ring, at the source)."""
        return {K: poly * el for K, el in row.items() if not (poly * el).is_zero()}

    def xdot(self, I, slot):
        """the labelled dot variable of the strand at ``slot`` of the vertex I (source end)."""
        lab = self.S.labels(I)
        return self.S.dotvar(lab, list(lab).index(slot) + 1)

    def bracket(self, I, J, sigma):
        """[sigma]_{I -> J}: D(std I -> sigma^{-1} std J), phi at equal-colour crossings (06 Sec. 6.1)."""
        return L6.bracket(self.S, I, J, tuple(sigma))

    def basis_braid(self, I, J, sigma):
        return self.S.term_element(I, J, tuple(sigma))

    @staticmethod
    def eps(I, z):
        return -1 if sum(1 for i in I if i > z) % 2 else 1

    # ---------------------------------------------------------------- differentials
    def dL(self, I):
        assert self.m not in I
        return dict(self.S.d(I))

    def dR(self, I):
        assert self.m in I
        return {K: x for K, x in self.S.d(I).items() if self.m in K}

    def F(self, I):
        assert self.m in I
        return {K: x for K, x in self.S.d(I).items() if self.m not in K}

    def dPhiL(self, I):
        """intertwiner differential of the prefix, 1 (x) d_Phi'  (C_L)"""
        assert self.m not in I
        return {I - {j}: self.S.sign0(I, j) * self.S.Phi(I, j) for j in sorted(I)}

    def dPhiR(self, I):
        """-(d_Phi' (x) 1) on C_R: the sign0 of 06 contains the factor -1 from m > j"""
        assert self.m in I
        return {I - {j}: self.S.sign0(I, j) * self.S.Phi(I, j) for j in sorted(I) if j != self.m}

    # ---------------------------------------------------------------- moves of the strand m
    def Psi(self, I):
        key = ("Psi", I)
        if key not in self._cache:
            S = self.S
            J = I | {self.m}
            self._cache[key] = {J: L6.Dlab(S, S.labels(I), S.labels(J))}
        return self._cache[key]

    def sigma_am(self):
        (a,) = self.same
        sig = list(range(1, self.m + 1))
        sig[a - 1], sig[self.m - 1] = self.m, a
        return tuple(sig)

    def X(self, I):
        """hand-over [(a m)]_{I -> I+m}  (I in C_L)"""
        key = ("X", I)
        if key not in self._cache:
            J = I | {self.m}
            self._cache[key] = {J: self.bracket(I, J, self.sigma_am())}
        return self._cache[key]

    def kappa(self, z, use_bracket=False):
        """kappa(I) = eps_z(I) [(a m)]_{I -> I+{z,m}} if z not in I (I in C_L)."""
        def f(I):
            key = ("kappa", z, use_bracket, I)
            if key not in self._cache:
                out = {}
                if z not in I:
                    K = I | {z, self.m}
                    el = self.bracket(I, K, self.sigma_am()) if use_bracket else self.basis_braid(I, K, self.sigma_am())
                    out[K] = self.eps(I, z) * el
                self._cache[key] = out
            return self._cache[key]
        return f

    def k(self, z):
        kap = self.kappa(z)
        rc = self.S.r(self.c)
        return lambda I: {K: -rc * el for K, el in kap(I).items()}

    def zetap(self, I):
        """zeta' = x_m - x_a at the source (N = 1)"""
        (a,) = self.same
        return self.xdot(I, self.m) - self.xdot(I, a)

    # ---------------------------------------------------------------- Koszul reverse move of a slot z (prefix)
    def Y(self, z, side):
        """reverse elementary move of z (z not in I -> I + z), with the sign eps_z(I) (Koszul), on C_L or C_R."""
        def f(I):
            key = ("Y", z, side, I)
            if key not in self._cache:
                out = {}
                if z not in I:
                    S = self.S
                    J = I | {z}
                    out[J] = self.eps(I, z) * L6.Dlab(S, S.labels(I), S.labels(J))
                self._cache[key] = out
            return self._cache[key]
        return f

    def Pz(self, z, I):
        """labelled bigon of z with every strand inner to it (slots < z and W), at the vertex I"""
        S = self.S
        lab = S.labels(I)
        out = S.D.one()
        for y in list(range(1, z)) + ["W"]:
            out *= L6.qfactor(S, lab, z, y)
        return out

    # ---------------------------------------------------------------- comparison map G' of the prefix (06 Def. 6.2)
    def Gp(self, I):
        """row of G' (prefix pairs only; m a spectator on C_L and C_R)."""
        key = ("Gp", I)
        if key in self._cache:
            return self._cache[key]
        S = self.S
        lab = S.labels(I)
        avail = [(y, b) for (y, b) in self.ppairs if y not in I and b in I]
        out = defaultdict(lambda: self.zero)
        xv = lambda s: S.dotvar(lab, list(lab).index(s) + 1)
        for n in range(len(avail) + 1):
            for F in itertools.combinations(avail, n):
                J = (I - {b for y, b in F}) | {y for y, b in F}
                sigma = list(range(1, self.m + 1))
                img = {b: y for y, b in F}
                for y, b in F:
                    sigma[y - 1], sigma[b - 1] = b, y
                epsF = L6.perm_sign([img.get(s, s) for s in sorted(I)])
                coeff = S.D(epsF)
                for y, b in F:
                    coeff *= -S.r(S.col(y))
                for (y, b) in self.ppairs:
                    if b in I and b not in img:
                        coeff *= xv(y) - xv(b)
                for (y, b), (y2, b2) in itertools.combinations(sorted(F), 2):
                    if y < y2 < b < b2 and self.adj(S.col(y), S.col(y2)):
                        coeff *= self.qpoly(lab, b, y2)
                out[frozenset(J)] += coeff * S.term_element(I, J, sigma)
        res = {K: v for K, v in out.items() if not v.is_zero()}
        self._cache[key] = res
        return res

    def qpoly(self, lab, s, s2):
        return L6.Qpoly(self.S, lab, s, s2)


# ---------------------------------------------------------------------- divisibility
def divide_row(row, poly):
    """row: dict K -> element; divide every coefficient by poly (at the source).  Returns (quotient, n_bad)."""
    q, bad = {}, 0
    for K, el in row.items():
        terms = []
        for b, f in el:
            qq, rr = f.quo_rem(poly)
            if not rr.is_zero():
                bad += 1
                continue
            terms.append((b, qq))
        if terms:
            # rebuild element
            from functools import reduce
            parent = el.parent()
            q[K] = sum((parent.term(b, qq) for b, qq in terms), parent.zero())
    return q, bad


def is_zero_mod(row, poly):
    return divide_row(row, poly)[1] == 0
