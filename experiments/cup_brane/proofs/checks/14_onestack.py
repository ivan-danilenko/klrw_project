"""
14 -- one-stack objects for the Y part of a gluing step (proofs/14_gluing_division.md section 1).

A stack word w = (w_1, ..., w_m) (innermost first) with red colour `red`; m = the outermost (last) slot.
06_lib.Setup gives the klrw cube C(w).  Notation:
    C_L = vertices I with m not in I (strand m at the far left),  C_R = vertices with m in I,
    F   = the components C_R -> C_L of the tree differential,  d_L / d_R = its components inside C_L / C_R,
    Psi(I) : I -> I + m  (I in C_L) the rightward natural move of m (phi at every same-colour crossing),
    h      = 11's transport row at the last step (C_R -> C_L, diagonal zeta excluded),
    zeta(I) = prod_{a < m, c(a) = c(m)} (x_a - x_m)  (labelled dots at the source; on C_L and C_R),
    P(I)    = prod_{z != m} q_{m z}  (the labelled bigon of m with all other strands, red included).

    python3 14_onestack.py identity TYPE RANK RED WORD      # check  zeta Psi F + d_L (Psi h) + (Psi h) d_L = P  on C_L
"""
import os
import sys
import time
import importlib
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L6 = importlib.import_module("06_lib")
TR = importlib.import_module("11_transport")


def log(*a):
    print(*a, flush=True)


class OneStack:
    def __init__(self, ct, red, word, base=None):
        if base is None:
            from sage.rings.rational_field import QQ
            base = QQ
        self.S = L6.Setup(ct, red, tuple(word), base=base)
        S = self.S
        self.m = S.m
        self.c = S.col(self.m)
        self.same = [a for a in range(1, self.m) if S.col(a) == self.c]
        self.zero = S.KLRW.zero()
        self._h = {}
        self._psi = {}

    # -- vertex sets
    def CL(self):
        return [I for I in L6.subsets(self.m) if self.m not in I]

    def CR(self):
        return [I for I in L6.subsets(self.m) if self.m in I]

    # -- maps (dict target -> element)
    def d(self, I):
        return self.S.d(I)

    def dL(self, I):
        return {K: x for K, x in self.S.d(I).items()}       # I in C_L: all components stay in C_L

    def dR(self, I):
        return {K: x for K, x in self.S.d(I).items() if self.m in K}

    def F(self, I):
        return {K: x for K, x in self.S.d(I).items() if self.m not in K}

    def h(self, I):
        if I not in self._h:
            row = TR.transport_row(self.S, I, self.m)
            self._h[I] = {K: x for K, x in row.items() if K != I}
        return self._h[I]

    def Psi(self, I):
        """I in C_L -> {I + m: rightward natural move}"""
        if I not in self._psi:
            S = self.S
            J = I | {self.m}
            self._psi[I] = {J: L6.Dlab(S, S.labels(I), S.labels(J))}
        return self._psi[I]

    def zeta(self, I, lab=None):
        S = self.S
        lab = S.labels(I) if lab is None else lab
        z = S.D.one()
        for a in self.same:
            z *= S.dotvar(lab, list(lab).index(a) + 1) - S.dotvar(lab, list(lab).index(self.m) + 1)
        return z

    def xm(self, I):
        S = self.S
        lab = S.labels(I)
        return S.dotvar(lab, list(lab).index(self.m) + 1)

    def P(self, I):
        S = self.S
        lab = S.labels(I)
        p = S.D.one()
        for z in lab:
            if z != self.m:
                p *= L6.qfactor(S, lab, self.m, z)
        return p

    def eI(self, I):
        return self.S.eI(I)

    # -- algebra of maps
    def compose(self, f, g, I):
        """(f then g) out of I; f, g: functions vertex -> dict"""
        acc = defaultdict(lambda: self.zero)
        for J, a in f(I).items():
            for K, b in g(J).items():
                acc[K] += a * b
        return {K: x for K, x in acc.items() if not x.is_zero()}

    @staticmethod
    def add(*rows, coeffs=None):
        acc = {}
        coeffs = coeffs or [1] * len(rows)
        for row, c in zip(rows, coeffs):
            for K, x in row.items():
                acc[K] = acc[K] + c * x if K in acc else c * x
        return {K: x for K, x in acc.items() if not x.is_zero()}


def identity_check(ct, red, word, verbose=True, negctrl=None):
    """zeta Psi F + d_L (Psi h) + (Psi h) d_L = P on C_L (every source I in C_L).
    negctrl: None, "noH" (drop the Psi h terms), "sign" (Psi h with the opposite sign)."""
    O = OneStack(ct, red, word)
    S = O.S
    t0 = time.time()
    bad = 0
    PsiH = lambda I: O.compose(O.Psi, O.h, I)
    for I in O.CL():
        zPsi = lambda V: {J: O.zeta(V) * x for J, x in O.Psi(V).items()}
        a = O.compose(zPsi, O.F, I)
        b = O.compose(O.dL, PsiH, I)
        c = O.compose(PsiH, O.dL, I)
        if negctrl == "noH":
            lhs = a
        elif negctrl == "sign":
            lhs = O.add(a, b, c, coeffs=[1, -1, -1])
        else:
            lhs = O.add(a, b, c)
        rhs = {I: O.P(I) * O.eI(I)}
        diff = O.add(lhs, rhs, coeffs=[1, -1])
        if diff:
            bad += 1
            if verbose and bad <= 3:
                log("   defect at", sorted(I), {tuple(sorted(K)): str(x)[:200] for K, x in diff.items()})
    log("identity %s red %s word %s%s: %d sources, %d bad [%.1fs]" % (ct, red, "".join(map(str, word)), " (negctrl %s)" % negctrl if negctrl else "", len(O.CL()), bad, time.time() - t0))
    return bad


# ------------------------------------------------------------------------------------------ division with remainder
def euclid(D, f, g, x):
    """f = g q + r in D with deg_x r < deg_x g (g monic in x up to a sign): returns (q, r)"""
    if f.is_zero():
        return D.zero(), D.zero()
    fu, gu = f.polynomial(x), g.polynomial(x)
    lc = gu.leading_coefficient()
    assert lc in (1, -1), lc
    q, r = fu.quo_rem(gu)
    back = lambda u: sum((D(c) * x ** i for i, c in enumerate(u.list())), D.zero())
    return back(q), back(r)


def quo_rem_row(O, I, row, g):
    """Euclidean division (in x_m at the source I, a vertex of C_L or C_R) of every coefficient of a row
    (dict K -> element, dots at the source) by the polynomial g; returns (quotient row, remainder row)."""
    KL = O.S.KLRW
    x = O.xm(I)
    qrow, rrow = {}, {}
    for K, el in row.items():
        qt, rt = [], []
        for b, f in el:
            q, r = euclid(O.S.D, f, g, x)
            if not q.is_zero():
                qt.append(KL.term(b, q))
            if not r.is_zero():
                rt.append(KL.term(b, r))
        if qt:
            qrow[K] = sum(qt[1:], qt[0])
        if rt:
            rrow[K] = sum(rt[1:], rt[0])
    return qrow, rrow


class Ydiv:
    """the Y-side data of the last slot by Euclidean division in x_m (14 section 2):
         R   = quo(Psi, zeta')           (zeta' = prod (x_m - x_a), monic in x_m)
         H   = quo(Psi h, zeta zeta')
         E0  = quo(zeta Psi_rem F, zeta zeta')
         Q   = quo(P, zeta zeta')
       claim: R F + d_L H + H d_L + E0 = Q   on C_L."""

    def __init__(self, O):
        self.O = O
        self._R, self._Rrem, self._H, self._E0 = {}, {}, {}, {}

    def zp(self, I):
        O = self.O
        return (-1) ** len(O.same) * O.zeta(I)

    def R(self, I):
        if I not in self._R:
            self._R[I], self._Rrem[I] = quo_rem_row(self.O, I, self.O.Psi(I), self.zp(I))
        return self._R[I]

    def Rrem(self, I):
        self.R(I)
        return self._Rrem[I]

    def H(self, I):
        if I not in self._H:
            O = self.O
            row = O.compose(O.Psi, O.h, I)
            self._H[I], _ = quo_rem_row(O, I, row, O.zeta(I) * self.zp(I))
        return self._H[I]

    def E0(self, I):
        if I not in self._E0:
            O = self.O
            row = {K: O.zeta(I) * x for K, x in O.compose(self.Rrem, O.F, I).items()}
            self._E0[I], _ = quo_rem_row(O, I, row, O.zeta(I) * self.zp(I))
        return self._E0[I]

    def Q(self, I):
        O = self.O
        q, _ = euclid(O.S.D, O.P(I), O.zeta(I) * self.zp(I), O.xm(I))
        return q


def ydiv_check(ct, red, word):
    O = OneStack(ct, red, word)
    Y = Ydiv(O)
    t0 = time.time()
    bad, bad0, e0nz = 0, 0, 0
    for I in O.CL():
        RF = O.compose(Y.R, O.F, I)
        comm = O.add(O.compose(O.dL, Y.H, I), O.compose(Y.H, O.dL, I))
        lhs = O.add(RF, comm, Y.E0(I))
        rhs = {I: Y.Q(I) * O.eI(I)}
        if O.add(lhs, rhs, coeffs=[1, -1]):
            bad += 1
        if O.add(RF, comm, rhs, coeffs=[1, 1, -1]):
            bad0 += 1
        if Y.E0(I):
            e0nz += 1
    # R anti-chain:  d_L R + R d_R = 0
    badR = sum(1 for I in O.CL() if O.add(O.compose(O.dL, Y.R, I), O.compose(Y.R, O.dR, I)))
    log("ydiv %s red %s word %s: R anti-chain defects %d; RF + [d,H] + E0 = Q: %d bad; without E0: %d bad; E0 != 0 at %d of %d sources; Q(empty) = %s [%.1fs]"
        % (ct, red, "".join(map(str, word)), badR, bad, bad0, e0nz, len(O.CL()), Y.Q(frozenset()), time.time() - t0))
    return O, Y


if __name__ == "__main__":
    if sys.argv[1] == "ydiv":
        ydiv_check([sys.argv[2], int(sys.argv[3])], int(sys.argv[4]), [int(ch) for ch in sys.argv[5]])
    if sys.argv[1] == "identity":
        ct = [sys.argv[2], int(sys.argv[3])]
        red = int(sys.argv[4])
        word = [int(ch) for ch in sys.argv[5]]
        identity_check(ct, red, word)
        if "--negctrl" in sys.argv:
            identity_check(ct, red, word, verbose=False, negctrl="noH")
            identity_check(ct, red, word, verbose=False, negctrl="sign")

