"""
16 -- Task C: the dot lemma through a twin slot (the 2-cell).

For a word u = u'.n with N_n = 1 and a multiplicity-free prefix u', and a central linear form f on C(u)
(f = gamma_n Q_n + g, g central on C(u')), the null-homotopy of f on C(u) = Cone(F_n : C_R -> C_L) is

    K_LR = gamma_n R_n,   K_LL = gamma_n H^Y_div + (1 (x) K_g),   K_RR = gamma_n H^X_div + s_R (K_g (x) 1),
    K_RL = kappa   with   d_R kappa + kappa d_L = - (F K_LL + K_RR F)            (the 2-cell)

(R_n = 14's division edge, H^Y_div / H^X_div = Rules D / X of 16_rules, K_g = Koszul).  This script builds everything
except kappa, checks the three other blocks of [D, K] = f, and solves for kappa (complete homogeneous ansatz), printing a
sparsified solution; with --rule it tests the candidate rule for kappa instead.

    python3 16_twocell.py TYPE RANK RED WORD NEXT      (f = M c0 of the next letter, M least)
"""
import os
import sys
import time
import importlib
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
T = importlib.import_module("16_lib")
L6 = importlib.import_module("06_lib")
RU = importlib.import_module("16_rules")
SV = importlib.import_module("14_solve")
KH = importlib.import_module("14_khom")
log = T.log


class TwoCell:
    def __init__(self, ct, red, word, f_lab):
        self.ct, self.red, self.word = ct, red, list(word)
        self.WY = RU.OneTwin(ct, red, word)
        self.WX = RU.OneTwinX(ct, red, word)
        self.O = self.WY.O
        O = self.O
        self.B = self.WY.B
        B = self.B
        n = O.m
        self.f = B.Rg(f_lab)
        gam = B.expand(self.f, n)
        self.gn = gam[n]
        Qn, _ = B.Q(n)
        self.g = B.Rg(self.f - self.gn * Qn) if self.gn.denominator() == 1 else None
        assert self.g is not None, ("gamma_n not polynomial", self.gn)
        self.gn = B.Rg(self.gn.numerator())
        self.gamg = B.expand(self.g, n - 1)
        for j, x in self.gamg.items():
            assert x.denominator() == 1, ("gamma_%d not polynomial" % j, x)
        self.sR = 1
        self._c = {}

    def D(self, f, I):
        return self.B.to_dot(self.B.Rg(f), self.O.S, self.O.S.labels(I))

    def Kg(self, I):
        """sum_j gamma_j h_j at I (Koszul sign (-1)^{#{i in I : i > j}}), on either half"""
        O, S = self.O, self.O.S
        out = {}
        for j, gj in self.gamg.items():
            if gj == 0 or j in I:
                continue
            J = I | {j}
            el = self.D(gj, I) * ((-1) ** sum(1 for i in I if i > j)) * L6.Dlab(S, S.labels(I), S.labels(J))
            out[J] = out[J] + el if J in out else el
        return {J: x for J, x in out.items() if not x.is_zero()}

    def KLR(self, I):
        if self.O.m in I:
            return {}
        gd = self.D(self.gn, I)
        return {K: gd * x for K, x in self.WY.R(I).items()}

    def KLL(self, I):
        if self.O.m in I:
            return {}
        gd = self.D(self.gn, I)
        return T.addrows({K: gd * x for K, x in self.WY.Hdiv(I).items()}, self.Kg(I))

    def KRR(self, I):
        if self.O.m not in I:
            return {}
        gd = self.D(self.gn, I)
        return T.addrows({K: gd * x for K, x in self.WX.Hdiv(I).items()}, self.Kg(I), coeffs=[1, self.sR])

    def check_blocks(self):
        O = self.O
        z = O.zero
        bad = defaultdict(int)
        for I in O.CL():
            lhs = T.addrows(T.compose(O.dL, self.KLL, I, z), T.compose(self.KLL, O.dL, I, z), T.compose(self.KLR, O.F, I, z))
            if T.addrows(lhs, {I: self.D(self.f, I) * O.eI(I)}, coeffs=[1, -1]):
                bad["LL"] += 1
            if T.addrows(T.compose(O.dL, self.KLR, I, z), T.compose(self.KLR, O.dR, I, z)):
                bad["LR"] += 1
        for I in O.CR():
            lhs = T.addrows(T.compose(O.dR, self.KRR, I, z), T.compose(self.KRR, O.dR, I, z), T.compose(O.F, self.KLR, I, z))
            if T.addrows(lhs, {I: self.D(self.f, I) * O.eI(I)}, coeffs=[1, -1]):
                bad["RR"] += 1
        return dict(bad)

    def Omega(self, I):
        O = self.O
        return T.addrows(T.compose(O.F, self.KLL, I, O.zero), T.compose(self.KRR, O.F, I, O.zero))

    def solve_kappa(self, restrict=None):
        O, S = self.O, self.O.S
        t0 = time.time()
        I0 = frozenset({O.m})
        om0 = None
        # degree of kappa = degree of K (that of K_LR at the empty source)
        el = next(iter(self.KLR(frozenset()).values()))
        off = el.degree(check_if_homogeneous=True) - (S.deg(frozenset()) - S.deg(frozenset({O.m})))
        comps = [(I, K) for I in O.CR() for K in O.CL() if len(K) == len(I) + 1]
        X = SV.Unknown("k", S, comps, off, restrict=restrict)
        sysm = SV.System([X])
        for I in O.CR():
            for K, x in self.Omega(I).items():
                sysm.add_known((I, K), x)
            for V, a in O.dR(I).items():
                for (V2, K), bl in X.basis.items():
                    if V2 != V:
                        continue
                    for i, b in enumerate(bl):
                        sysm.add_var((I, K), sysm.var(X, (V, K), i), a * b)
            for (I2, V), bl in X.basis.items():
                if I2 != I:
                    continue
                for K, a in O.dL(V).items():
                    for i, b in enumerate(bl):
                        sysm.add_var((I, K), sysm.var(X, (I, V), i), b * a)
        x, A, bb = sysm.solve()
        log("  kappa: unknowns %d, equations %d, solvable %s [%.1fs]" % (X.n, len(sysm.keys), x is not None, time.time() - t0))
        if x is None:
            return None
        log("  kernel dim %d" % A.right_kernel_matrix().nrows())
        x = SV.sparsify(sysm, A, bb, x)
        km = sysm.assemble(X, x)
        n = 0
        for (I, K), el in sorted(km.items(), key=lambda t: (len(t[0][0]), sorted(t[0][0]), sorted(t[0][1]))):
            for line in KH.describe(S, I, K, el):
                log("    kappa %s -> %s : %s" % (sorted(I), sorted(K), line))
                n += 1
        log("  %d terms" % n)
        return km


def main(ct, red, word, nxt):
    Bn = T.Bigons(ct, red, list(word) + [nxt])
    e, c0 = Bn.e_c0(len(word) + 1)
    M = RU.least_monomial(Bn, c0, len(word))
    f = M * c0
    log("word %s red %d, next %d: f = M c0, M = %s, f = %s" % ("".join(map(str, word)), red, nxt, M, f))
    TC = TwoCell(ct, red, word, str(f))
    log("  gamma_n = %s, g = %s" % (TC.gn, TC.g))
    for sR in (1, -1):
        TC.sR = sR
        TC.WX._H = {}
        b = TC.check_blocks()
        log("  s_R = %+d: block defects %s" % (sR, b))
        if "RR" not in b:
            break
    TC.solve_kappa()
    return TC


if __name__ == "__main__":
    ct = [sys.argv[1], int(sys.argv[2])]
    main(ct, int(sys.argv[3]), [int(ch) for ch in sys.argv[4]], int(sys.argv[5]))
