"""
16 -- Task C: the dot lemma by recursion on the word (16 section 3.0), and the full one-stack datum for words whose
prefix has twins.

For a stack word u (slots 1..n) and a central linear form f on C(u) with polynomial expansion coefficients (Prop. 1.4):
    K(u, f) on C(u) = Cone(F_n : C_R -> C_L):
        K_LR = gamma_n R_n,      K_LL = gamma_n H^Y_div + iota_L(K(u', g)),
        K_RR = gamma_n H^X_div - iota_R(K(u', g)),      K_RL = kappa_n
    with g = f - gamma_n Q_n;  N_n = 0: R_n = Psi_n, H_div = 0;  N_n = 1: 14's division edge, Rules D / X (16_rules);
    kappa_n = 0 (tested: the R -> L block of [D, K] is checked; if it is not zero the construction reports it).
iota_L / iota_R add the strand n at the far left / right (05 Lemma 3.1; klrw basis braids compatible, 05 section 3).
The Y-datum of w = w'.m:  H^Y = M H_div - iota_L(K(w', M c0)),  M R F + [d_L, H^Y] = M e x_m;  X likewise.

    python3 16_dotrec.py TYPE RANK RED WORD [Y|X]       # full datum of the word, checked
    python3 16_dotrec.py testset                        # every N <= 1 test-set word whose datum is in reach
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
log = T.log
KAPPA = os.environ.get("KAPPA", "transport")     # "transport": 14 section 5.2's 2-cell; "zero": kappa = 0
KAPPA_SIGN = int(os.environ.get("KAPPA_SIGN", "-1"))
XRULE = os.environ.get("XRULE", "sigma")      # "sigma": H^X_div = eps sigma(Rule D) eps (16 section 3.2'); "X": Rule X


def onetwin_x(ct, red, word):
    if XRULE == "sigma":
        SG = importlib.import_module("16_sigma1")
        return SG.OneTwinXsigma(ct, red, word)
    return RU.OneTwinX(ct, red, word)


class Transport:
    """elements of the cube algebra of u' -> that of u = u'.n with the strand n at the far left (L) or right (R)"""

    def __init__(self, Op, O, side):
        self.Op, self.O, self.side = Op, O, side
        self.cn = O.c
        self._v = {}

    def var(self, name):
        if name not in self._v:
            if self.side == "L" and name.startswith("x_"):
                _, c, k = name.split("_")
                if int(c) == self.cn:
                    self._v[name] = self.O.S.D("x_%s_%d" % (c, int(k) + 1))
                else:
                    self._v[name] = self.O.S.D(name)
            else:
                self._v[name] = self.O.S.D(name)
        return self._v[name]

    def vert(self, I):
        return frozenset(I) | ({self.O.m} if self.side == "R" else frozenset())

    def element(self, el, Ip, Kp):
        S = self.O.S
        I, K = self.vert(Ip), self.vert(Kp)
        acc = S.KLRW.zero()
        for b, f in el:
            w = list(b.word())
            if self.side == "L":
                w = [x + 1 for x in w]
            br = S.KLRW.KLRWBraid._element_constructor_(S.state(S.labels(K)), tuple(w))
            assert br.left_state() == S.state(S.labels(I))
            names = f.parent().variable_names()
            cf = S.D.zero()
            for exps, c in f.dict().items():
                mon = S.D(c)
                for nm, e in zip(names, exps):
                    if e:
                        mon *= self.var(nm) ** e
                cf += mon
            acc += S.KLRW.term(br, cf)
        return acc


class DotRec:
    """K(u, f) for a word u: a function vertex -> {vertex: element} with [d, K] = f id on C(u)"""

    def __init__(self, ct, red, word, f_lab, checks=True, depth=0):
        self.ct, self.red, self.word = list(ct), red, list(word)
        self.n = len(word)
        self.O = T.onestack(ct, red, word)
        self.B = T.Bigons(ct, red, word)
        B, O = self.B, self.O
        self.f = B.Rg(str(f_lab))
        self.depth = depth
        gam = B.expand(self.f, self.n)
        gn = gam[self.n]
        assert gn.denominator() == 1, ("gamma_n not polynomial: f not null-homotopic (Prop. 1.4)", gn)
        self.gn = B.Rg(gn.numerator())
        Qn, _ = B.Q(self.n)
        self.g = B.Rg(self.f - self.gn * Qn)
        self.N = len(O.same)
        if self.n == 1:
            self.sub = None
        else:
            self.sub = DotRec(ct, red, word[:-1], self.g, checks=False, depth=depth + 1)
            self.TL = Transport(self.sub.O, O, "L")
            self.TR = Transport(self.sub.O, O, "R")
        if self.N == 0:
            self.WY = self.WX = None
        elif self.N == 1:
            self.WY = RU.OneTwin(ct, red, word)
            self.WX = onetwin_x(ct, red, word)
        else:
            raise AssertionError("N >= 2")
        self._K = {}
        self.kappa_bad = None
        self.kappa_nondiv = None

    def D(self, f, I):
        return self.B.to_dot(self.B.Rg(f), self.O.S, self.O.S.labels(I))

    def Ksub(self, I, side):
        if self.sub is None:
            return {}
        Ip = frozenset(I) - {self.n}
        Tr = self.TL if side == "L" else self.TR
        out = {}
        for Kp, el in self.sub.K(Ip).items():
            K = Tr.vert(Kp)
            out[K] = Tr.element(el, Ip, Kp)
        return out

    def K(self, I):
        I = frozenset(I)
        if I in self._K:
            return self._K[I]
        O, n = self.O, self.n
        gd = self.D(self.gn, I)
        if n not in I:
            if self.N == 0:
                R = O.Psi(I)
                Hd = {}
            else:
                R = self.WY.R(I)
                Hd = self.WY.Hdiv(I)
            out = T.addrows({K: gd * x for K, x in R.items()}, {K: gd * x for K, x in Hd.items()}, self.Ksub(I, "L"))
        else:
            Hd = self.WX.Hdiv(I) if self.N == 1 else {}
            out = T.addrows({K: gd * x for K, x in Hd.items()}, self.Ksub(I, "R"), coeffs=[1, -1])
            if self.N == 1 and KAPPA != "zero":
                out = T.addrows(out, self.kappa(I))
        self._K[I] = out
        return out

    def kappa(self, I):
        """the 2-cell (14 section 5.2): kappa = -zeta^{-1} (h A + B h),  A = iota_L K(u', g) on C_L, B = iota_R K(u', g) on C_R,
        h = 11's transport row at the last slot (C_R -> C_L), division by zeta = prod (x_a - x_n) at the source (exact or
        reported)."""
        O = self.O
        z = O.zero
        A = lambda J: self.Ksub(J, "L") if self.n not in J else {}
        Bf = lambda J: self.Ksub(J, "R") if self.n in J else {}
        om = T.addrows(T.compose(O.h, A, I, z), T.compose(Bf, O.h, I, z))
        zeta = O.zeta(I)
        out = {}
        for K, el in om.items():
            terms = []
            for b, f in el:
                q, r = f.quo_rem(zeta)
                if not r.is_zero():
                    self.kappa_nondiv = (self.kappa_nondiv or 0) + 1
                    continue
                terms.append(O.S.KLRW.term(b, q))
            if terms:
                out[K] = KAPPA_SIGN * sum(terms[1:], terms[0])
        return out

    def check(self):
        """sources where [d, K] != f; and separately the sources where the R -> L block (the 2-cell) is not zero"""
        O = self.O
        z = O.zero
        bad, badRL = [], []
        for I in L6.subsets(self.n):
            lhs = T.addrows(T.compose(O.d, self.K, I, z), T.compose(self.K, O.d, I, z))
            diff = T.addrows(lhs, {I: self.D(self.f, I) * O.eI(I)}, coeffs=[1, -1])
            if diff:
                bad.append(I)
                if self.n in I and any(self.n not in K for K in diff):
                    badRL.append(I)
        return bad, badRL


class FullDatum:
    """the one-stack datum of w = w'.m with the recursive dot lemma on C(w')"""

    def __init__(self, ct, red, word, side="Y", M=None):
        self.side = side
        self.O = T.onestack(ct, red, word)
        O = self.O
        self.B = T.Bigons(ct, red, word)
        B = self.B
        m = O.m
        self.e, self.c0 = B.e_c0(m)
        self.M = RU.least_monomial(B, self.c0, m - 1) if M is None else B.Rg(str(M))
        self.N = len(O.same)
        if self.N == 0:
            self.W = None
        elif self.N == 1:
            self.W = RU.OneTwin(ct, red, word) if side == "Y" else onetwin_x(ct, red, word)
        else:
            raise AssertionError("N >= 2 not covered")
        self.DR = DotRec(ct, red, word[:-1], self.M * self.c0) if m > 1 else None
        if self.DR is not None:
            self.Tr = Transport(self.DR.O, O, "L" if side == "Y" else "R")
        self._H = {}

    def R(self, I):
        O = self.O
        if self.W is None:
            return O.Psi(I) if O.m not in I else {}
        return self.W.R(I)

    def Kw(self, I):
        if self.DR is None:
            return {}
        Ip = frozenset(I) - {self.O.m}
        out = {}
        for Kp, el in self.DR.K(Ip).items():
            out[self.Tr.vert(Kp)] = self.Tr.element(el, Ip, Kp)
        return out

    def H(self, I):
        if I not in self._H:
            O = self.O
            Md = self.B.to_dot(self.M, O.S, O.S.labels(I))
            hd = self.W.Hdiv(I) if self.W is not None else {}
            sg = -1 if self.side == "Y" else 1
            self._H[I] = T.addrows({J: Md * x for J, x in hd.items()}, self.Kw(I), coeffs=[1, sg])
        return self._H[I]

    def check(self):
        O = self.O
        bad = []
        srcs = O.CL() if self.side == "Y" else O.CR()
        dV = O.dL if self.side == "Y" else O.dR
        for I in srcs:
            RF = T.compose(self.R, O.F, I, O.zero) if self.side == "Y" else T.compose(O.F, self.R, I, O.zero)
            Md = self.B.to_dot(self.M, O.S, O.S.labels(I))
            lhs = T.addrows({J: Md * x for J, x in RF.items()}, T.compose(dV, self.H, I, O.zero), T.compose(self.H, dV, I, O.zero))
            rhs = {I: self.B.to_dot(self.M * self.e, O.S, O.S.labels(I)) * O.xm(I) * O.eI(I)}
            if T.addrows(lhs, rhs, coeffs=[1, -1]):
                bad.append(I)
        return bad


def run_word(ct, red, word, side):
    t0 = time.time()
    try:
        FD = FullDatum(ct, red, word, side)
    except AssertionError as e:
        log("  %s %s red %d: not covered (%s)" % (side, "".join(map(str, word)), red, str(e)[:70]))
        return None
    # the dot lemma on the prefix first (with its 2-cell diagnostic)
    if FD.DR is not None:
        bK, bRL = FD.DR.check()
    else:
        bK, bRL = [], []
    bad = FD.check()
    log("  %s %-11s red %d N=%d M=%s: dot lemma on C(w'): [d,K] = M c0 fails at %d (R->L block at %d) of %d; datum fails at %d sources [%.1fs]" % (
        side, "".join(map(str, word)), red, FD.N, FD.M, len(bK), len(bRL), 2 ** (len(word) - 1), len(bad), time.time() - t0))
    return dict(side=side, word="".join(map(str, word)), dot_bad=len(bK), rl_bad=len(bRL), bad=len(bad))


ALLWORDS = False


def testset(maxlen=10):
    out = []
    for side in ("Y", "X"):
        for N in (0, 1):
            words = RU.testset_words(side, N)
            for (w, red), (ct, tag) in sorted(words.items(), key=lambda kv: (len(kv[0][0]), kv[0][0])):
                if (len(set(w[:-1])) == len(w) - 1 and not ALLWORDS) or len(w) > maxlen:
                    continue           # multiplicity-free prefixes: 16_rules.datum_testset
                r = run_word(ct, red, [int(ch) for ch in w], side)
                if r:
                    out.append(r)
    log("SUMMARY dotrec: %d words with twins in the prefix, datum exact %d, dot lemma exact %d" % (
        len(out), sum(1 for r in out if r["bad"] == 0), sum(1 for r in out if r["dot_bad"] == 0)))
    for r in out:
        log("   %s %-11s  dot lemma %s  datum %s" % (r["side"], r["word"], "ok" if r["dot_bad"] == 0 else "FAILS %d (R->L %d)" % (r["dot_bad"], r["rl_bad"]),
                                                    "EXACT" if r["bad"] == 0 else "fails %d" % r["bad"]))
    return out


if __name__ == "__main__":
    if sys.argv[1] == "testset":
        ALLWORDS = "--all" in sys.argv
        testset(int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 10)
    else:
        ct = [sys.argv[1], int(sys.argv[2])]
        run_word(ct, int(sys.argv[3]), [int(ch) for ch in sys.argv[4]], sys.argv[5] if len(sys.argv) > 5 else "Y")
