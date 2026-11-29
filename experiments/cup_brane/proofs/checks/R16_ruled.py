"""
R16 (referee of 16_one_stack.md) -- Rule D of 16 Sec. 3.1, implemented FROM THE TEXT ALONE (not from 16_rules.py).

Infrastructure used (refereed in R14_15): 14_onestack.OneStack (cube of 06_lib, C_L, C_R, F, d_L, d_R, h, P,
zeta, Euclid), 14_rdiv.Rdiv (the division edge of 14 Def. 3.2 with the innermost free linker).

Text of Rule D (16 Sec. 3.1), N = 1, Same = {a}, z innermost free linker, z' the other linker; for I in C_L:
  D1  a notin I              target I+a, bare move Psi_a      coeff (e/lc_a) kappa(I,a)
  D2  z, z' notin I          target I+z, Psi_z                coeff (e/t_{c,c(z)}) kappa(I,z)
  D3  a, z notin I           target I+z, (a m) both down      coeff r_c lc_a (1 | q(a,z') if z' in I) kappa(I,z)
  D4  a notin I, z or z' in I target I+a, (a m) m up into a  coeff r_c q_4 kappa(I,a)
        q_4 = t_{c,c(y)} if only y in {z,z'} in I;  t_{c,c(z')} q(m,z) + t_{c,c(z)} q(a,z') if both
  (A1) dot completion on the outer member b of a twin pair (y,b), y notin I, b in I, y,b fixed:
        x_b -> x_b + (-1)^{#{i in J: y<i<b}} r_{c(b)} swap(y,b)
  (A2) attached swaps: child T' (exchange set E) gets, for every twin pair (y,b) in the tree state, disjoint
        from E and the moved elements, with exactly one linker xi in E, the child T' o swap(y,b) with
        coeff x r_{c(b)} t_{c(b),c(xi)} (-1)^{#{i in J': y<i<b}} (-1)^{[xi outer member of its pair]}, recursively.
Ambiguities of the text are options:
  emode  = "Q"  (e = x_m-coefficient of Q, as "Q = e x_m + c_0" reads)   | "P" (e = leading coefficient of P)
  a2mode = "keep" (child coefficient = parent coefficient x r t sign)     | "summand" (15's rule: x_xi summand)
           | "off"
  a1kids = apply (A1) also to the (A2) children (default False), and (A2) to the (A1) children (default True).

    sage -python R16_ruled.py TYPE RANK RED WORD [emode=Q] [a2mode=keep] [neg=D1|D2|D3|D4|A1|A2]
"""
import os, sys, time, importlib, itertools
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
O14 = importlib.import_module("14_onestack")
RD14 = importlib.import_module("14_rdiv")
L6 = importlib.import_module("06_lib")


def log(*a):
    print(*a, flush=True)


def twin_pairs(S):
    """consecutive same-colour pairs (y < b) of the word."""
    out = []
    for y in range(1, S.m + 1):
        for b in range(y + 1, S.m + 1):
            if S.col(b) == S.col(y):
                out.append((y, b))
                break
    return out


class MyRuleD:
    def __init__(self, ct, red, word, emode="Q", a2mode="keep", a1kids=False, neg=None, O=None, degfilter=False, a2only=False):
        self.O = O or O14.OneStack(ct, red, word)
        O = self.O
        S = self.S = O.S
        self.m, self.c = O.m, O.c
        assert len(O.same) == 1, "N != 1"
        (self.a,) = O.same
        self.Rd = RD14.Rdiv(O)                 # innermost free linker
        self.z = self.Rd.z
        a, m, c = self.a, self.m, self.c
        lk = [y for y in range(a + 1, m) if L6.adjacent(S, S.col(y), c)]
        assert len(lk) == 2 and self.z in lk, ("linkers", lk)
        self.zp = [y for y in lk if y != self.z][0]
        # lc_a
        if c == S.red:
            inner_adj = [y for y in range(1, a) if L6.adjacent(S, S.col(y), c)]
            assert not inner_adj
            self.lc_a = S.u(c)
        else:
            inner_adj = [y for y in range(1, a) if L6.adjacent(S, S.col(y), c)]
            assert len(inner_adj) == 1, inner_adj
            self.lc_a = S.t(c, S.col(inner_adj[0]))
        self.emode, self.a2mode, self.a1kids, self.neg = emode, a2mode, a1kids, neg
        I0 = frozenset()
        xm = O.xm(I0)
        Q0 = self.Q(I0)
        eQ = Q0.coefficient({xm: 1})
        P0 = O.P(I0)
        eP = P0.polynomial(xm).leading_coefficient()
        self.eQ, self.eP = S.D(eQ), S.D(eP)
        self.e = self.eQ if emode == "Q" else self.eP
        self.pairs = twin_pairs(S)
        self._H = {}
        self.degfilter = degfilter
        self.a2only = a2only
        self.dropped = []
        self._oH = None

    # ----------------------------------------------------------------- helpers
    def Q(self, I):
        O = self.O
        zp = (-1) ** len(O.same) * O.zeta(I)
        q, r = O14.euclid(O.S.D, O.P(I), O.zeta(I) * zp, O.xm(I))
        return q

    def x(self, I, s):
        lab = self.S.labels(I)
        return self.S.dotvar(lab, list(lab).index(s) + 1)

    def q(self, I, s, y):
        S = self.S
        return S.t(S.col(s), S.col(y)) * self.x(I, s) + S.t(S.col(y), S.col(s)) * self.x(I, y)

    @staticmethod
    def kappa(I, s):
        return -1 if sum(1 for i in I if i > s) % 2 else 1

    def div(self, num, den):
        q, r = self.S.D(num).quo_rem(self.S.D(den))
        assert r == 0, (num, den)
        return q

    def term_degree(self, I, t):
        J, sigma, coeff, tag = t
        el = self.S.D(coeff) * self.S.term_element(I, J, sigma)
        return el.degree(check_if_homogeneous=True)

    def right_degree(self, I, t):
        """the degree of a component I -> J of H must be D(I) - D(J) + o_H; o_H from D1 at the empty vertex."""
        S = self.S
        if self._oH is None:
            I0 = frozenset()
            t0 = [x for x in self.base_terms(I0) if x[3] == "D1"][0]
            self._oH = self.term_degree(I0, t0) - (S.deg(I0) - S.deg(t0[0]))
        return self.term_degree(I, t) == S.deg(I) - S.deg(t[0]) + self._oH

    # ----------------------------------------------------------------- the rule
    def base_terms(self, I):
        """list of (J, sigma, coeff, tag)"""
        S, a, m, c, z, zp = self.S, self.a, self.m, self.c, self.z, self.zp
        idt = list(range(1, m + 1))
        ex = list(idt); ex[a - 1], ex[m - 1] = m, a
        T = []
        sg = lambda tag: -1 if self.neg == tag else 1
        if a not in I:
            T.append((I | {a}, tuple(idt), sg("D1") * self.div(self.e, self.lc_a) * self.kappa(I, a), "D1"))
        if z not in I and zp not in I:
            T.append((I | {z}, tuple(idt), sg("D2") * self.div(self.e, S.t(c, S.col(z))) * self.kappa(I, z), "D2"))
        if a not in I and z not in I:
            f = S.D.one() if zp not in I else self.q(I, a, zp)
            T.append((I | {z}, tuple(ex), sg("D3") * S.r(c) * self.lc_a * f * self.kappa(I, z), "D3"))
        if a not in I and (z in I or zp in I):
            if z in I and zp in I:
                q4 = S.t(c, S.col(zp)) * self.q(I, m, z) + S.t(c, S.col(z)) * self.q(I, a, zp)
            else:
                y = z if z in I else zp
                q4 = S.t(c, S.col(y))
            T.append((I | {a}, tuple(ex), sg("D4") * S.r(c) * q4 * self.kappa(I, a), "D4"))
        return T

    def moved(self, I, J, sigma):
        """slots whose strand is permuted or whose state changes"""
        return {s for s in range(1, self.m + 1) if sigma[s - 1] != s or ((s in I) != (s in J))}

    def exchanged(self, sigma):
        return {s for s in range(1, self.m + 1) if sigma[s - 1] != s}

    def A1(self, I, terms):
        S = self.S
        out = []
        for (J, sigma, coeff, tag) in terms:
            out.append((J, sigma, coeff, tag))
            mv = self.moved(I, J, sigma)
            for (y, b) in self.pairs:
                if y in I or b not in I or y in mv or b in mv:
                    continue
                xb = self.x(I, b)
                cb = S.D(coeff).derivative(xb)
                if cb == 0:
                    continue
                sign = (-1) ** sum(1 for i in J if y < i < b)
                if self.neg == "A1":
                    sign = -sign
                s2 = list(sigma); s2[y - 1], s2[b - 1] = b, y
                out.append(((J - {b}) | {y}, tuple(s2), cb * S.r(S.col(b)) * sign, tag + "+A1(%d,%d)" % (y, b)))
        return out

    def linkers_of(self, y, b):
        S = self.S
        return [x for x in range(y + 1, b) if L6.adjacent(S, S.col(x), S.col(b))]

    def A2(self, I, terms):
        if self.a2mode == "off":
            return terms
        S = self.S
        out = list(terms)
        frontier = list(terms)
        seen = set((J, sigma) for (J, sigma, _, _) in terms)
        while frontier:
            new = []
            for (J, sigma, coeff, tag) in frontier:
                E = self.exchanged(sigma)
                if not E:
                    continue
                if self.a2only and "A1" not in tag:
                    continue
                mv = self.moved(I, J, sigma)
                for (y, b) in self.pairs:
                    if y in I or b not in I or y in mv or b in mv or y in E or b in E:
                        continue
                    lk = [x for x in self.linkers_of(y, b) if x in E]
                    if len(lk) != 1:
                        continue
                    xi = lk[0]
                    partner = sigma[xi - 1]
                    outer = 1 if xi > partner else 0
                    sign = (-1) ** sum(1 for i in J if y < i < b) * (-1) ** outer
                    if self.neg == "A2":
                        sign = -sign
                    if self.a2mode == "keep":
                        cc = coeff
                    else:          # 15's rule: from the x_xi summand of a dotted parent
                        cf = S.D(coeff)
                        if cf.degree() <= 0 or cf.is_constant():
                            cc = coeff
                        else:
                            xx = self.x(I, xi)
                            dcoef = cf.derivative(xx)
                            if dcoef == 0:
                                continue
                            cc = self.div(dcoef, S.t(S.col(xi), S.col(b)))
                    s2 = list(sigma); s2[y - 1], s2[b - 1] = b, y
                    J2 = (J - {b}) | {y}
                    key = (J2, tuple(s2))
                    if key in seen:
                        continue
                    seen.add(key)
                    t = (J2, tuple(s2), cc * S.r(S.col(b)) * S.t(S.col(b), S.col(xi)) * sign,
                         tag + "+A2(%d,%d|%d)" % (y, b, xi))
                    if self.degfilter and not self.right_degree(I, t):
                        self.dropped.append((I, t))
                        continue
                    out.append(t)
                    new.append(t)
            frontier = new
        return out

    def terms(self, I):
        T = self.base_terms(I)
        T = self.A1(I, T)
        T = self.A2(I, T)
        if self.a1kids:
            T = self.A1(I, T)
        return T

    def H(self, I):
        I = frozenset(I)
        if I not in self._H:
            S = self.S
            acc = defaultdict(lambda: S.KLRW.zero())
            for (J, sigma, coeff, tag) in self.terms(I):
                acc[frozenset(J)] += S.D(coeff) * S.term_element(I, J, sigma)
            self._H[I] = {J: v for J, v in acc.items() if not v.is_zero()}
        return self._H[I]

    def R(self, I):
        q, bad = self.Rd.R(I)
        assert not bad
        return q

    def defect(self, I):
        O = self.O
        RF = O.compose(self.R, O.F, I)
        dH = O.compose(O.dL, self.H, I)
        Hd = O.compose(self.H, O.dL, I)
        rhs = {I: self.Q(I) * O.eI(I)}
        return O.add(RF, dH, Hd, rhs, coeffs=[1, 1, 1, -1])

    def check(self, verts=None):
        bad = []
        for I in (verts or self.O.CL()):
            if self.defect(I):
                bad.append(I)
        return bad


def parse_opts(args):
    o = {}
    for a in args:
        if "=" in a:
            k, v = a.split("=", 1)
            o[k] = v
    return o


if __name__ == "__main__":
    ct = [sys.argv[1], int(sys.argv[2])]
    red = int(sys.argv[3])
    word = [int(ch) for ch in sys.argv[4]]
    o = parse_opts(sys.argv[5:])
    t0 = time.time()
    W = MyRuleD(ct, red, word, emode=o.get("emode", "Q"), a2mode=o.get("a2mode", "keep"),
                a1kids=o.get("a1kids", "0") == "1", neg=o.get("neg"), degfilter=o.get("deg", "0") == "1",
                a2only=o.get("a2only", "0") == "1")
    bad = W.check()
    if W.degfilter:
        log("  degree filter dropped %d A2 candidates: %s" % (len(W.dropped), sorted(set(t[3] for _, t in W.dropped))))
    log("R16 Rule D (text) %s red %d %s: a=%d z=%d z'=%d eQ=%s eP=%s lc_a=%s opts=%s: fails at %d of %d sources [%.1fs]" % (
        sys.argv[4], red, ct, W.a, W.z, W.zp, W.eQ, W.eP, W.lc_a, o, len(bad), len(W.O.CL()), time.time() - t0))
