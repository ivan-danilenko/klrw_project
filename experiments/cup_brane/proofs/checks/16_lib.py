"""
16 -- library for proofs/16_one_stack.md: the one-stack ingredients (rightward edge R, homotopy H of the
renormalised bigon) of a gluing component, extracted from 15's verified data and checked on the cube of
ONE stack word (06_lib.Setup via 14_onestack.OneStack).

Conventions (14 section 0, 16 section 0).  One stack word w = (w_1..w_m), red colour k; C_L = {I : m not in I},
C_R = {I : m in I}; F = components C_R -> C_L of the tree differential; d_L, d_R its components inside C_L, C_R.
    Y-problem (on C_L):   d_L R + R d_R = 0,    mu * R F + d_L H + H d_L = b * x_m          (H : C_L -> C_L, |K| = |I|+1)
    X-problem (on C_R):   d_L R + R d_R = 0,    lam * F R + d_R H + H d_R = a * x_m         (H : C_R -> C_R)
R normalised by: coefficient 1 of the bare move (empty -> {m}) at the source empty.

Two-stack data (12_lib envelopes) -> one stack:
  * Y side = the right stack K'.p of S_J (red kR), sources of S_{J'} with the left block J all in A (U_J = empty);
    the left block and W_L are uncrossed far-left strands: drop them (letters shift, dot indices shift).
  * X side = the left stack J.p of S_{J'} (red kL), sources with the right block K' all in BR (U_K = empty);
    the right block and W_R are uncrossed far-right strands: drop them.  The target b'' (p in BR) is identified
    with C_R of J.p (p up) with the vertex sign (-1)^{|target|} (14 Prop. 1.1, iota).
"""
import os
import sys
import json
import time
import importlib
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
O14 = importlib.import_module("14_onestack")
L6 = importlib.import_module("06_lib")
log = O14.log

_ONE = {}


def onestack(ct, red, word):
    key = (tuple(ct), red, tuple(word))
    if key not in _ONE:
        _ONE[key] = O14.OneStack(list(ct), red, list(word))
    return _ONE[key]


# ------------------------------------------------------------------------------------------ element conversion
class Converter:
    """two-stack element (12_lib Ctx algebra) with an uncrossed block of `nfar` strands + one red strand on one side
    -> element of the one-stack algebra O.S.KLRW.
    side 'Y': the far block is on the LEFT (nfar black strands + W_L): drop the first nfar+1 positions;
              dot x_c_k -> x_c_(k - #far strands of colour c).
    side 'X': the far block is on the RIGHT: drop the last nfar+1 positions; dots unchanged."""

    def __init__(self, O, side, far_colours):
        self.O, self.side = O, side
        self.nfar = len(far_colours)
        self.shift = defaultdict(int)
        if side == "Y":
            for c in far_colours:
                self.shift[c] += 1
        self._names = {}
        self._D = O.S.D

    def _var(self, name):
        if name not in self._names:
            if name.startswith("x_"):
                _, c, k = name.split("_")
                c, k = int(c), int(k)
                k2 = k - self.shift[c]
                assert k2 >= 1, name
                self._names[name] = self._D("x_%d_%d" % (c, k2))
            else:
                self._names[name] = self._D(name)
        return self._names[name]

    def coeff(self, f):
        names = f.parent().variable_names()
        out = self._D.zero()
        for exps, c in f.dict().items():
            mon = self._D(c)
            for nm, e in zip(names, exps):
                if e:
                    mon *= self._var(nm) ** e
            out += mon
        return out

    def element(self, el, I, K):
        """el: two-stack element; I, K: one-stack vertices (source, target)"""
        S = self.O.S
        src, tgt = S.state(S.labels(I)), S.state(S.labels(K))
        acc = S.KLRW.zero()
        for b, f in el:
            w = list(b.word())
            if self.side == "Y":
                off = self.nfar + 1
                assert all(x > off for x in w), ("letter in the far block", w, off)
                w = [x - off for x in w]
            else:
                nloc = S.m + 1
                assert all(x < nloc for x in w), ("letter in the far block", w, nloc)
            br = S.KLRW.KLRWBraid._element_constructor_(tgt, tuple(w))
            assert br.left_state() == src, (I, K, w)
            acc += S.KLRW.term(br, self.coeff(f))
        return acc


# ------------------------------------------------------------------------------------------ one-stack algebra helpers
def compose(f, g, I, zero):
    acc = defaultdict(lambda: zero)
    for J, a in f(I).items():
        for K, b in g(J).items():
            acc[K] += a * b
    return {K: x for K, x in acc.items() if not x.is_zero()}


def addrows(*rows, coeffs=None):
    acc = {}
    coeffs = coeffs or [1] * len(rows)
    for row, c in zip(rows, coeffs):
        for K, x in row.items():
            acc[K] = acc[K] + c * x if K in acc else c * x
    return {K: x for K, x in acc.items() if not x.is_zero()}


def as_fn(M):
    return lambda I: M.get(I, {})


def scal_row(c, row):
    return {K: c * x for K, x in row.items()}


def check_Y(O, R, H, mu, b, sources=None):
    """returns (anti-chain defects of R, defects of mu R F + [d_L, H] - b x_m) as lists of sources"""
    zero = O.zero
    Rf, Hf = as_fn(R), as_fn(H)
    badR, badH = [], []
    for I in (sources or O.CL()):
        if addrows(compose(O.dL, Rf, I, zero), compose(Rf, O.dR, I, zero)):
            badR.append(I)
        lhs = addrows(scal_row(mu, compose(Rf, O.F, I, zero)), compose(O.dL, Hf, I, zero), compose(Hf, O.dL, I, zero))
        rhs = {I: b * O.xm(I) * O.eI(I)}
        if addrows(lhs, rhs, coeffs=[1, -1]):
            badH.append(I)
    return badR, badH


def check_X(O, R, H, lam, a, sources=None):
    """R : C_L -> C_R (anti-chain, checked at C_L sources), H : C_R -> C_R with lam F R + [d_R, H] = a x_m"""
    zero = O.zero
    Rf, Hf = as_fn(R), as_fn(H)
    badR, badH = [], []
    for I in O.CL():
        if addrows(compose(O.dL, Rf, I, zero), compose(Rf, O.dR, I, zero)):
            badR.append(I)
    for I in (sources or O.CR()):
        lhs = addrows(scal_row(lam, compose(O.F, Rf, I, zero)), compose(O.dR, Hf, I, zero), compose(Hf, O.dR, I, zero))
        rhs = {I: a * O.xm(I) * O.eI(I)}
        if addrows(lhs, rhs, coeffs=[1, -1]):
            badH.append(I)
    return badR, badH


def diag_poly(O, row, I):
    """if row = {I: f * e_I} (identity braid), return f, else None"""
    if set(row) != {I}:
        return None if row else O.S.D.zero()
    el = row[I]
    terms = list(el)
    if len(terms) != 1:
        return None
    b, f = terms[0]
    if len(b.word()) != 0:
        return None
    return f


# ------------------------------------------------------------------------------------------ serialisation
def el_to_json(el):
    out = []
    for b, f in el:
        names = f.parent().variable_names()
        for exps, c in f.dict().items():
            out.append(dict(word=list(b.word()), mono={nm: int(e) for nm, e in zip(names, exps) if e}, coeff=str(c)))
    return out


def map_to_json(M):
    return [dict(src=sorted(I), tgt=sorted(K), terms=el_to_json(x)) for I, row in M.items() for K, x in row.items()]


def map_from_json(O, rows):
    S = O.S
    from sage.rings.rational_field import QQ
    M = defaultdict(lambda: defaultdict(lambda: O.zero))
    for r in rows:
        I, K = frozenset(r["src"]), frozenset(r["tgt"])
        tgt = S.state(S.labels(K))
        for t in r["terms"]:
            br = S.KLRW.KLRWBraid._element_constructor_(tgt, tuple(t["word"]))
            assert br.left_state() == S.state(S.labels(I))
            cf = S.D(QQ(t["coeff"]))
            for nm, e in t["mono"].items():
                cf *= S.D(nm) ** e
            M[I][K] += S.KLRW.term(br, cf)
    return {I: {K: x for K, x in row.items() if not x.is_zero()} for I, row in M.items()}


def poly_to_str(f):
    return str(f)


# ------------------------------------------------------------------------------------------ renormalised bigons (14 Lemma 4.1)
class Bigons:
    """labelled polynomial calculus for a stack word (dots X_s labelled by slots, parameters r_c, t_c_c', u_c):
       P_j = q_{jW} prod_{z<j} q_{jz},  Q_j = floor(P_j / (zeta_j zeta'_j)) in X_j  (zeta_j zeta'_j = prod_{a<j, c(a)=c(j)} -(X_a - X_j)^2),
       e_j = leading coefficient, c0_j = Q_j - e_j X_j;  expansion of a linear form in the Q_j (triangular)."""

    def __init__(self, ct, red, word):
        from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing
        from sage.rings.rational_field import QQ
        from degree_model import edges as dynkin_edges
        self.ct, self.red, self.word = list(ct), red, list(word)
        self.n = len(word)
        self.E = dynkin_edges(self.ct)
        from sage.combinat.root_system.cartan_type import CartanType
        cols = sorted(set(word) | {red} | set(CartanType(self.ct).index_set()))
        names = ["r_%d" % c for c in cols] + ["u_%d" % c for c in cols]
        for c in cols:
            for c2 in cols:
                if frozenset((c, c2)) in self.E:
                    names.append("t_%d_%d" % (c, c2))
        names += ["X%d" % s for s in range(1, self.n + 1)]
        self.Rg = PolynomialRing(QQ, names)
        self.K = self.Rg.fraction_field()
        self.X = {s: self.Rg("X%d" % s) for s in range(1, self.n + 1)}

    def col(self, s):
        return self.word[s - 1]

    def adj(self, c, c2):
        return frozenset((c, c2)) in self.E

    def q(self, j, z):
        Rg = self.Rg
        cj = self.col(j)
        if z == "W":
            return Rg("u_%d" % cj) * self.X[j] if cj == self.red else Rg.one()
        cz = self.col(z)
        if cz == cj:
            return Rg("r_%d" % cj) ** 2
        if self.adj(cj, cz):
            return Rg("t_%d_%d" % (cj, cz)) * self.X[j] + Rg("t_%d_%d" % (cz, cj)) * self.X[z]
        return Rg.one()

    def P(self, j):
        p = self.q(j, "W")
        for z in range(1, j):
            p *= self.q(j, z)
        return p

    def same(self, j):
        return [a for a in range(1, j) if self.col(a) == self.col(j)]

    def Q(self, j):
        P = self.P(j)
        zz = self.Rg.one()
        for a in self.same(j):
            zz *= -(self.X[a] - self.X[j]) ** 2
        x = self.X[j]
        Pu = P.polynomial(x)
        Zu = zz.polynomial(x)
        q, r = Pu.quo_rem(Zu)
        back = lambda u: sum((c * x ** i for i, c in enumerate(u.list())), self.Rg.zero())
        return back(q), back(r)

    def e_c0(self, j):
        Qj, _ = self.Q(j)
        x = self.X[j]
        e = Qj.coefficient({x: 1})
        c0 = Qj - e * x
        return e, c0

    def expand(self, f, upto=None):
        """f linear form in X_1..X_upto (default n): f = sum_j gamma_j Q_j (triangular, top-down); returns {j: gamma_j}"""
        upto = upto or self.n
        f = self.K(f)
        gam = {}
        for j in range(upto, 0, -1):
            x = self.X[j]
            num = f.numerator()
            den = f.denominator()
            cj = self.K(num.coefficient({x: 1})) / self.K(den)
            Qj, _ = self.Q(j)
            e = Qj.coefficient({x: 1})
            g = cj / self.K(e)
            gam[j] = g
            f = f - g * self.K(Qj)
        assert f == 0, ("expansion remainder", f)
        return gam

    def to_dot(self, f, S, lab):
        """labelled polynomial -> element of S.D at the labelled state lab (X_s -> dot on the strand labelled s)"""
        sub = {}
        for s in range(1, self.n + 1):
            if s in lab:
                sub[self.X[s]] = S.dotvar(lab, list(lab).index(s) + 1)
        out = S.D.zero()
        names = self.Rg.variable_names()
        for exps, c in f.dict().items():
            mon = S.D(c)
            for nm, e in zip(names, exps):
                if e:
                    if nm.startswith("X"):
                        mon *= sub[self.Rg(nm)] ** e
                    else:
                        mon *= S.D(nm) ** e
            out += mon
        return out
