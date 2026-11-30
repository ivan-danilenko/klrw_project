"""
23, round 7 -- hyperbolic stalks of IC sheaves of T-stable affine cones by recursion over the blow-up of the vertex
(no resolution needs to be found by hand).

Setting.  C = V(I) in an affine space with coordinates x_k of pairwise distinct, non-proportional T-weights w_k; C is a
cone: some cocharacter nu has <nu, w_k> > 0 for every coordinate in the support of C.  lambda a generic cocharacter.
eta(C) := sum_i dim H^i_c(C^-, IC(C)) t^i at the vertex 0 (C^- the repelling set of lambda; IC = Q[d] on the smooth part,
so a smooth point with r repelling of d directions gives t^(2r - d)), as in 23 sections 9.2 and 20.3.

Lemma 23.1 (recursion) [proved, from standard facts].  Let Y = (C \\ 0)/nu (a projective variety of dimension d - 1 with at
most finite quotient singularities along the nu-action), Chat -> C the (weighted) blow-up of the vertex, with exceptional
divisor Y.  Then
    eta(C) = sum_{y in Y^T} t^{e(y)} eta(C_y, lambda_y)  -  t^{-d} (IP_Y - l)(t^2),
where Y^T = the coordinate axes contained in C; C_y = C cap {x_y = 1} (a slice to the nu-orbit through e_y, with the
torus ker w_y); lambda_y = lambda - (<lambda, w_y>/<nu, w_y>) nu (the action of lambda on Y near y); e(y) = +1 if
<lambda, w_y> < 0 (the fibre of Chat -> Y at y is repelling), else -1; IP_Y = t^{d-1} sum_y eta(C_y, lambda_y) (Kirwan /
Braden: BB decomposition of IH(Y) into hyperbolic stalks, by purity), and l(s) = the stalk of IC(C) at 0 = the primitive
part of IP_Y in degrees s^k, 2k <= d - 1 (Gysin sequence of the link, hard Lefschetz for IH(Y) and the ample class of the
nu-bundle).
Proof.  The decomposition theorem for the proper birational Chat -> C (an isomorphism off 0): pi_* IC(Chat) = IC(C) plus a
skyscraper at 0 whose graded dimension is H^*(Y, IC(Chat)|_Y) minus the stalk of IC(C) at 0; IC(Chat)|_Y = IC(Y)[1]
(Chat is locally Y x line, rationally; the finite stabilisers lie in the connected torus and act trivially on cohomology).
Hyperbolic localisation commutes with proper push-forward (Braden), is additive, sends the skyscraper to its stalk, and on
Chat it is the sum over the T-fixed points of Chat over 0 (the points of Y^T; T-fixed points of Y are isolated because the
weights are pairwise non-proportional), where Chat is locally C_y x (fibre line).  The stalk of IC(C) at the vertex is the
truncation of the link cohomology, which is the primitive IH of Y in degrees < d (Gysin sequence of the Seifert bundle
link -> Y + hard Lefschetz for IH(Y)). ∎  Smooth cones (Zariski tangent space of dimension d at 0) end the recursion with
t^(2r - d).  Each C_y is again a cone if some cocharacter of ker w_y is positive on the weights of its support (checked by a
linear program at every step; the recursion stops with an error otherwise).

    sage -python 23_etarec.py --test-gr36        validation of Lemma 23.1 itself: at all 2778 singular (component, point)
                                                 pairs of Gr(3,6), the recursion eta() alone (no toric lemma, no small
                                                 resolution) applied factor-wise (free directions by the smooth formula,
                                                 eta() on each singular factor, Kuenneth) against round 6's eta (toric
                                                 lemma 20.1, small resolutions), 23_data/gr36_eta.json.  Refusals of the
                                                 recursion (ValueError / AssertionError: non-isolated fixed points, not a
                                                 cone, ...) are caught and counted, not fatal; the result is
                                                 agree / refused / DIFFER per factor kind (vars, dim).
    sage -python 23_etarec.py --test-gr36 --whole-cone   the same, eta() applied to the whole local cone (free directions and
                                                 all factors at once) instead of factor-wise.
[After R23g (E1b): the round-7 version of --test-gr36 applied eta() to the whole local cone and stopped at the first
refused pair (R23g_logs/etarec_test_gr36.log); the cited 8612/8612 validation was 23_ipcomp.py's pipeline, which at
Gr(3,6) used no blow-up step.  Fixed in the R23g repair pass.]
Computation over GF(32003).
"""
import sys
import os
import json
import importlib.util
import itertools
import time
from fractions import Fraction
from collections import Counter
from sage.all import GF, PolynomialRing, QQ, RR, MixedIntegerLinearProgram, vector

HERE = os.path.dirname(os.path.abspath(__file__))
PR = 32003
STATS = Counter()


# ---------------------------------------------------------------- Laurent polynomials in t as Counter {exp: coeff}
def tshift(a, e):
    return Counter({k + e: v for k, v in a.items()})


def tadd(a, b, sign=1):
    out = Counter(a)
    for k, v in b.items():
        out[k] += sign * v
    return Counter({k: v for k, v in out.items() if v != 0})


def pair(l, w):
    return sum(Fraction(x) * Fraction(y) for x, y in zip(l, w))


def positive_cocharacter(ws, ortho):
    """a rational vector nu with <nu, w> >= 1 for w in ws and <nu, o> = 0 for o in ortho, or None"""
    if not ws:
        return [Fraction(0)] * (len(ortho[0]) if ortho else 0)
    n = len(ws[0])
    p = MixedIntegerLinearProgram(maximization=False, solver="GLPK")
    v = p.new_variable(real=True)
    for w in ws:
        p.add_constraint(sum(w[i] * v[i] for i in range(n)) >= 1)
    for o in ortho:
        p.add_constraint(sum(o[i] * v[i] for i in range(n)) == 0)
    p.set_objective(sum(v[i] for i in range(n)) * 0)
    try:
        p.solve()
    except Exception:
        return None
    val = p.get_values(v)
    nu = [RR(val[i]).nearby_rational(max_denominator=10 ** 6) for i in range(n)]
    nu = [Fraction(int(x.numerator()), int(x.denominator())) for x in nu]
    # project onto ker(ortho) exactly (the LP solution satisfies it up to rounding)
    nu = project(nu, ortho)
    if not (all(pair(nu, w) > 0 for w in ws)):
        return None
    # perturb inside ker(ortho) so that lambda - c nu is generic (positivity kept by shrinking the perturbation)
    import random
    rng = random.Random(len(ws) * 1000 + len(ortho))
    r = project([Fraction(rng.randint(-50, 50)) for _ in range(n)], ortho)
    delta = Fraction(1, 7)
    while not all(pair([a + delta * b for a, b in zip(nu, r)], w) > 0 for w in ws):
        delta /= 2
    return [a + delta * b for a, b in zip(nu, r)]


def project(x, ortho):
    """orthogonal projection of x onto the common kernel of the vectors in ortho (exact)"""
    if not ortho:
        return list(x)
    from sage.all import matrix as smat
    M = smat(QQ, [[QQ(a) for a in o] for o in ortho])
    B = M.right_kernel().basis_matrix()          # rows span ker
    if B.nrows() == 0:
        return [Fraction(0)] * len(x)
    xv = vector(QQ, [QQ(a.numerator) / QQ(a.denominator) for a in x])
    coef = (B * B.transpose()).solve_right(B * xv)
    y = B.transpose() * coef
    return [Fraction(int(c.numerator()), int(c.denominator())) for c in y]


class Cone:
    """C = V(gens) in the coordinates `coords` (strings) with weights W[coord] (integer vectors); ortho = the weights
    already fixed to 1 (the torus acting is their common kernel)."""

    def __init__(self, coords, gens, W, ortho):
        self.coords = list(coords)
        self.W = W
        self.ortho = list(ortho)
        if self.coords:
            self.R = PolynomialRing(GF(PR), self.coords, order="degrevlex")
            I = self.R.ideal([self.R(g) for g in gens]) if gens else self.R.ideal([self.R(0)])
            self.G = [g for g in I.groebner_basis() if g != 0]
            self.I = self.R.ideal(self.G) if self.G else self.R.ideal([self.R(0)])
        else:
            self.R = None
            self.G = []
            self.I = None

    def reduce_support(self):
        """drop coordinates that vanish on C (degree-1 monomials in the GB)"""
        zero = set()
        for g in self.G:
            if g.degree() == 1 and len(g.monomials()) == 1:
                zero.add(str(g.variables()[0]))
        if not zero:
            return self
        keep = [c for c in self.coords if c not in zero]
        sub = {self.R(c): 0 for c in zero}
        gens = [str(g.subs(sub)) for g in self.G]
        gens = [g for g in gens if g != "0"]
        return Cone(keep, gens, self.W, self.ortho)



def _tmul(a, b):
    out = Counter()
    for e1, c1 in a.items():
        for e2, c2 in b.items():
            out[e1 + e2] += c1 * c2
    return Counter({e: c for e, c in out.items() if c != 0})


def _proj(ws, ortho):
    """orthogonal projection of the weight vectors onto span(ortho)^perp (exact; the characters of ker(ortho))"""
    fr = lambda q: Fraction(int(QQ(q).numerator()), int(QQ(q).denominator()))
    if not ortho:
        return [[fr(x) for x in w] for w in ws]
    from sage.all import matrix as smat, vector as svec
    O = smat(QQ, [[QQ(x) for x in o] for o in ortho])
    B = O.row_space().basis_matrix()
    G = (B * B.transpose()).inverse()
    out = []
    for w in ws:
        v = svec(QQ, [QQ(x) for x in w])
        out.append([fr(x) for x in (v - B.transpose() * (G * (B * v)))])
    return out


def _rank(ws, ortho=()):
    from sage.all import matrix as smat
    P = _proj(ws, ortho)
    return smat(QQ, P).rank() if P else 0


def normalize(coords, gens):
    """(1) eliminate graph coordinates: a generator c*x - h with x not occurring in h (c a non-zero constant) shows that
    the projection forgetting x is an isomorphism of C onto its image (equivariant: x and h have the same weight);
    (2) split into variable-disjoint factors.  Returns a list of (coords, gens) factors (gens empty = affine space)."""
    coords = list(coords)
    gens = list(gens)
    changed = True
    while changed and coords:
        changed = False
        R = PolynomialRing(GF(PR), coords, order="degrevlex")
        G = [g for g in R.ideal([R(g) for g in gens]).groebner_basis() if g != 0] if gens else []
        for g in G:
            for v in g.variables():
                if g.degree(v) != 1:
                    continue
                co = g.coefficient({v: 1})
                if not co.is_constant() or co == 0:
                    continue
                h = g - co * v
                if v in h.variables():
                    continue
                val = -h / co
                rest = [str(x) for x in R.gens() if x != v]
                G2 = [f.subs({v: val}) for f in G if f != g]
                G2 = [f for f in G2 if f != 0]
                coords = rest
                gens = [str(f) for f in G2]
                changed = True
                break
            if changed:
                break
        if not changed:
            gens = [str(g) for g in G]
    if not coords:
        return []
    R = PolynomialRing(GF(PR), coords, order="degrevlex")
    G = [R(g) for g in gens]
    par = {v: v for v in coords}

    def f(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    for g in G:
        vs = [str(v) for v in g.variables()]
        for v in vs[1:]:
            par[f(v)] = f(vs[0])
    groups = {}
    for v in coords:
        groups.setdefault(f(v), []).append(v)
    out = []
    for r, vs in groups.items():
        gs = [str(g) for g in G if g.variables() and str(g.variables()[0]) in vs]
        out.append((vs, gs))
    return out


def eta(coords, gens, W, lam, ortho=(), depth=0):
    """hyperbolic stalk (Counter in t) of IC(C) at 0 for the cone C = V(gens)"""
    if depth > 0 and coords and os.environ.get("ETAREC_NORMALIZE"):      # opt-in (not validated; slow on D')
        facs = normalize(coords, gens)
        if len(facs) != 1 or len(facs[0][0]) != len(coords):
            out = Counter({0: 1})
            for vs, gs in facs:
                if not gs:
                    out = _tmul(out, smooth_eta_w([W[v] for v in vs], lam))
                elif all(len(PolynomialRing(GF(PR), vs)(g).monomials()) <= 2 for g in gs) and \
                        _rank([W[v] for v in vs], ortho) == PolynomialRing(GF(PR), vs).ideal(gs).dimension():
                    out = _tmul(out, toric_eta(vs, gs, W, lam, ortho))
                else:
                    out = _tmul(out, eta(vs, gs, W, lam, ortho, depth))
            return out
    C = Cone(coords, gens, W, ortho).reduce_support()
    if not C.coords:
        return Counter({0: 1})
    if C.G and C.I.is_one():
        raise ValueError("empty cone")
    d = C.I.dimension() if C.G else len(C.coords)
    # Zariski tangent space at 0 = kernel of the linear parts of the generators.  The generators are homogeneous for the
    # current torus, so each linear part involves coordinates of one weight (on that torus); a basis of the span of the
    # linear parts in echelon form has the weights of its pivot coordinates.
    from sage.all import matrix as smat
    rows = []
    for g in C.G:
        v = [g.monomial_coefficient(C.R(c)) for c in C.coords]
        if any(x != 0 for x in v):
            rows.append(v)
    if rows:
        Lm = smat(GF(PR), rows).echelon_form()
        piv = Lm.pivots()
    else:
        piv = ()
    tdim = len(C.coords) - len(piv)
    assert tdim >= d, "tangent dimension below dimension"
    if tdim == d:
        lv = [pair(lam, W[c]) for c in C.coords]
        assert sum(1 for v in lv if v == 0) == sum(1 for i in piv if lv[i] == 0), "lambda not generic"
        r = sum(1 for v in lv if v < 0) - sum(1 for i in piv if lv[i] < 0)
        STATS["smooth"] += 1
        return Counter({2 * r - d: 1})
    ws = [W[c] for c in C.coords]
    nu = positive_cocharacter(ws, list(C.ortho))
    if nu is None:
        raise ValueError("not a cone at depth %d" % depth)
    # Lemma 23.1 needs isolated fixed points of the current torus on Y: coordinates whose weights are proportional on the
    # current torus (= ker of the weights fixed to 1) must not be simultaneously non-zero on C (with the others zero)
    from sage.all import matrix as smat
    ro = smat(QQ, [[QQ(x) for x in o] for o in C.ortho]).rank() if C.ortho else 0
    for i, c in enumerate(C.coords):
        for c2 in C.coords[i + 1:]:
            M = smat(QQ, [[QQ(x) for x in W[c]], [QQ(x) for x in W[c2]]] + [[QQ(x) for x in o] for o in C.ortho])
            if M.rank() <= ro + 1:
                sub0 = {C.R(v): 0 for v in C.coords if v not in (c, c2)}
                Gr = [g.subs(sub0) for g in C.G]
                Gr = [g for g in Gr if g != 0]
                prod_ = C.R(c) * C.R(c2)
                if not Gr or prod_ not in C.R.ideal(Gr).radical():
                    raise ValueError("non-isolated fixed points on Y (proportional weights %s, %s) at depth %d" % (c, c2, depth))
    STATS["blowup"] += 1
    # fixed points of Y: coordinate axes in C
    axes = []
    for c in C.coords:
        pt = {C.R(v): (1 if v == c else 0) for v in C.coords}
        if all(g.subs(pt) == 0 for g in C.G):
            axes.append(c)
    tot = Counter()
    sumY = Counter()
    for y in axes:
        wy = W[y]
        ly = [x - pair(lam, wy) / pair(nu, wy) * z for x, z in zip(lam, nu)]
        others = [c for c in C.coords if c != y]
        # isolated lambda-fixed points on Y: the ratios <lambda, w>/<nu, w> are pairwise distinct (<=> lambda_y != 0 on
        # the other coordinates); this fails only if two weights are proportional on the current torus
        assert all(pair(ly, W[c]) != 0 for c in others), "lambda_y not generic (proportional weights on the subtorus)"
        sub = {C.R(y): 1}
        gy = [str(g.subs(sub)) for g in C.G]
        gy = [g for g in gy if g != "0"]
        ey = eta(others, gy, W, ly, list(C.ortho) + [wy], depth + 1)
        sumY = tadd(sumY, ey)
        e = 1 if pair(lam, wy) < 0 else -1
        assert pair(lam, wy) != 0
        tot = tadd(tot, tshift(ey, e))
    # IP of Y (degree d - 1) in s = t^2
    IPY = tshift(sumY, d - 1)
    assert all(k % 2 == 0 for k in IPY), ("IP_Y odd", IPY)
    ip = [IPY.get(2 * i, 0) for i in range(d)]
    assert ip == ip[::-1], ("IP_Y not palindromic", ip)
    ell = []
    for k in range(d):
        if 2 * k <= d - 1:
            ell.append(ip[k] - (ip[k - 1] if k > 0 else 0))
    sky = Counter()
    for k in range(d):
        c = ip[k] - (ell[k] if k < len(ell) else 0)
        if c:
            sky[2 * k - d] += c
    out = tadd(tot, sky, -1)
    assert all(v > 0 for v in out.values()), ("negative eta", out)
    return out


_G6 = None


def toric_eta(coords, gens, W, lam, ortho=()):
    """Lemma 20.1 (round 6) for a binomial prime ideal whose coordinate weights have rank = dim: the hyperbolic stalk from
    the orbit stratification of the repelling set and Stanley's toric g-polynomials (faces / g from 23_gr36eta.py)."""
    global _G6
    if _G6 is None:
        spec = importlib.util.spec_from_file_location("g36eta", os.path.join(HERE, "23_gr36eta.py"))
        _G6 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_G6)
    ws = _proj([list(W[c]) for c in coords], ortho)
    faces, d = _G6.cone_faces(ws)
    g = _G6.toric_g_all(faces, d)
    lv = [pair(lam, w) for w in ws]
    assert all(v != 0 for v in lv), "lambda not generic (toric)"
    out = Counter()
    for F, dimF in faces.items():
        if not all(lv[i] < 0 for i in F):
            continue
        sm1 = [1]
        for _ in range(dimF):
            sm1 = [x - y for x, y in zip([0] + sm1, sm1 + [0])]
        for i, c in enumerate(sm1):
            for j, c2 in enumerate(g[F]):
                out[i + j] += c * c2
    out = Counter({e: c for e, c in out.items() if c != 0})
    assert all(c > 0 for c in out.values()), "negative coefficient in toric eta"
    STATS["toric"] += 1
    return Counter({2 * e - d: c for e, c in out.items()})


def smooth_eta_w(ws, lam):
    r = sum(1 for w in ws if pair(lam, w) < 0)
    assert all(pair(lam, w) != 0 for w in ws)
    return Counter({2 * r - len(ws): 1})


def typeA_grid(coords, W):
    """type A: every coordinate weight is e_row - e_col; return the grid (rows, cols, entry map) or None"""
    ent = {}
    for c in coords:
        w = list(W[c])
        pos = [i for i, x in enumerate(w) if x == 1]
        neg = [i for i, x in enumerate(w) if x == -1]
        if len(pos) != 1 or len(neg) != 1 or any(x not in (0, 1, -1) for x in w):
            return None
        ent[(pos[0], neg[0])] = c
    rows = sorted(set(r for r, _ in ent))
    cols = sorted(set(c for _, c in ent))
    return rows, cols, ent


def typeA_det_eta(coords, gens, W, lam):
    """round 6's small resolutions, with weights of any rank: {det = 0} of a 3x3 grid of coordinates (L in ker A; also
    the transpose resolution as a cross-check), and D' = {det = 0} with one entry 0 (the resolution R of 23 section 14.4).
    Returns eta or None if the factor is not of these kinds."""
    gr = typeA_grid(coords, W)
    if gr is None or len(gens) != 1:
        return None
    rows, cols, ent = gr
    if len(rows) != 3 or len(cols) != 3:
        return None
    R = PolynomialRing(GF(PR), coords)
    f = R(gens[0])
    from sage.all import matrix as smat
    M = smat(R, 3, 3, lambda r, c: R(ent[(rows[r], cols[c])]) if (rows[r], cols[c]) in ent else 0)
    dt = M.det()
    if set(f.monomials()) != set(dt.monomials()):
        return None
    n = len(W[coords[0]])
    E = lambda i: [1 if k == i else 0 for k in range(n)]
    sub = lambda a, b: [x - y for x, y in zip(a, b)]
    add = lambda *xs: [sum(z) for z in zip(*xs)]
    rho = {r: E(rows[r]) for r in range(3)}
    kap = {c: E(cols[c]) for c in range(3)}
    ew = lambda r, c: sub(rho[r], kap[c])
    if len(ent) == 9:
        if len(f.monomials()) == 6:          # the determinant, not the permanent (round 6's invariant)
            ce = {m: f.monomial_coefficient(m) / dt.monomial_coefficient(m) for m in dt.monomials()}
            inv = 1
            for m in dt.monomials():
                inv *= ce[m] if dt.monomial_coefficient(m) == 1 else 1 / ce[m]
            if inv != 1:
                return None
        out = Counter()
        out2 = Counter()
        for c0 in range(3):
            tw = [sub(kap[c], kap[c0]) for c in range(3) if c != c0] + [ew(r, c) for r in range(3) for c in range(3) if c != c0]
            out += smooth_eta_w(tw, lam)
            tw2 = [sub(rho[c0], rho[c]) for c in range(3) if c != c0] + [ew(r, c) for r in range(3) for c in range(3) if r != c0]
            out2 += smooth_eta_w(tw2, lam)
        assert out == out2, "the two small resolutions of det disagree"
        STATS["det"] += 1
        return out
    if len(ent) == 8:
        zero = [(r, c) for r in range(3) for c in range(3) if (rows[r], cols[c]) not in ent]
        r3, c3 = zero[0]
        r12 = [r for r in range(3) if r != r3]
        c12 = [c for c in range(3) if c != c3]
        mu = {j: sub(rho[r12[j]], kap[c3]) for j in range(2)}
        S = add(rho[r12[0]], rho[r12[1]])
        Kp = add(kap[c12[0]], kap[c12[1]])
        nu = {i: add(sub(S, Kp), sub(kap[c12[i]], kap[c3])) for i in range(2)}
        qw = lambda i, j: sub(sub(S, rho[r12[j]]), sub(Kp, kap[c12[i]]))
        ww = {i: sub(rho[r3], kap[c12[i]]) for i in range(2)}
        out = Counter()
        for j0 in range(2):
            for i0 in range(2):
                j1, i1 = 1 - j0, 1 - i0
                tw = [sub(mu[j1], mu[j0]), sub(nu[i1], nu[i0]), mu[j0], ww[i1], qw(i0, j0), qw(0, j1), qw(1, j1)]
                out += smooth_eta_w(tw, lam)
        STATS["Dprime"] += 1
        return out
    return None


def spinor_pd_eta(coords, gens, W, lam):
    """Pfaffian D' (spinor charts): C = {A in Lambda^2 C^5 : rank A <= 2, a_{al be} = 0}, nine coordinates a_ij ({i,j} !=
    {al,be}) of weight u_i + u_j, generators the five 4x4 Pfaffians with a_{al be} = 0.  C is the affine cone over the
    Schubert divisor Sigma = {P in Gr(2,5) : P cap C^3 != 0} (C^3 = span of the other three indices), which has the small
    resolution R'' = {(L, P) : L in P(C^3), L subset P} (fibre P^1 over Gr(2,3), codim 3 in Sigma); IP_Sigma =
    (1+s+s^2)(1+s+s^2+s^3), l = 1+s+s^2.  Lemma 23.1: eta(C) = sum_{y = P_ij} t^{+-1} eta_{Sigma,y} - t^{-6}(IP_Sigma - l)(t^2),
    eta_{Sigma,y} = sum over the fixed points (e_c, P_ij), c in {i,j} cap C^3, of t^{2r-5}, tangent weights
    u_c' - u_c (c' in C^3, c' != c) and u_d' - u_d (d' not in {c, d}, d the other index of y).  Returns None if the factor is
    not of this kind."""
    if len(coords) != 9 or len(gens) != 5:
        return None
    # pairs from the weights: each weight has exactly two non-zero entries, with a fixed sign per index
    pair_of = {}
    sign = {}
    for c in coords:
        w = list(W[c])
        nz = [i for i, x in enumerate(w) if x != 0]
        if len(nz) != 2 or w[nz[0]] != w[nz[1]] and abs(w[nz[0]]) != abs(w[nz[1]]):
            return None
        for i in nz:
            if i in sign and sign[i] != w[i]:
                return None
            sign[i] = w[i]
        pair_of[c] = tuple(nz)
    idx = sorted(sign)
    if len(idx) != 5 or len(set(pair_of.values())) != 9:
        return None
    allpairs = [(i, j) for a_, i in enumerate(idx) for j in idx[a_ + 1:]]
    missing = [p for p in allpairs if p not in pair_of.values()]
    if len(missing) != 1:
        return None
    al, be = missing[0]
    R = PolynomialRing(GF(PR), coords)
    var = {p: R(c) for c, p in pair_of.items()}
    ent = lambda i, j: (var[(i, j)] if (i, j) in var else (-var[(j, i)] if (j, i) in var else R(0)))
    from sage.all import matrix as smat
    pfs = []
    for sub in itertools.combinations(idx, 4):
        M = smat(R, 4, 4, lambda r, c: ent(sub[r], sub[c]) if r != c else 0)
        pfs.append(M.pfaffian())
    # same ideal up to rescaling coordinates: compare supports generator by generator (as sets of monomial supports)
    G = [R(g) for g in gens]
    if sorted(sorted(map(str, f.monomials())) for f in pfs if f != 0) != sorted(sorted(map(str, g.monomials())) for g in G):
        return None
    if R.ideal(G).dimension() != 6:
        return None
    n = len(W[coords[0]])
    u = {i: [sign[i] // 2 if k == i else 0 for k in range(n)] for i in idx}
    sub_ = lambda a, b: [x - y for x, y in zip(a, b)]
    C3 = [i for i in idx if i not in (al, be)]
    out = Counter()
    for (i, j), c in [(p, cc) for cc, p in pair_of.items()]:
        wy = W[c]
        ey = Counter()
        for cpt in [x for x in (i, j) if x in C3]:
            d = j if cpt == i else i
            tw = [sub_(u[c2], u[cpt]) for c2 in C3 if c2 != cpt] + [sub_(u[d2], u[d]) for d2 in idx if d2 not in (cpt, d)]
            ey += smooth_eta_w(tw, lam)
        e = 1 if pair(lam, wy) < 0 else -1
        assert pair(lam, wy) != 0
        out = tadd(out, tshift(ey, e))
    # correction t^{-6}(IP_Sigma - l)(t^2), IP_Sigma - l = s + 2s^2 + 3s^3 + 2s^4 + s^5
    corr = Counter({2 * k - 6: m for k, m in [(1, 1), (2, 2), (3, 3), (4, 2), (5, 1)]})
    out = tadd(out, corr, -1)
    assert all(v > 0 for v in out.values()), ("negative eta (PD')", out)
    STATS["PDprime"] += 1
    return out


def eta_factor(coords, gens, W, lam):
    """eta of one singular factor: Lemma 20.1 if binomial and toric (weight rank = dim); else round 6's small resolutions
    for the type-A kinds det / D'; else the recursion (Lemma 23.1)"""
    R = PolynomialRing(GF(PR), coords, order="degrevlex")
    G = [R(g) for g in gens]
    d = R.ideal(G).dimension()
    if all(len(g.monomials()) <= 2 for g in G):
        from sage.all import matrix as smat
        rk = smat(QQ, [list(W[c]) for c in coords]).rank()
        if rk == d:
            return toric_eta(coords, gens, W, lam), "toric"
    e = None if os.environ.get("ETAREC_NO_SMALLRES") else typeA_det_eta(coords, gens, W, lam)
    if e is not None:
        return e, "smallres"
    e = None if os.environ.get("ETAREC_NO_PD") else spinor_pd_eta(coords, gens, W, lam)
    if e is not None:
        return e, "smallres PD'"
    return eta(coords, gens, W, lam), "recursion"


# ---------------------------------------------------------------- validation on Gr(3,6)
def test_gr36():
    G = json.load(open(os.path.join(HERE, "23_data", "gr36_components.json")))["comps"]
    L = json.load(open(os.path.join(HERE, "23_data", "gr36_singfactors.json")))["pairs"]
    E = json.load(open(os.path.join(HERE, "23_data", "gr36_eta.json")))
    lam6 = [5 ** (i + 1) for i in range(6)]          # chamber lambda_1 < ... < lambda_6; generic for root differences

    def wt(var, p):
        j, a_ = var[1:].split("_")
        j, a_ = int(j), int(a_)
        pp = sorted(int(x) - 1 for x in p)
        w = [0] * 6
        w[j] += 1
        w[pp[a_]] -= 1
        return tuple(w)
    whole = "--whole-cone" in sys.argv
    res = {}                       # factor kind -> Counter(agree / refused: <exception> / DIFFER)
    t0 = time.time()
    bad = []
    for q, r in enumerate(L):
        ci, p = r["comp"], r["point"]
        coords = r["free"] + [v for f in r["factors"] for v in f["vars"]]
        gens = [g for f in r["factors"] for g in f["gens"]]
        kind = tuple((len(f["vars"]), int(f.get("dim", -1))) for f in r["factors"])
        W = {v: wt(v, p) for v in coords}
        ref = E["comps"][str(ci)]["eta"][p]
        ref = Counter({int(k): v for k, v in (ref if isinstance(ref, list) else ref.items())})
        try:
            if whole:
                e = eta(coords, gens, W, lam6)
            else:                  # as 23_ipcomp.point_eta: smooth formula on the free directions, eta() per factor
                e = smooth_eta_w([W[v] for v in r["free"]], lam6)
                for f in r["factors"]:
                    e = _tmul(e, eta(f["vars"], f["gens"], W, lam6))
            out = "agree" if e == ref else "DIFFER"
            if out == "DIFFER" and len(bad) < 10:
                bad.append((ci, p, sorted(e.items()), sorted(ref.items())))
        except (ValueError, AssertionError) as ex:          # the recursion refuses; it must not answer wrongly
            out = "refused: " + type(ex).__name__
        res.setdefault(kind, Counter())[out] += 1
        if (q + 1) % 500 == 0:
            print("  %d pairs [%.0fs]" % (q + 1, time.time() - t0))
            sys.stdout.flush()
    tot = Counter()
    print("Gr(3,6) singular pairs (%d), Lemma 23.1 recursion %s vs round 6's eta, by singular factor (vars, dim): [%.0fs]" % (
        len(L), "on the whole local cone" if whole else "factor-wise", time.time() - t0))
    for k, v in sorted(res.items()):
        print("   %s: %s" % (k, dict(v)))
        tot.update(v)
    print("   total: %s" % dict(tot))
    print("   recursion nodes: %s" % dict(STATS))
    print("RESULT: agree %d, refused %d, DIFFER %d (of %d)" % (
        tot["agree"], sum(v for k, v in tot.items() if k.startswith("refused")), tot["DIFFER"], len(L)))
    for b in bad:
        print("   DIFF comp %d at %s: recursion %s, round 6 %s" % b)


if __name__ == "__main__":
    if "--test-gr36" in sys.argv:
        test_gr36()
