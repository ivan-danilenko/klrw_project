"""
R23f -- own computation of hyperbolic stalks eta_{K,p} at singular (component, fixed point) pairs of Lambda in T^*Gr(3,6),
compared DIRECTLY with the KLRW per-envelope survivors (21_data/r8_types_A5_w3.json), plus chamber-independence of
IP(K) = t^{dim K} sum_p eta^{lambda'}_{K,p} for random Weyl chambers lambda'.

    sage -python R23f_eta.py [--per-kind N] [--seed S] [--chambers C] [--ext-sample] [--json OUT]

Components: the referee's own cells (R23f_data/cells_3_6_S.json, GF(31991)) where available, else 23's
(23_data/gr36_components.json, GF(32003)); 23's gr36_singfactors.json (formerly gr36_local.json) is used ONLY to select sample pairs by kind (every
factor is recomputed here and its kind re-derived).  Own code for: the local ideal at p (elimination), the factor split,
  * toric factors: orbit stratification of the repelling set; faces of sigma^v and of sigma = dual via Sage's Cone class;
    Stanley's g of the cross-sections of the faces of sigma (own recursion);
  * rank <= 1 coordinate matrices (conifold, 2x3, 3x3): small resolution by the image line (rows <= cols) or the coimage
    line, own tangent weights; for square matrices both (cross-check);
  * {det = 0} (3x3): kernel-line resolution and image-hyperplane resolution;
  * D' (3x3 with one zero entry): R = {u in L, Q L in M, w in M^perp} (own derivation) and the same for the transpose.
The cocharacter of the dictionary chamber: lambda_i = i (all weights here are roots e_a - e_b, so every lambda in the
chamber lambda_1 < ... < lambda_6 gives the same signs).
"""
import sys
import os
import json
import glob
import random
import itertools
from collections import Counter, defaultdict
from sage.all import GF, QQ, ZZ, PolynomialRing, matrix, vector, Cone, lcm

HERE = os.path.dirname(os.path.abspath(__file__))
N = 9
P = 32003      # the prime of the ideals (both 31991 and 32003 give the same GBs, R23f_compare.py); all ideals have +-1 coeffs


def name(T):
    return "".join(str(i + 1) for i in T)


def dictionary(d):
    col = dict((e, c) for e, c in d["elements"])
    out = {}
    for k, J in d["ideals"].items():
        w = [0, 1, 1, 1, 0, 0, 0]
        for e in J:
            c = col[e]
            w[c] -= 1
            w[c + 1] += 1
        out[int(k)] = "".join(str(i) for i in range(1, 7) if w[i] == 1)
    return out


# ----------------------------------------------------------------------------------------------- polynomials in t
def tpoly_add(a, b, c=1):
    out = Counter(a)
    for e, v in b.items():
        out[e] += c * v
    return Counter({e: v for e, v in out.items() if v != 0})


def tpoly_mul(a, b):
    out = Counter()
    for e1, c1 in a.items():
        for e2, c2 in b.items():
            out[e1 + e2] += c1 * c2
    return Counter({e: v for e, v in out.items() if v != 0})


def lamval(lam, w):
    return sum(lam[i] * w[i] for i in range(6))


def smooth(lam, weights):
    vals = [lamval(lam, w) for w in weights]
    assert all(v != 0 for v in vals), "non-generic lambda"
    r = sum(1 for v in vals if v < 0)
    return Counter({2 * r - len(weights): 1})


def E(i):
    return tuple(1 if k == i else 0 for k in range(6))


def sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def add(*xs):
    return tuple(sum(z) for z in zip(*xs))


# ----------------------------------------------------------------------------------------------- the local ideal at p
def local_factor(cellS, gens, p):
    """K given by generators `gens` (strings in a{j}_{a} or u{j}_{a}) in the cell chart of cellS (0-based list);
    returns (zero vars, free vars, [factor (vars, gens)]) of K cap U_p in the chart coordinates b{j}_{a} of p."""
    S = sorted(cellS)
    pp = sorted(p)
    an = ["a%d_%d" % (j, a_) for j in range(6) if j not in S for a_ in range(3)]
    bn = ["b%d_%d" % (j, a_) for j in range(6) if j not in pp for a_ in range(3)]
    R = PolynomialRing(GF(P), an + bn + ["z"], order="degrevlex")
    U = matrix(R, 6, 3)
    for a_, i in enumerate(S):
        U[i, a_] = 1
    for j in range(6):
        if j not in S:
            for a_ in range(3):
                U[j, a_] = R("a%d_%d" % (j, a_))
    Up = U.matrix_from_rows(pp)
    D = Up.det()
    Nm = U * Up.adjugate()
    G = [R(g.replace("u", "a")) for g in gens]
    G += [R("z") * D - 1]
    for j in range(6):
        if j in pp:
            continue
        for a_ in range(3):
            G.append(R("b%d_%d" % (j, a_)) * D - Nm[j, a_])
    I = R.ideal(G)
    El = I.elimination_ideal([R(v) for v in an] + [R("z")])
    Rb = PolynomialRing(GF(P), bn, order="degrevlex")
    Ib = Rb.ideal([Rb(str(f)) for f in El.gens() if f != 0])
    GB = list(Ib.groebner_basis())
    zero = sorted(set(str(g) for g in GB if g.degree() == 1 and len(g.monomials()) == 1))
    rest = [g for g in GB if str(g) not in zero]
    live = [v for v in bn if v not in zero]
    par = {v: v for v in live}

    def f(x):
        while par[x] != x:
            x = par[x]
        return x
    for g in rest:
        vs = [str(v) for v in g.variables()]
        for v in vs[1:]:
            par[f(v)] = f(vs[0])
    groups = defaultdict(list)
    for v in live:
        groups[f(v)].append(v)
    free, facs = [], []
    for r_, vs in groups.items():
        gs = [str(g) for g in rest if str(g.variables()[0]) in vs]
        if gs:
            facs.append((sorted(vs), gs))
        else:
            free += vs
    return zero, sorted(free), facs, len(bn) - len(zero)


def wt(var, p):
    j, a_ = var[1:].split("_")
    pp = sorted(p)
    return sub(E(int(j)), E(pp[int(a_)]))


# ----------------------------------------------------------------------------------------------- toric eta (own)
_gcache = {}


def g_of_cone(tau):
    """Stanley's g-polynomial (list of coefficients) of the cross-section polytope of the pointed cone tau (Sage Cone)"""
    key = (tau.dim(), tuple(sorted(tuple(r) for r in tau.rays())), tau.lattice_dim())
    if key in _gcache:
        return _gcache[key]
    m = tau.dim()
    if m <= 1:
        _gcache[key] = [1]
        return [1]
    h = [0] * m           # degree <= m - 1
    for face in tau.face_lattice():
        fc = face if hasattr(face, "rays") else face.element
        if fc.dim() == m:
            continue
        gp = g_of_cone(fc) if fc.dim() >= 1 else [1]
        k = m - 1 - fc.dim()
        # g(face) * (x - 1)^k
        poly = [1]
        for _ in range(k):
            poly = [a - b for a, b in zip([0] + poly, poly + [0])]
        prod = [0] * (len(gp) + len(poly) - 1)
        for i, x in enumerate(gp):
            for j, y in enumerate(poly):
                prod[i + j] += x * y
        for i, x in enumerate(prod):
            h[i] += x
    while len(h) > 1 and h[-1] == 0:
        h.pop()
    n = m - 1
    assert len(h) == n + 1 and h == h[::-1], ("toric h not palindromic", h)
    g = [h[0]] + [h[i] - h[i - 1] for i in range(1, n // 2 + 1)]
    assert all(c >= 0 for c in g)
    _gcache[key] = g
    return g


def toric_eta(weights, lam):
    W = matrix(QQ, [list(w) for w in weights])
    d = W.rank()
    B = W.row_space().basis_matrix()
    C = [B.solve_left(vector(QQ, w)) for w in weights]
    den = lcm([x.denominator() for c in C for x in c] + [1])
    Ci = [tuple(int(x * den) for x in c) for c in C]
    lamv = [lamval(lam, w) for w in weights]
    assert all(v != 0 for v in lamv)
    # the functional lambda on the span, in the coordinates C
    ell = matrix(QQ, [list(c) for c in Ci]).solve_right(vector(QQ, lamv))
    sv = Cone(Ci)                                  # sigma^vee (full-dimensional in Q^d)
    assert sv.dim() == d and sv.is_strictly_convex()
    sig = sv.dual()
    out = Counter()                                # in s
    for face in sv.face_lattice():
        F = face
        rays = [vector(QQ, r) for r in F.rays()]
        if any(ell.dot_product(r) >= 0 for r in rays):
            continue
        # dual face sigma_F = F^perp cap sigma
        orth = [r for r in sig.rays() if all(vector(QQ, r).dot_product(x) == 0 for x in rays)]
        if orth:
            sF = Cone(orth, lattice=sig.lattice())
            gF = g_of_cone(sF)
        else:
            gF = [1]
        dimF = F.dim()
        sm1 = [1]
        for _ in range(dimF):
            sm1 = [a - b for a, b in zip([0] + sm1, sm1 + [0])]
        for i, c in enumerate(sm1):
            for j, c2 in enumerate(gF):
                out[i + j] += c * c2
    out = Counter({e: c for e, c in out.items() if c != 0})
    assert all(c > 0 for c in out.values()), ("negative coefficient", out)
    return Counter({2 * e - d: c for e, c in out.items()})


# ----------------------------------------------------------------------------------------------- matrices, resolutions
def coord_matrix(vs):
    rows = sorted(set(int(v[1:].split("_")[0]) for v in vs))
    cols = sorted(set(int(v[1:].split("_")[1]) for v in vs))
    return rows, cols


def is_rank1(vs, gs):
    rows, cols = coord_matrix(vs)
    if len(vs) != len(rows) * len(cols):
        return None
    R = PolynomialRing(GF(P), vs)
    M = matrix(R, len(rows), len(cols), lambda r, c: R("b%d_%d" % (rows[r], cols[c])))
    I1 = R.ideal([R(g) for g in gs])
    I2 = R.ideal(M.minors(2))
    return (rows, cols) if I1 == I2 else None


def rank1_eta(rows, cols, p, lam, side):
    pp = sorted(p)
    al = {j: E(j) for j in rows}
    be = {a_: E(pp[a_]) for a_ in cols}
    out = Counter()
    if side == "image":            # L line in the row space containing im A
        for j0 in rows:
            tw = [sub(al[j], al[j0]) for j in rows if j != j0] + [sub(al[j0], be[a_]) for a_ in cols]
            out += smooth(lam, tw)
    else:                          # line in the dual of the column space containing the row space of A
        for a0 in cols:
            tw = [sub(be[a0], be[a_]) for a_ in cols if a_ != a0] + [sub(al[j], be[a0]) for j in rows]
            out += smooth(lam, tw)
    return out


def det_check(vs, gs, nzero):
    rows, cols = coord_matrix(vs)
    if len(rows) != 3 or len(cols) != 3 or len(gs) != 1 or len(vs) != 9 - nzero:
        return None
    R = PolynomialRing(GF(P), vs)
    f = R(gs[0])
    M = matrix(R, 3, 3, lambda r, c: R("b%d_%d" % (rows[r], cols[c])) if "b%d_%d" % (rows[r], cols[c]) in vs else 0)
    dt = M.det()
    if set(f.monomials()) != set(dt.monomials()):
        return None
    # f is det up to rescaling the variables iff the ratio vector of coefficients is a character value; for 6 monomials one
    # invariant: product over even permutations / product over odd ones of (coef f / coef det) must be 1
    if len(f.monomials()) == 6:
        inv = GF(P)(1)
        for m in dt.monomials():
            r = f.monomial_coefficient(m) / dt.monomial_coefficient(m)
            sgn = 1 if dt.monomial_coefficient(m) == 1 else -1
            inv *= r if sgn == 1 else 1 / r
        if inv != 1:
            return None
    return rows, cols


def det_eta(rows, cols, p, lam, version):
    pp = sorted(p)
    al = {r: E(rows[r]) for r in range(3)}
    be = {c: E(pp[cols[c]]) for c in range(3)}
    out = Counter()
    for x0 in range(3):
        if version == "kernel":        # L = <f_x0> in ker A
            tw = [sub(be[c], be[x0]) for c in range(3) if c != x0] + \
                 [sub(al[r], be[c]) for r in range(3) for c in range(3) if c != x0]
        else:                          # H = span(e_r, r != x0) contains im A
            tw = [sub(al[x0], al[r]) for r in range(3) if r != x0] + \
                 [sub(al[r], be[c]) for r in range(3) for c in range(3) if r != x0]
        out += smooth(lam, tw)
    return out


def dprime_eta(rows, cols, vs, p, lam, transpose=False):
    """A' = [[P, u], [w^T, 0]] (zero entry at (r3, c3)); det A' = -w^T adj(P) u; R = {u in L, Q L in M, w in M^perp},
    Q = adj P.  Weights: e_j (rows) alpha, f_c (columns) beta; entry (r, c) has weight alpha_r - beta_c."""
    pp = sorted(p)
    al = {r: E(rows[r]) for r in range(3)}
    be = {c: E(pp[cols[c]]) for c in range(3)}
    present = set(vs)
    zero = [(r, c) for r in range(3) for c in range(3) if "b%d_%d" % (rows[r], cols[c]) not in present]
    assert len(zero) == 1
    r3, c3 = zero[0]
    if transpose:     # A'^T: rows <-> columns, weights alpha_r - beta_c -> (-beta_c) - (-alpha_r): swap roles, negate
        al, be = {c: tuple(-x for x in be[c]) for c in range(3)}, {r: tuple(-x for x in al[r]) for r in range(3)}
        r3, c3 = c3, r3
    R12 = [r for r in range(3) if r != r3]
    C12 = [c for c in range(3) if c != c3]
    # u = column c3 restricted to rows R12: u_j weight alpha_{R12[j]} - beta_{c3}; as vectors e_j of the u-space: same
    mu = [sub(al[R12[j]], be[c3]) for j in range(2)]
    # w = row r3 restricted to columns C12: w_i weight alpha_{r3} - beta_{C12[i]}
    ww = [sub(al[r3], be[C12[i]]) for i in range(2)]
    # P_{jk} (row R12[j], col C12[k]) weight alpha_{R12[j]} - beta_{C12[k]}; Q = adj P: Q_{ij} = +-P_{1-j,1-i}
    #   Q_{ij} (i indexes the target f_i of Q, j the source e_j): weight alpha_{R12[1-j]} - beta_{C12[1-i]}
    qw = lambda i, j: sub(al[R12[1 - j]], be[C12[1 - i]])
    # target vectors f_i of Q: weight nu_i = qw(i, j) + mu_j (independent of j)
    nu = [add(qw(i, 0), mu[0]) for i in range(2)]
    assert all(add(qw(i, 1), mu[1]) == nu[i] for i in range(2))
    # w is a functional on the target: w_i * (Qu)_i has constant weight
    assert len(set(add(ww[i], nu[i]) for i in range(2))) == 1
    out = Counter()
    for j0 in range(2):            # L = <e_j0>
        for i0 in range(2):        # M = <f_i0>
            j1, i1 = 1 - j0, 1 - i0
            tw = [sub(mu[j1], mu[j0]),          # T_L P^1
                  sub(nu[i1], nu[i0]),          # T_M P^1
                  mu[j0],                       # u in L
                  ww[i1],                       # w in M^perp
                  qw(i0, j0), qw(0, j1), qw(1, j1)]   # Q with Q e_j0 in M
            out += smooth(lam, tw)
    return out


# ----------------------------------------------------------------------------------------------- one pair
def pair_eta(cellS, gens, p, lams):
    """returns (kind, {lam: eta}, cross-check info)"""
    zero, free, facs, dimloc = local_factor(cellS, gens, p)
    assert len(facs) == 1, "not exactly one singular factor: %s" % (facs,)
    vs, gs = facs[0]
    Rf = PolynomialRing(GF(P), vs + ["dummy1"])
    dfac = Rf.ideal([Rf(g) for g in gs]).dimension() - 1
    binom = all(len(Rf(g).monomials()) <= 2 for g in gs)
    degs = tuple(sorted(Rf(g).degree() for g in gs))
    kind = (len(vs), dfac, degs)
    res = {}
    cross = []
    r1 = is_rank1(vs, gs)
    dc = det_check(vs, gs, 0) if (len(vs) == 9 and len(gs) == 1) else None
    dpc = det_check(vs, gs, 1) if (len(vs) == 8 and len(gs) == 1 and not binom) else None
    for lam in lams:
        fr = smooth(lam, [wt(v, p) for v in free]) if free else Counter({0: 1})
        if binom:
            Wt = [wt(v, p) for v in vs]
            assert matrix(QQ, [list(w) for w in Wt]).rank() == dfac, "binomial factor not a T-orbit closure"
            e1 = toric_eta(Wt, lam)
            tag = "toric"
            if r1 is not None:
                rows, cols = r1
                sides = ["image"] if len(rows) < len(cols) else (["coimage"] if len(rows) > len(cols) else ["image", "coimage"])
                for sd in sides:
                    cross.append(("rank1-" + sd, rank1_eta(rows, cols, p, lam, sd) == e1))
                tag = "toric rank<=1 %dx%d" % (len(rows), len(cols))
        elif dc is not None:
            rows, cols = dc
            e1 = det_eta(rows, cols, p, lam, "kernel")
            cross.append(("det image", det_eta(rows, cols, p, lam, "image") == e1))
            tag = "det"
        elif dpc is not None:
            rows, cols = dpc
            e1 = dprime_eta(rows, cols, vs, p, lam)
            cross.append(("D' transpose", dprime_eta(rows, cols, vs, p, lam, transpose=True) == e1))
            tag = "D'"
        else:
            raise RuntimeError("unknown factor %s %s" % (vs, gs))
        res[tuple(lam)] = tpoly_mul(fr, e1)
    return (tag, kind, len(free)), res, cross


def full(comps, rows_by_key, Einv, lams, out_json=None):
    """--all: every component, every fixed point: own eta in every chamber of `lams`; P1 against the KLRW survivors in the
    dictionary chamber lams[0]; IP chamber-independence, palindromicity; Ext = t^codim IP."""
    lam0 = lams[0]
    stat = Counter()
    kinds = Counter()
    cross = Counter()
    ipstat = Counter()
    extstat = Counter()
    fails = []
    import time
    t0 = time.time()
    for ci, c in enumerate(comps):
        key = (tuple(c["fixed"]), c["dimK"])
        r = rows_by_key[key]
        S = [int(x) - 1 for x in c["cell"]]
        M = set(c["fixed"])
        dK = c["dimK"]
        tot = {lam: Counter() for lam in lams}
        for p in c["fixed"]:
            P_ = set(int(x) for x in p)
            ex = []
            for i in P_:
                for j in range(1, 7):
                    if j not in P_ and "".join(str(x) for x in sorted(P_ - {i} | {j})) in M:
                        ex.append(sub(E(j - 1), E(i - 1)))
            if len(ex) == dK:
                res = {lam: smooth(lam, ex) for lam in lams}
                tag = "smooth"
            else:
                (tag, kind, nfree), res, cr = pair_eta(S, c["K"], [int(x) - 1 for x in p], lams)
                kinds[(tag, kind)] += 1
                for nm, v in cr:
                    cross[(nm, v)] += 1
            for lam in lams:
                tot[lam] = tpoly_add(tot[lam], res[lam])
            surv = r["env"].get(str(Einv[p]), {}).get("surviving", [])
            obs = Counter()
            for h, a_, m in surv:
                obs[h] += m
            ok = (obs == Counter({e + N: v for e, v in res[lam0].items()}))
            stat[(tag.split(" ")[0], ok)] += 1
            if not ok:
                fails.append((r["tid"], p, tag))
        ips = {lam: Counter({e + dK: v for e, v in tot[lam].items()}) for lam in lams}
        same = all(ips[lam] == ips[lam0] for lam in lams)
        pal = all(e % 2 == 0 for e in ips[lam0]) and all(ips[lam0][e] == ips[lam0][2 * dK - e] for e in ips[lam0])
        ext = Counter({r["ext"][0] + dh: m for dh, m in r["ext"][1]})
        ipstat[(same, pal)] += 1
        extstat[ext == Counter({e + (N - dK): v for e, v in ips[lam0].items()})] += 1
        if (ci + 1) % 100 == 0:
            print("  %d components [%.0fs]" % (ci + 1, time.time() - t0))
            sys.stdout.flush()
    print("FULL: (component, fixed point) pairs by kind and P1 agreement with KLRW: %s" % dict(stat))
    print("FULL: singular factor kinds: %s" % dict(kinds))
    print("FULL: cross-checks: %s" % dict(cross))
    print("FULL: IP (chamber-independent over %d chambers, palindromic): %s; Ext = t^codim IP: %s; failures %s" % (
        len(lams), dict(ipstat), dict(extstat), fails[:20]))


def main():
    a = sys.argv[1:]
    per = int(a[a.index("--per-kind") + 1]) if "--per-kind" in a else 4
    seed = int(a[a.index("--seed") + 1]) if "--seed" in a else 7
    nch = int(a[a.index("--chambers") + 1]) if "--chambers" in a else 4
    rnd = random.Random(seed)
    D = json.load(open(os.path.join(HERE, "21_data", "r8_types_A5_w3.json")))
    Ed = dictionary(D)
    Einv = {v: k for k, v in Ed.items()}
    rows_by_key = {}
    for r in D["rows"]:
        rows_by_key[(tuple(sorted(Ed[int(k)] for k in r["fixed_points"])), N - r["ext"][0])] = r
    # components: own cells first
    comps = []
    own = set()
    for f in glob.glob(os.path.join(HERE, "R23f_data", "cells_3_6_*.json")):
        M = json.load(open(f))
        own.add(M["S"])
        Sc = [int(x) - 1 for x in M["S"]]
        allv = ["a%d_%d" % (j, a_) for j in range(6) if j not in Sc for a_ in range(3)]
        for c in M["comps"]:
            sup = set(v.replace("u", "a") for v in c["support"])
            gens = list(c["K"]) + [v for v in allv if v not in sup]      # coordinates outside the support vanish on K
            comps.append(dict(cell=M["S"], K=gens, fixed=sorted(c["fixed"]), dimK=c["dimK"], src="own"))
    G = json.load(open(os.path.join(HERE, "23_data", "gr36_components.json")))["comps"]
    gidx = {}
    for ci, c in enumerate(G):
        key = (tuple(sorted(c["fixed"])), c["dimK"])
        gidx[key] = ci
        if c["cell"] not in own:
            comps.append(dict(cell=c["cell"], K=c["K"], fixed=sorted(c["fixed"]), dimK=c["dimK"], src="23"))
    byk = {(tuple(c["fixed"]), c["dimK"]): c for c in comps}
    assert len(byk) == 1120
    if "--all" in a:
        rnd2 = random.Random(seed)
        lams = [(1, 2, 3, 4, 5, 6)]
        while len(lams) < nch + 1:
            l_ = tuple(rnd2.sample(range(1, 7), 6))
            if l_ not in lams:
                lams.append(l_)
        print("components: own %d, 23 %d; chambers %s" % (sum(1 for c in comps if c["src"] == "own"),
                                                          sum(1 for c in comps if c["src"] == "23"), lams))
        full(sorted(comps, key=lambda c: (c["cell"], c["fixed"], c["dimK"])), rows_by_key, Einv, lams)
        return
    # sample selection by 23's kinds (selection only)
    L = json.load(open(os.path.join(HERE, "23_data", "gr36_singfactors.json")))["pairs"]
    kinds = defaultdict(list)
    for r in L:
        f = r["factors"][0]
        kinds[(len(f["vars"]), f["dim"], tuple(f["degrees"]))].append(r)
    sample = []
    for kk in sorted(kinds):
        lst = kinds[kk][:]
        rnd.shuffle(lst)
        # prefer pairs on own components
        lst.sort(key=lambda r: 0 if G[r["comp"]]["cell"] in own else 1)
        for r in lst[:per]:
            g = G[r["comp"]]
            sample.append(((tuple(sorted(g["fixed"])), g["dimK"]), r["point"], kk))
    lam0 = (1, 2, 3, 4, 5, 6)
    lams = [lam0]
    while len(lams) < nch + 1:          # distinct random Weyl chambers (a duplicate would be summed twice below)
        l_ = tuple(rnd.sample(range(1, 7), 6))
        if l_ not in lams:
            lams.append(l_)
    out = []
    stats = Counter()
    crossstat = Counter()
    for key, p, kk in sample:
        c = byk[key]
        S = [int(x) - 1 for x in c["cell"]]
        pt = [int(x) - 1 for x in p]
        lamrev = (6, 5, 4, 3, 2, 1)       # control: the opposite chamber (attracting instead of repelling)
        (tag, kind, nfree), res, cross = pair_eta(S, c["K"], pt, [lam0, lamrev])
        r = rows_by_key[key]
        surv = r["env"].get(str(Einv[p]), {}).get("surviving", [])
        obs = Counter()
        for h, a_, m in surv:
            obs[h] += m
        pred = Counter({e + N: v for e, v in res[lam0].items()})
        ok = (obs == pred)
        stats[(kk, tag, ok)] += 1
        stats[("CONTROL opposite chamber agrees", obs == Counter({e + N: v for e, v in res[lamrev].items()}))] += 1
        for nm, v in cross:
            crossstat[(nm, v)] += 1
        out.append(dict(type=int(r["tid"]), key=[list(key[0]), int(key[1])], src=c["src"], point=p, kind23=[int(x) if not isinstance(x, tuple) else [int(y) for y in x] for x in kk],
                        kind=[int(kind[0]), int(kind[1]), [int(y) for y in kind[2]]], tag=tag, free=int(nfree),
                        eta=[[int(e), int(v)] for e, v in sorted(res[lam0].items())], klrw=[[int(e), int(v)] for e, v in sorted(obs.items())], ok=bool(ok)))
        print("  type %4d (%s, cell %s) at %s: %s %s free %d | t^9 eta = %s | KLRW %s | %s" % (
            r["tid"], c["src"], c["cell"], p, tag, kind, nfree, sorted(pred.items()), sorted(obs.items()),
            "OK" if ok else "FAIL"))
        sys.stdout.flush()
    print("P1 at the sampled singular pairs (kind of 23, my tag, agrees with KLRW): ")
    for k_, v in sorted(stats.items(), key=str):
        print("   %s: %d" % (k_, v))
    print("cross-checks of the local formulas: %s" % dict(crossstat))
    # chamber independence of IP for the components of the sample, and Ext
    seen = []
    for key, p, kk in sample:
        if key not in seen:
            seen.append(key)
    if "--ext-sample" in a:          # also one component per distinct KLRW Ext polynomial
        byext = {}
        for r in D["rows"]:
            byext.setdefault((r["ext"][0], tuple(map(tuple, r["ext"][1]))), []).append(r)
        for ek, lst in sorted(byext.items()):
            r = rnd.choice(lst)
            key = (tuple(sorted(Ed[int(k)] for k in r["fixed_points"])), N - r["ext"][0])
            if key not in seen:
                seen.append(key)
        print("distinct KLRW Ext polynomials: %d" % len(byext))
    ipstat = Counter()
    extstat = Counter()
    for key in seen:
        c = byk[key]
        S = [int(x) - 1 for x in c["cell"]]
        M = set(c["fixed"])
        dK = c["dimK"]
        tot = {lam: Counter() for lam in lams}
        for p in c["fixed"]:
            pt = [int(x) - 1 for x in p]
            P_ = set(int(x) for x in p)
            ex = []
            for i in P_:
                for j in range(1, 7):
                    if j not in P_ and "".join(str(x) for x in sorted(P_ - {i} | {j})) in M:
                        ex.append(sub(E(j - 1), E(i - 1)))
            if len(ex) == dK:
                for lam in lams:
                    tot[lam] = tpoly_add(tot[lam], smooth(lam, ex))
            else:
                _, res, _ = pair_eta(S, c["K"], pt, lams)
                for lam in lams:
                    tot[lam] = tpoly_add(tot[lam], res[lam])
        ips = {lam: Counter({e + dK: v for e, v in tot[lam].items()}) for lam in lams}
        same = all(ips[lam] == ips[lam0] for lam in lams)
        pal = all(e % 2 == 0 for e in ips[lam0]) and all(ips[lam0][e] == ips[lam0][2 * dK - e] for e in ips[lam0])
        r = rows_by_key[key]
        ext = Counter({r["ext"][0] + dh: m for dh, m in r["ext"][1]})
        model = Counter({e + (N - dK): v for e, v in ips[lam0].items()})
        ipstat[(same, pal)] += 1
        extstat[ext == model] += 1
        print("  IP check type %4d dim %d, %d fixed points: chamber-independent over %d chambers %s, palindromic %s, "
              "IP = %s, t^codim IP = Ext: %s" % (r["tid"], dK, len(M), len(lams), same, pal,
                                                 [ips[lam0].get(2 * i, 0) for i in range(dK + 1)], ext == model))
        sys.stdout.flush()
    print("RESULT pairs: %d sampled, P1 agrees at %d; cross-checks %s; components checked for IP %d: "
          "(chamber-independent, palindromic) %s; Ext = t^codim IP: %s; chambers %s" % (
              len(sample), sum(1 for o in out if o["ok"]), dict(crossstat), len(seen), dict(ipstat), dict(extstat), lams))
    if "--json" in a:
        json.dump(dict(pairs=out, lams=lams), open(a[a.index("--json") + 1], "w"), indent=0)


if __name__ == "__main__":
    main()
