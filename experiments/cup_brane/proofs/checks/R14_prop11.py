"""
R14 (referee of 14/15) -- test of 14 Prop. 1.1 (decomposition of an adjacent gluing component into X- and Y-data
through the Koszul complex of x_p) on verified first-order components of 15_data.

For a component G : S_{J'} -> S_J (15_load) with vertex classes  a (p in A), b' (p in BL)  of S_{J'}  and
b'' (p in BR), c (p in C) of S_J:
  1. split G = G_AB + G_AC + G_BC + G_BB; check G_AC = 0, d G_AB + G_AB d = 0 (a -> b''), d G_BC + G_BC d = 0 (b' -> c);
  2. iota : b' -> b'' (identity diagram, U -> U - p) with a vertex sign eps(U) found by propagation along d and
     CHECKED: d_{b'} iota = iota d_{b''} exactly;
  3. solve exactly over QQ (own enumeration of the hom space b' -> b'', R14_d5w5_lib.Space):
         F^X G_AB + d H + H d = c * x_p iota          (unknowns: H, the scalar c)
     then put H^Y-part := G_BB - H and verify BY DIRECT COMPOSITION
         F^X G_AB + [d, H] = c x_p iota,      G_BC F^Y + [d, G_BB - H] = - c x_p iota;
  4. the Koszul reformulation: with Kos = (b' (+) b'', D_K = d_{b'} - d_{b''} + c x_p iota) check that
     chi1 = (1, H, G_AB) : S_{J'} -> Kos is a chain map (D chi1 = chi1 D_K) and chi2 = (G_BC, G_BB - H, 1) : Kos -> S_J
     an anti-chain map (D_K chi2 + chi2 D = 0), and that the literal cone D_K' = d_{b'} + d_{b''} + c x_p iota
     does NOT square to zero;
  5. compare c / lambda with e_X (09 section 2), lambda = the coefficient of (i) at the empty vertex.

    sage -python R14_prop11.py first 15_data/first_A4_w2_s0.json [--noxin] [--maxdots 4]
    sage -python R14_prop11.py brane 15_data/brane_D4_w1.json K M          (first-order component S_K -> S_M)
"""
import os
import sys
import time
import importlib
from collections import defaultdict
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RL = importlib.import_module("R14_d5w5_lib")
LD = importlib.import_module("15_load")
L = RL.L
log = RL.log


class Step:
    def __init__(self, ctx, S, T, p, J):
        self.ctx, self.S, self.T, self.p, self.P = ctx, S, T, p, ctx.P
        self.J = frozenset(J)


def split(st, G):
    p = st.p
    parts = dict(AB={}, AC={}, BC={}, BB={})
    for U, row in G.items():
        for w, x in row.items():
            k = ("A" if p not in U else "B") + ("B" if p not in w else "C")
            parts[k].setdefault(U, {})[w] = x
    return parts


def add(acc, w, x):
    acc[w] = acc[w] + x if w in acc else x


def clean(acc):
    return {w: x for w, x in acc.items() if not x.is_zero()}


def compose_at(U, first, second, tfilter=None):
    """sum_u first(U)[u] * second(u)[w]"""
    acc = {}
    for u, a in first(U).items():
        for w, b in second(u).items():
            if tfilter is None or tfilter(w):
                add(acc, w, a * b)
    return acc


def main():
    mode = sys.argv[1]
    opts = sys.argv[2:]
    t0 = time.time()
    if mode == "first":
        rec = LD.load_first(opts[0])
        step, G = rec["step"], rec["G"]
        st = Step(step.ctx, step.S, step.T, step.p, step.J)
        tag = os.path.basename(opts[0])
    else:
        br = LD.load_brane(opts[0])
        k, m = int(opts[1]), int(opts[2])
        Jk, Jm = br["ideal"][k], br["ideal"][m]
        assert len(Jk - Jm) == 1 and Jm < Jk
        (p,) = tuple(Jk - Jm)
        st = Step(br["ctx"], br["env"][k], br["env"][m], p, Jm)
        G = br["g"][(k, m)]
        tag = "%s S_%d->S_%d" % (os.path.basename(opts[0]), k, m)
    noxin = "--noxin" in opts
    md = int(opts[opts.index("--maxdots") + 1]) if "--maxdots" in opts else 4
    ctx, S, T, p, P = st.ctx, st.S, st.T, st.p, st.P
    zero = ctx.zero
    log("== %s: p = %s (colour %d), J = %s; S.left %s S.right %s | T.left %s T.right %s" % (
        tag, p, P.colour[p], sorted(st.J, key=lambda q: int(q[1:])), S.left, S.right, T.left, T.right))
    Sv = list(S.vertices())
    A_ = [U for U in Sv if p not in U]
    Bp = [U for U in Sv if p in U]
    Bpp = [w for w in T.vertices() if p not in w]
    Bppset = set(Bpp)
    parts = split(st, G)
    nterm = lambda M: sum(len(list(x)) for r in M.values() for x in r.values())
    log("   terms: G_AB %d, G_AC %d, G_BC %d, G_BB %d" % tuple(nterm(parts[k]) for k in ("AB", "AC", "BC", "BB")))
    GAB = lambda U: parts["AB"].get(U, {})
    GBC = lambda U: parts["BC"].get(U, {})
    GBB = lambda U: parts["BB"].get(U, {})
    dS = lambda U: S.d(U)
    dT = lambda U: T.d(U)
    dS_bb = lambda U: {u: x for u, x in S.d(U).items() if p in u}        # d_{b'}
    FX = lambda U: {u: x for u, x in S.d(U).items() if p not in u}       # F^X : b' -> a
    dT_cc = lambda w: {u: x for u, x in T.d(w).items() if p in u}        # d_c
    FY = lambda w: {u: x for u, x in T.d(w).items() if p not in u}       # F^Y : c -> b''
    # 1. anti-chain property of the edges
    outermost = (S.left[-1] == p and T.right[-1] == p)
    log("   p outermost in the left stack of S_{J'} and in the right stack of S_J: %s" % outermost)
    if not outermost:
        log("   (Prop. 1.1's setting needs p outermost; stopping)")
        return
    bad_ab = sum(1 for U in A_ if clean(_sum(compose_at(U, dS, GAB), compose_at(U, GAB, dT))))
    bad_bc = 0
    for U in Bp:
        acc = _sum(compose_at(U, dS_bb, GBC), compose_at(U, GBC, dT_cc))
        bad_bc += bool(clean(acc))
    log("   G_AC = 0: %s; d G_AB + G_AB d = 0 fails at %d/%d sources of a; d G_BC + G_BC d = 0 fails at %d/%d of b'" % (
        not parts["AC"], bad_ab, len(A_), bad_bc, len(Bp)))
    # 2. iota
    eps = {}
    root = frozenset([p])
    eps[root] = 1
    todo = [root]
    mism = 0
    nedge = 0
    # propagate along edges U -> W (both in b') and backwards
    nbr = defaultdict(list)
    for U in Bp:
        for W, xs in dS_bb(U).items():
            xt = T.d(U - {p}).get(W - {p}, zero)
            if xs == xt:
                s = 1
            elif xs == -xt:
                s = -1
            else:
                mism += 1
                continue
            nbr[U].append((W, s))
            nbr[W].append((U, s))
            nedge += 1
    # eps(W) x_S = eps(U) x_T  ->  eps(W) = eps(U) * s  (x_T = s x_S)
    while todo:
        U = todo.pop()
        for W, s in nbr[U]:
            if W not in eps:
                eps[W] = eps[U] * s
                todo.append(W)
    # exact check of d_{b'} iota = iota d_{b''} at every vertex of b'
    iota_bad = 0
    for U in Bp:
        if U not in eps:
            iota_bad += 1
            continue
        for W in set(dS_bb(U)) | set(W2 | {p} for W2 in T.d(U - {p})):
            lhs = dS_bb(U).get(W, zero) * eps.get(W, 0)
            rhs = T.d(U - {p}).get(W - {p}, zero) * eps[U]
            if lhs != rhs:
                iota_bad += 1
                break
    # in the exterior language: compare eps with (-1)^{|U_X| or |U_Y|}
    def cnt(U, side):
        return sum(1 for q in U if q != p and S.side[q] == side)
    pat = set()
    for U in Bp:
        if U in eps:
            pat.add((eps[U] * (-1) ** cnt(U, "L"), eps[U] * (-1) ** cnt(U, "R")))
    log("   iota: %d edges compared, %d components not +-equal; vertices without sign %d; d iota = iota d fails at %d; "
        "eps*(-1)^|U_X| and eps*(-1)^|U_Y| take values %s" % (nedge, mism, len(Bp) - len(eps), iota_bad, sorted(pat)))
    # 3. the degree and the x_p iota column
    sp_t = time.time()
    dg = RL.Deg(ctx)
    DS, DT = RL.VertexDeg(S, dg), RL.VertexDeg(T, dg)
    e0 = G.get(frozenset(), {}).get(frozenset())
    assert e0 is not None, "no (i) at the empty vertex"
    off = RL.vsub(RL.vadd(dg.of(e0), DS(frozenset())), DT(frozenset()))
    ((b0, cf0),) = list(e0)
    lam = cf0
    log("   (i) at the empty vertex: %s ; degree offset computed" % lam)
    xp_name = lambda U: str(L.dot(S, U, p))
    cpar = None
    xcol = {}
    for U in Bp:
        R = RL.vsub(RL.vadd(RL.vsub(DT(U - {p}), DS(U)), off), dg.xdeg[xp_name(U)])
        e = dg.params_for(R)
        assert e is not None, "x_p iota has no monomial of the degree"
        if cpar is None:
            cpar = e
        assert e == cpar
        b = L.braid(S, U, T, U - {p})
        assert len(b.word()) == 0
        mono = ctx.D(1)
        for n, x in e.items():
            mono *= ctx.D(n) ** x
        xcol[U] = ctx.KLRW.term(b, mono * ctx.D(xp_name(U)) * eps[U])
    pm = ctx.D(1)
    for n, x in cpar.items():
        pm *= ctx.D(n) ** x
    log("   x_p iota: parameter monomial %s" % pm)
    # H space b' -> b''
    sp = RL.Space(ctx, S, T, Bp, off, hshift=0, mono=True, xin5=not noxin, max_dots=md, targets=Bpp)
    sp.DS, sp.DT = DS, DT
    # assemble: columns = H coords, then kF (F^X G_AB, fixed 1), then kc (- x_p iota, unknown c)
    rowid = {}
    cols = []
    inc = defaultdict(list)
    for Up in Bp:
        for U, a in dS_bb(Up).items():
            inc[U].append((Up, a))

    def put(col, comp, x):
        for key, c in RL.expand(x).items():
            r = rowid.setdefault(comp + key, len(rowid))
            col[r] = col.get(r, 0) + c

    for k in range(len(sp.coords)):
        U, U2 = sp.coords[k][0], sp.coords[k][1]
        E = sp.element(k)
        col = {}
        for Up, a in inc.get(U, ()):
            put(col, (Up, U2), a * E)
        for w, b in T.d(U2).items():
            put(col, (U, w), E * b)
        cols.append({r: v for r, v in col.items() if v})
    colF = {}
    for U in Bp:
        for w, x in clean(compose_at(U, FX, GAB)).items():
            put(colF, (U, w), x)
    colc = {}
    for U in Bp:
        put(colc, (U, U - {p}), -xcol[U])
    kF, kc = len(cols), len(cols) + 1
    cols.append({r: v for r, v in colF.items() if v})
    cols.append({r: v for r, v in colc.items() if v})
    log("   H space: %d coordinates; system %d rows x %d columns [%.1fs]" % (len(sp.coords), len(rowid), len(cols), time.time() - sp_t))
    res = RL.exact_solve(len(cols), cols, {kF: 1})
    if not res["consistent"]:
        log("   NO solution: F^X G_AB is not homotopic to a multiple of x_p iota within this ansatz (b' -> b'', %s)" % ("mono" if noxin else "mono+Xin5"))
        return
    part, kern, free = RL.particular_and_kernel(len(cols), {kF: 1}, res)
    c = part.get(kc, Fraction(0))
    c_free = any(v.get(kc, 0) for v in kern)
    log("   solvable: kernel %d; c = %s%s" % (res["kernel_dim"], c, " (NOT determined: x_p iota null-homotopic in the ansatz?)" if c_free else " (determined)"))
    H = defaultdict(dict)
    for k in range(len(sp.coords)):
        v = part.get(k, 0)
        if v:
            U, U2 = sp.coords[k][0], sp.coords[k][1]
            add(H[U], U2, sp.element(k, ctx.D(v.numerator) / v.denominator))
    H = {U: clean(r) for U, r in H.items()}
    Hf = lambda U: H.get(U, {})
    cQ = ctx.D(c.numerator) / c.denominator
    HY = {}
    for U in Bp:
        acc = dict(GBB(U))
        for w, x in Hf(U).items():
            add(acc, w, -x)
        HY[U] = clean(acc)
    HYf = lambda U: HY.get(U, {})
    # direct verification
    bx = by = 0
    for U in Bp:
        acc = _sum(compose_at(U, FX, GAB), compose_at(U, dS_bb, Hf), compose_at(U, Hf, dT))
        add(acc, U - {p}, -cQ * xcol[U])
        bx += bool(clean(acc))
        acc = _sum(compose_at(U, GBC, FY), compose_at(U, dS_bb, HYf), compose_at(U, HYf, dT))
        add(acc, U - {p}, cQ * xcol[U])
        by += bool(clean(acc))
    log("   DIRECT: F^X G_AB + [d,H] = c x_p iota fails at %d/%d; G_BC F^Y + [d, G_BB - H] = -c x_p iota fails at %d/%d" % (bx, len(Bp), by, len(Bp)))
    # 4. Koszul reformulation
    # chi1: a -> b'' (G_AB), b' -> b' (1), b' -> b'' (H).  D_S chi1 = chi1 D_K  with D_K = d_{b'} - d_{b''} + c x_p iota
    nb1 = 0
    for U in Sv:
        acc = {}
        # D_S chi1 at U: sum_u D_S(U,u) chi1(u)
        for u, x in S.d(U).items():
            if p in u:
                add(acc, ("b'", u), x)                       # chi1(u -> u) = 1
                for w, y in Hf(u).items():
                    add(acc, ("b''", w), x * y)
            else:
                for w, y in GAB(u).items():
                    add(acc, ("b''", w), x * y)
        # chi1 D_K
        if p in U:
            for u, x in dS_bb(U).items():
                add(acc, ("b'", u), -x)
            add(acc, ("b''", U - {p}), -cQ * xcol[U])
            for w, y in Hf(U).items():
                for w2, z in T.d(w).items():
                    add(acc, ("b''", w2), y * z)                # - (H)(-d_{b''})
        else:
            for w, y in GAB(U).items():
                for w2, z in T.d(w).items():
                    add(acc, ("b''", w2), y * z)
        nb1 += bool(clean(acc))
    nb2 = 0
    for U in Bp:                                            # sources of Kos in b'
        acc = {}
        # D_K chi2 + chi2 D_S_J
        for u, x in dS_bb(U).items():
            for w, y in GBC(u).items():
                add(acc, w, x * y)
            for w, y in HYf(u).items():
                add(acc, w, x * y)
        add(acc, U - {p}, cQ * xcol[U])                       # c x_p iota then 1
        for w, y in GBC(U).items():
            for w2, z in T.d(w).items():
                add(acc, w2, y * z)
        for w, y in HYf(U).items():
            for w2, z in T.d(w).items():
                add(acc, w2, y * z)
        nb2 += bool(clean(acc))
    for w in Bpp:                                           # sources of Kos in b'': chi2 = 1, D_K = -d_{b''}
        acc = {}
        for u, x in T.d(w).items():
            add(acc, u, -x)
            add(acc, u, x)
        nb2 += bool(clean(acc))
    # the literal cone: D_K'^2 on b' -> b'' = d_{b'} c x iota + c x iota d_{b''}
    nlit = 0
    for U in Bp:
        acc = {}
        for u, x in dS_bb(U).items():
            add(acc, u - {p}, x * cQ * xcol[u])
        for w, y in T.d(U - {p}).items():
            add(acc, w, cQ * xcol[U] * y)
        nlit += bool(clean(acc))
    log("   Koszul: chi1 chain map fails at %d/%d; chi2 anti-chain fails at %d/%d; literal cone d+d+c x iota: D^2 != 0 at %d/%d" % (
        nb1, len(Sv), nb2, len(Bp) + len(Bpp), nlit, len(Bp)))
    # 5. compare c/lambda with e_X
    cc = P.colour[p]
    D = ctx.D
    eX = D("r_%d" % cc) ** (2 * sum(1 for q in st.J if P.colour[q] == cc))
    for q in st.J:
        if P.adj(q, p):
            eX *= D("t_%d_%d" % (cc, P.colour[q]))
    if cc == P.kL:
        eX *= D("u_%d" % cc)
    eY = D("r_%d" % cc) ** (2 * sum(1 for q in P.elems if q not in st.J and q != p and P.colour[q] == cc))
    for q in P.elems:
        if q not in st.J and q != p and P.adj(q, p):
            eY *= D("t_%d_%d" % (cc, P.colour[q]))
    if cc == P.kR:
        eY *= D("u_%d" % cc)
    alpha = cQ * pm / lam
    log("   lambda = %s; c x_p-monomial = %s * %s; alpha = c/lambda = %s; e_X = %s; e_Y = %s" % (lam, c, pm, alpha, eX, eY))
    log("   alpha / e_X = %s" % (alpha / eX))
    log("   done [%.1fs]" % (time.time() - t0))


def _sum(*dicts):
    acc = {}
    for d in dicts:
        for w, x in d.items():
            add(acc, w, x)
    return acc


if __name__ == "__main__":
    main()
