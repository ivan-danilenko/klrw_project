"""
F14 (fixer of 14/15, after R14_15) -- own check of 14 Prop. 1.1 as REVISED (the Koszul reformulation with
D_K = d_{b'} - d_{b''} + f iota; chi_1 a chain map, chi_2 an anti-chain map, composite G; iota = (-1)^{|U cap J|};
the hypothesis "p outermost in both stacks").

For a verified first-order component G : S_{J'} -> S_J (15_load), vertex classes a (p in A), b' (p in BL) of S_{J'},
b'' (p in BR), c (p in C) of S_J:
  0. cone shape: d_{J'} has no component a -> b', d_J none b'' -> c (needs p outermost; reported either way);
  1. iota(U) = (-1)^{|U cap J|} e : b' -> b'' (same state): d_{b'} iota = iota d_{b''} checked at every vertex, and the
     unsigned identity as a negative control;
  2. G_AC = 0; G_AB, G_BC anti-chain;
  3. X-datum: solve exactly over QQ (own elimination, F14_d5w5_rerun.exact_solve) for H : b' -> b'' in the normal-form
     space of 15_lib (strand-monotone + Xin5, targets in b'') and a scalar c with  F^X G_AB + d H + H d = c x_p iota;
     H^Y-part := G_BB - H;
  4. by DIRECT COMPOSITION: the X- and Y-equations; D_K^2 = 0 for D_K = d_{b'} - d_{b''} + f iota (f = c x_p) and
     D'^2 != 0 for the literal cone d_{b'} + d_{b''} + f iota; chi_1 = (1, H, G_AB) : S_{J'} -> Kos with
     D_{J'} chi_1 = chi_1 D_K; chi_2 = (G_BC, G_BB - H, 1) : Kos -> S_J with D_K chi_2 + chi_2 D_J = 0;
     chi_1 chi_2 = G componentwise; negative controls: chi_1 against the literal cone, chi_2 with the sign of
     1_{b''} flipped.

    sage -python F14_prop11.py first 15_data/first_A4_w2_S9S8_data.json
    sage -python F14_prop11.py brane 15_data/brane_D4_w1.json K M
"""
import os
import sys
import time
import importlib
from fractions import Fraction
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
F = importlib.import_module("15_lib")
LD = importlib.import_module("15_load")
EX = importlib.import_module("F14_d5w5_rerun")
L = F.L
log = L.log


def addto(acc, w, x):
    acc[w] = acc[w] + x if w in acc else x


def nz(acc):
    return {w: x for w, x in acc.items() if not x.is_zero()}


def comp(U, first, second):
    """(first then second)(U) = sum_u first(U)[u] * second(u)"""
    acc = {}
    for u, a in first(U).items():
        for w, b in second(u).items():
            addto(acc, w, a * b)
    return acc


def plus(*ds):
    acc = {}
    for d in ds:
        for w, x in d.items():
            addto(acc, w, x)
    return acc


def scal(d, s):
    return {w: s * x for w, x in d.items()}


def main():
    mode, opts = sys.argv[1], sys.argv[2:]
    t0 = time.time()
    if mode == "first":
        rec = LD.load_first(opts[0])
        step = rec["step"]
        ctx, S, T, p, J, G = rec["ctx"], step.S, step.T, step.p, frozenset(step.J), rec["G"]
        tag = os.path.basename(opts[0])
    else:
        br = LD.load_brane(opts[0])
        k, m = int(opts[1]), int(opts[2])
        Jk, Jm = br["ideal"][k], br["ideal"][m]
        assert Jm < Jk and len(Jk - Jm) == 1
        (p,) = tuple(Jk - Jm)
        ctx, S, T, J, G = br["ctx"], br["env"][k], br["env"][m], frozenset(Jm), br["g"][(k, m)]
        tag = "%s S_%d->S_%d" % (os.path.basename(opts[0]), k, m)
    P = ctx.P
    zero = ctx.zero
    log("== %s: p = %s (colour %d); J = %s" % (tag, p, P.colour[p], sorted(J, key=lambda q: int(q[1:]))))
    log("   S_{J'}: left %s right %s | S_J: left %s right %s" % (S.left, S.right, T.left, T.right))
    Sv, Tv = list(S.vertices()), list(T.vertices())
    a_ = [U for U in Sv if p not in U]
    bp = [U for U in Sv if p in U]
    bpp = [w for w in Tv if p not in w]
    c_ = [w for w in Tv if p in w]
    outer = S.left[-1] == p and T.right[-1] == p
    # 0. cone shape
    n_ab = sum(1 for U in a_ for W in S.d(U) if p in W)
    n_bc = sum(1 for w in bpp for W in T.d(w) if p in W)
    log("   p outermost in left(S_{J'}) and right(S_J): %s; d_{J'} components a -> b': %d; d_J components b'' -> c: %d"
        % (outer, n_ab, n_bc))
    # 1. iota
    s = lambda U: (-1) ** len(U & J)
    bad_i, bad_i0, bad_state = 0, 0, 0
    for U in bp:
        if S.state(U) != T.state(U - {p}):
            bad_state += 1
            continue
        lhs = {W - {p}: x for W, x in S.d(U).items() if p in W}
        rhs = T.d(U - {p})
        for W2 in set(lhs) | set(rhs):
            x, y = lhs.get(W2, zero), rhs.get(W2, zero)
            if x * s(W2 | {p}) != y * s(U):
                bad_i += 1
                break
        for W2 in set(lhs) | set(rhs):
            if lhs.get(W2, zero) != rhs.get(W2, zero):
                bad_i0 += 1
                break
    log("   iota = (-1)^{|U cap J|} e: states differ at %d vertices; d_{b'} iota = iota d_{b''} fails at %d/%d vertices of b'; "
        "unsigned identity (control) fails at %d" % (bad_state, bad_i, len(bp), bad_i0))
    if not outer or n_ab or n_bc or bad_state:
        log("   the setting of Prop. 1.1 does not apply (cone shape / identification of b' and b''): stop [%.0fs]" % (time.time() - t0))
        return
    # 2. split G
    parts = dict(AB={}, AC={}, BC={}, BB={})
    for U, row in G.items():
        for w, x in row.items():
            parts[("A" if p not in U else "B") + ("B" if p not in w else "C")].setdefault(U, {})[w] = x
    GAB = lambda U: parts["AB"].get(U, {})
    GBC = lambda U: parts["BC"].get(U, {})
    GBB = lambda U: parts["BB"].get(U, {})
    dS = lambda U: S.d(U)
    dT = lambda w: T.d(w)
    dbp = lambda U: {W: x for W, x in S.d(U).items() if p in W}
    FX = lambda U: {W: x for W, x in S.d(U).items() if p not in W}
    dcc = lambda w: {W: x for W, x in T.d(w).items() if p in W}
    FY = lambda w: {W: x for W, x in T.d(w).items() if p not in W}
    ab_bad = sum(1 for U in a_ if nz(plus(comp(U, dS, GAB), comp(U, GAB, dT))))
    bc_bad = sum(1 for U in bp if nz(plus(comp(U, dbp, GBC), comp(U, GBC, dcc))))
    nt = lambda M: sum(len(list(x)) for r in M.values() for x in r.values())
    log("   G: AB %d, AC %d, BC %d, BB %d terms; G_AB anti-chain fails at %d/%d, G_BC at %d/%d" % (
        nt(parts["AB"]), nt(parts["AC"]), nt(parts["BC"]), nt(parts["BB"]), ab_bad, len(a_), bc_bad, len(bp)))
    if parts["AC"]:
        log("   G_AC != 0: Prop. 1.1 does not apply; stop")
        return
    # 3. the X-datum by exact solve
    gr = F.Grad(ctx)
    DS, DT = F.VDeg(S, gr), F.VDeg(T, gr)
    e0 = G[frozenset()][frozenset()]
    off = F.vsub(F.vadd(gr.vec(e0.degree(check_if_homogeneous=True)), DS(frozenset())), DT(frozenset()))
    ((_, lam),) = list(e0)
    xp = lambda U: L.dot(S, U, p)
    cp = P.colour[p]
    mono = None
    xi = {}
    for U in bp:
        R = F.vsub(F.vadd(F.vsub(DT(U - {p}), DS(U)), off), gr.ddeg[cp])
        e = gr.solve(R)
        assert e is not None and all(v >= 0 for v in e), "x_p iota has no polynomial monomial of the degree"
        assert mono is None or e == mono
        mono = e
        b = L.braid(S, U, T, U - {p})
        assert len(b.word()) == 0
        xi[U] = ctx.KLRW.term(b, gr.pmono(e) * xp(U) * s(U))          # x_p iota at U (monomial included)
    pb = F.Problem(ctx, S, T, {p}, 0, off, bp, extra_exclude=lambda U, U2, sig: p in U2, gr=gr, degS=DS, degT=DT,
                   verbose=False)
    pb.assemble()
    cols = list(pb.cols)
    colF = defaultdict(int)
    for U in bp:
        for w, x in nz(comp(U, FX, GAB)).items():
            F.add_products(colF, pb.rowid, (U, w), x)
    colc = defaultdict(int)
    for U in bp:
        F.add_products(colc, pb.rowid, (U, U - {p}), -xi[U])
    kF, kc = len(cols), len(cols) + 1
    cols += [dict(colF), dict(colc)]
    res = EX.exact_solve(len(cols), cols, {kF: Fraction(1)})
    log("   H-space b' -> b'' (strand-monotone + Xin5): %d coordinates; system %d rows; exact: %s, rank %d of %d unknowns" % (
        len(pb.coords), len(pb.rowid), "consistent" if res["consistent"] else "INCONSISTENT", res["rank"], res["nfree"]))
    if not res["consistent"]:
        log("   no X-datum in this ansatz: stop")
        return
    x = exact_particular(len(cols), cols, {kF: Fraction(1)})
    c = x.get(kc, Fraction(0))
    H = defaultdict(dict)
    for k in range(len(pb.coords)):
        v = x.get(k, 0)
        if v:
            U, U2 = pb.coords[k][0], pb.coords[k][1]
            addto(H[U], U2, pb.element(k, ctx.D(v.numerator) / v.denominator))
    H = {U: nz(r) for U, r in H.items()}
    Hf = lambda U: H.get(U, {})
    cq = ctx.D(c.numerator) / c.denominator
    fi = lambda U: {U - {p}: cq * xi[U]} if U in xi else {}        # f iota, f = c x_p
    HY = {U: nz(plus(GBB(U), scal(Hf(U), -1))) for U in bp}
    HYf = lambda U: HY.get(U, {})
    log("   solution: c = %s; H has %d terms, H^Y := G_BB - H has %d" % (c, nt(H), nt(HY)))
    # 4. direct composition
    bx = sum(1 for U in bp if nz(plus(comp(U, FX, GAB), comp(U, dbp, Hf), comp(U, Hf, dT), scal(fi(U), -1))))
    by = sum(1 for U in bp if nz(plus(comp(U, GBC, FY), comp(U, dbp, HYf), comp(U, HYf, dT), fi(U))))
    log("   X-equation F^X G_AB + [d, H] = f iota fails at %d/%d; Y-equation G_BC F^Y + [d, G_BB - H] = -f iota fails at %d/%d"
        % (bx, len(bp), by, len(bp)))
    # Kos: sources b' (tag 0) and b'' (tag 1); D_K(U in b') = d_{b'}(U) + f iota(U) ; D_K(w in b'') = - d_{b''}(w)
    DK = lambda v: (plus({(0, W): x for W, x in dbp(v[1]).items()}, {(1, W): x for W, x in fi(v[1]).items()})
                    if v[0] == 0 else {(1, W): -x for W, x in dT(v[1]).items()})
    DKlit = lambda v: (plus({(0, W): x for W, x in dbp(v[1]).items()}, {(1, W): x for W, x in fi(v[1]).items()})
                       if v[0] == 0 else {(1, W): x for W, x in dT(v[1]).items()})
    kv = [(0, U) for U in bp] + [(1, w) for w in bpp]
    sq = sum(1 for v in kv if nz(comp(v, DK, DK)))
    sqlit = sum(1 for v in kv if nz(comp(v, DKlit, DKlit)))
    log("   D_K = d_{b'} - d_{b''} + f iota: D_K^2 != 0 at %d/%d sources; literal cone d_{b'} + d_{b''} + f iota: D^2 != 0 at %d/%d"
        % (sq, len(kv), sqlit, len(kv)))
    # chi_1 : S_{J'} -> Kos
    def chi1(U):
        if p in U:
            return plus({(0, U): ctx.KLRW.term(L.braid(S, U, S, U), ctx.D(1))}, {(1, w): y for w, y in Hf(U).items()})
        return {(1, w): y for w, y in GAB(U).items()}
    n1 = sum(1 for U in Sv if nz(plus(comp(U, dS, chi1), scal(comp(U, chi1, DK), -1))))
    n1lit = sum(1 for U in Sv if nz(plus(comp(U, dS, chi1), scal(comp(U, chi1, DKlit), -1))))
    # chi_2 : Kos -> S_J
    def chi2(v, sign=1):
        if v[0] == 0:
            return plus(GBC(v[1]), HYf(v[1]))
        return {v[1]: sign * ctx.KLRW.term(L.braid(T, v[1], T, v[1]), ctx.D(1))}
    n2 = sum(1 for v in kv if nz(plus(comp(v, DK, chi2), comp(v, chi2, dT))))
    n2neg = sum(1 for v in kv if nz(plus(comp(v, DK, lambda u: chi2(u, -1)), comp(v, lambda u: chi2(u, -1), dT))))
    ncomp = sum(1 for U in Sv if nz(plus(comp(U, chi1, chi2), scal(G.get(U, {}), -1))))
    log("   chi_1 = (1, H, G_AB): D_{J'} chi_1 = chi_1 D_K fails at %d/%d sources (against the literal cone: %d)" % (n1, len(Sv), n1lit))
    log("   chi_2 = (G_BC, G_BB - H, 1): D_K chi_2 + chi_2 D_J = 0 fails at %d/%d (with 1_{b''} replaced by -1: %d)" % (n2, len(kv), n2neg))
    log("   chi_1 chi_2 = G fails at %d/%d sources of S_{J'}" % (ncomp, len(Sv)))
    # alpha vs e_X
    D = ctx.D
    eX = D("r_%d" % cp) ** (2 * sum(1 for q in J if P.colour[q] == cp))
    for q in J:
        if P.adj(q, p):
            eX *= D("t_%d_%d" % (cp, P.colour[q]))
    if cp == P.kL:
        eX *= D("u_%d" % cp)
    alpha = cq * gr.pmono(mono) / lam
    log("   lambda = %s; f = %s x_p; f/(lambda x_p) = %s; e_X = %s; ratio %s [%.0fs]" % (
        lam, cq * gr.pmono(mono), alpha, eX, alpha / eX, time.time() - t0))


def exact_particular(ncols, cols, fixed):
    """a particular exact solution (free unknowns = 0) of the system of EX.exact_solve, by back substitution"""
    rows = defaultdict(dict)
    b = defaultdict(Fraction)
    for k in range(ncols):
        for r, v in cols[k].items():
            v = EX.fr(v)
            if not v:
                continue
            if k in fixed:
                b[r] -= v * fixed[k]
            else:
                rows[r][k] = v
    pivots, order = {}, []
    for r in sorted(set(rows) | set(b), key=lambda r: len(rows.get(r, {}))):
        rw, bv = dict(rows.get(r, {})), b.get(r, Fraction(0))
        while True:
            hit = [c for c in rw if c in pivots]
            if not hit:
                break
            for c in hit:
                if c not in rw:
                    continue
                f = rw[c]
                prow, pbv = pivots[c]
                for c2, v2 in prow.items():
                    nv = rw.get(c2, 0) - f * v2
                    if nv:
                        rw[c2] = nv
                    else:
                        rw.pop(c2, None)
                bv -= f * pbv
        if not rw:
            assert not bv
            continue
        c0 = min(rw)
        inv = 1 / rw[c0]
        pivots[c0] = ({c: v * inv for c, v in rw.items()}, bv * inv)
        order.append(c0)
    x = dict(fixed)
    for c in reversed(order):
        rw, bv = pivots[c]
        x[c] = bv - sum((v * x.get(c2, 0) for c2, v in rw.items() if c2 != c), Fraction(0))
    return x


if __name__ == "__main__":
    main()
