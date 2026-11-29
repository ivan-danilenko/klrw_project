"""
R20 -- referee's own per-vertex lift (20 section 6) on a stored brane, from the generators G_km(0 -> 0) only.

  mode one   : local solves at parameters 1 (the Laurent class); then the forced Laurent monomial of every term is
               restored, every component of order n is multiplied by M^n (M = least monomial clearing all negative
               exponents), and D^2 = 0 is checked EXACTLY over R_pol by klrw products.  Also reported: whether the
               result has the stored first-order normalisation (it cannot if M != 1).
  mode formal: local solves directly over R_pol (exact multidegree), with the stored generators (12's lambda); a
               failure (rhs not in the image at some vertex) is reported with its vertex.
  --gen-scale VAR: multiply every generator by the variable VAR (test of a non-minimal normalisation over R_pol).

    sage -python R20_lift.py 15_data/brane_A3_w2.json [--modes one,formal]
"""
import os
import sys
import time
import importlib
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R20_lib as R  # noqa: E402
from sage.all import QQ, matrix, vector  # noqa: E402
H = importlib.import_module("R20_hom")
log = R.log


def lift(Bm, pot, gens):
    """per-vertex lift; returns (g, stats) or raises RuntimeError at the first unsolvable vertex"""
    K = Bm.K
    ks = sorted(Bm.ideal)
    pairs = sorted(((k, m) for k in ks for m in ks if Bm.ideal[m] < Bm.ideal[k]),
                   key=lambda km: len(Bm.ideal[km[0]] - Bm.ideal[km[1]]))
    g = {}
    st = defaultdict(int)
    for (k, m) in pairs:
        n = len(Bm.ideal[k] - Bm.ideal[m])
        c = R.sub(pot[k], pot[m])
        Sk, Sm = Bm.env[k], Bm.env[m]
        mids = [l for l in ks if Bm.ideal[m] < Bm.ideal[l] < Bm.ideal[k]]
        G = {}
        for U in sorted(Sk.vertices(), key=len):
            if n == 1 and not U:
                G[U] = {frozenset(): gens[(k, m)]}
                continue
            rhs = defaultdict(lambda: QQ(0))
            for Up, y in Sk.d(U).items():
                for w, z in G.get(Up, {}).items():
                    for kk, v in Bm.P.coords(y * z).items():
                        rhs[(w, kk)] -= v
            for l in mids:
                for Upp, y in g.get((k, l), {}).get(U, {}).items():
                    for w, z in g.get((l, m), {}).get(Upp, {}).items():
                        for kk, v in Bm.P.coords(y * z).items():
                            rhs[(w, kk)] -= v
            rhs = {a: v for a, v in rhs.items() if v}
            unk = []
            for U2 in Sm.vertices():
                if len(U2) != len(U) + n - 1:
                    continue
                for a in Bm.P.piece(Sk.state(U), Sm.state(U2), R.add(R.sub(Bm.D(k, U), Bm.D(m, U2)), c)):
                    unk.append((U2, a))
            if not rhs:
                continue
            st["systems"] += 1
            st["max_unknowns"] = max(st["max_unknowns"], len(unk))
            cols = []
            for (U2, a) in unk:
                col = {}
                for w, y in Sm.d(U2).items():
                    for kk, v in Bm.P.coords(a * y).items():
                        col[(w, kk)] = col.get((w, kk), 0) + v
                cols.append(col)
            keys = {}
            for col in cols:
                for kk in col:
                    keys.setdefault(kk, len(keys))
            for kk in rhs:
                keys.setdefault(kk, len(keys))
            M = matrix(QQ, len(keys), max(len(unk), 1), sparse=True)
            for j, col in enumerate(cols):
                for kk, v in col.items():
                    M[keys[kk], j] = v
            b = vector(QQ, len(keys), sparse=True)
            for kk, v in rhs.items():
                b[keys[kk]] = v
            try:
                x = M.solve_right(b)
            except ValueError:
                raise RuntimeError("unsolvable at S_%d -> S_%d, source %s (|U| = %d, order %d; %d unknowns)" % (
                    k, m, sorted(U), len(U), n, len(unk)))
            row = defaultdict(lambda: K.zero())
            for (U2, a), xi in zip(unk, x):
                if xi:
                    row[U2] += xi * a
            G[U] = {U2: e for U2, e in row.items() if not e.is_zero()}
        G = {U: r for U, r in G.items() if r}
        if G:
            g[(k, m)] = G
    return g, st


def defects(Bm, g, exact_poly=True):
    """number of (pair, source) with d_k g + g d_m + sum g g != 0; exact klrw arithmetic (exact_poly) or coords"""
    K = Bm.K
    ks = sorted(Bm.ideal)
    bad = 0
    for k in ks:
        for m in ks:
            if not Bm.ideal[m] < Bm.ideal[k]:
                continue
            mids = [l for l in ks if Bm.ideal[m] < Bm.ideal[l] < Bm.ideal[k]]
            G = g.get((k, m), {})
            for U in Bm.env[k].vertices():
                acc = defaultdict(lambda: K.zero())
                for Up, y in Bm.env[k].d(U).items():
                    for w, z in G.get(Up, {}).items():
                        acc[w] += y * z
                for U2, y in G.get(U, {}).items():
                    for w, z in Bm.env[m].d(U2).items():
                        acc[w] += y * z
                for l in mids:
                    for U2, y in g.get((k, l), {}).get(U, {}).items():
                        for w, z in g.get((l, m), {}).get(U2, {}).items():
                            acc[w] += y * z
                if exact_poly:
                    nz = any(not x.is_zero() for x in acc.values())
                else:
                    nz = any(Bm.P.coords(x) for x in acc.values())
                bad += nz
    return bad


def restore(Bm, pot, g):
    """Laurent monomials restored; component of order n multiplied by M^n; returns (g_poly, M)"""
    K, gr, D = Bm.K, Bm.gr, Bm.K.base()
    terms = []
    neg = [0] * len(gr.pnames)
    for (k, m), G in g.items():
        c = R.sub(pot[k], pot[m])
        for U, row in G.items():
            for U2, x in row.items():
                Rtot = R.add(R.sub(Bm.D(k, U), Bm.D(m, U2)), c)
                for b, cf in x:
                    for e, q in cf.iterator_exp_coeff():
                        dots = {nm: a for nm, a in zip(gr.names, e) if a and nm.startswith("x_")}
                        Rp = R.sub(Rtot, gr.vec(K.braid_degree(b)))
                        for nm, a in dots.items():
                            for _ in range(a):
                                Rp = R.sub(Rp, gr.xdeg[nm])
                        pe = gr.solve(Rp)
                        assert pe is not None
                        neg = [max(a, -x) for a, x in zip(neg, pe)]
                        terms.append(((k, m), U, U2, b, dots, pe, q))
    gp = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: K.zero())))
    for (k, m), U, U2, b, dots, pe, q in terms:
        n = len(Bm.ideal[k] - Bm.ideal[m])
        ex = [x + n * a for x, a in zip(pe, neg)]
        assert min(ex) >= 0
        mon = D(q)
        for nm, a in zip(gr.pnames, ex):
            if a:
                mon *= D(nm) ** a
        for nm, a in dots.items():
            mon *= D(nm) ** a
        gp[(k, m)][U][U2] += K.term(b, mon)
    return {km: {U: {w: x for w, x in r.items() if not x.is_zero()} for U, r in G.items()} for km, G in gp.items()}, \
        {nm: a for nm, a in zip(gr.pnames, neg) if a}


def main():
    path = sys.argv[1]
    args = sys.argv[2:]
    modes = ["one", "formal"]
    scale = None
    for i, a in enumerate(args):
        if a == "--modes":
            modes = args[i + 1].split(",")
        if a == "--gen-scale":
            scale = args[i + 1]
    for mode in modes:
        t0 = time.time()
        Bm = H.B(path, mode)
        offs, pot, bad = Bm.placement()
        assert not bad
        gens = {}
        for (k, m), G in Bm.g.items():
            if len(Bm.ideal[k] - Bm.ideal[m]) == 1:
                x = G[frozenset()][frozenset()]
                if scale:
                    x = Bm.K.base()(scale) * x
                    pot = None
                gens[(k, m)] = x
        if pot is None:
            # potentials of the rescaled generators
            Bm.g = {km: {frozenset(): {frozenset(): x}} for km, x in gens.items()}
            offs, pot, bad = Bm.placement()
        try:
            g, st = lift(Bm, pot, gens)
        except RuntimeError as e:
            log("[%s] LIFT FAILED: %s [%.0fs]" % (mode, e, time.time() - t0))
            continue
        nterms = {km: sum(len(list(x)) for r in G.values() for x in r.values()) for km, G in g.items()}
        log("[%s] lift done: %s; terms per component %s [%.0fs]" % (mode, dict(st), dict(sorted(nterms.items())), time.time() - t0))
        if mode == "one":
            nb = defects(Bm, g, exact_poly=False)
            log("[one] D^2 = 0 at parameters 1 (coordinates): %s (%d defects)" % (nb == 0, nb))
            gp, M = restore(Bm, pot, g)
            nb2 = defects(Bm, gp, exact_poly=True)
            log("[one] Laurent monomials restored, order-n components times M^n, M = %s: D^2 = 0 exactly over R_pol: %s (%d defects)" % (
                M, nb2 == 0, nb2))
            for km in sorted(gens):
                a = gp[km][frozenset()][frozenset()]
                log("   first order %s: rebuilt over R_pol G(0->0) = %s ; stored %s" % (km, a, gens[km]))
            # compare the stored brane's higher components with the rebuilt ones (up to M^n) -- only the
            # number of terms; equality is not expected (any particular solution)
        else:
            nb2 = defects(Bm, g, exact_poly=True)
            log("[formal] D^2 = 0 exactly over R_pol for the lift with the stored generators: %s (%d defects)" % (nb2 == 0, nb2))
    log("DONE")


if __name__ == "__main__":
    main()
