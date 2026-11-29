"""
20 -- Task G: the comparison theorem made effective.  From the MODULE-LEVEL data only (the generators
G_km(0 -> 0) of the first-order components of a stored brane, i.e. the module maps Delta_k -> Delta_m), rebuild a
whole brane (all components of all orders) by LOCAL linear algebra, vertex by vertex, at parameters 1:

    for each pair J_m < J_k (order n), for each source vertex U of S_k in increasing |U|:
        solve   sum_{U2} X(U -> U2) d_m(U2 -> w)  =  rhs(U -> w)   for all w,
        rhs(U -> w) = - sum_{U'} d_k(U -> U') g_km(U' -> w) - sum_l sum_{U''} g_kl(U -> U'') g_lm(U'' -> w),
    unknowns X(U -> U2) in the complete degree pieces of e_U A e_U2 (|U2| = |U| + n - 1); any particular solution.
    (first order, U = empty: X(0 -> 0) := the module-map generator, not solved.)

By 20 Lemma 1.1 a solution at parameters 1, homogeneous in the Laurent multidegree, is (after restoring the forced
Laurent monomial of every term) a solution over the Laurent ring; it is then a twisted complex over the polynomial
ring after multiplying every component by a large enough monomial (not done here).
Check: D^2 = 0 at parameters 1 by direct composition on every component (independent of the solver), negative
control (one coefficient doubled).

    sage -python 20_lift.py 15_data/brane_A3_w2.json
"""
import os
import sys
import json
import time
import random
import importlib
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("20_lib")
MM = importlib.import_module("20_modmaps")
F = importlib.import_module("15_lib")
log = L.log
from sage.all import matrix, vector, QQ  # noqa: E402


def add_coords(acc, comp, cs, f=1):
    for k, v in cs.items():
        acc[(comp, k)] = acc.get((comp, k), 0) + f * v


class Lifter:
    def __init__(self, path, mode="one", step=None):
        """path: a brane file; or step = (ctx, S_J', S_J, generator) for one first-order component (keys 1 -> 0)"""
        if step is None:
            self.B = MM.BraneModules(path, mode)
            B = self.B
            _, self.pot, bad = B.placement()
            assert not bad
        else:
            ctx, S, T, gen = step
            self.B = MM.BraneModules.from_envs(ctx, {1: S, 0: T}, mode)
            B = self.B
            B.ideal = {1: frozenset([1]), 0: frozenset()}
            c = None
            for b, cf in gen:
                c = B.sp.vec(ctx.KLRW.term(b, cf).degree(check_if_homogeneous=True))
            self.pot = {1: c, 0: (0,) * len(c)}
        self.ctx = B.ctx
        self.K = self.ctx.KLRW
        self.g = {}                 # (k, m) -> {U: {U2: element}}
        self.inc = {}
        self.stats = defaultdict(int)

    def lift_pair(self, k, m, gen=None):
        B = self.B
        Sk, Sm = B.env[k], B.env[m]
        n = len(B.ideal[k] - B.ideal[m])
        c = F.vsub(self.pot[k], self.pot[m])
        mids = [l for l in B.ideal if B.ideal[m] < B.ideal[l] < B.ideal[k] and (k, l) in self.g and (l, m) in self.g]
        G = {}
        verts = sorted(Sk.vertices(), key=len)
        for U in verts:
            # right-hand side (coordinates at parameters 1)
            rhs = {}
            for Up, y in Sk.d(U).items():
                for w, z in G.get(Up, {}).items():
                    add_coords(rhs, w, B.sp.coords(y * z), -1)
            for l in mids:
                for Upp, y in self.g[(k, l)].get(U, {}).items():
                    for w, z in self.g[(l, m)].get(Upp, {}).items():
                        add_coords(rhs, w, B.sp.coords(y * z), -1)
            rhs = {a: v for a, v in rhs.items() if v}
            if n == 1 and not U:
                G[U] = {frozenset(): gen}
                self.stats["fixed"] += 1
                # consistency: generator alone at the bottom (no target below) -- nothing to solve
                continue
            unknowns = []
            if getattr(self, "ansatz", "full") == "mono":
                # strand-monotone coordinates only (15_lib.Problem, no linker condition): a smaller ansatz; a solution
                # found in it is a solution
                if not hasattr(self, "_pb"):
                    self._pb = dict(gr=F.Grad(self.ctx))
                    self._pb["degS"] = F.VDeg(Sk, self._pb["gr"])
                    self._pb["degT"] = F.VDeg(Sm, self._pb["gr"])
                pb = F.Problem(self.ctx, Sk, Sm, (), n - 1, c, sources=[U], mono=True, xin5=False, max_dots=8,
                               gr=self._pb["gr"], degS=self._pb["degS"], degT=self._pb["degT"], verbose=False)
                assert not pb.stats.get("too_many_dots")
                for kk in range(len(pb.coords)):
                    unknowns.append((pb.coords[kk][1], pb.element(kk)))
            else:
                for U2 in Sm.vertices():
                    if len(U2) != len(U) + n - 1:
                        continue
                    R = F.vadd(F.vsub(B.D(k, U), B.D(m, U2)), c)
                    for a in B.sp.piece(Sk.state(U), Sm.state(U2), R):
                        unknowns.append((U2, a))
            if not unknowns:
                if rhs:
                    raise RuntimeError("no unknowns but non-zero rhs at %s (S_%d -> S_%d)" % (sorted(U), k, m))
                continue
            cols = []
            for (U2, a) in unknowns:
                col = {}
                for w, y in Sm.d(U2).items():
                    add_coords(col, w, B.sp.coords(a * y))
                cols.append(col)
            keys = {}
            for col in cols:
                for kk in col:
                    keys.setdefault(kk, len(keys))
            for kk in rhs:
                keys.setdefault(kk, len(keys))
            self.stats["systems"] += 1
            self.stats["unknowns"] += len(unknowns)
            self.stats["max_unknowns"] = max(self.stats["max_unknowns"], len(unknowns))
            if not keys:
                continue
            M = matrix(QQ, len(keys), len(unknowns), sparse=True)
            for j, col in enumerate(cols):
                for kk, v in col.items():
                    M[keys[kk], j] = v
            b = vector(QQ, len(keys), sparse=True)
            for kk, v in rhs.items():
                b[keys[kk]] = v
            if not rhs:
                continue            # choose X = 0
            try:
                x = M.solve_right(b)
            except ValueError:
                raise RuntimeError("local obstruction at %s (S_%d -> S_%d): rhs not in the image" % (sorted(U), k, m))
            row = defaultdict(lambda: self.K.zero())
            for (U2, a), xi in zip(unknowns, x):
                if xi:
                    row[U2] += xi * a
            G[U] = {U2: e for U2, e in row.items() if not e.is_zero()}
        G = {U: r for U, r in G.items() if r}
        if G:
            self.g[(k, m)] = G
        return G

    def run(self):
        B = self.B
        t0 = time.time()
        pairs = sorted(((k, m) for k in B.ideal for m in B.ideal if B.ideal[m] < B.ideal[k]),
                       key=lambda km: len(B.ideal[km[0]] - B.ideal[km[1]]))
        for (k, m) in pairs:
            n = len(B.ideal[k] - B.ideal[m])
            gen = None
            if n == 1:
                gen = B.g[(k, m)][frozenset()][frozenset()]
            G = self.lift_pair(k, m, gen)
            nt = sum(len(list(x)) for r in G.values() for x in r.values())
            log("   S_%d -> S_%d (order %d): %d terms (stored: %s) [%.0fs]" % (
                k, m, n, nt, sum(len(list(x)) for r in B.g.get((k, m), {}).values() for x in r.values()) if (k, m) in B.g else 0,
                time.time() - t0))
        return time.time() - t0

    def check(self, gmap=None):
        """D^2 = 0 at parameters 1 on every pair (Massey equations), by direct composition"""
        B = self.B
        g = gmap or self.g
        bad = []
        for k in B.ideal:
            for m in B.ideal:
                if not B.ideal[m] < B.ideal[k]:
                    continue
                Sk, Sm = B.env[k], B.env[m]
                G = g.get((k, m), {})
                mids = [l for l in B.ideal if B.ideal[m] < B.ideal[l] < B.ideal[k]]
                for U in Sk.vertices():
                    acc = {}
                    for Up, y in Sk.d(U).items():
                        for w, z in G.get(Up, {}).items():
                            add_coords(acc, w, B.sp.coords(y * z))
                    for U2, y in G.get(U, {}).items():
                        for w, z in Sm.d(U2).items():
                            add_coords(acc, w, B.sp.coords(y * z))
                    for l in mids:
                        for U2, y in g.get((k, l), {}).get(U, {}).items():
                            for w, z in g.get((l, m), {}).get(U2, {}).items():
                                add_coords(acc, w, B.sp.coords(y * z))
                    if any(v for v in acc.values()):
                        bad.append((k, m, U))
        return bad


def restore_and_rescale(LF):
    """Laurent lift (forced monomial of every term, 20 Lemma 1.1(b)) and rescaling of S_k by p^{l(k) M}
    (l = |J_k|, M = the largest negative exponent per parameter), giving a brane over the POLYNOMIAL algebra"""
    B = LF.B
    gr, D, K = B.sp.gr, LF.ctx.D, LF.K
    terms = []
    neg = [0] * len(gr.pnames)
    for (k, m), G in LF.g.items():
        c = F.vsub(LF.pot[k], LF.pot[m])
        for U, r in G.items():
            for U2, x in r.items():
                R = F.vadd(F.vsub(B.D(k, U), B.D(m, U2)), c)
                for b, cf in x:
                    for e, q in cf.iterator_exp_coeff():
                        dots = {g: a for g, a in zip(B.sp.gens, e) if a and g.startswith("x_")}
                        Rp = F.vsub(R, B.sp.vec(K.braid_degree(b)))
                        for g, a in dots.items():
                            for _ in range(a):
                                Rp = F.vsub(Rp, gr.ddeg[int(g.split("_")[1])])
                        pe = gr.solve(Rp)
                        assert pe is not None, "term not homogeneous in the Laurent multidegree"
                        neg = [max(a, -x) for a, x in zip(neg, pe)]
                        terms.append(((k, m), U, U2, b, dots, pe, q))
    out = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: K.zero())))
    for (k, m), U, U2, b, dots, pe, q in terms:
        dl = len(B.ideal[k]) - len(B.ideal[m])
        ex = [x + dl * a for x, a in zip(pe, neg)]
        assert all(x >= 0 for x in ex)
        mon = D(q)
        for nme, a in zip(gr.pnames, ex):
            if a:
                mon *= D(nme) ** a
        for g, a in dots.items():
            mon *= D(g) ** a
        out[(k, m)][U][U2] += K.term(b, mon)
    return {km: {U: dict(r) for U, r in G.items()} for km, G in out.items()}, dict(zip(gr.pnames, neg))


def check_poly(LF, gp):
    """D^2 = 0 over the polynomial algebra (15_load.massey_defect, klrw products, no specialisation)"""
    LD = importlib.import_module("15_load")
    B = LF.B
    nbad = 0
    for k in B.ideal:
        for m in B.ideal:
            if not B.ideal[m] < B.ideal[k]:
                continue
            mids = [l for l in B.ideal if B.ideal[m] < B.ideal[l] < B.ideal[k] and (k, l) in gp and (l, m) in gp]
            if (k, m) not in gp and not mids:
                continue
            bad = LD.massey_defect(LF.ctx, B.env[k], B.env[m], gp.get((k, m), {}), [(gp[(k, l)], gp[(l, m)]) for l in mids])
            nbad += len(bad)
    return nbad


def lift_step(path, divide=None, ansatz="full"):
    """local lift over the POLYNOMIAL algebra (mode formal) of one stored first-order component, from its generator
    G(0->0) (divided by the variable `divide` if given); returns (success, message); success is checked by direct
    composition (12_lib.check_all)"""
    LD = importlib.import_module("15_load")
    L12 = importlib.import_module("12_lib")
    rec = LD.load_first(path)
    ctx, step = rec["ctx"], rec["step"]
    gen = rec["G"][frozenset()][frozenset()]
    if divide:
        (b, cf), = list(gen)
        gen = ctx.KLRW.term(b, cf // ctx.D(divide))
    LF = Lifter(None, "formal", step=(ctx, step.S, step.T, gen))
    LF.ansatz = ansatz
    t0 = time.time()
    try:
        G = LF.lift_pair(1, 0, gen)
    except RuntimeError as e:
        return False, "%s [%.0fs, %s]" % (e, time.time() - t0, dict(LF.stats))
    n, fails = L12.check_all(step, lambda U: G.get(U, {}))
    return not fails, "%d terms; d G + G d = 0 at %d/%d sources [%.0fs, %s]" % (
        sum(len(list(x)) for r in G.values() for x in r.values()), n - len(fails), n, time.time() - t0, dict(LF.stats))


if __name__ == "__main__":
    if sys.argv[1] in ("--setup", "--setup-mono"):
        # a step without a record: 15_first.setup_step (12's chains), generator = 12's sigma-generator at (0 -> 0)
        L12 = importlib.import_module("12_lib")
        FI = importlib.import_module("15_first")
        SG = importlib.import_module("12_sigma")
        t, rk, nd, st = sys.argv[2:6]
        ctx, step, info, how = FI.setup_step([t, rk, nd], ["--step", st])
        gen = SG.SigmaGen(step).G(frozenset())[frozenset()]
        LF = Lifter(None, "formal", step=(ctx, step.S, step.T, gen))
        LF.ansatz = "mono" if sys.argv[1] == "--setup-mono" else "full"
        t0 = time.time()
        try:
            G = LF.lift_pair(1, 0, gen)
            n, fails = L12.check_all(step, lambda U: G.get(U, {}))
            log("%s%s_w%s step %s (%s), generator %s: local lift over Q[r,t,u] (%s ansatz): SUCCESS, %d terms; d G + G d = 0 at %d/%d sources [%.0fs, %s]" % (
                t, rk, nd, st, how, gen, LF.ansatz, sum(len(list(x)) for r in G.values() for x in r.values()), n - len(fails), n, time.time() - t0, dict(LF.stats)))
            if not fails:
                LD = importlib.import_module("15_load")
                G2, U = LD.perturbed(G)
                _, f2 = L12.check_all(step, lambda V: G2.get(V, {}), [U] + [V for V in step.S.vertices() if U in step.S.d(V)])
                log("negative control (one coefficient doubled): %s" % ("detected" if f2 else "NOT detected"))
        except RuntimeError as e:
            log("%s%s_w%s step %s: local lift (%s ansatz) FAILED: %s [%.0fs, %s]" % (t, rk, nd, st, LF.ansatz, e, time.time() - t0, dict(LF.stats)))
        sys.exit(0)
    if sys.argv[1] in ("--step", "--step-mono"):
        for path in sys.argv[2:]:
            dv = None
            if ":" in path:
                path, dv = path.split(":")
            ok, msg = lift_step(path, dv, "mono" if sys.argv[1] == "--step-mono" else "full")
            log("%s%s: local lift over Q[r,t,u]: %s; %s" % (os.path.basename(path), "" if dv is None else " (generator / %s)" % dv, ok, msg))
        sys.exit(0)
    path = sys.argv[1]
    tag = os.path.basename(path).replace(".json", "").replace("brane_", "")
    LF = Lifter(path)
    log("== %s: lifting the module maps (parameters 1), vertex by vertex" % tag)
    T = LF.run()
    log("local systems: %s; time %.0fs" % (dict(LF.stats), T))
    t0 = time.time()
    bad = LF.check()
    log("CHECK D^2 = 0 at parameters 1 on every component, every source: %s (%d defects) [%.0fs]" % (not bad, len(bad), time.time() - t0))
    # negative control
    keys = [(km, U, U2) for km, G in LF.g.items() for U, r in G.items() for U2 in r]
    km, U, U2 = random.Random(3).choice(keys)
    g2 = {a: {u: dict(r) for u, r in G.items()} for a, G in LF.g.items()}
    x = g2[km][U][U2]
    b, cf = list(x)[0]
    g2[km][U][U2] = x + LF.K.term(b, cf)
    bad2 = LF.check(g2)
    log("negative control (one coefficient of S_%d -> S_%d doubled): %s" % (km[0], km[1], "detected" if bad2 else "NOT detected"))
    t0 = time.time()
    gp, M = restore_and_rescale(LF)
    nb = check_poly(LF, gp)
    log("POLYNOMIAL brane (Laurent monomials restored, S_k rescaled by p^(|J_k| M), M = %s): D^2 = 0 over Q[r, t, u]: %s (%d defects) [%.0fs]" % (
        {a: b for a, b in M.items() if b}, nb == 0, nb, time.time() - t0))
    nterms = {"%d->%d" % km: sum(len(list(x)) for r in G.values() for x in r.values()) for km, G in LF.g.items()}
    json.dump(dict(case=tag, stats=dict(LF.stats), seconds=T, check=not bad, negctrl=bool(bad2), nterms=nterms,
                   poly_check=(nb == 0), rescaling_M={a: b for a, b in M.items() if b}),
              open(os.path.join(HERE, "20_data", "lift_%s.json" % tag), "w"), indent=1)
    log("DONE")
