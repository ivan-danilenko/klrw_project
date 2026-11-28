"""
12 section 3.3: the symmetry sigma = mirror o transpose (10 section 3) on the klrw algebra, and the
sigma-symmetric generator: the X-side part of a gluing component is the sigma-image of the Y-side part
of the gluing component of the mirrored step (poset reversed, red colours exchanged).

    python3 12_sigma.py A 3 2 [--steps K,..] [--sample N]      # all steps of sl_4 omega_2, full generator

sigma on an element  f * psi_w : s -> s'  (dots f at the source):  word reversed, letters i -> N - i, sign
(-1) per crossing of two black strands of equal colour, dots moved to the other end with mirrored
indices (x_{c,k} -> x_{c, n_c + 1 - k}); an anti-automorphism with the same r, t, u (10 section 3).
Vertex correspondence: U -> U^sigma = (all elements) - U (A <-> C, BL <-> BR).
"""
import sys
import os
import time
import random
import copy
import importlib
from collections import defaultdict, Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
L = importlib.import_module("12_lib")
U12 = importlib.import_module("12_unique")
FG = importlib.import_module("12_full")
log = L.log


def mirror_ctx(ctx):
    P = ctx.P
    Pm = L.Poset(P.ct, P.elems, P.colour, {(b, a) for (a, b) in P.less}, P.kR, P.kL)
    c2 = copy.copy(ctx)
    c2.P = Pm
    return c2


def mirror_step(step, ctxm):
    S, T = step.S, step.T
    chains = dict(src=(list(T.right), list(T.left)), tgt=(list(S.right), list(S.left)))
    Jm = frozenset(step.P.elems) - step.Jp
    return L.StepData(ctxm, Jm, step.p, chains=chains)


class Sigma:
    """sigma: elements of the mirrored envelopes -> elements of the original ones"""

    def __init__(self, ctx):
        self.ctx = ctx
        self.KLRW = ctx.KLRW
        self.D = ctx.D
        self.ncol = Counter(ctx.P.colour[q] for q in ctx.P.elems)

    def dots_mirror(self, f):
        """x_{c,k} -> x_{c, n_c+1-k}"""
        D = self.D
        names = D.variable_names()
        img = []
        for nm in names:
            if nm.startswith("x_"):
                _, c, k = nm.split("_")
                c, k = int(c), int(k)
                img.append(D("x_%d_%d" % (c, self.ncol[c] + 1 - k)))
            else:
                img.append(D(nm))
        return D.hom(img)(f) if hasattr(D, "hom") else f.subs({D(n): v for n, v in zip(names, img)})

    def __call__(self, x, envS_m, V, envT_m, W, envS, U, envT, U2):
        """x : V -> W (mirrored envelopes); returns sigma(x) : U -> U2 with U = sigma(W), U2 = sigma(V)"""
        KLRW, D = self.KLRW, self.D
        Nst = len(envS_m.labels(V))
        out = KLRW.zero()
        for b, f in x:
            lab = list(envS_m.labels(V))
            sgn = 1
            for letter in b.word():
                a1, a2 = lab[letter - 1], lab[letter]
                if a1 not in ("WL", "WR") and a2 not in ("WL", "WR") and \
                        self.ctx.P.colour[a1] == self.ctx.P.colour[a2]:
                    sgn = -sgn
                lab[letter - 1], lab[letter] = a2, a1
            word = tuple(Nst - int(i) for i in reversed(b.word()))
            el = KLRW.element_from_braid(word, left_state=envS.state(U)) if word else KLRW.idempotent(envS.state(U))
            fm = self.dots_mirror(f)
            out += sgn * (el * (fm * KLRW.idempotent(envT.state(U2))))
        return out


class SigmaGen:
    """
    The sigma-symmetric generator of a step:  G = Ypart(step) + alpha * eps sigma(Ypart(mirror step)) eps,
    eps = vertex signs relating sigma(d of the mirrored envelopes) to the tree-formula d,
    alpha = monomial * sign fixing (i) to the closed rule (sign (-1)^{N_X} * strand sign, lam e_X = mu e_Y).
    """

    def __init__(self, step, rng=None, flags=None):
        self.step = step
        ctx = step.ctx
        self.ctx = ctx
        self.ctxm = mirror_ctx(ctx)
        self.mstep = mirror_step(step, self.ctxm)
        self.sig = Sigma(ctx)
        self.gY = FG.FullGen(step, flags)
        self.gX = FG.FullGen(self.mstep, flags)
        rng = rng or random.Random(1)
        for g in (self.gY, self.gX):
            srcs = list(g.S.vertices())
            g.setup(srcs if len(srcs) <= 512 else rng.sample(srcs, 512))
        self.all = frozenset(step.P.elems)
        self._epsS, self._epsT = {frozenset(): 1}, {frozenset(): 1}
        self._cache = {}
        self.alpha = None
        self._fix_alpha()

    # -- vertex signs: sigma(d_{T^m}) = eps d_S eps on S_{J'};  sigma(d_{S^m}) = eps d_T eps on S_J
    def eps(self, which, U):
        env, envm, cache = (self.step.S, self.mstep.T, self._epsS) if which == "S" else (self.step.T, self.mstep.S, self._epsT)
        if U in cache:
            return cache[U]
        q = max(U, key=lambda z: env.slot_of[z])
        U0 = U - {q}
        e0 = self.eps(which, U0)
        x = env.d(U)[U0]
        V, W = self.all - U0, self.all - U          # mirrored: lowering q in envm goes from V = sigma(U0) to W = sigma(U)
        xm = envm.d(V).get(W)
        y = self.sig(xm, envm, V, envm, W, env, U, env, U0)
        r = ratio(y, x)
        assert r in (1, -1), (which, U, r)
        cache[U] = e0 * r
        return cache[U]

    def ypart(self, g, U):
        """the Y-side terms of FullGen g at U (drop (i) and X-side (iii)); cached"""
        key = (id(g), U)
        if not hasattr(self, "_ycache"):
            self._ycache = {}
        if key in self._ycache:
            return self._ycache[key]
        self._ycache[key] = self._ypart(g, U)
        return self._ycache[key]

    def _ypart(self, g, U):
        out = {}
        S, T = g.S, g.T
        for rec in g.raw_terms(U):
            kind = rec[0]
            if kind == "i":
                continue
            if kind == "iii" and g.depth[rec[6]["q"]][0] == "L":
                continue
            U2 = rec[1]
            for (b, cf, ex, x) in g.term_element(U, rec, None):
                if ex is None:
                    continue
                ex2 = dict(ex)
                for n_, v_ in g.norm.items():
                    ex2[n_] = ex2.get(n_, 0) + v_
                m = g.ps.mono(ex2) if all(v >= 0 for v in ex2.values()) else None
                if m is None:
                    continue
                if x is not None:
                    m = m * x
                el = g.ctx.KLRW.term(b, g.ctx.D(cf) * m)
                out[U2] = out[U2] + el if U2 in out else el
        return out

    def xpart_raw(self, U):
        """sigma(Ypart(mirror)) at the source U of S_{J'} (before alpha, with vertex signs)"""
        step, ms = self.step, self.mstep
        Um = self.all - U          # vertex of mstep.T
        out = {}
        n = len(U)
        # candidate targets U2 in S_J: |U2| = |U|, |U ^ U2| <= 4
        elems = list(self.all)
        inU = [q for q in elems if q in U]
        outU = [q for q in elems if q not in U]
        import itertools
        cands = {U}
        for k in (1, 2):
            for rem in itertools.combinations(inU, k):
                for add in itertools.combinations(outU, k):
                    cands.add((U - set(rem)) | set(add))
        for U2 in cands:
            V = self.all - U2       # vertex of mstep.S
            if not any(rec[1] == Um for rec in self.gX.raw_terms(V)):
                continue
            row = self.ypart(self.gX, V)
            if Um not in row:
                continue
            y = self.sig(row[Um], ms.S, V, ms.T, Um, step.S, U, step.T, U2)
            if not y.is_zero():
                out[U2] = self.eps("S", U) * self.eps("T", U2) * y
        return out

    def _fix_alpha(self):
        step = self.step
        U0 = frozenset()
        xp = self.xpart_raw(U0)
        y = xp.get(U0)
        assert y is not None, "no (i) term from sigma"
        ((b, cf),) = list(y)
        # wanted: (i) = (-1)^{N_X} * strand sign * lam with lam e_X = mu e_Y, mu = coefficient of (ii) in Ypart
        Up = frozenset([step.p])
        yi = self.ypart(self.gY, Up)[Up]
        ((b2, cf2),) = list(yi)
        mu = cf2 * L.strand_sign(step.S, Up, step.T, Up) * (-1) ** self.gY.NY
        eY, eX = self.gY.lam_mu()   # eY/g, eX/g
        lam = mu * eY / eX
        want = (-1) ** self.gY.NX * L.strand_sign(step.S, U0, step.T, U0) * lam
        alpha = want / cf
        # make everything polynomial: if alpha has a denominator, rescale the Y part instead
        num, den = alpha.numerator(), alpha.denominator()
        self.alpha_num, self.alpha_den = num, den

    def G(self, U):
        if U in self._cache:
            return self._cache[U]
        acc = {}
        for U2, x in self.ypart(self.gY, U).items():
            acc[U2] = self.alpha_den * x
        for U2, x in self.xpart_raw(U).items():
            acc[U2] = acc[U2] + self.alpha_num * x if U2 in acc else self.alpha_num * x
        self._cache[U] = {w: v for w, v in acc.items() if not v.is_zero()}
        return self._cache[U]


def ratio(y, x):
    dx, dy = dict(x), dict(y)
    if set(dx) != set(dy):
        return None
    ks = set(dy[b] / dx[b] for b in dx)
    return ks.pop() if len(ks) == 1 else None


def run(ctx, J, p, samples=None, rng=None, flags=None):
    t0 = time.time()
    step = L.StepData(ctx, J, p)
    sg = SigmaGen(step, rng, flags)
    srcs = list(step.S.vertices())
    if samples and samples < len(srcs):
        srcs = rng.sample(srcs, samples)
    n, fails = L.check_all(step, sg.G, srcs)
    res = dict(p=p, J=sorted(J, key=lambda q: int(q[1:])), NX=sg.gY.NX, NY=sg.gY.NY,
               alpha="%s/%s" % (sg.alpha_num, sg.alpha_den), checked=n, failures=len(fails),
               seconds=round(time.time() - t0, 1))
    if fails:
        U, bad = fails[0]
        res["first_failure"] = L.fmt_st(step.S, U)
        res["first_failure_components"] = [(L.fmt_st(step.T, w), [(m, str(c)) for m, c in L.show_element(step, U, w, x)][:4])
                                           for w, x in list(bad.items())[:3]]
    return res, sg, step, fails


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    opts = sys.argv[1:]
    t, rank, node = args[0], int(args[1]), int(args[2])
    samples = int(opts[opts.index("--sample") + 1]) if "--sample" in opts else None
    seed = int(opts[opts.index("--seed") + 1]) if "--seed" in opts else 0
    which = [int(x) for x in opts[opts.index("--steps") + 1].split(",")] if "--steps" in opts else None
    flags = opts[opts.index("--flags") + 1].split(",") if "--flags" in opts else None
    rng = random.Random(seed)
    P = L.Poset.minuscule(t, rank, node)
    log("case %s%d omega_%d: %s kL %d kR %d" % (t, rank, node, " ".join("%s:c%d" % (q, P.colour[q]) for q in P.elems), P.kL, P.kR))
    ctx = L.Ctx(P)
    summ = Counter()
    for i, (J, p) in enumerate(P.adjacent_steps()):
        if which is not None and i not in which:
            continue
        res, sg, step, fails = run(ctx, J, p, samples, rng, flags)
        summ["pass" if not res["failures"] else "FAIL"] += 1
        log("step %d: %s" % (i, res))
    log("SUMMARY", dict(summ))
