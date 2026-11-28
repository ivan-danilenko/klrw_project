"""
12 section 3: generator for an adjacent gluing component S_{J'} -> S_J for ANY moving element p
(repeated colour allowed).  Pure rule: support from the rules below, parameter monomials from the
degree principle (10 Prop. 5.3: the unique monomial of the multidegree), integer coefficients and signs
from the closed rule of 12 section 3.  No solver.

    python3 12_full.py A 3 2 [--steps K,..] [--sample N] [--seed S] [--negctrl]

Rules (Y side = right block K' of the step, p's partner b in K'; the X side has the mirror rules for
elements of J, implemented for blocks WITHOUT same-colour pairs (chain terms) -- see 12 section 3.4).
Notation: in the target envelope S_J every element has a stack (L / R) and a depth (1 = innermost);
"down" = A / BR, "up" = BL / C; a *pair* = two consecutive comparable elements of one colour in one
stack, (a, b') with a inner, b' outer; its *linkers* z_in, z_out (inner / outer by depth) are the
elements between them in the order of a colour adjacent to theirs.  p counts as the outermost element
of the right stack (in S_J), "down" (BR) for the terms of G_BB.
  (i)    p: A -> BR,  sign (-1)^{N_X}                         (N_X = #{q in J : c(q) = c(p)})
  (ii)   p: BL -> C,  sign (-1)^{N_Y}                         (N_Y = #{q in K' : c(q) = c(p)})
  (iii q) p: BL -> BR, q down -> up (q comparable with p), sign -eta(q)(-1)^{N(q)} (X), +eta(q)(-1)^{N(q)} (Y),
         integer multiplicity = sum over the roles of q (below), 1 if q has no role.
  for every pair pi = (a, b') of the right stack (pi = (b, p) for p's own pair), with linkers z_in, z_out:
     b' down:  T1 = a raised into b''s slot (strands of a, b' exchanged): iff a down and #(z up) >= 1;
                    coefficient r t_{c,c(z)} (z the up linker) or, if both up, the dot polynomial
                    r [t_{c,c(z_out)} Q(b', z_in) + t_{c,c(z_in)} Q(a, z_out)];
               T2 = z_in raised, strands of a, b' exchanged: iff z_in down; dotted Q(z_out, a) iff a down, z_out up;
               roles: (iii z_in) += [z_out up];  (iii a) += 1.
     b' up:    T3 = a raised into b''s slot: iff a down and #(z down) >= 1; dotted (same polynomial) iff both down;
               T4 = z_in raised, exchange: iff z_in down and a up; dotted Q(z_out, a) iff z_out down;
               roles: (iii z_in) += [z_out, a both down or both up]; (iii a) += [#(z up) in {0, 2}].
     signs: those of (ii) for p's own pair, those of (iii b') for a spectator pair.
"""
import sys
import os
import time
import random
import importlib
from collections import defaultdict, Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
L = importlib.import_module("12_lib")
U12 = importlib.import_module("12_unique")
log = L.log


def bipartition(P):
    """2-colouring of the Dynkin nodes (a tree)"""
    nodes = sorted({c for c in P.colour.values()} | {P.kL, P.kR})
    adj = defaultdict(set)
    for e in P.E:
        a, b = tuple(e)
        adj[a].add(b)
        adj[b].add(a)
    col = {}
    for s in sorted(adj) or nodes:
        if s in col:
            continue
        col[s] = 1
        todo = [s]
        while todo:
            x = todo.pop()
            for y in adj[x]:
                if y not in col:
                    col[y] = -col[x]
                    todo.append(y)
    return col


class ParamSolver:
    """parameter monomial (exponent dict over r, t, u) of a given degree (degree principle)"""

    def __init__(self, ctx):
        from sage.matrix.constructor import matrix
        D = ctx.D
        Gr = ctx.KLRW.grading_group
        self.names = [n for n in D.variable_names() if not n.startswith("x_")]
        vecs = [list(D.element_degree(D(n), Gr)._vector_()) for n in self.names]
        self.A = matrix(L.QQ, vecs).transpose()
        self.D = D
        self.cache = {}

    def solve(self, deg):
        from sage.modules.free_module_element import vector
        key = tuple(deg._vector_())
        if key not in self.cache:
            try:
                e = self.A.solve_right(vector(L.QQ, key))
                if all(x in L.ZZ for x in e) and (self.A * e) == vector(L.QQ, key):
                    self.cache[key] = {n: int(x) for n, x in zip(self.names, e) if x}
                else:
                    self.cache[key] = None
            except ValueError:
                self.cache[key] = None
        return self.cache[key]

    def mono(self, ex):
        m = self.D.one()
        for n, e in ex.items():
            m *= self.D(n) ** e
        return m


class FullGen:
    def __init__(self, step, flags=None):
        self.step = step
        self.flags = set(flags or [])
        S, T, P, p = step.S, step.T, step.P, step.p
        self.S, self.T, self.P, self.p = S, T, P, p
        self.ctx = step.ctx
        self.bip = bipartition(P)
        c = P.colour[p]
        self.c = c
        self.NX = sum(1 for q in step.J if P.colour[q] == c)
        self.NY = sum(1 for q in step.Kp if P.colour[q] == c)
        self.dS, self.dT = U12.Degrees(S), U12.Degrees(T)
        self.ps = ParamSolver(self.ctx)
        # stacks and depths in the TARGET envelope S_J
        self.depth = {}
        for i, q in enumerate(T.left):
            self.depth[q] = ("L", i + 1)
        for i, q in enumerate(T.right):
            self.depth[q] = ("R", i + 1)
        # pairs in each stack of S_J (p included in the right stack): consecutive same colour, comparable
        self.pairs = {"L": [], "R": []}
        for side, word in (("L", T.left), ("R", T.right)):
            for i, a in enumerate(word):
                for j in range(i + 1, len(word)):
                    bq = word[j]
                    if P.colour[bq] != P.colour[a] or not P.comparable(a, bq):
                        continue
                    lo, hi = (a, bq) if P.lt(a, bq) else (bq, a)
                    if any(P.colour[w] == P.colour[a] and P.lt(lo, w) and P.lt(w, hi) for w in P.elems):
                        continue
                    zs = [w for w in word if P.lt(lo, w) and P.lt(w, hi) and P.adj(w, a)]
                    zs.sort(key=lambda w: self.depth[w][1])
                    self.pairs[side].append(dict(a=a, b=bq, zin=zs[0] if zs else None,
                                                 zout=zs[-1] if len(zs) > 1 else None, nz=len(zs)))
                    break
        self.unique_colour = sum(1 for q in P.elems if P.colour[q] == c) == 1
        self._norm = None
        self._cache = {}
        self.offset = None

    # -- elementary data
    def N(self, q):
        side, dep = self.depth[q]
        word = self.T.left if side == "L" else self.T.right
        return sum(1 for w in word[:dep - 1] if self.P.colour[w] == self.P.colour[q])

    def eta(self, q):
        return self.bip[self.P.colour[q]] * self.bip[self.c]

    def sign_iii(self, q):
        s = self.eta(q) * (-1) ** self.N(q)
        return -s if self.depth[q][0] == "L" else s

    @staticmethod
    def up(st, q):
        return st[q] in ("BL", "C")

    # -- the terms at a source vertex (before normalisation): list of (kind, U2, sigma, dotpoly-spec, mult, sign)
    def raw_terms(self, U):
        S, T, P, p = self.S, self.T, self.P, self.p
        st = S.st(U)
        out = []
        if st[p] == "A":
            out.append(("i", U, None, None, 1, (-1) ** self.NX))
            return out
        out.append(("ii", U, None, None, 1, (-1) ** self.NY))
        # target states as seen in S_J: p is BR (down) for all G_BB terms
        tst = dict(st)
        tst[p] = "BR"
        mult = Counter()
        rolecount = Counter()
        # pairs of the right stack (including p's own pair (b, p)) -- the Y-side rules
        for pi in self.pairs["R"]:
            a, bq, zin, zout = pi["a"], pi["b"], pi["zin"], pi["zout"]
            if pi["nz"] != 2:
                continue
            own = (bq == p)
            if not own and not P.comparable(p, bq) and "spect_all" not in self.flags:
                continue                      # spectator pair: only if b' is comparable with p
            sgn = (-1) ** self.NY if own else self.sign_iii(bq)
            bup = self.up(tst, bq)
            aup = self.up(tst, a)
            nup = sum(1 for z in (zin, zout) if self.up(tst, z))
            if not bup:
                if not aup and nup >= 1:
                    # T1: a raised into b''s slot; b''s strand to a's slot (down)
                    U2 = (U - {p}) | {a} if own else (U - {p}) | {a}
                    sig = {bq: a, a: bq}
                    if nup == 1:
                        zu = zin if self.up(tst, zin) else zout
                        out.append(("T1", U2, sig, None, 1, sgn, dict(pair=(a, bq), z=zu)))
                    else:
                        out.append(("T1d", U2, sig, ("Q2", bq, zin, a, zout), 1, sgn, dict(pair=(a, bq))))
                if not self.up(tst, zin):
                    # T2: z_in raised; the strands of a, b' exchange slots but keep their regions,
                    # so if a is up its label goes down and the label b' goes up
                    U2 = (U - {p}) | {zin}
                    if aup:
                        U2 = (U2 - {a}) | {bq}
                    sig = {bq: a, a: bq}
                    dotted = (not aup) and self.up(tst, zout)
                    out.append(("T2d" if dotted else "T2", U2, sig, ("Q1", zout, a) if dotted else None, 1, sgn,
                                dict(pair=(a, bq))))
                mult[zin] += 1 if self.up(tst, zout) else 0
                rolecount[zin] += 1
                if not own or "own_arole" in self.flags:
                    mult[a] += 1
                    rolecount[a] += 1
            else:
                ndown = 2 - nup
                if not aup and ndown >= 1:
                    U2 = (U - {p}) | {a}
                    sig = {bq: a, a: bq}
                    if ndown == 1:
                        zd = zin if not self.up(tst, zin) else zout
                        out.append(("T3", U2, sig, None, 1, sgn, dict(pair=(a, bq), z=zd)))
                    else:
                        out.append(("T3d", U2, sig, ("Q2", bq, zin, a, zout), 1, sgn, dict(pair=(a, bq))))
                if not self.up(tst, zin) and aup:
                    U2 = (U - {p}) | {zin}
                    sig = {bq: a, a: bq}
                    dotted = not self.up(tst, zout)
                    out.append(("T4d" if dotted else "T4", U2, sig, ("Q1", zout, bq) if dotted else None, 1, sgn,
                                dict(pair=(a, bq))))
                mult[zin] += 1 if (self.up(tst, zout) == aup) else 0
                rolecount[zin] += 1
                mult[a] += 1 if nup in (0, 2) else 0
                rolecount[a] += 1
        # dot correction (12 section 3.5): a dot x_q on the inner linker q of a pair (a', b') with a' down
        # and b' up is completed by the exchange of that pair (labels swapped, regions kept)
        if "no_dotcorr" not in self.flags:
            extra = []
            for rec in out:
                if rec[3] is None:
                    continue
                kind, U2, sig = rec[0], rec[1], rec[2]
                dots_on = set(rec[3][1:])
                own_pair = set(rec[6]["pair"]) if len(rec) > 6 and "pair" in rec[6] else set()
                for pi2 in self.pairs["R"]:
                    if pi2["nz"] != 2 or pi2["zin"] not in dots_on:
                        continue
                    a2, b2 = pi2["a"], pi2["b"]
                    if {a2, b2} & own_pair or p in (a2, b2):
                        continue
                    if self.up(tst, a2) or not self.up(tst, b2):
                        continue
                    U3 = (U2 - {b2}) | {a2}
                    sig3 = dict(sig or {})
                    sig3[a2], sig3[b2] = b2, a2
                    sgn3 = rec[5] * (-1 if "dotcorr_minus" in self.flags else 1)
                    extra.append(("DX" + kind, U3, sig3, None, 1, sgn3, dict(pair=(a2, b2), parent=kind)))
            out.extend(extra)
        # pairs of the left stack (X side): only the chain rule (iii q); roles as for the mirror
        # (not implemented beyond Rule 8.2(b)): inner linker excluded when the other linker is down
        for pi in self.pairs["L"]:
            a, bq, zin, zout = pi["a"], pi["b"], pi["zin"], pi["zout"]
            if pi["nz"] != 2:
                continue
            mult[zin] += 0 if not self.up(tst, zout) else 1
            rolecount[zin] += 1
        # (iii q)
        for q in P.elems:
            if q == p or self.up(tst, q) or not P.comparable(p, q):
                continue
            m = mult[q] if rolecount[q] else 1
            if m:
                out.append(("iii", (U - {p}) | {q}, None, None, m, self.sign_iii(q), dict(q=q)))
        return out

    # -- assembling elements
    def dotpoly(self, U, spec):
        """dot polynomial (as a list of (dot variable, element whose parameter t-factor is attached)) """
        S, P = self.S, self.P
        if spec[0] == "Q1":
            _, y, z = spec     # Q(y, z) = t(y->z) x_y + t(z->y) x_z
            return [(L.dot(S, U, y), (y, z)), (L.dot(S, U, z), (z, y))]
        _, bq, zin, a, zout = spec   # t(c->c(zout)) Q(bq, zin) + t(c->c(zin)) Q(a, zout)
        out = []
        for (x, y) in ((bq, zin), (a, zout)):
            out.append((L.dot(S, U, x), (x, y)))
            out.append((L.dot(S, U, y), (y, x)))
        return out

    def term_element(self, U, rec, coeff_mono_fn):
        kind, U2, sig, dspec, mult, sgn = rec[:6]
        S, T = self.S, self.T
        b = L.braid(S, U, T, U2, sig)
        e = L.strand_sign(S, U, T, U2, sig)
        base_deg = self.dT(U2) - self.dS(U) + self.offset - self.ctx.KLRW.braid_degree(b)
        if dspec is None:
            ex = self.ps.solve(base_deg)
            return [(b, mult * sgn * e, ex, None)]
        out = []
        for x, _ in self.dotpoly(U, dspec):
            dx = self.ctx.D.element_degree(x, self.ctx.KLRW.grading_group)
            ex = self.ps.solve(base_deg - dx)
            out.append((b, mult * sgn * e, ex, x))
        return out

    def setup(self, sources=None):
        """offset from (i) at the bottom vertex with lam0 = eY/gcd; normalising monomial from all terms"""
        ctx, S, T = self.ctx, self.S, self.T
        pr = U12.predicted(self.step) if self.unique_colour else self.lam_mu()
        lam0 = pr["lam"] if self.unique_colour else pr[0]
        U0 = frozenset()
        b0 = L.braid(S, U0, T, U0, None)
        el = ctx.KLRW.term(b0, lam0)
        self.offset = el.degree(check_if_homogeneous=True) - (self.dT(U0) - self.dS(U0))
        srcs = sources if sources is not None else list(S.vertices())
        mins = Counter()
        bad = []
        for U in srcs:
            for rec in self.raw_terms(U):
                for (b, cf, ex, x) in self.term_element(U, rec, None):
                    if ex is None:
                        bad.append((rec[0], L.fmt_st(S, U)))
                        continue
                    for n, v in ex.items():
                        mins[n] = min(mins[n], v)
        self.norm = {n: -v for n, v in mins.items() if v < 0}
        self.bad_degree = bad
        return self.norm

    def lam_mu(self):
        """eX, eY of 09 section 2 with r^{2N}; lam0 = eY/g"""
        ctx, P, p, step = self.ctx, self.P, self.p, self.step
        D = ctx.D
        eX = ctx.r(p) ** (2 * self.NX)
        for z in step.J:
            if P.adj(z, p):
                eX *= ctx.t(p, z)
        if self.c == P.kL:
            eX *= ctx.u(self.c)
        eY = ctx.r(p) ** (2 * self.NY)
        for z in step.Kp:
            if P.adj(z, p):
                eY *= ctx.t(p, z)
        if self.c == P.kR:
            eY *= ctx.u(self.c)
        g = eX.gcd(eY)
        return (eY // g, eX // g)

    def G(self, U):
        if U in self._cache:
            return self._cache[U]
        ctx = self.ctx
        acc = {}
        for rec in self.raw_terms(U):
            U2 = rec[1]
            for (b, cf, ex, x) in self.term_element(U, rec, None):
                if ex is None:
                    continue
                ex2 = dict(ex)
                for n_, v_ in self.norm.items():
                    ex2[n_] = ex2.get(n_, 0) + v_
                if any(v_ < 0 for v_ in ex2.values()):
                    self.neg_terms = getattr(self, "neg_terms", 0) + 1
                    continue
                m = self.ps.mono(ex2)
                if x is not None:
                    m = m * x
                el = ctx.KLRW.term(b, ctx.D(cf) * m)
                acc[U2] = acc[U2] + el if U2 in acc else el
        self._cache[U] = {w: v for w, v in acc.items() if not v.is_zero()}
        return self._cache[U]


def all_steps(P):
    return P.adjacent_steps()


def run(ctx, J, p, samples=None, rng=None, negctrl=False):
    t0 = time.time()
    step = L.StepData(ctx, J, p)
    g = FullGen(step)
    srcs_all = list(step.S.vertices())
    srcs = srcs_all if not samples or samples >= len(srcs_all) else rng.sample(srcs_all, samples)
    g.setup(srcs_all if len(srcs_all) <= 512 else rng.sample(srcs_all, 512))
    n, fails = L.check_all(step, g.G, srcs)
    res = dict(p=p, J=sorted(J, key=lambda q: int(q[1:])), NX=g.NX, NY=g.NY,
               pairs_R=[(d["a"], d["b"], d["zin"], d["zout"]) for d in g.pairs["R"]],
               pairs_L=[(d["a"], d["b"], d["zin"], d["zout"]) for d in g.pairs["L"]],
               norm=g.norm, bad_degree=len(g.bad_degree), checked=n, failures=len(fails),
               seconds=round(time.time() - t0, 1))
    if fails:
        U, bad = fails[0]
        res["first_failure"] = L.fmt_st(step.S, U)
        res["first_failure_components"] = [(L.fmt_st(step.T, w), [(m, str(c)) for m, c in L.show_element(step, U, w, x)][:4])
                                           for w, x in list(bad.items())[:3]]
    return res, g, step, fails


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    opts = sys.argv[1:]
    t, rank, node = args[0], int(args[1]), int(args[2])
    samples = int(opts[opts.index("--sample") + 1]) if "--sample" in opts else None
    seed = int(opts[opts.index("--seed") + 1]) if "--seed" in opts else 0
    which = [int(x) for x in opts[opts.index("--steps") + 1].split(",")] if "--steps" in opts else None
    rng = random.Random(seed)
    P = L.Poset.minuscule(t, rank, node)
    log("case %s%d omega_%d: %s kL %d kR %d" % (t, rank, node, " ".join("%s:c%d" % (q, P.colour[q]) for q in P.elems), P.kL, P.kR))
    ctx = L.Ctx(P)
    steps = all_steps(P)
    summ = Counter()
    for i, (J, p) in enumerate(steps):
        if which is not None and i not in which:
            continue
        res, g, step, fails = run(ctx, J, p, samples, rng)
        summ["pass" if not res["failures"] else "FAIL"] += 1
        log("step %d: %s" % (i, res))
    log("SUMMARY", dict(summ))


def generator(step, flags=None):
    g = FullGen(step, flags)
    srcs = list(step.S.vertices())
    g.setup(srcs if len(srcs) <= 512 else random.Random(1).sample(srcs, 512))
    return g.G
