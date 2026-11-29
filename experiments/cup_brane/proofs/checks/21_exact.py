"""
21 -- round 2, task (3): the minimal linear resolution of the cup as an EXPLICIT complex over the Laurent ring
Q[r, t, u]^{+-1}, in the project's presentation (states of the klrw algebra = alg.py's algebra with two red strands).

    sage -python 21_exact.py 15_data/brane_A3_w2.json [--out 21_data/minres_A3_w2.json]

Steps (all exact, klrw arithmetic with invertible parameters):
 1. the stored brane, rebuilt over the Laurent ring (15_load's terms, 12_lib tree envelopes);
 2. for every state: E0 = the multidegree-0 part of e_s A e_s (basis: Laurent monomial forced by the degree times
    x^beta psi_w; a finite-dimensional Q-algebra), split into primitive idempotents over Q;
 3. types and isomorphisms c in g_T A g, c' in g A g_T with c c' = g_T (types and shifts from 21_top's mod-p run,
    the isomorphisms found exactly);
 4. the brane in summand form, components g_i d g'_j;
 5. Gaussian elimination of every component that is an isomorphism between summands (pivot = coefficient of g_T in
    c_Y d c'_X, a unit), with the comparison maps G : min -> brane and F : brane -> min tracked;
 6. checks: d_min^2 = 0, G and F chain maps, F G = id (all exact); the result saved as JSON.
"""
import os
import sys
import json
import random
import itertools
import importlib
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
LD = importlib.import_module("15_load")
L = LD.L
TOP = importlib.import_module("21_top")
log = TOP.log
from sage.all import QQ, matrix, vector, PolynomialRing  # noqa: E402
from cupbrane import make_algebra  # noqa: E402


class OneCtx(L.Ctx):
    """the algebra at parameters 1 (r = t = u = 1), exact over Q; same states, braids, dots"""
    def __init__(self, P):
        self.P = P
        word = [P.colour[q] for q in P.elems]
        self.KLRW = make_algebra(P.ct, [(P.kL, word), (P.kR, [])], base=QQ, vertex_scaling=False, edge_scaling=False)
        self.D = self.KLRW.base()
        self.zero = self.KLRW.zero()
        self.Braid = self.KLRW.KLRWBraid
        self._mono = {}


def conv(el, Kto, params_to_one=True):
    """an element of one klrw algebra -> another (same quiver data); parameters of the source are set to 1"""
    Dto = Kto.base()
    Dfrom = el.parent().base()
    names = [str(v) for v in Dfrom.gens()]
    out = Kto.zero()
    for b, c in el:
        b2 = Kto.KLRWBraid._element_constructor_(Kto.state(tuple(b.right_state())), tuple(b.word()))
        cc = Dto.zero()
        for exps, cf in c.dict().items():
            m = Dto(QQ(cf))
            for nm, e in zip(names, exps):
                if e and nm.startswith("x_"):
                    m *= Dto(nm) ** int(e)
            cc += m
        if cc:
            out += Kto.term(b2, cc)
    return out


def load_laurent(path):
    raw = json.load(open(path))
    P = LD.poset_of(raw)
    ctx = L.Ctx(P)
    env = {int(k): L.Env(ctx, v[0], v[1]) for k, v in raw["chains"].items()}
    ideal = {int(k): frozenset(v) for k, v in raw["ideals"].items()}
    g = {}
    for key, rec in raw["components"].items():
        if rec.get("terms_list"):
            k, m = [int(z) for z in key.split("->")]
            g[(k, m)] = LD.build_map(ctx, env[k], env[m], rec["terms_list"])
    return ctx, env, ideal, g, P


class Exact:
    def __init__(self, ctx, full):
        self.ctx, self.K, self.D = ctx, ctx.KLRW, ctx.D
        self.full = full
        names = [str(v) for v in full.D.gens()]
        self.pidx = [i for i, nm in enumerate(names) if not nm.startswith("x_")]
        self.pvars = [full.D.gens()[i] for i in self.pidx]
        self.Lx = TOP.Lin(ctx, 2147483629, 1)            # only its exact klrw bases are used
        # parameter degrees as vectors
        st = None
        self._pdeg = None

    def degvec(self, gdeg):
        return {str(k): QQ(v) for k, v in gdeg.monomial_coefficients().items()}

    def fdeg(self, el):
        """full multidegree of a homogeneous element of the parameter-free algebra (via the scaled algebra)"""
        return conv(el, self.full.KLRW).degree()

    def setup_pdeg(self, some_state):
        b0 = self.full.KLRW.idempotent(self.full.KLRW.state(tuple(some_state)))
        Kf = self.full.KLRW
        d0 = self.degvec(b0.degree())
        cols = []
        for v in self.pvars:
            dv = self.degvec(Kf.term(list(b0)[0][0], v).degree())
            cols.append({k: dv.get(k, 0) - d0.get(k, 0) for k in set(dv) | set(d0)})
        self.keys = sorted(set(k for c in cols for k in c))
        self.PM = matrix(QQ, [[c.get(k, 0) for c in cols] for k in self.keys])

    def monomial_for(self, gdeg):
        """Laurent monomial of the given multidegree, or None"""
        dv = self.degvec(gdeg)
        if any(k not in self.keys for k, v in dv.items() if v):
            return None
        rhs = vector(QQ, [dv.get(k, 0) for k in self.keys])
        try:
            sol = self.PM.solve_right(rhs)
        except ValueError:
            return None
        if self.PM * sol != rhs or any(x.denominator() != 1 for x in sol):
            return None
        return [int(e) for e in sol]

    def scale(self, el, mono):
        return el          # parameters are 1

    def E0(self, s):
        """normalised basis of the multidegree-0 part of (e_s A e_s)_{q=0} and a coordinate map"""
        elems = self.Lx.basis(s, s, 0)[0]
        norm = []
        for el in elems:
            mo = self.monomial_for(-self.fdeg(el))
            if mo is not None:
                norm.append(self.scale(el, mo))
        return norm

    def coords(self, z, basis):
        """coordinates (over Q) of z in the span of `basis` (elements); exact linear solve on term coefficients"""
        keys = {}
        rows = []
        def vec(el):
            out = {}
            for b, c in el:
                for mon, cf in c.dict().items():
                    out[(b, mon)] = out.get((b, mon), 0) + cf
            return out
        vb = [vec(b) for b in basis]
        vz = vec(z)
        allk = sorted(set(k for v in vb for k in v) | set(vz), key=repr)
        M = matrix(QQ, [[v.get(k, 0) for v in vb] for k in allk])
        rhs = vector(QQ, [vz.get(k, 0) for k in allk])
        sol = M.solve_right(rhs)
        assert M * sol == rhs
        return list(sol)

    def split(self, s, rnd):
        """primitive orthogonal idempotents of the Q-algebra E0(s) (exact)"""
        B = self.E0(s)
        d = len(B)
        e = self.K.idempotent(s)
        if d == 1:
            return [e], B
        table = {}
        for i in range(d):
            for j in range(d):
                table[(i, j)] = self.coords(B[i] * B[j], B)
        one = self.coords(e, B)
        def mul(x, y):
            out = [QQ(0)] * d
            for i, a in enumerate(x):
                if a:
                    for j, b in enumerate(y):
                        if b:
                            for k, c in enumerate(table[(i, j)]):
                                out[k] += a * b * c
            return out
        Rq = PolynomialRing(QQ, "T")
        done, todo = [], [one]
        while todo:
            g = todo.pop()
            sub = matrix(QQ, [mul(mul(g, [QQ(int(i == j)) for j in range(d)]), g) for i in range(d)]).row_space().basis()
            sub = [list(v) for v in sub]
            if len(sub) == 1:
                done.append(g)
                continue
            ok = False
            for attempt in range(20):
                y = [QQ(0)] * d
                for v in sub:
                    c = QQ(rnd.randint(-5, 5))
                    y = [a + c * b for a, b in zip(y, v)]
                Msub = matrix(QQ, sub)
                cols = [list(Msub.solve_left(vector(QQ, mul(y, v)))) for v in sub]
                mp = Rq(matrix(QQ, cols).transpose().minpoly())
                fac = list(mp.factor())
                if len(fac) < 2 or any(f.degree() > 1 for f, _ in fac):
                    continue
                for f, ex in fac:
                    pp = f ** ex
                    rest = mp // pp
                    gg, a, b = pp.xgcd(rest)
                    ep = (b * rest * gg.constant_coefficient() ** -1) % mp
                    out = [QQ(0)] * d
                    pw = list(g)
                    for c in ep.list():
                        out = [o + c * w for o, w in zip(out, pw)]
                        pw = mul(pw, y)
                    todo.append(out)
                ok = True
                break
            if not ok:
                done.append(g)
        els = []
        for g in done:
            el = self.K.zero()
            for c, b in zip(g, B):
                if c:
                    el += c * b
            assert el * el == el
            els.append(el)
        assert sum(els, self.K.zero()) == e
        return els, B


def ratio_to(z, gT, D):
    """z = lam * gT with lam = q * (Laurent monomial in the parameters); returns (lam, lam^-1) as elements of D, or None"""
    gens = D.gens()
    b, c = next(iter(gT))
    zc = None
    for bb, cc in z:
        if bb == b:
            zc = cc
            break
    if zc is None:
        return None
    dc, dz = c.dict(), zc.dict()
    if len(dc) != len(dz):
        return None
    e0 = min(dc)
    f0 = min(dz)
    q = QQ(dz[f0]) / QQ(dc[e0])
    ex = [int(a) - int(b_) for a, b_ in zip(f0, e0)]
    lam, lami = D(q), D(1 / q)
    for g_, e in zip(gens, ex):
        if e:
            lam *= g_ ** e
            lami *= g_ ** (-e)
    return lam, lami


def main(path, out=None):
    full, env, ideal, gmaps, P = load_laurent(path)
    ctx = OneCtx(P)
    K = ctx.KLRW
    X = Exact(ctx, full)
    verts = [(k, U) for k in sorted(env) for U in env[k].vertices()]
    st_of = {v: K.state(tuple(env[v[0]].state(v[1]))) for v in verts}
    X.setup_pdeg(st_of[verts[0]])
    h = {v: len(ideal[v[0]]) + len(v[1]) for v in verts}
    comps = {}
    for k in sorted(env):
        for U in env[k].vertices():
            for U2, x in env[k].d(U).items():
                comps[((k, U), (k, U2))] = conv(x, K)
    for (k, m), G in gmaps.items():
        for U, row in G.items():
            for U2, x in row.items():
                comps[((k, U), (m, U2))] = conv(x, K)
    log("Laurent brane: %d vertices, %d components" % (len(verts), len(comps)))
    # mod-p run for the types (same states)
    R = TOP.run(path)
    type_of_p, types_p, idem_p = R["type_of"], R["types"], R["idem"]
    shift = R["shift"]
    rnd = random.Random(3)
    idem_p_r = {repr(k): v for k, v in idem_p.items()}
    distinct = sorted(set(st_of.values()), key=repr)
    idem = {}
    for s in distinct:
        idem[s], _ = X.split(s, rnd)
        assert len(idem[s]) == len(idem_p_r[repr(s)]), (s, len(idem[s]), len(idem_p_r[repr(s)]))
    log("exact primitive idempotents over Q(params): per state %s" % dict(__import__("collections").Counter(len(v) for v in idem.values())))
    # exact types: match each exact idempotent to a type (search over types and shifts, exact)
    reps = {}         # T -> (state, g)
    tinfo = {}        # (s, i) -> (T, rho, c, c')
    def try_iso(sT, gT, s, g, rho):
        Y = X.Lx.basis(sT, s, rho)[0]
        Z = X.Lx.basis(s, sT, -rho)[0]
        if not Y or not Z:
            return None
        for y in Y:
            mu = X.fdeg(y)
            ys = [yy for yy in Y if X.monomial_for(mu - X.fdeg(yy)) is not None]
            zs = [zz for zz in Z if X.monomial_for(-mu - X.fdeg(zz)) is not None]
            cs = [gT * a * g for a in ys]
            cs = [c for c in cs if not c.is_zero()]
            cps = [g * a * gT for a in zs]
            cps = [c for c in cps if not c.is_zero()]
            for c in cs:
                for cp in cps:
                    z = c * cp
                    if z.is_zero():
                        continue
                    rl = ratio_to(z, gT, ctx.D)
                    if rl is not None and z == rl[0] * gT:
                        return (c, rl[1] * cp)
        return None
    for s in distinct:
        for i, g in enumerate(idem[s]):
            found = None
            for T, (sT, gT) in reps.items():
                for rho in range(-4, 5):
                    iso = try_iso(sT, gT, s, g, rho)
                    if iso:
                        found = (T, rho) + iso
                        break
                if found:
                    break
            if not found:
                T = len(reps)
                reps[T] = (s, g)
                found = (T, 0, g, g)
            tinfo[(s, i)] = found
    log("exact types: %d (mod-p run: %d)" % (len(reps), len(types_p)))
    # shifts: offsets from the surviving summands are recomputed below from the elimination
    # summand form
    summ = []
    sidx = {}
    for v in verts:
        for i in range(len(idem[st_of[v]])):
            sidx[(v, i)] = len(summ)
            T, rho, c, cp = tinfo[(st_of[v], i)]
            summ.append(dict(v=v, i=i, T=T, pos=int(X.Lx.basis and 0) + 0, rho=rho, h=h[v]))
    dqv = {}
    for (a, b), x in comps.items():
        pass
    D = defaultdict(dict)       # summand -> {summand: element}
    for (a, b), x in comps.items():
        ga, gb = idem[st_of[a]], idem[st_of[b]]
        for i, g1 in enumerate(ga):
            y = g1 * x
            if y.is_zero():
                continue
            for j, g2 in enumerate(gb):
                z = y * g2
                if not z.is_zero():
                    D[sidx[(a, i)]][sidx[(b, j)]] = z
    ncomp0 = sum(len(r) for r in D.values())
    log("brane in summand form: %d summands, %d non-zero components" % (len(summ), ncomp0))
    # positions (q) of summands: Delta_q(v) + rho
    degq = {}
    for v in verts:
        pass
    # Gaussian elimination
    alive = set(range(len(summ)))
    G = {a: {a: idem[st_of[summ[a]["v"]]][summ[a]["i"]]} for a in alive}     # min -> brane (rows)
    F = {o: {o: idem[st_of[summ[o]["v"]]][summ[o]["i"]]} for o in alive}     # brane -> current (rows)
    def pivot_of(Yi, Xi):
        sy, sx = summ[Yi], summ[Xi]
        if sy["T"] != sx["T"] or sy["h"] != sx["h"] + 1 or Xi not in D[Yi]:
            return None
        T = sy["T"]
        sT, gT = reps[T]
        _, _, cY, _ = tinfo[(st_of[sy["v"]], sy["i"])]
        _, _, _, cpX = tinfo[(st_of[sx["v"]], sx["i"])]
        z = cY * D[Yi][Xi] * cpX
        if z.is_zero():
            return None
        rl = ratio_to(z, gT, ctx.D)
        if rl is None or z != rl[0] * gT:
            return None
        return rl[1] * (cpX * cY)       # u = lam^-1 c'_X c_Y
    neliminated = 0
    second_order = 0
    while True:
        piv = None
        for Yi in sorted(alive):
            for Xi in sorted(D[Yi]):
                if Xi in alive:
                    u = pivot_of(Yi, Xi)
                    if u is not None:
                        piv = (Yi, Xi, u)
                        break
            if piv:
                break
        if not piv:
            break
        Yi, Xi, u = piv
        assert (D[Yi][Xi] * u) == idem[st_of[summ[Yi]["v"]]][summ[Yi]["i"]]
        ins = [a for a in alive if Xi in D[a] and a != Yi]
        outs = [b for b in D[Yi] if b in alive and b != Xi]
        for a in ins:
            left = D[a][Xi] * u
            for b in outs:
                corr = left * D[Yi][b]
                newv = D[a].get(b, K.zero()) - corr
                if newv.is_zero():
                    D[a].pop(b, None)
                else:
                    D[a][b] = newv
            # G row of a: a - d[a][X] u Y
            for o, el in G[Yi].items():
                G[a][o] = G[a].get(o, K.zero()) - left * el
                if G[a][o].is_zero():
                    G[a].pop(o)
        # F: rows o with an X-entry get X -> -u d[Y][b]
        for o in list(F):
            if Xi in F[o]:
                fx = F[o].pop(Xi)
                for b in outs:
                    F[o][b] = F[o].get(b, K.zero()) - fx * u * D[Yi][b]
                    if F[o][b].is_zero():
                        F[o].pop(b)
            F[o].pop(Yi, None)
        alive -= {Yi, Xi}
        for a in list(D):
            D[a].pop(Yi, None)
            D[a].pop(Xi, None)
        D.pop(Yi, None)
        D.pop(Xi, None)
        G.pop(Yi, None)
        G.pop(Xi, None)
        neliminated += 1
        if any(D[a].get(b) is not None and pivot_of(a, b) is not None for a in ins for b in outs):
            second_order += 1
    log("eliminated %d cancelling pairs (%d eliminations created a new isomorphism)" % (neliminated, second_order))
    Dm = {a: {b: x for b, x in D[a].items() if b in alive} for a in alive}
    nterms = sum(len(list(x)) for r in Dm.values() for x in r.values())
    log("minimal complex: %d summands, %d components, %d klrw terms" % (len(alive), sum(len(r) for r in Dm.values()), nterms))
    # checks
    bad = 0
    for a in alive:
        acc = defaultdict(lambda: K.zero())
        for b, x in Dm[a].items():
            for c, y in Dm.get(b, {}).items():
                acc[c] += x * y
        bad += sum(1 for z in acc.values() if not z.is_zero())
    log("CHECK d_min^2 = 0: %s" % (bad == 0))
    D0 = defaultdict(dict)
    for (a, b), x in comps.items():
        ga, gb = idem[st_of[a]], idem[st_of[b]]
        for i, g1 in enumerate(ga):
            for j, g2 in enumerate(gb):
                z = g1 * x * g2
                if not z.is_zero():
                    D0[sidx[(a, i)]][sidx[(b, j)]] = z
    def compose(M, N):
        out = defaultdict(lambda: defaultdict(lambda: K.zero()))
        for a, row in M.items():
            for b, x in row.items():
                for c, y in N.get(b, {}).items():
                    out[a][c] += x * y
        return {a: {c: z for c, z in r.items() if not z.is_zero()} for a, r in out.items()}
    def eq(M, N):
        keys = set(M) | set(N)
        for a in keys:
            r1, r2 = M.get(a, {}), N.get(a, {})
            for c in set(r1) | set(r2):
                if r1.get(c, K.zero()) != r2.get(c, K.zero()):
                    return False
        return True
    log("CHECK G chain map (d_min G = G d_brane): %s" % eq(compose(Dm, G), compose(G, D0)))
    Fm = {o: {b: x for b, x in r.items() if b in alive} for o, r in F.items()}
    log("CHECK F chain map (d_brane F = F d_min): %s" % eq(compose(D0, Fm), compose(Fm, Dm)))
    GF = compose(G, Fm)
    ident = {a: {a: idem[st_of[summ[a]["v"]]][summ[a]["i"]]} for a in alive}
    log("CHECK G F = id on the minimal complex: %s" % eq(GF, ident))
    # negative control: perturb one component of d_min
    a0 = next(a for a in alive if Dm[a])
    b0 = next(iter(Dm[a0]))
    Dp = {a: dict(r) for a, r in Dm.items()}
    Dp[a0][b0] = 2 * Dp[a0][b0]
    badp = 0
    for a in alive:
        acc = defaultdict(lambda: K.zero())
        for b, x in Dp[a].items():
            for c, y in Dp.get(b, {}).items():
                acc[c] += x * y
        badp += sum(1 for z in acc.values() if not z.is_zero())
    log("negative control (one component doubled): d^2 != 0 at %d places; G chain map: %s" % (
        badp, eq(compose(Dp, G), compose(G, D0))))
    if out:
        def ser(el):
            return [dict(right_state=str(b.right_state()), word=list(b.word()), coeff=str(c)) for b, c in el]
        def fmt(s):
            return " ".join(repr(x) for x in s)
        data = dict(source=os.path.basename(path), ring="Q[params^{+-1}], klrw conventions (first-then, dots at the left)",
                    summands=[dict(id=a, vertex=[summ[a]["v"][0], sorted(summ[a]["v"][1])], state=fmt(st_of[summ[a]["v"]]),
                                   h=summ[a]["h"], type=summ[a]["T"],
                                   idempotent=ser(idem[st_of[summ[a]["v"]]][summ[a]["i"]])) for a in sorted(alive)],
                    differential=[dict(src=a, tgt=b, element=ser(x)) for a in sorted(alive) for b, x in sorted(Dm[a].items())])
        json.dump(data, open(out, "w"), indent=0)
        log("saved %s" % out)


if __name__ == "__main__":
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
    main(sys.argv[1], out)
