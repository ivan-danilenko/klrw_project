"""
R23b (referee of 23 round 2) -- INDEPENDENT recomputation of the minimal models of the single envelopes S_J (and of the
whole cup) of a stored brane, by PAIRING RANKS, without decomposing the vertex projectives into summands and without
21_top.py / 23_env.py.

    sage -python R23b_envmin.py 15_data/brane_A3_w2.json A 4 [--seed S] [--p P]

Uses: the loader 15_load.py (vertices and components of the stored brane: tree-formula envelopes + stored gluing maps),
klrw for products.  Own code: bases (basis theorem via klrw's braids_by_states + dot monomials), the splitting of
E_0(s) = (e_s A e_s)_0 (only to find ONE representative idempotent g_T per type and to count summands), the type test, the
multiplicities, the top complexes.

Method.  For a type T with representative g_T (state s_T, (g_T A g_T)_0 = kappa g_T checked) and a vertex v (state s_v,
q-degree Delta_v), the multiplicity of P_T at position a = Delta_v + rho in P_v is the rank of the pairing
    (g_T A e_v)_rho  x  (e_v A g_T)_{-rho}  ->  (g_T A g_T)_0 = kappa,   (y, x) -> coefficient of g_T in y x
(block-diagonal in any decomposition of e_v; a block is non-zero iff the summand is ~ g_T<rho>, then of rank 1).
For a complex C of vertex projectives, the (T, a)-part of Hom(C, L_T) has the term Q_v = (e_v A g_T)_{-rho_v}/radical at v,
and the map Q_w -> Q_v, x -> d_vw x; its rank is the rank of the bilinear form (y, x) -> coeff(y d_vw x) on
(+)_v (g_T A e_v)_{rho_v} x (+)_w (e_w A g_T)_{-rho_w} (the pairing on Q_v is non-degenerate).  Hence
    mult(T, a, h) of the minimal model = sum_{h(v)=h} rank(pairing_v) - rank B_h - rank B_{h+1}.
This is done (1) for every envelope S_k separately (its internal components only) and (2) for the whole brane (all
components); P1 / P1' of 23 section 9.2 are then compared with the referee's own hyperbolic stalks (R23b_eta.py) and own
zero-fibre components (R23_data), types matched to components by the envelope set (= fixed set; injective in type A).
"""
import os
import sys
import json
import random
import importlib
import importlib.util
import itertools
from collections import defaultdict, Counter, deque

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
LD = importlib.import_module("15_load")
log = LD.L.log

from sage.all import GF, matrix, vector, PolynomialRing  # noqa: E402

spec = importlib.util.spec_from_file_location("r23beta", os.path.join(HERE, "R23b_eta.py"))
ETA = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ETA)


class Alg:
    def __init__(self, ctx, p, seed):
        self.K = ctx.KLRW
        self.D = ctx.D
        self.F = GF(p)
        self.p = p
        rnd = random.Random(seed)
        self.names = [str(v) for v in self.D.gens()]
        self.isdot = [nm.startswith("x_") for nm in self.names]
        self.val = [None if d else self.F(rnd.randint(1, p - 1)) for d in self.isdot]
        self.ndots = sum(self.isdot)
        self._basis = {}
        self._pc = {}
        self._mbd = {}

    def qdeg_braid(self, b):
        d = self.K.braid_degree(b)
        return int(d) if isinstance(d, int) else int(d.ordinary_grading())

    def braids(self, s, t):
        return list(self.K.KLRWBraid.braids_by_states(s, t))

    def min_deg(self, s, t):
        key = (s, t)
        if key not in self._mbd:
            bs = self.braids(s, t)
            self._mbd[key] = min(self.qdeg_braid(b) for b in bs) if bs else None
        return self._mbd[key]

    def basis(self, s, t, m):
        key = (s, t, m)
        if key in self._basis:
            return self._basis[key]
        keys = {}
        elems = []
        for b in self.braids(s, t):
            d0 = self.qdeg_braid(b)
            if d0 > m or (m - d0) % 2:
                continue
            k = (m - d0) // 2
            for combo in itertools.combinations_with_replacement(range(self.ndots), k):
                exp = [0] * self.ndots
                for c in combo:
                    exp[c] += 1
                keys[(b.word(), tuple(exp))] = len(elems)
                elems.append((b, tuple(exp)))
        self._basis[key] = (elems, keys)
        return self._basis[key]

    def element(self, s, t, m, i):
        b, exp = self.basis(s, t, m)[0][i]
        mono = self.D.one()
        dv = [g for g, d in zip(self.D.gens(), self.isdot) if d]
        for v, e in zip(dv, exp):
            mono *= v ** e
        return self.K.term(b, mono)

    def vec(self, el, s, t, m):
        elems, keys = self.basis(s, t, m)
        out = [self.F(0)] * len(elems)
        for b, c in el:
            for exp, cf in c.dict().items():
                dexp = tuple(e for e, d in zip(exp, self.isdot) if d)
                v = self.F(cf)
                for e, d, x in zip(exp, self.isdot, self.val):
                    if not d and e:
                        v *= x ** e
                kk = (b.word(), dexp)
                if kk not in keys:
                    raise KeyError(("not in basis", s, t, m, kk))
                out[keys[kk]] += v
        return out

    def prod_basis(self, s, t, u, m1, m2, i, j):
        key = (s, t, u, m1, m2, i, j)
        r = self._pc.get(key)
        if r is None:
            el = self.element(s, t, m1, i) * self.element(t, u, m2, j)
            v = self.vec(el, s, u, m1 + m2)
            r = [(k, c) for k, c in enumerate(v) if c]
            self._pc[key] = r
        return r

    def mul(self, x, y, s, t, u, m1, m2):
        n = len(self.basis(s, u, m1 + m2)[0])
        out = [self.F(0)] * n
        for i, a in enumerate(x):
            if not a:
                continue
            for j, b in enumerate(y):
                if not b:
                    continue
                ab = a * b
                for k, c in self.prod_basis(s, t, u, m1, m2, i, j):
                    out[k] += ab * c
        return out

    def unit(self, s, i, m):
        v = [self.F(0)] * len(self.basis(s[0], s[1], m)[0])
        v[i] = self.F(1)
        return v


def split(A, s, rnd):
    """primitive orthogonal idempotents of E_0(s) (own implementation: Fitting decomposition of left multiplication by
    random elements of the corner algebras)"""
    F = A.F
    elems, _ = A.basis(s, s, 0)
    d = len(elems)
    one = A.vec(A.K.idempotent(s), s, s, 0)
    R = PolynomialRing(F, "z")

    def mul(x, y):
        return A.mul(x, y, s, s, s, 0, 0)

    def corner(g):
        vs = [mul(mul(g, A.unit((s, s), i, 0)), g) for i in range(d)]
        return [list(r) for r in matrix(F, vs).row_space().basis()]

    out, todo = [], [one]
    while todo:
        g = todo.pop()
        C = corner(g)
        if len(C) == 1:
            out.append(g)
            continue
        Cm = matrix(F, C)
        done = False
        for _ in range(20):
            y = [F(0)] * d
            for v in C:
                c = F(rnd.randint(0, A.p - 1))
                y = [a + c * b for a, b in zip(y, v)]
            # matrix of left multiplication by y on C
            cols = [list(Cm.solve_left(vector(F, mul(y, v)))) for v in C]
            M = matrix(F, cols).transpose()
            mp = R(M.minpoly())
            fac = list(mp.factor())
            if len(fac) < 2 or any(f.degree() > 1 for f, _ in fac):
                continue
            for f, e in fac:
                pe = f ** e
                rest = mp // pe
                _, a_, b_ = pe.xgcd(rest)
                ep = (b_ * rest) % mp            # = 1 mod pe, = 0 mod rest
                # evaluate ep(y) in the unital algebra gE_0g
                val = [F(0)] * d
                pw = list(g)
                for c in ep.list():
                    if c:
                        val = [a + c * b for a, b in zip(val, pw)]
                    pw = mul(pw, y)
                todo.append(val)
            done = True
            break
        if not done:
            out.append(g)        # local (no split found in 20 random tries)
    tot = [F(0)] * d
    for g in out:
        assert mul(g, g) == g
        tot = [a + b for a, b in zip(tot, g)]
    assert tot == one
    for g1, g2 in itertools.combinations(out, 2):
        assert not any(mul(g1, g2)) and not any(mul(g2, g1))
    return out


def main():
    path, kind, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
    a = sys.argv
    seed = int(a[a.index("--seed") + 1]) if "--seed" in a else 3
    p = int(a[a.index("--p") + 1]) if "--p" in a else 1000003
    br = LD.load_brane(path)
    env, g, ideal, ctx = br["env"], br["g"], br["ideal"], br["ctx"]
    A = Alg(ctx, p, seed)
    F = A.F
    rnd = random.Random(seed + 101)
    # ---- vertices, components, degrees
    verts = [(k, U) for k in sorted(env) for U in env[k].vertices()]
    st = {v: env[v[0]].state(v[1]) for v in verts}
    hh = {v: len(ideal[v[0]]) + len(v[1]) for v in verts}
    comps = []
    for k in sorted(env):
        for U in env[k].vertices():
            for U2, x in env[k].d(U).items():
                comps.append(((k, U), (k, U2), x, "int"))
    for (k, m), G in g.items():
        for U, row in G.items():
            for U2, x in row.items():
                comps.append(((k, U), (m, U2), x, "glue"))
    if "--neg" in a:
        # negative control: drop the internal components out of the S_0 vertex with the most of them
        # (at a vertex of S_0 with adjacent twins, i.e. a pivot of the cancellation)
        outc = Counter(v for v, w, x, kd in comps if kd == "int" and v[0] == 0)
        tw = [v for v in outc if any(repr(x) == repr(y) and repr(x)[0] == "V"
                                     for x, y in zip(list(st[v]), list(st[v])[1:]))]
        vstar = max(tw, key=lambda v: (outc[v], sorted(v[1])))
        nb = len(comps)
        comps = [c for c in comps if not (c[3] == "int" and c[0] == vstar)]
        log("  NEGATIVE CONTROL: dropped %d internal components out of S_0 vertex %s" % (nb - len(comps), sorted(vstar[1])))
    adj = defaultdict(list)
    for v, w, x, _ in comps:
        dq = int(x.degree(check_if_homogeneous=True).ordinary_grading())
        adj[v].append((w, -dq))
        adj[w].append((v, dq))
    Dq = {verts[0]: 0}
    dqu = deque([verts[0]])
    while dqu:
        v = dqu.popleft()
        for w, dd in adj[v]:
            if w not in Dq:
                Dq[w] = Dq[v] + dd
                dqu.append(w)
    assert len(Dq) == len(verts)
    bad = sum(1 for v, w, x, _ in comps if Dq[v] - Dq[w] != int(x.degree().ordinary_grading()))
    bad_h = sum(1 for v, w, x, _ in comps if hh[v] - hh[w] != 1)
    # normalise: Delta_q of the cover vertex := its h (Delta_q - h constant?)
    off = Counter(Dq[v] - hh[v] for v in verts)
    c0 = min(off)
    for v in verts:
        Dq[v] -= c0
    log("R23b_envmin %s: %d vertices, %d components (%d internal, %d gluing); degree inconsistencies %d; h-violations %d; "
        "Delta_q - h values %s" % (os.path.basename(path), len(verts), len(comps), sum(1 for c in comps if c[3] == "int"),
                                   sum(1 for c in comps if c[3] == "glue"), bad, bad_h, dict(Counter(Dq[v] - hh[v] for v in verts))))
    # ---- idempotents and types
    states = sorted(set(st.values()), key=repr)
    idem = {s: split(A, s, rnd) for s in states}
    log("  states %d; primitive idempotents per state %s; total summands in the brane %d" % (
        len(states), dict(Counter(len(x) for x in idem.values())), sum(len(idem[st[v]]) for v in verts)))
    reps = []        # (s_T, g_T)

    def coeffT(T, z):
        sT, gT = reps[T]
        i0 = next(i for i, c in enumerate(gT) if c)
        lam = z[i0] / gT[i0]
        assert [lam * c for c in gT] == list(z), "(g_T A g_T)_0 != kappa g_T"
        return lam

    def rho_range(sT, s):
        lo, hi = A.min_deg(sT, s), A.min_deg(s, sT)
        if lo is None or hi is None:
            return []
        return list(range(lo, -hi + 1))

    def left_vecs(T, s, rho, left=None):
        """g_T * basis of (s_T, s)_rho  (rows y)"""
        sT, gT = reps[T]
        nb = len(A.basis(sT, s, rho)[0])
        return [A.mul(gT, A.unit((sT, s), i, rho), sT, sT, s, 0, rho) for i in range(nb)]

    def right_vecs(T, s, rho, eright=None):
        """basis of (s, s_T)_{-rho} * g_T  (columns x)"""
        sT, gT = reps[T]
        nb = len(A.basis(s, sT, -rho)[0])
        return [A.mul(A.unit((s, sT), j, -rho), gT, s, sT, sT, -rho, 0) for j in range(nb)]

    _pair = {}

    def pairing(T, s, rho, eL=None):
        """matrix coeff(y x) for y in left_vecs, x in right_vecs; eL (idempotent at s) inserted: y eL x"""
        key = (T, s, rho, None if eL is None else tuple(eL))
        if key in _pair:
            return _pair[key]
        sT = reps[T][0]
        Y = left_vecs(T, s, rho)
        X = right_vecs(T, s, rho)
        if eL is not None:
            Y = [A.mul(y, eL, sT, s, s, rho, 0) for y in Y]
        M = matrix(F, len(Y), len(X))
        for i, y in enumerate(Y):
            if not any(y):
                continue
            for j, x in enumerate(X):
                if not any(x):
                    continue
                z = A.mul(y, x, sT, s, sT, rho, -rho)
                if any(z):
                    M[i, j] = coeffT(T, z)
        _pair[key] = M
        return M

    type_of = {}
    for s in states:
        for i, gi in enumerate(idem[s]):
            found = None
            for T in range(len(reps)):
                for rho in rho_range(reps[T][0], s):
                    if pairing(T, s, rho, gi).rank() > 0:
                        found = (T, rho)
                        break
                if found:
                    break
            if not found:
                # new type: check (g A g)_0 = kappa g
                elems = A.basis(s, s, 0)[0]
                cor = [A.mul(A.mul(gi, A.unit((s, s), j, 0), s, s, s, 0, 0), gi, s, s, s, 0, 0) for j in range(len(elems))]
                assert matrix(F, cor).rank() == 1, "new type with dim (gAg)_0 > 1"
                reps.append((s, gi))
                found = (len(reps) - 1, 0)
            type_of[(s, i)] = found
    NT = len(reps)
    log("  types: %d" % NT)
    # ---- multiplicities by pairing ranks (no decomposition used), cross-checked with the splitting
    mult = {}      # (s, T, rho) -> rank
    for s in states:
        tot = 0
        for T in range(NT):
            for rho in rho_range(reps[T][0], s):
                r = pairing(T, s, rho).rank()
                if r:
                    mult[(s, T, rho)] = r
                    tot += r
        assert tot == len(idem[s]), ("multiplicity count != number of primitive idempotents", s, tot, len(idem[s]))
        # and the type test agrees with the ranks
        cnt = Counter(type_of[(s, i)] for i in range(len(idem[s])))
        assert cnt == Counter({(T, rho): r for (s2, T, rho), r in mult.items() if s2 == s}), ("type test vs ranks", s)
    log("  multiplicities by pairing ranks = splitting counts at all %d states; type assignments consistent" % len(states))

    # ---- top complexes
    def minimal_model(vlist, clist):
        """returns {T: Counter{(h, a): mult}} for the complex with vertices vlist and components clist"""
        vset = set(vlist)
        res = defaultdict(Counter)
        bycomp = defaultdict(list)
        for v, w, x, _ in clist:
            if v in vset and w in vset:
                bycomp[(v, w)].append(x)
        for T in range(NT):
            sT = reps[T][0]
            # positions
            terms = defaultdict(lambda: defaultdict(list))   # a -> h -> [(v, rho, m)]
            for v in vlist:
                s = st[v]
                for rho in rho_range(sT, s):
                    m = mult.get((s, T, rho), 0)
                    if m:
                        terms[Dq[v] + rho][hh[v]].append((v, rho, m))
            for apos, byh in terms.items():
                rk = {}
                for h in byh:
                    tgt = byh.get(h - 1)
                    if not tgt:
                        continue
                    src = byh[h]
                    # rows: y's of the sources, cols: x's of the targets
                    rows = []
                    for (v, rv, mv) in src:
                        Y = left_vecs(T, st[v], rv)
                        rows.append((v, rv, Y))
                    cols = []
                    for (w, rw, mw) in tgt:
                        X = right_vecs(T, st[w], rw)
                        cols.append((w, rw, X))
                    nr = sum(len(Y) for _, _, Y in rows)
                    nc = sum(len(X) for _, _, X in cols)
                    M = matrix(F, nr, nc)
                    r0 = 0
                    for (v, rv, Y) in rows:
                        c0_ = 0
                        for (w, rw, X) in cols:
                            xs = bycomp.get((v, w), [])
                            if xs:
                                dd = Dq[v] - Dq[w]
                                dvec = [F(0)] * len(A.basis(st[v], st[w], dd)[0])
                                for x in xs:
                                    dvec = [p_ + q_ for p_, q_ in zip(dvec, A.vec(x, st[v], st[w], dd))]
                                for i, y in enumerate(Y):
                                    if not any(y):
                                        continue
                                    yd = A.mul(y, dvec, sT, st[v], st[w], rv, dd)
                                    if not any(yd):
                                        continue
                                    assert rv + dd == rw
                                    for j, xx in enumerate(X):
                                        z = A.mul(yd, xx, sT, st[w], sT, rw, -rw)
                                        if any(z):
                                            M[r0 + i, c0_ + j] = coeffT(T, z)
                            c0_ += len(X)
                        r0 += len(Y)
                    rk[h] = M.rank()
                for h, lst in byh.items():
                    mm = sum(m for _, _, m in lst) - rk.get(h, 0) - rk.get(h + 1, 0)
                    assert mm >= 0
                    if mm:
                        res[T][(h, apos)] += mm
        return res

    # envelope sets (from multiplicities)
    envset = defaultdict(set)
    for v in verts:
        for (s, T, rho), m in mult.items():
            if s == st[v]:
                envset[T].add(v[0])
    # whole brane
    whole = minimal_model(verts, comps)
    tot_whole = sum(sum(c.values()) for c in whole.values())
    brane_summands = sum(len(idem[st[v]]) for v in verts)
    offs = {T: Counter(apos - h for (h, apos) in c) for T, c in whole.items()}
    log("  WHOLE BRANE: %d summands -> minimal %d; types in the minimal model %d; types with >1 offset a-h: %d" % (
        brane_summands, tot_whole, len(whole), sum(1 for c in offs.values() if len(c) > 1)))
    byh = Counter()
    for c in whole.values():
        for (h, apos), m in c.items():
            byh[h] += m
    log("    by h: %s" % [byh[h] for h in range(max(byh) + 1)])
    # envelopes
    # fixed-point labels of envelopes (own weight computation)
    ct = list(br["raw"]["cartan"])
    elements = dict((q, c) for q, c in br["raw"]["elements"])
    kL = int(br["raw"]["kL"])
    lab = {}
    for k, J in ideal.items():
        lab[k] = weight_label(kind, int(ct[1]), kL, [elements[q] for q in J])
    log("  envelopes -> fixed points: %s" % {k: (lab[k], len(ideal[k])) for k in sorted(lab)})
    envmm = {}
    for k in sorted(env):
        vk = [v for v in verts if v[0] == k]
        ck = [c for c in comps if c[0][0] == k and c[1][0] == k]
        envmm[k] = minimal_model(vk, ck)
    # ---- model side: own components (R23 zero fibre) and own eta
    zfname = ("zf_A_2_%d.json" % n) if kind == "A" else ("zf_D_%d.json" % n)
    zf = json.load(open(os.path.join(HERE, "R23_data", zfname)))
    N = 2 * (n - 2) if kind == "A" else 2 * n - 2
    byfix = defaultdict(list)
    for ci, c in enumerate(zf):
        byfix[tuple(sorted(c["fixed"]))].append(ci)
    match = {}
    for T in range(NT):
        key = tuple(sorted(lab[k] for k in envset[T]))
        cand = byfix.get(key, [])
        match[T] = cand
    amb = sum(1 for T in match if len(match[T]) != 1)
    log("  types matched to R23 components by envelope set = fixed set: %d unique, %d ambiguous/unmatched" % (NT - amb, amb))
    etacache = {}

    def eta(ci, pt):
        if (ci, pt) not in etacache:
            etacache[(ci, pt)] = ETA.eta_of(kind, n, zf[ci], pt)[0]
        return etacache[(ci, pt)]
    good = badc = 0
    lin_bad = 0
    pairs_2te = 0
    alt_good = 0
    for k in sorted(env):
        Jk = len(ideal[k])
        comp_k = {}
        for T, c in envmm[k].items():
            pol = Counter()
            for (h, apos), m in c.items():
                pol[h - Jk] += m
            comp_k[T] = pol
            o = Counter(apos - h for (h, apos) in c)
            if len(o) > 1 or (T in offs and set(o) != set(offs[T])):
                lin_bad += 1
        mism = []
        for T in range(NT):
            got = comp_k.get(T, Counter())
            if len(match[T]) != 1:
                continue
            ci = match[T][0]
            if lab[k] in zf[ci]["fixed"]:
                e = eta(ci, lab[k])
                pred = Counter({N - Jk + ex: c for ex, c in e.items()})
                alt = Counter({N - Jk - ex: c for ex, c in e.items()})      # with eta(1/t) instead
            else:
                pred = Counter()
                alt = Counter()
            got = Counter({x: y for x, y in got.items() if y})
            if got == pred:
                good += 1 if (pred or got) else 0
                if len(pred) == 1 and list(pred.values())[0] == 2:
                    pairs_2te += 1
            else:
                badc += 1
                mism.append((T, dict(got), dict(pred)))
            if got == alt and (alt or got):
                alt_good += 1
        tot = sum(sum(c.values()) for c in comp_k.values())
        byh = Counter()
        for c in comp_k.values():
            for h, m in c.items():
                byh[h] += m
        nin = sum(len(idem[st[v]]) for v in verts if v[0] == k)
        log("  S_%d (p = %s, |J| = %d): vertex summands %d -> minimal %d, types %d; by envelope degree %s; P1 mismatches %d %s" % (
            k, lab[k], Jk, nin, tot, len(comp_k), [byh[h] for h in range(max(byh) + 1)], len(mism), mism[:4]))
    log("  P1 (own eta, own components): %d (type, envelope) pairs with p_J in K agree, %d disagree; of which eta = 2t^e: %d;"
        " envelope minimal models non-linear or with offset != cup offset: %d" % (good, badc, pairs_2te, lin_bad))
    log("  alternative eta(1/t) (opposite cocharacter / Verdier dual) would agree on %d pairs" % alt_good)
    # P1'
    tot_env = sum(sum(sum(c.values()) for c in envmm[k].values()) for k in envmm)
    bad2 = 0
    for T in range(NT):
        s_ = Counter()
        for k in envmm:
            for (h, apos), m in envmm[k].get(T, {}).items():
                s_[(h, apos)] += m
        if s_ != Counter({x: y for x, y in whole.get(T, {}).items() if y}):
            bad2 += 1
    log("  P1': sum over envelopes of minimal models %d vs whole-brane minimal model %d; types with a different (h, a)-"
        "distribution: %d" % (tot_env, tot_whole, bad2))
    # cup Ext vs t^codim IP (own IP = BB sum of own eta)
    badc2 = 0
    for T, c in whole.items():
        if len(match[T]) != 1:
            continue
        ci = match[T][0]
        tot = Counter()
        for pt in zf[ci]["fixed"]:
            tot.update(eta(ci, pt))
        want = Counter({N + ex: v for ex, v in tot.items()})
        got = Counter()
        for (h, apos), m in c.items():
            got[h] += m
        if want != got:
            badc2 += 1
    log("  cup Ext(L, L_T) = t^codim IP(K_T) (own IP via BB sum of own eta): %d failures of %d types" % (badc2, len(whole)))


def weight_label(kind, rank, kL, colours):
    """fixed-point label of mu_J = omega_kL - sum alpha_{c} (own computation)"""
    if kind == "A":
        n = rank + 1
        w = [0] * (n + 1)
        for i in range(1, kL + 1):
            w[i] += 1
        for c in colours:
            w[c] -= 1
            w[c + 1] += 1
        idx = [i for i in range(1, n + 1) if w[i] == 1]
        assert len(idx) == 2 and sum(w) == 2
        return "%d%d" % tuple(idx)
    # type D, omega_1 = eps_1; alpha_i = eps_i - eps_{i+1} (i < n), alpha_n = eps_{n-1} + eps_n
    n = rank
    w = [0] * (n + 1)
    w[1] = 1
    for c in colours:
        if c < n:
            w[c] -= 1
            w[c + 1] += 1
        else:
            w[n - 1] -= 1
            w[n] -= 1
    nz = [(i, w[i]) for i in range(1, n + 1) if w[i]]
    assert len(nz) == 1 and abs(nz[0][1]) == 1, w
    return "%+d" % (nz[0][0] * nz[0][1])


if __name__ == "__main__":
    main()
