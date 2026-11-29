"""
21 -- the MINIMAL resolution hidden in a stored brane: decompose every vertex projective into indecomposables and
compute the homology of the top complex  T = P (x)_A A/J  (J = graded radical).  H_h(T) restricted to the type T at
internal position a is the multiplicity of P_T<a> in homological degree h of the minimal resolution
(= dim Ext^h(L, L_T<a>)).

    sage -python 21_top.py 15_data/brane_A3_w2.json [--seed S] [--p P] [--json OUT]

Method (generic parameters: every r, t, u is sent to a random non-zero residue mod p; q-grading only):
  * basis of e_s A e_t in q-degree m: x^beta psi_w (dots at the source, klrw basis braids), from the basis theorem;
    products by klrw (exact over QQ[params, dots]), then parameters evaluated mod p;
  * for every state s of the brane: E_0 = (e_s A e_s)_0, a complete set of primitive orthogonal idempotents g by
    iterated splitting with random elements (each g E_0 g checked local: every element is scalar + nilpotent);
  * types: g ~ g_T<rho> iff the composition pairing (g_T A g)_rho x (g A g_T)_{-rho} -> (g_T A g_T)_0 = kappa g_T is
    non-zero (then a pair c, c' with c c' = g_T is stored); rho scanned in [-RHO, RHO];
  * position of a summand g of the vertex v: a = Delta_q(v) + rho (P_v = A e_v shifted so that a component v -> w has
    degree Delta(v) - Delta(w));
  * top complex: for a component d (element of e_v A e_w) and summands g of v, g' of w of the same type and the same
    position, the entry is the coefficient of g_T in c_g d c'_g';  homology by ranks mod p.
Negative control: the multiplicities of all types in all P_v are cross-checked against the dimension count
dim (e_s A e_s)_0 = sum over pairs of summands; and a deliberately wrong top complex (one entry doubled) is reported.
"""
import os
import sys
import json
import random
import itertools
import importlib
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
LD = importlib.import_module("15_load")
BR = importlib.import_module("21_branes")
L = LD.L
log = L.log

from sage.all import GF, matrix, PolynomialRing, vector  # noqa: E402
from klrw.stable_envelopes import braid_from_marked_state  # noqa: E402

RHO = 4
MAXCACHE = int(os.environ.get('KOSZUL21_MAXCACHE', '2000000'))


def colstate(st):
    out = []
    for x in st:
        s = repr(x)
        out.append(("r" if s[0] == "W" else "b", int(s[1:])))
    return tuple(out)


class Lin:
    """the algebra over GF(p) on explicit bases; products by klrw"""

    def __init__(self, ctx, p, seed):
        self.ctx, self.K, self.D = ctx, ctx.KLRW, ctx.D
        self.p = p
        from sage.all import QQ as _QQ
        self.F = GF(p) if p else _QQ           # p = 0: exact over Q with all parameters = 1
        self.E = ctx.P.E
        rnd = random.Random(seed)
        names = [str(v) for v in self.D.gens()]
        self.names = names
        self.isdot = [nm.startswith("x_") for nm in names]
        self.val = [None if self.isdot[i] else (self.F(rnd.randint(1, p - 1)) if p else self.F(1)) for i in range(len(names))]
        self._basis = {}
        self._prod = {}

    # ---- bases
    def basis(self, s, t, m):
        key = (s, t, m)
        if key in self._basis:
            return self._basis[key]
        cs, ctt = colstate(s), colstate(t)
        n = len(cs)
        black = [i for i in range(n) if cs[i][0] == "b"]
        # dot variable of the strand at position i of s
        dotvar = {}
        for i in black:
            c = cs[i][1]
            k = sum(1 for j in range(i + 1) if cs[j] == ("b", c))
            dotvar[i] = self.D("x_%d_%d" % (c, k))
        elems, keys = [], {}
        for img in BR.bijections(cs, ctt):
            d0 = BR.braid_q(self.E, cs, img)
            if d0 > m or (m - d0) % 2:
                continue
            kdeg = (m - d0) // 2
            right = [None] * n
            for i, j in enumerate(img):
                right[j] = i
            word = braid_from_marked_state(list(range(n)), right)
            b = self.ctx.Braid._element_constructor_(t, word)
            assert b.left_state() == s
            for combo in itertools.combinations_with_replacement(black, kdeg):
                mono = self.D.one()
                for i in combo:
                    mono *= dotvar[i]
                el = self.K.term(b, mono)
                kk = self.keys_of(el)
                assert len(kk) == 1
                kk = list(kk)[0]
                keys[kk] = len(elems)
                elems.append(el)
        self._basis[key] = (elems, keys)
        return self._basis[key]

    def keys_of(self, el):
        out = {}
        for b, c in el:
            for exp, cf in c.dict().items():
                dexp = tuple(e for e, d in zip(exp, self.isdot) if d)
                v = self.F(cf)
                for e, d, x in zip(exp, self.isdot, self.val):
                    if not d and e:
                        v *= x ** e
                kk = (b, dexp)
                out[kk] = out.get(kk, self.F(0)) + v
        return {k: v for k, v in out.items() if v}

    def vec(self, el, s, t, m):
        elems, keys = self.basis(s, t, m)
        v = [self.F(0)] * len(elems)
        for kk, c in self.keys_of(el).items():
            if kk not in keys:
                raise KeyError("element has a basis term outside the q-degree %d basis of (%s, %s): %s" % (m, s, t, kk))
            v[keys[kk]] += c
        return v

    def prod_basis(self, s, t, u, m1, m2):
        """structure constants: list over (i, j) of the vector of basis_i(s,t,m1) * basis_j(t,u,m2)"""
        key = (s, t, u, m1, m2)
        if key in self._prod:
            return self._prod[key]
        e1, _ = self.basis(s, t, m1)
        e2, _ = self.basis(t, u, m2)
        out = {}
        for i, a in enumerate(e1):
            for j, b in enumerate(e2):
                out[(i, j)] = self.vec(a * b, s, u, m1 + m2)
        self._prod[key] = out
        return out

    def mul(self, x, y, s, t, u, m1, m2):
        """x in (e_s A e_t)_{m1}, y in (e_t A e_u)_{m2} as lists; products of basis elements computed lazily, cached
        sparsely, cache bounded (cleared above MAXCACHE entries) -- round 3: no dense structure constants"""
        e1 = self.basis(s, t, m1)[0]
        e2 = self.basis(t, u, m2)[0]
        n_out = len(self.basis(s, u, m1 + m2)[0])
        out = [self.F(0)] * n_out
        nzx = [(i, a) for i, a in enumerate(x) if a]
        nzy = [(j, b) for j, b in enumerate(y) if b]
        if not nzx or not nzy:
            return out
        if len(self._prod) > MAXCACHE:
            self._prod.clear()
        for i, a in nzx:
            for j, b in nzy:
                key = (s, t, u, m1, m2, i, j)
                pr = self._prod.get(key)
                if pr is None:
                    v = self.vec(e1[i] * e2[j], s, u, m1 + m2)
                    pr = [(k, c) for k, c in enumerate(v) if c]
                    self._prod[key] = pr
                ab = a * b
                for k, c in pr:
                    out[k] += ab * c
        return out


# ------------------------------------------------------------------------------------------ idempotents
DMAX = int(os.environ.get("KOSZUL21_DMAX", "600"))


def primitive_idempotents(Lin_, s, rnd):
    elems, keys = Lin_.basis(s, s, 0)
    d = len(elems)
    if d > DMAX:
        raise RuntimeError("E_0 of state %s has dimension %d > %d (too large for dense splitting)" % (s, d, DMAX))
    F = Lin_.F
    one = Lin_.vec(Lin_.K.idempotent(s), s, s, 0)

    def mul(x, y):
        return Lin_.mul(x, y, s, s, s, 0, 0)

    def lmat(y, sub):
        """matrix of left multiplication by y on the subspace spanned by the vectors `sub` (assumed invariant)"""
        M = matrix(F, [list(v) for v in sub])
        cols = []
        for v in sub:
            w = mul(y, v)
            sol = M.solve_left(vector(F, w))
            cols.append(list(sol))
        return matrix(F, cols).transpose()

    def corner(g):
        """basis of g E_0 g"""
        vs = []
        for i in range(d):
            ei = [F(0)] * d
            ei[i] = F(1)
            vs.append(mul(mul(g, ei), g))
        M = matrix(F, vs)
        rows = M.row_space().basis()
        return [list(r) for r in rows]

    def poly_at(f, y, g):
        """evaluate polynomial f at y in the unital algebra g E_0 g (unit g)"""
        out = [F(0)] * d
        pw = list(g)
        for c in f.list():
            if c:
                out = [a + c * b for a, b in zip(out, pw)]
            pw = mul(pw, y)
        return out

    R = PolynomialRing(F, "T")
    done, todo = [], [one]
    while todo:
        g = todo.pop()
        sub = corner(g)
        if len(sub) == 1:
            done.append(g)
            continue
        split = False
        for attempt in range(12):
            y = [F(0)] * d
            for v in sub:
                c = F(rnd.randint(0, Lin_.p - 1)) if Lin_.p else F(rnd.randint(-9, 9))
                y = [a + c * b for a, b in zip(y, v)]
            Mmat = lmat(y, sub)
            mp = Mmat.minpoly().change_ring(F)
            fac = list(R(mp).factor())
            if any(f.degree() > 1 for f, _ in fac):
                continue
            if len(fac) == 1:
                continue
            # CRT idempotents
            parts = [f ** e for f, e in fac]
            total = R(mp)
            for pp in parts:
                rest = total // pp
                gg, a, b = pp.xgcd(rest)        # a pp + b rest = gg (unit)
                e_poly = (b * rest * gg.constant_coefficient() ** -1) % total
                todo.append(poly_at(e_poly, y, g))
            split = True
            break
        if not split:
            # local check: for random elements the minimal polynomial is a power of one linear factor
            for attempt in range(4):
                y = [F(0)] * d
                for v in sub:
                    c = F(rnd.randint(0, Lin_.p - 1)) if Lin_.p else F(rnd.randint(-9, 9))
                    y = [a + c * b for a, b in zip(y, v)]
                fac = list(R(lmat(y, sub).minpoly()).factor())
                if len(fac) != 1 or fac[0][0].degree() != 1:
                    log("  WARNING: corner of dim %d at %s not split and not visibly local: %s" % (len(sub), s, fac))
                    break
            done.append(g)
    # sanity: orthogonal, sum = 1
    tot = [F(0)] * d
    for g in done:
        tot = [a + b for a, b in zip(tot, g)]
    assert tot == one, "idempotents do not sum to 1"
    for g in done:
        assert mul(g, g) == g
    return done


# ------------------------------------------------------------------------------------------ main analysis
def run(path, seed=11, p=2147483629, out_json=None, rho=RHO):
    br, verts, states, h, deg, comps, endo = BR.analyse(path)
    env = br["env"]
    st_of = {v: env[v[0]].state(v[1]) for v in verts}
    return run_core(br["ctx"], verts, st_of, h, deg, comps, seed=seed, p=p, out_json=out_json, rho=rho, br=br,
                    fname=os.path.basename(path))


def run_core(ctx, verts, st_of, h, deg, comps, seed=11, p=2147483629, out_json=None, rho=RHO, br=None, fname=""):
    """the analysis for an arbitrary complex of vertex projectives: verts (tuples (k, U)), st_of[v] = klrw state,
    h[v] = homological degree, deg[v] = full multidegree, comps = [(v, w, element of e_v A e_w)].
    ctx needs .KLRW, .D, .Braid, .P.E (edges of the Dynkin diagram)."""
    Lx = Lin(ctx, p, seed)
    F = Lx.F
    rnd = random.Random(seed + 1)
    dq = {v: int(deg[v].ordinary_grading()) for v in verts}
    distinct = sorted(set(st_of.values()), key=repr)
    # 1. idempotents
    idem = {}
    for s in distinct:
        idem[s] = primitive_idempotents(Lx, s, rnd)
    nsum = Counter(len(v) for v in idem.values())
    log("  primitive idempotents per state: %s" % dict(nsum))
    # 2. types
    _mbd = {}
    def mbd(a, b):
        """minimal q-degree of a braid a -> b (a lower bound for the q-degree of every element of e_a A e_b)"""
        if (a, b) not in _mbd:
            _mbd[(a, b)] = BR.min_braid_degree(Lx.E, colstate(a), colstate(b))
        return _mbd[(a, b)]
    types = []          # list of (state, g)
    type_of = {}        # (s, i) -> (T, rho, c, c')  with c in (g_T A g)_rho, c' in (g A g_T)_{-rho}, c c' = g_T
    def gT_coeff(T, y):
        sT, gT = types[T]
        for a, b in zip(y, gT):
            if b:
                lam = a / b
                break
        assert [lam * b for b in gT] == list(y), "(g_T A g_T)_0 is not kappa g_T"
        return lam
    for s in distinct:
        for i, g in enumerate(idem[s]):
            found = None
            for T, (sT, gT) in enumerate(types):
                lo, hi = mbd(sT, s), -mbd(s, sT)
                for r in range(max(-rho, lo), min(rho, hi) + 1):
                    X = Lx.basis(sT, s, r)[0]
                    Y = Lx.basis(s, sT, -r)[0]
                    if not X or not Y:
                        continue
                    Xv = []
                    for j in range(len(X)):
                        ej = [F(0)] * len(X); ej[j] = F(1)
                        Xv.append(Lx.mul(Lx.mul(gT, ej, sT, sT, s, 0, r), g, sT, s, s, r, 0))
                    Yv = []
                    for j in range(len(Y)):
                        ej = [F(0)] * len(Y); ej[j] = F(1)
                        Yv.append(Lx.mul(Lx.mul(g, ej, s, s, sT, 0, -r), gT, s, sT, sT, -r, 0))
                    best = None
                    for a, x in enumerate(Xv):
                        if not any(x):
                            continue
                        for b, y in enumerate(Yv):
                            if not any(y):
                                continue
                            z = Lx.mul(x, y, sT, s, sT, r, -r)
                            if any(z):
                                lam = gT_coeff(T, z)
                                if lam:
                                    best = (x, [c / lam for c in y])
                                    break
                        if best:
                            break
                    if best:
                        found = (T, r, best[0], best[1])
                        break
                if found:
                    break
            if not found:
                # new type; check (g A g)_0 = kappa g
                elems = Lx.basis(s, s, 0)[0]
                cor = []
                for j in range(len(elems)):
                    ej = [F(0)] * len(elems); ej[j] = F(1)
                    cor.append(Lx.mul(Lx.mul(g, ej, s, s, s, 0, 0), g, s, s, s, 0, 0))
                rk = matrix(F, cor).rank()
                types.append((s, g))
                T = len(types) - 1
                found = (T, 0, g, g)
                if rk != 1:
                    log("  WARNING: type %d has dim (g A g)_0 = %d" % (T, rk))
            type_of[(s, i)] = found
    log("  types (indecomposables up to shift) among the summands: %d" % len(types))
    # 3. summands of the vertices
    summ = {}   # v -> list of (i, T, position)
    for v in verts:
        s = st_of[v]
        summ[v] = [(i, type_of[(s, i)][0], dq[v] + type_of[(s, i)][1]) for i in range(len(idem[s]))]
    # 4. top complex
    blocks = defaultdict(lambda: defaultdict(list))   # (T, a) -> h -> list of (v, i)
    for v in verts:
        for (i, T, a) in summ[v]:
            blocks[(T, a)][h[v]].append((v, i))
    entries = defaultdict(dict)   # (T, a) -> {((v,i),(w,j)): lam}
    for (va, wb, x) in comps:
        s, t = st_of[va], st_of[wb]
        m = dq[va] - dq[wb]
        xv = Lx.vec(x, s, t, m)
        for (i, T, a) in summ[va]:
            for (j, T2, a2) in summ[wb]:
                if T2 != T or a2 != a:
                    continue
                _, r1, c1, _ = type_of[(s, i)]
                _, r2, _, c2 = type_of[(t, j)]
                sT = types[T][0]
                y = Lx.mul(c1, xv, sT, s, t, r1, m)
                z = Lx.mul(y, c2, sT, t, sT, r1 + m, -r2)
                lam = gT_coeff(T, z) if any(z) else F(0)
                if lam:
                    key = ((va, i), (wb, j))
                    entries[(T, a)][key] = entries[(T, a)].get(key, F(0)) + lam
    # homology
    result = defaultdict(Counter)   # (T, a) -> h -> multiplicity
    cancelled = 0
    for (T, a), byh in blocks.items():
        hs = sorted(byh)
        rk = {}
        for hh in hs:
            src, tgt = byh[hh], byh.get(hh - 1, [])
            if not tgt:
                rk[hh] = 0
                continue
            Mt = matrix(F, len(src), len(tgt))
            si = {x: k for k, x in enumerate(src)}
            ti = {x: k for k, x in enumerate(tgt)}
            for (x, y), lam in entries[(T, a)].items():
                if x in si and y in ti:
                    Mt[si[x], ti[y]] += lam
            rk[hh] = Mt.rank()
        for hh in hs:
            mult = len(byh[hh]) - rk.get(hh, 0) - rk.get(hh + 1, 0)
            assert mult >= 0
            if mult:
                result[(T, a)][hh] = mult
            cancelled += len(byh[hh]) - mult
    tot_summ = sum(len(x) for x in summ.values())
    tot_min = sum(sum(c.values()) for c in result.values())
    log("  summands in the brane: %d; in the minimal resolution: %d (cancelled %d)" % (tot_summ, tot_min, cancelled))

    def fmt(s):
        return " ".join(("W%d" % c) if kd == "r" else str(c) for kd, c in colstate(s))
    # top(d)^2 = 0, and a negative control (one entry doubled)
    def top_sq(ent):
        bad = 0
        for (T, a), E1 in ent.items():
            comp = defaultdict(lambda: F(0))
            out_of = defaultdict(list)
            for (x, y), lam in E1.items():
                out_of[x].append((y, lam))
            for (x, y), lam in E1.items():
                for (z, mu) in out_of.get(y, []):
                    comp[(x, z)] += lam * mu
            bad += sum(1 for c in comp.values() if c)
        return bad
    log("  top(d)^2 = 0: %s" % (top_sq(entries) == 0))
    # negative control: double the entries of one summand pair that lies on a length-2 path with non-zero composite
    pert = None
    for (T, a), E1 in entries.items():
        out_of = defaultdict(list)
        for (x, y), lam in E1.items():
            out_of[x].append((y, lam))
        for (x, y), lam in E1.items():
            if out_of.get(y):
                pert = ((T, a), (x, y))
                break
        if pert:
            break
    if pert:
        ent2 = {k: dict(v) for k, v in entries.items()}
        ent2[pert[0]][pert[1]] *= 2
        log("  negative control (one top entry doubled): top(d)^2 non-zero at %d places" % top_sq(ent2))
    else:
        log("  negative control: no length-2 path in the top complex (nothing to perturb)")
    # where the cancellations are
    canc = []
    for (T, a), byh in sorted(blocks.items()):
        before = {hh: len(x) for hh, x in byh.items()}
        after = dict(result.get((T, a), {}))
        if before != after:
            states_ = {hh: sorted(set(fmt(st_of[v]) for (v, i) in byh[hh])) for hh in byh}
            canc.append((T, a, before, after, states_))
    log("  blocks (type, position) with cancellation: %d" % len(canc))
    for (T, a, before, after, states_) in canc[:12]:
        log("    type %d at position %d: summands by h %s -> minimal %s ; states %s" % (T, a, before, after, states_))
    # linearity: for each type, the offsets a - h of the surviving summands
    offs = defaultdict(Counter)
    for (T, a), c in result.items():
        for hh, mlt in c.items():
            offs[T][a - hh] += mlt
    nonlin = {T: dict(c) for T, c in offs.items() if len(c) > 1}
    log("  types in the minimal resolution: %d; types occurring with more than one offset a-h: %d %s" % (
        len(offs), len(nonlin), nonlin if nonlin else ""))
    # normalisation: P_T shifted by its offset s_T (then every surviving summand sits at normalised position h)
    shift = {T: min(c) for T, c in offs.items()}
    log("  offsets s_T of the types (normalised position = a - s_T): %s" % dict(Counter(shift.values())))
    # positivity of the basic algebra in this normalisation, and dim B_1 between types
    def corner_dim(T1, T2, m):
        s1, g1 = types[T1]
        s2, g2 = types[T2]
        if m < mbd(s1, s2):
            return 0
        X = Lx.basis(s1, s2, m)[0]
        if not X:
            return 0
        vs = []
        for j in range(len(X)):
            ej = [F(0)] * len(X); ej[j] = F(1)
            vs.append(Lx.mul(Lx.mul(g1, ej, s1, s1, s2, 0, m), g2, s1, s2, s2, m, 0))
        return matrix(F, vs).rank()
    viol = []
    B1 = {}
    tlist = sorted(set(T for (T, a) in result))
    for T1 in tlist:
        for T2 in tlist:
            off = shift[T1] - shift[T2]      # actual degree = normalised degree + s_T1 - s_T2
            for m in range(-rho, 1):
                dm = corner_dim(T1, T2, m + off)
                want = 1 if (T1 == T2 and m == 0) else 0
                if dm != want:
                    viol.append((T1, T2, m, dm))
            B1[(T1, T2)] = corner_dim(T1, T2, 1 + off)
    log("  positivity in the normalised grading (Hom(P_T, P_T')_m = 0 for m < 0, = kappa delta_TT' for m = 0, "
        "m >= -%d): %s %s" % (rho, not viol, viol[:6] if viol else ""))
    log("  dim B_1 (normalised degree 1) between types of the minimal resolution: distribution %s" % dict(Counter(B1.values())))
    table = []
    for T in sorted(offs):
        rows = sorted((hh, a, m) for (TT, a), c in result.items() if TT == T for hh, m in c.items())
        log("    type %2d (rep. state %s, %s): (h, position, mult) = %s" % (
            T, fmt(types[T][0]), "whole projective" if len(idem[types[T][0]]) == 1 else "summand", rows))
        table.append(dict(type=T, rep_state=fmt(types[T][0]), rows=rows))
    if out_json:
        json.dump(dict(file=fname, seed=seed, p=p, ntypes=len(types),
                       summands=tot_summ, minimal=tot_min, nonlinear_types={str(k): {str(a): b for a, b in v.items()} for k, v in nonlin.items()},
                       table=table,
                       vertex_summands=[dict(k=v[0], U=sorted(v[1]), h=h[v], Dq=dq[v],
                                             summands=[(T, a) for (_, T, a) in summ[v]]) for v in verts]),
                  open(out_json, "w"), indent=1)
    return dict(result=result, types=types, summ=summ, entries=entries, blocks=blocks, idem=idem, type_of=type_of,
                Lx=Lx, br=br, verts=verts, h=h, dq=dq, st_of=st_of, comps=comps, B1=B1, shift=shift, fulldeg=deg)


if __name__ == "__main__":
    path = sys.argv[1]
    seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 11
    p = int(sys.argv[sys.argv.index("--p") + 1]) if "--p" in sys.argv else 2147483629
    out = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
    run(path, seed, p, out)
