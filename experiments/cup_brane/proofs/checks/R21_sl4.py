"""
R21 (referee of 21_koszul_route.md) -- independent reproduction of the sl_4 omega_2 numbers of 21 section 2.2:
summands of the vertex projectives, cancellations, the minimal resolution, linearity, types, Ext polynomials,
positivity and dim B_1.

    python3 R21_sl4.py 15_data/brane_A3_w2.json [--params one|rand] [--block]

Independent of 21_top.py / 21_dual.py (shares only the loader 15_load and klrw's products / basis braids).
Method (EXACT arithmetic over QQ; parameters all = 1 by default -- by 20 Lemma 1.1 any non-zero parameters over an
algebraically closed field give an isomorphic graded algebra and brane; '--params rand' uses random non-zero rationals):
  * q-degrees of all terms computed here from the colours of the crossing strands (own table), vertex shifts Delta(v)
    propagated along the components;
  * bases of (e_s A e_t)_m = klrw basis braids x dot monomials at the source (basis theorem F1);
  * E_0(s) = (e_s A e_s)_0 split into orthogonal idempotents with exact minimal polynomials over QQ; every final corner
    g E_0 g is checked to be ONE-dimensional (so g is primitive and End(P_g)_0 = QQ: a certificate, not a heuristic);
  * types: g ~ P_T<rho> iff the pairing (e_{s_T} A e_s)_rho x (e_s A e_{s_T})_{-rho} -> QQ, (x, y) -> phi_T(x g y) is
    non-zero, phi_T(z) := coefficient of g_T in g_T z g_T; rho runs over the COMPLETE range allowed by the minimal braid
    degrees (no cut-off);
  * NO per-vertex decomposition: the multiplicity of P_T<a> in P_v is the rank of the pairing
    (e_{s_T} A e_v)_{a-D(v)} x (e_v A e_{s_T})_{D(v)-a} -> QQ, and the rank of the top complex Hom(P_T<a>, P_.)/rad
    at h -> h-1 is the rank of (x, y) -> phi_T(x d y) (x at vertices of degree h, y at vertices of degree h-1).
    multiplicity in the minimal model = sum_v m_v - rank_h - rank_{h+1}.
"""
import os
import sys
import json
import time
import random
import itertools
import importlib
from collections import defaultdict, Counter, deque

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
LD = importlib.import_module("15_load")

from sage.all import QQ, ZZ, matrix, vector, PolynomialRing  # noqa: E402
from klrw.stable_envelopes import braid_from_marked_state  # noqa: E402


def log(*a):
    print(*a, flush=True)


class Alg:
    def __init__(self, ctx, P, mode="one", seed=3):
        self.ctx, self.P = ctx, P
        self.K, self.D, self.Braid = ctx.KLRW, ctx.D, ctx.Braid
        names = [str(v) for v in self.D.gens()]
        self.names = names
        self.isdot = [nm.startswith("x_") for nm in names]
        rnd = random.Random(seed)
        self.val = []
        for nm, d in zip(names, self.isdot):
            if d:
                self.val.append(None)
            elif mode == "one":
                self.val.append(QQ(1))
            else:
                v = QQ(rnd.choice([1, -1]) * rnd.randint(1, 9)) / rnd.randint(1, 7)
                self.val.append(v)
        self.edges = set(frozenset(e) for e in P.E)
        self._basis = {}
        self._dmin = {}

    # ---------------------------------------------------------------- combinatorics (own)
    @staticmethod
    def kind(node):
        s = repr(node)
        return ("r" if s[0] == "W" else "b", int(s[1:]))

    def cq(self, a, b):
        if a[0] == "r" and b[0] == "r":
            raise ValueError("red-red crossing")
        if a[0] == "b" and b[0] == "b":
            if a[1] == b[1]:
                return -2
            return 1 if frozenset((a[1], b[1])) in self.edges else 0
        return 1 if a[1] == b[1] else 0

    def braid_q(self, b):
        lab = [self.kind(x) for x in b.left_state()]
        d = 0
        for letter in b.word():
            i = letter - 1
            d += self.cq(lab[i], lab[i + 1])
            lab[i], lab[i + 1] = lab[i + 1], lab[i]
        return d

    def bijections(self, s, t):
        cs = [self.kind(x) for x in s]
        ct = [self.kind(x) for x in t]
        gs, gt = defaultdict(list), defaultdict(list)
        for i, a in enumerate(cs):
            gs[a].append(i)
        for j, a in enumerate(ct):
            gt[a].append(j)
        keys = list(gs)
        choices = [[tuple(gt[k])] if k[0] == "r" else list(itertools.permutations(gt[k])) for k in keys]
        for ch in itertools.product(*choices):
            img = [None] * len(cs)
            for k, perm in zip(keys, ch):
                for i, j in zip(gs[k], perm):
                    img[i] = j
            yield img

    def inv_q(self, s, img):
        cs = [self.kind(x) for x in s]
        d = 0
        for i in range(len(cs)):
            for j in range(i + 1, len(cs)):
                if img[i] > img[j]:
                    d += self.cq(cs[i], cs[j])
        return d

    def dmin(self, s, t):
        key = (s, t)
        if key not in self._dmin:
            self._dmin[key] = min(self.inv_q(s, img) for img in self.bijections(s, t))
        return self._dmin[key]

    # ---------------------------------------------------------------- elements
    def coords(self, x):
        out = defaultdict(lambda: QQ(0))
        for b, c in x:
            for exp, cf in c.dict().items():
                dexp = tuple(e for e, d in zip(exp, self.isdot) if d)
                v = QQ(cf)
                for e, d, val in zip(exp, self.isdot, self.val):
                    if not d and e:
                        v *= val ** e
                out[(b, dexp)] += v
        return {k: v for k, v in out.items() if v}

    def qdegs(self, x):
        out = set()
        for b, c in x:
            bq = self.braid_q(b)
            for exp in c.dict():
                out.add(bq + 2 * sum(e for e, d in zip(exp, self.isdot) if d))
        return out

    def basis(self, s, t, m):
        key = (s, t, m)
        if key in self._basis:
            return self._basis[key]
        n = len(s)
        black = [i for i in range(n) if self.kind(s[i])[0] == "b"]
        dotvar = {}
        for i in black:
            c = self.kind(s[i])[1]
            k = sum(1 for j in range(i + 1) if self.kind(s[j]) == ("b", c))
            dotvar[i] = self.D("x_%d_%d" % (c, k))
        elems, index = [], {}
        for img in self.bijections(s, t):
            d0 = self.inv_q(s, img)
            if d0 > m or (m - d0) % 2:
                continue
            right = [None] * n
            for i, j in enumerate(img):
                right[j] = i
            word = braid_from_marked_state(list(range(n)), right)
            b = self.Braid._element_constructor_(t, word)
            assert b.left_state() == s
            assert self.braid_q(b) == d0
            for combo in itertools.combinations_with_replacement(black, (m - d0) // 2):
                mono = self.D.one()
                for i in combo:
                    mono *= dotvar[i]
                el = self.K.term(b, mono)
                ks = list(self.coords(el))
                assert len(ks) == 1
                index[ks[0]] = len(elems)
                elems.append(el)
        self._basis[key] = (elems, index)
        return self._basis[key]

    def vec(self, x, s, t, m):
        elems, index = self.basis(s, t, m)
        v = [QQ(0)] * len(elems)
        for k, c in self.coords(x).items():
            if k not in index:
                raise KeyError("term outside the degree-%d basis" % m)
            v[index[k]] += c
        return v

    def elem(self, v, s, t, m):
        elems, _ = self.basis(s, t, m)
        out = self.K.zero()
        for c, e in zip(v, elems):
            if c:
                out += c * e
        return out


# -------------------------------------------------------------------- idempotents of E_0(s), exactly over QQ
def split_idempotents(A, s, rnd):
    elems, _ = A.basis(s, s, 0)
    n = len(elems)
    one = A.vec(A.K.idempotent(s), s, s, 0)
    table = {}
    for i in range(n):
        for j in range(n):
            table[(i, j)] = A.vec(elems[i] * elems[j], s, s, 0)

    def mul(u, v):
        out = [QQ(0)] * n
        for i, a in enumerate(u):
            if not a:
                continue
            for j, b in enumerate(v):
                if not b:
                    continue
                for k, c in enumerate(table[(i, j)]):
                    if c:
                        out[k] += a * b * c
        return out

    def corner(g):
        rows = [mul(mul(g, [QQ(1) if k == i else QQ(0) for k in range(n)]), g) for i in range(n)]
        return [list(r) for r in matrix(QQ, rows).row_space().basis()]

    R = PolynomialRing(QQ, "T")
    done, todo = [], [one]
    while todo:
        g = todo.pop()
        sub = corner(g)
        if len(sub) == 1:
            done.append(g)
            continue
        Msub = matrix(QQ, sub)
        ok = False
        for attempt in range(300):
            y = [QQ(0)] * n
            for v in sub:
                c = QQ(rnd.randint(-5, 5))
                y = [a + c * b for a, b in zip(y, v)]
            cols = [list(Msub.solve_left(vector(QQ, mul(y, v)))) for v in sub]
            L = matrix(QQ, cols).transpose()
            mp = R(L.minpoly())
            fac = list(mp.factor())
            if len(fac) < 2 or any(f.degree() > 1 for f, _ in fac):
                continue
            for f, e in fac:
                pp = f ** e
                rest = mp // pp
                gg, a, b = pp.xgcd(rest)
                epoly = (b * rest / gg.constant_coefficient()) % mp
                out = [QQ(0)] * n
                pw = list(g)
                for c in epoly.list():
                    if c:
                        out = [u + c * w for u, w in zip(out, pw)]
                    pw = mul(pw, y)
                todo.append(out)
            ok = True
            break
        if not ok:
            raise RuntimeError("could not split a corner of dimension %d at %s (not certified)" % (len(sub), s))
    tot = [sum(g[k] for g in done) for k in range(n)]
    assert tot == one
    for g in done:
        assert mul(g, g) == g
        for h in done:
            if h is not g:
                assert not any(mul(g, h))
    return done, mul


# -------------------------------------------------------------------- main
def main(path, mode="one", do_block=False):
    t0 = time.time()
    br = LD.load_brane(path)
    ctx, env, gmap, ideal, P = br["ctx"], br["env"], br["g"], br["ideal"], br["P"]
    A = Alg(ctx, P, mode)
    log("parameters:", mode, dict((nm, str(v)) for nm, v, d in zip(A.names, A.val, A.isdot) if not d))
    verts = [(k, U) for k in sorted(env) for U in env[k].vertices()]
    st = {v: env[v[0]].state(v[1]) for v in verts}
    h = {(k, U): len(ideal[k]) + len(U) for (k, U) in verts}
    comps = []
    for k in sorted(env):
        for U in env[k].vertices():
            for U2, x in env[k].d(U).items():
                comps.append(((k, U), (k, U2), x, "env"))
    for (k, m), G in gmap.items():
        for U, row in G.items():
            for U2, x in row.items():
                comps.append(((k, U), (m, U2), x, "glue%d" % (len(ideal[k]) - len(ideal[m]))))
    log("vertices %d, components %d (env %d)" % (len(verts), len(comps), sum(1 for c in comps if c[3] == "env")))
    assert all(h[a] - h[b] == 1 for a, b, _, _ in comps), "a component does not lower h by 1"
    # q-degrees (own), propagation
    cdeg = []
    for a, b, x, _ in comps:
        ds = A.qdegs(x)
        assert len(ds) == 1, ("inhomogeneous component", ds)
        cdeg.append(ds.pop())
    adj = defaultdict(list)
    for (a, b, x, _), d in zip(comps, cdeg):
        adj[a].append((b, -d))
        adj[b].append((a, d))
    Dq = {verts[0]: 0}
    dq = deque([verts[0]])
    while dq:
        a = dq.popleft()
        for b, dd in adj[a]:
            if b not in Dq:
                Dq[b] = Dq[a] + dd
                dq.append(b)
    assert len(Dq) == len(verts)
    bad = sum(1 for (a, b, x, _), d in zip(comps, cdeg) if Dq[a] - Dq[b] != d)
    lin = Counter(Dq[v] - h[v] for v in verts)
    log("component q-degrees %s; inconsistent %d; Delta_q - h: %s" % (dict(Counter(cdeg)), bad, dict(lin)))
    # normalise Delta so that Delta - h = 0 if constant
    if len(lin) == 1:
        c0 = list(lin)[0]
        Dq = {v: Dq[v] - c0 for v in verts}
    states = sorted(set(st.values()), key=repr)
    log("distinct states %d [%.0fs]" % (len(states), time.time() - t0))
    rnd = random.Random(17)
    # ---- idempotents and types
    idem, mulE = {}, {}
    types = []            # (state, g, phi)

    def phi_of(s, g):
        elems, _ = A.basis(s, s, 0)
        n = len(elems)
        mul = mulE[s]
        piv = next(k for k in range(n) if g[k])
        phi = []
        for i in range(n):
            z = mul(mul(g, [QQ(1) if k == i else QQ(0) for k in range(n)]), g)
            lam = z[piv] / g[piv]
            assert [lam * c for c in g] == z, "(g A g)_0 is not QQ g"
            phi.append(lam)
        return phi

    pmemo = {}

    def pairing(T, s, rho, middle=None):
        if middle is None:
            key = (T, s, rho)
            if key not in pmemo:
                pmemo[key] = pairing_(T, s, rho)
            return pmemo[key]
        return pairing_(T, s, rho, middle)

    def pairing_(T, s, rho, middle=None):
        """matrix phi_T(x [middle] y), x in (e_sT A e_s)_rho, y in (e_s A e_sT)_{-rho}; middle = idempotent vector of E_0(s)"""
        sT, gT, phi = types[T]
        X = A.basis(sT, s, rho)[0]
        Y = A.basis(s, sT, -rho)[0]
        if not X or not Y:
            return None, X, Y
        if middle is not None:
            gm = A.elem(middle, s, s, 0)
            X2 = [x * gm for x in X]
        else:
            X2 = X
        M = [[sum(a * b for a, b in zip(phi, A.vec(x * y, sT, sT, 0))) for y in Y] for x in X2]
        return matrix(QQ, M), X, Y

    def rho_range(sT, s):
        return range(A.dmin(sT, s), -A.dmin(s, sT) + 1)

    summ_of_state = {}
    for s in states:
        done, mul = split_idempotents(A, s, rnd)
        idem[s], mulE[s] = done, mul
        found = []
        for g in done:
            hit = None
            for T in range(len(types)):
                for rho in rho_range(types[T][0], s):
                    M, X, Y = pairing(T, s, rho, middle=g)
                    if M is not None and M.rank() > 0:
                        assert M.rank() == 1
                        hit = (T, rho)
                        break
                if hit:
                    break
            if hit is None:
                types.append((s, g, phi_of(s, g)))
                hit = (len(types) - 1, 0)
            found.append(hit)
        summ_of_state[s] = found
    log("primitive idempotents per state: %s; types: %d [%.0fs]" % (
        dict(Counter(len(v) for v in idem.values())), len(types), time.time() - t0))
    # ---- multiplicities per vertex by pairing ranks (no per-vertex idempotents)
    mult_v = {}          # v -> {(T, a): (m, rowsel, colsel, X, Y)}
    tot = 0
    for v in verts:
        s = st[v]
        out = {}
        for T in range(len(types)):
            for rho in rho_range(types[T][0], s):
                M, X, Y = pairing(T, s, rho)
                if M is None:
                    continue
                r = M.rank()
                if r:
                    rows = list(M.pivot_rows())
                    cols = list(M.pivots())
                    out[(T, Dq[v] + rho)] = (r, rows, cols, X, Y, rho)
        msum = sum(x[0] for x in out.values())
        assert msum == len(idem[s]), ("completeness", v, msum, len(idem[s]))
        mult_v[v] = out
        tot += msum
    log("indecomposable summands in the brane (sum of pairing ranks): %d [%.0fs]" % (tot, time.time() - t0))
    kinds = Counter()
    for v in verts:
        pos = sorted(a - Dq[v] for (T, a), x in mult_v[v].items() for _ in range(x[0]))
        kinds[tuple(pos)] += 1
    log("vertices by summand offsets a - Delta(v): %s" % dict(kinds))
    # ---- top complex ranks
    byTa = defaultdict(lambda: defaultdict(list))
    for v in verts:
        for (T, a), x in mult_v[v].items():
            byTa[(T, a)][h[v]].append(v)
    comp_at = defaultdict(list)
    for a_, b_, x, kind in comps:
        comp_at[a_].append((b_, x))
    result = defaultdict(Counter)
    cancelled = 0
    nontriv_blocks = 0
    for (T, a), byh in byTa.items():
        sT = types[T][0]
        phi = types[T][2]
        rk = {}
        for hh in byh:
            src = byh[hh]
            tgt = set(byh.get(hh - 1, []))
            if not tgt:
                continue
            ridx, cidx = {}, {}
            for v in src:
                for i in mult_v[v][(T, a)][1]:
                    ridx[(v, i)] = len(ridx)
            for w in sorted(tgt, key=repr):
                for j in mult_v[w][(T, a)][2]:
                    cidx[(w, j)] = len(cidx)
            M = matrix(QQ, len(ridx), len(cidx))
            for v in src:
                _, rows, _, X, _, rho = mult_v[v][(T, a)]
                for (w, x) in comp_at[v]:
                    if w not in tgt:
                        continue
                    _, _, cols, _, Yw, rhow = mult_v[w][(T, a)]
                    for i in rows:
                        xd = X[i] * x
                        if xd.is_zero():
                            continue
                        for j in cols:
                            z = xd * Yw[j]
                            if z.is_zero():
                                continue
                            M[ridx[(v, i)], cidx[(w, j)]] += sum(p * c for p, c in zip(phi, A.vec(z, sT, sT, 0)))
            rk[hh] = M.rank()
        for hh, vs in byh.items():
            m0 = sum(mult_v[v][(T, a)][0] for v in vs)
            mm = m0 - rk.get(hh, 0) - rk.get(hh + 1, 0)
            assert mm >= 0
            if mm:
                result[(T, a)][hh] = mm
            cancelled += m0 - mm
        if any(rk.values()):
            nontriv_blocks += 1
    tot_min = sum(sum(c.values()) for c in result.values())
    log("minimal resolution: %d summands; cancelled %d; (type, position) blocks with cancellation %d [%.0fs]" % (
        tot_min, cancelled, nontriv_blocks, time.time() - t0))
    offs = defaultdict(Counter)
    for (T, a), c in result.items():
        for hh, mm in c.items():
            offs[T][a - hh] += mm
    nonlin = {T: dict(c) for T, c in offs.items() if len(c) > 1}
    log("types in the minimal resolution: %d; types with more than one offset a-h: %d %s" % (len(offs), len(nonlin), nonlin))
    shift = {T: min(c) for T, c in offs.items()}
    log("offsets: %s" % dict(Counter(shift.values())))
    noff = Counter()
    offv = 0
    for v in verts:
        here = Counter()
        for (T, a), x in mult_v[v].items():
            if T in shift:
                here[a - shift[T] - h[v]] += x[0]
            else:
                here["unused type"] += x[0]
        noff.update(here)
        offv += any(k != 0 for k in here)
    log("normalised offsets a - s_T - h of all summands of the brane: %s; vertices with an off-diagonal summand: %d" % (
        dict(sorted(noff.items(), key=str)), offv))
    byh_tot = Counter()
    extp = {}
    for T in offs:
        c = Counter()
        for (TT, a), cc in result.items():
            if TT == T:
                for hh, mm in cc.items():
                    c[hh] += mm
                    byh_tot[hh] += mm
        extp[T] = c
    log("terms of the minimal resolution by h: %s" % [byh_tot[i] for i in range(max(byh_tot) + 1)])
    cover = [T for T, c in extp.items() if c[0]]
    log("cover type(s): %s, state %s; Ext^*(L, L) = %s" % (cover, [types[T][0] for T in cover], dict(sorted(extp[cover[0]].items()))))

    def poly(c):
        return " + ".join(("%d t^%d" % (m, e)) for e, m in sorted(c.items()))
    log("Ext polynomials (multiset): %s" % dict(Counter(poly(c) for c in extp.values())))
    # ---- positivity and B_1 in the normalised grading, complete degree range
    tl = sorted(offs)

    def hom_dim(T1, T2, m):
        s1, g1, _ = types[T1]
        s2, g2, _ = types[T2]
        X = A.basis(s1, s2, m)[0]
        if not X:
            return 0
        e1 = A.elem(g1, s1, s1, 0)
        e2 = A.elem(g2, s2, s2, 0)
        rows = [A.vec(e1 * x * e2, s1, s2, m) for x in X]
        return matrix(QQ, rows).rank()
    viol, B1 = [], Counter()
    for T1 in tl:
        for T2 in tl:
            off = shift[T1] - shift[T2]
            lo = A.dmin(types[T1][0], types[T2][0]) - off
            for mn in range(lo, 1):
                dm = hom_dim(T1, T2, mn + off)
                want = 1 if (T1 == T2 and mn == 0) else 0
                if dm != want:
                    viol.append((T1, T2, mn, dm))
            B1[hom_dim(T1, T2, 1 + off)] += 1
    log("positivity (complete range of degrees <= 0): %s %s" % (not viol, viol[:5]))
    log("dim B_1(T, T') distribution over ordered pairs: %s" % dict(B1))
    if "--extra" in sys.argv:
        # (1) where the cancellations are: kinds of the vertices in the blocks (T, a) with cancellation
        def vkind(v):
            pos = sorted(a_ - Dq[v] for (T_, a_), x_ in mult_v[v].items() for _ in range(x_[0]))
            return {(0,): "single", (0, 0): "serre", (-1, 1): "shifted"}.get(tuple(pos), str(pos))
        ksum = Counter()
        for (T, a), byh in byTa.items():
            before = {hh: sum(mult_v[v][(T, a)][0] for v in vs) for hh, vs in byh.items()}
            after = dict(result.get((T, a), {}))
            if before == after:
                continue
            kinds_in = Counter()
            for hh, vs in byh.items():
                for v in vs:
                    kinds_in[vkind(v)] += mult_v[v][(T, a)][0]
            canc = sum(before.values()) - sum(after.values())
            ksum[(tuple(sorted(kinds_in.items())), canc)] += 1
        log("blocks with cancellation, by (summands per vertex kind, number cancelled): %s" % dict(ksum))
        tot_shift = sum(1 for v in verts if vkind(v) == "shifted") * 2
        surv_shift = 0
        for (T, a), c in result.items():
            for hh, mm in c.items():
                # survivors at a shifted vertex would sit at a - h = +-1 (offsets are all 0 here, so none survive)
                if a - hh != shift[T]:
                    surv_shift += mm
        log("summands at shifted (adjacent-twin) vertices: %d; off-diagonal survivors: %d" % (tot_shift, surv_shift))
        # (2) B generated in degree 1 in degree 2 (normalised)
        arrows = {}
        for T1 in tl:
            for T2 in tl:
                off = shift[T1] - shift[T2]
                s1, g1, _ = types[T1]
                s2, g2, _ = types[T2]
                X = A.basis(s1, s2, 1 + off)[0]
                if not X:
                    continue
                e1, e2 = A.elem(g1, s1, s1, 0), A.elem(g2, s2, s2, 0)
                for x in X:
                    y = e1 * x * e2
                    if any(A.vec(y, s1, s2, 1 + off)):      # evaluated at the parameters (not the polynomial lift)
                        arrows[(T1, T2)] = y
                        break
        gen_bad = 0
        nrel = 0
        npaths = 0
        for T1 in tl:
            for T3 in tl:
                off = shift[T1] - shift[T3]
                full = hom_dim(T1, T3, 2 + off)
                prods = [arrows[(T1, T2)] * arrows[(T2, T3)] for T2 in tl if (T1, T2) in arrows and (T2, T3) in arrows]
                npaths += len(prods)
                s1, s3 = types[T1][0], types[T3][0]
                rk = matrix(QQ, [A.vec(p, s1, s3, 2 + off) for p in prods]).rank() if prods else 0
                nrel += len(prods) - rk
                if rk != full:
                    gen_bad += 1
        log("arrows %d; length-2 paths %d; quadratic relations %d; pairs (T, T'') where B_2 is not spanned by products of "
            "arrows: %d" % (len(arrows), npaths, nrel, gen_bad))
        # (3) the exchange terms of the tree formula: restrictions to summands
        rho_of = {}
        for s in states:
            for g, (T, rho) in zip(idem[s], summ_of_state[s]):
                rho_of[(s, id(g))] = (T, rho)
        ex = Counter()
        nex = 0
        for (a_, b_, x, kind) in comps:
            if kind != "env":
                continue
            has_r = any(any(e for e, nm in zip(exp, A.names) if nm.startswith("r_")) for _, c in x for exp in c.dict())
            if not has_r:
                continue
            nex += 1
            sv, sw = st[a_], st[b_]
            pat = []
            for g in idem[sv]:
                Tg, rg = rho_of[(sv, id(g))]
                eg = A.elem(g, sv, sv, 0)
                for g2 in idem[sw]:
                    Tg2, rg2 = rho_of[(sw, id(g2))]
                    eg2 = A.elem(g2, sw, sw, 0)
                    if any(A.vec(eg * x * eg2, sv, sw, Dq[a_] - Dq[b_])):
                        pat.append(((Dq[a_] + rg) - (Dq[b_] + rg2) + shift.get(Tg2, 0) - shift.get(Tg, 0), vkind(a_), vkind(b_)))
            ex[tuple(sorted(pat))] += 1
        log("exchange components (envelope terms with an r): %d; restriction patterns (type-degree, source kind, target kind): %s" % (nex, dict(ex)))
    out = dict(types=[repr(types[T][0]) for T in range(len(types))], shift={str(T): shift[T] for T in shift},
               ext={str(T): dict(extp[T]) for T in extp}, summands=tot, minimal=tot_min,
               vertex_kinds={str(k): v for k, v in kinds.items()})
    if do_block:
        block(A, types, idem, mulE, states, pairing, rho_range, split_idempotents, rnd, t0, tl)
    return out


def block(A, types, idem, mulE, states, pairing, rho_range, split, rnd, t0, used):
    s0 = states[0]
    nodes = list(s0)
    reds = [x for x in nodes if repr(x)[0] == "W"]
    allst = set()
    for perm in set(itertools.permutations(nodes)):
        if [x for x in perm if repr(x)[0] == "W"] != reds:
            continue
        allst.add(A.K.state(perm))
    log("block: %d states" % len(allst))
    nsum = 0
    ntypes0 = len(types)
    for s in sorted(allst, key=repr):
        done, mul = split(A, s, rnd)
        mulE[s] = mul
        for g in done:
            nsum += 1
            hit = False
            for T in range(len(types)):
                for rho in rho_range(types[T][0], s):
                    M, X, Y = pairing(T, s, rho, middle=g)
                    if M is not None and M.rank() > 0:
                        hit = True
                        break
                if hit:
                    break
            if not hit:
                elems, _ = A.basis(s, s, 0)
                n = len(elems)
                piv = next(k for k in range(n) if g[k])
                phi = []
                for i in range(n):
                    z = mul(mul(g, [QQ(1) if k == i else QQ(0) for k in range(n)]), g)
                    phi.append(z[piv] / g[piv])
                types.append((s, g, phi))
    log("block: summands %d; types %d (of which %d occur in the brane, %d in the minimal resolution) [%.0fs]" % (
        nsum, len(types), ntypes0, len(used), time.time() - t0))


if __name__ == "__main__":
    path = sys.argv[1]
    mode = sys.argv[sys.argv.index("--params") + 1] if "--params" in sys.argv else "one"
    res = main(path, mode, "--block" in sys.argv)
    if "--json" in sys.argv:
        json.dump(res, open(sys.argv[sys.argv.index("--json") + 1], "w"), indent=1)
