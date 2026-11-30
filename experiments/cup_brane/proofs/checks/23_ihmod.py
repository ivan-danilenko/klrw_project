"""
23, round 4 (task 2) -- the geometric quiver representation on (+)_T IH(K_T) for sl_n omega_2 (Gr(2,n)) and D_n omega_1
(Q^{2n-2}), with SINGULAR K_T allowed, compared with B^! e_L from KLRW (23_koszulrep.py dumps).

Definitions (fixed before any comparison with KLRW; nothing below is fitted to KLRW data):
  * X = Gr(2,n) (torus T = (C^*)^n / diagonal, realised as t_n = 0) or Q^{2n-2} (T = (C^*)^n, weight of e_{+-j} = +-t_j);
    Z = H_T(X), acting on everything through the generators z (type A: c_1, c_2 of the tautological bundle, localised
    t_a + t_b, t_a t_b at the fixed point ab; type D: the hyperplane class (localised +-t_j at e_{+-j}) and the class of
    the maximal isotropic P^{n-1} = P<e_1..e_n> (localised prod_{k != j}(-t_k - t_j) at e_j, 0 at e_{-j})).
  * IH_T(K) as a graded Z-module: H_T(Y~) of an explicit T-equivariant resolution Y~ -> K with isolated fixed points
    (GKM description: tuples of polynomials at the fixed points, congruent along the T-curves), free over S = H_T(pt);
      - type A, K = K(L, pi): Y~ = {(V, l_1..l_m) : l_j in P(C^{B_j}), V in Gr(2, l_1 + .. + l_m)} (23 Lemma 3.3);
      - type D, K = K(F, H, pi): Y~ = P_{base}(C^H + sum_B E_B), with, for a block of size 2, base_B = one ruling P^1 of the
        quadric Q_B = P^1 x P^1 and E_B the tautological rank-2 isotropic bundle (a SMALL resolution of the cone over Q_B),
        for a block of size >= 3, base_B = Q_B and E_B = O(-1) (the blow-up of the vertex);
    when Y~ -> K is small (type A: no block of size >= 3 that can vanish; type D: no block of size >= 3 together with
    another factor) IH_T(K) = H_T(Y~); otherwise IH_T(K) = the indecomposable Z-direct summand of H_T(Y~) that contains
    the unit class (decomposition theorem: the other summands are IC sheaves of smaller strata), found by splitting the
    algebra End^0_Z(H_T(Y~)) into primitive idempotents.  Checked: graded rank = IP(K) of 23 Lemmas 3.3 / 4.2.
  * The arrow map for an ordered pair (K, K') with odd codim K' - codim K: a generator of the degree-
    delta = (codim K - codim K' + 1)/2 part of Hom_Z(IH_T(K), IH_T(K')) (raises h = codim + 2 deg by one), REQUIRED to be
    one-dimensional (it is reported if not); its reduction mod S_+ is the map IH(K) -> IH(K').  (Equivariant Ext between
    pure IC sheaves maps to Hom_Z of their hypercohomologies; the generator is unique up to a scalar, which the
    comparison allows anyway.)
  Linear algebra mod p (default the KLRW prime 2147483629).

Z-linearity is imposed for z_1 only (default; it generates Z (x) Frac(S) because its values at the fixed points are pairwise
different linear forms), or for both generators with --allz (control, same results on sl_4 omega_2).

Comparison (as in 23_quivrep.py): KLRW representation N^* from the dump; types matched to model components by fixed set
and Ext polynomial; path basis from the cyclic generator; multiplicative system for one scalar per arrow; controls.

    sage -python 23_ihmod.py A 4 23_data/koszulrep_A3_w2.json [--check-round3] [--pairs arrows|inclusions|all]
    sage -python 23_ihmod.py D 4 23_data/koszulrep_D4_w1.json
    sage -python 23_ihmod.py A 5 23_data/koszulrep_A4_w2.json
"""
import os
import sys
import json
import time
import random
import itertools
import importlib
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sage.all import GF, PolynomialRing, matrix, vector, prod  # noqa: E402

T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


P_DEFAULT = 8388287      # safe prime < 2^23: LinBox dense linear algebra, and discrete logs mod 2 and q = (p-1)/2


class Ctx:
    def __init__(self, nvars, p):
        self.p = p
        self.F = GF(p)
        self.R = PolynomialRing(self.F, ["t%d" % (i + 1) for i in range(nvars)])
        self.t = self.R.gens()
        self.nv = nvars
        self._mons = {}
        self._sub = {}

    def mons(self, d):
        if d < 0:
            return []
        if d not in self._mons:
            ms = [self.R(1)] if d == 0 else sorted(self.R.monomials_of_degree(d), reverse=True)
            self._mons[d] = (ms, {m: i for i, m in enumerate(ms)}, {tuple(m.exponents()[0]): i for i, m in enumerate(ms)},
                             [tuple(m.exponents()[0]) for m in ms])
        return self._mons[d][0]

    def eidx(self, d):
        self.mons(d)
        return self._mons[d][2]

    def exps(self, d):
        self.mons(d)
        return self._mons[d][3]

    def midx(self, d):
        self.mons(d)
        return self._mons[d][1]

    def coeffs(self, f, d):
        """coefficient vector of a homogeneous polynomial f of degree d"""
        ms = self.mons(d)
        idx = self.eidx(d)
        v = [self.F(0)] * len(ms)
        if f == 0:
            return v
        for e, c in f.dict().items():
            v[idx[tuple(e)]] += c
        return v

    def subst(self, w, d):
        """linear map S_d -> S_d|_{w = 0}: list over the monomials of degree d of {image exponent: coeff}
        (t_u eliminated, u = the largest index occurring in w; powers of the substituted form precomputed as dicts)"""
        key = (w, d)
        if key in self._sub:
            return self._sub[key]
        lin = {}
        for e, c in w.dict().items():
            i = [k for k, x in enumerate(e) if x][0]
            lin[i] = c
        u = max(lin)
        rep = {}
        for i, c in lin.items():
            if i != u:
                ee = [0] * self.nv
                ee[i] = 1
                rep[tuple(ee)] = -c / lin[u]
        pw = [{tuple([0] * self.nv): self.F(1)}]
        for k in range(d):
            nxt = defaultdict(lambda: self.F(0))
            for e1, c1 in pw[-1].items():
                for e2, c2 in rep.items():
                    nxt[tuple(a + b for a, b in zip(e1, e2))] += c1 * c2
            pw.append({e: c for e, c in nxt.items() if c})
        out = []
        for ex in self.exps(d):
            k = ex[u]
            base = list(ex)
            base[u] = 0
            out.append({tuple(a + b for a, b in zip(e2, base)): c2 for e2, c2 in pw[k].items()})
        self._sub[key] = out
        return out


# ------------------------------------------------------------------------------------------------ GKM varieties
class GKM:
    """smooth projective T-variety with isolated fixed points: pts (labels), edges[pt] = list of (weight, pt2),
    proj[pt] = fixed point of X"""

    def __init__(self, ctx, name, edges, proj):
        self.ctx, self.name, self.edges, self.proj = ctx, name, edges, proj
        self.pts = sorted(edges, key=str)
        self.pid = {q: i for i, q in enumerate(self.pts)}
        self.dim = len(edges[self.pts[0]])
        for q in self.pts:
            assert len(edges[q]) == self.dim, (name, q)
            ws = [w for (w, _) in edges[q]]
            for a, b in itertools.combinations(ws, 2):
                # pairwise linear independence (GKM)
                M = matrix(ctx.F, [ctx.coeffs(a, 1), ctx.coeffs(b, 1)])
                assert M.rank() == 2, ("not GKM", name, q, a, b)
            for (w, q2) in edges[q]:
                assert any(q3 == q and (w2 == w or w2 == -w) for (w2, q3) in edges[q2]), ("edge not symmetric", name, q, q2)

    def HT(self, d):
        """basis of (H_T)_d as list of vectors (list over points of polynomials)"""
        c = self.ctx
        ms = c.mons(d)
        nm = len(ms)
        npt = len(self.pts)
        rows = []
        seen = set()
        for q in self.pts:
            for (w, q2) in self.edges[q]:
                k = (min(self.pid[q], self.pid[q2]), max(self.pid[q], self.pid[q2]))
                if k in seen:
                    continue
                seen.add(k)
                sub = c.subst(w, d)
                eqs = defaultdict(dict)
                for j, img in enumerate(sub):
                    for e, cc in img.items():
                        eqs[e][self.pid[q] * nm + j] = eqs[e].get(self.pid[q] * nm + j, 0) + cc
                        eqs[e][self.pid[q2] * nm + j] = eqs[e].get(self.pid[q2] * nm + j, 0) - cc
                rows.extend(eqs.values())
        Mt = matrix(c.F, len(rows), npt * nm, {(r, j): v for r, rr in enumerate(rows) for j, v in rr.items() if v},
                    sparse=False)
        ker = Mt.right_kernel_matrix().rows() if rows else matrix.identity(c.F, npt * nm).rows()
        out = []
        for kv in ker:
            out.append([sum(kv[i * nm + j] * ms[j] for j in range(nm) if kv[i * nm + j]) for i in range(npt)])
        return out


def flat(ctx, vec_, d):
    out = []
    for f in vec_:
        out.extend(ctx.coeffs(f, d))
    return out


class Module:
    """graded free S-module with a Z-action: gens degrees deg[k]; C[z][j][k] = coefficient (polynomial) of g_j in z*g_k.
    Optionally the GKM vectors of the generators (vec[k])."""

    def __init__(self, ctx, name, deg, C, vec=None, pts=None, proj=None):
        self.ctx, self.name, self.deg, self.C, self.vec, self.pts, self.proj = ctx, name, deg, C, vec, pts, proj

    def betti(self):
        c = Counter(self.deg)
        return [c[i] for i in range(max(self.deg) + 1)]


def module_from_gkm(Y, zfun, zdeg):
    """H_T(Y) with generators (graded Nakayama) and the matrices of the z's"""
    c = Y.ctx
    gens = []          # (degree, vector)
    for d in range(Y.dim + 1):
        full = Y.HT(d)
        nm = len(c.mons(d))
        ent = {}
        r = 0
        for (dg, v) in gens:
            gd = vdicts(v)
            for mexp in c.exps(d - dg):
                for j, x in shifted_col(c, gd, mexp, d).items():
                    ent[(r, j)] = x
                r += 1
        nsub = r
        for v in full:
            for j, x in shifted_col(c, vdicts(v), tuple([0] * c.nv), d).items():
                ent[(r, j)] = x
            r += 1
        allr = matrix(c.F, r, len(Y.pts) * nm, ent)
        Sm = [None] * nsub
        piv = allr.transpose().pivots()          # greedy maximal independent set of rows, in order
        for i in piv:
            if i >= len(Sm):
                gens.append((d, full[i - len(Sm)]))
        assert len(piv) == len(full), (Y.name, d, len(piv), len(full))
    assert len(gens) == len(Y.pts), ("not equivariantly formal?", Y.name, len(gens), len(Y.pts))
    deg = [g[0] for g in gens]
    vecs = [g[1] for g in gens]
    C = {}
    for zi, zf in enumerate(zfun):
        zv = [zf(Y.proj[q]) for q in Y.pts]
        C[zi] = express_all(c, deg, vecs, [[zv[i] * vecs[k][i] for i in range(len(Y.pts))] for k in range(len(deg))],
                            [deg[k] + zdeg[zi] for k in range(len(deg))])
    return Module(c, Y.name, deg, C, vecs, Y.pts, Y.proj)


_BM = {}


def vdicts(vec_):
    return [({tuple(e): cc for e, cc in f.dict().items()} if f != 0 else {}) for f in vec_]


def shifted_col(c, gd, mexp, e):
    """sparse coordinates of mono * g (g given by per-point exponent dicts) in degree e"""
    idx = c.eidx(e)
    nm = len(idx)
    out = {}
    for i, dct in enumerate(gd):
        for ex, cc in dct.items():
            out[i * nm + idx[tuple(a + b for a, b in zip(ex, mexp))]] = cc
    return out


def express_all(c, deg, vecs, targets, tdeg):
    """express each target vector (degree tdeg[i]) in the basis {mono * g_l}: returns matrix C[j][i] (polynomials)"""
    n = len(deg)
    npt = len(vecs[0]) if vecs else 0
    gds = [vdicts(v) for v in vecs]
    out = [[c.R(0)] * len(targets) for _ in range(n)]
    bydeg = defaultdict(list)
    for i, e in enumerate(tdeg):
        bydeg[e].append(i)
    for e, idxs in bydeg.items():
        nm = len(c.mons(e))
        ent, lab = {}, []
        for l in range(n):
            if e - deg[l] < 0:
                continue
            ms = c.mons(e - deg[l])
            for mono, mexp in zip(ms, c.exps(e - deg[l])):
                col = len(lab)
                for r, v in shifted_col(c, gds[l], mexp, e).items():
                    ent[(r, col)] = v
                lab.append((l, mono))
        if not lab:
            continue
        Bm = matrix(c.F, npt * nm, len(lab), ent)
        rent = {}
        for col, i in enumerate(idxs):
            for r, v in shifted_col(c, vdicts(targets[i]), tuple([0] * c.nv), e).items():
                rent[(r, col)] = v
        rhs = matrix(c.F, npt * nm, len(idxs), rent)
        X = None
        if Bm.nrows() > Bm.ncols():
            # random projection to a square system (fast); verified below, fallback to the rectangular solve
            from sage.all import random_matrix
            Rp = random_matrix(c.F, Bm.ncols(), Bm.nrows())
            try:
                X = (Rp * Bm).solve_right(Rp * rhs)
                if Bm * X != rhs:
                    X = None
            except ValueError:
                X = None
        if X is None:
            X = Bm.solve_right(rhs)
        assert Bm * X == rhs
        for col, i in enumerate(idxs):
            for r, (l, mono) in enumerate(lab):
                if X[r, col]:
                    out[l][i] += X[r, col] * mono
    return out


# ------------------------------------------------------------------------------------------------ Hom_Z
def pdict(f):
    return f.dict() if f != 0 else {}


def hom(M, N, delta, zdeg, want_basis=True):
    """basis of Hom_Z^delta(M, N): list of matrices F (dict (l,k) -> polynomial), F_{lk} of degree deg_M[k] + delta - deg_N[l];
    condition C_N^z F = F C_M^z for every z"""
    c = M.ctx
    unk = []
    uid = {}
    for l in range(len(N.deg)):
        for k in range(len(M.deg)):
            e = M.deg[k] + delta - N.deg[l]
            for mono in c.mons(e):
                uid[(l, k, mono)] = len(unk)
                unk.append((l, k, mono))
    if not unk:
        return []
    CM = {z: [[pdict(x) for x in row] for row in M.C[z]] for z in M.C}
    CN = {z: [[pdict(x) for x in row] for row in N.C[z]] for z in N.C}
    rows = defaultdict(lambda: defaultdict(int))
    for z in M.C:
        for (l2, k2, mono), u in uid.items():
            me = mono.exponents()[0]
            # (C_N F)_{l k2}: sum_m C_N[l][m] F[m][k2]  with m = l2
            for l in range(len(N.deg)):
                for e, cc in CN[z][l][l2].items():
                    ee = tuple(a + b for a, b in zip(e, me))
                    rows[(z, l, k2, ee)][u] += cc
            # -(F C_M)_{l2 k}: sum_j F[l2][j] C_M[j][k] with j = k2
            for k in range(len(M.deg)):
                for e, cc in CM[z][k2][k].items():
                    ee = tuple(a + b for a, b in zip(e, me))
                    rows[(z, l2, k, ee)][u] -= cc
    rr = [r for r in rows.values() if any(v % c.p for v in r.values())]
    ent = {(i, u): v for i, r in enumerate(rr) for u, v in r.items() if v % c.p}
    Mt = matrix(c.F, len(rr), len(unk), ent)            # dense (LinBox)
    if Mt.nrows() > Mt.ncols() + 40:
        # same kernel as a random row-projection with enough rows (checked: the kernel found annihilates Mt)
        from sage.all import random_matrix
        Rp = random_matrix(c.F, Mt.ncols() + 40, Mt.nrows())
        K0 = (Rp * Mt).right_kernel_matrix()
        if K0.nrows() and (Mt * K0.transpose()) != 0:
            K0 = Mt.right_kernel_matrix()
    else:
        K0 = Mt.right_kernel_matrix()
    ker = K0.rows()
    out = []
    for kv in ker:
        Fm = defaultdict(lambda: c.R(0))
        for u, x in enumerate(kv):
            if x:
                l, k, mono = unk[u]
                Fm[(l, k)] += x * mono
        out.append(dict(Fm))
    return out


def tomat(c, Fm, nl, nk):
    return matrix(c.R, nl, nk, lambda l, k: Fm.get((l, k), c.R(0)))


def reduce0(M, N, Fm, delta):
    """the non-equivariant map: blocks by source degree d: matrix (rows N gens of degree d+delta, cols M gens of degree d)"""
    out = {}
    for d in sorted(set(M.deg)):
        ks = [k for k in range(len(M.deg)) if M.deg[k] == d]
        ls = [l for l in range(len(N.deg)) if N.deg[l] == d + delta]
        if not ks or not ls:
            continue
        out[d] = matrix(M.ctx.F, len(ls), len(ks), lambda i, j: Fm.get((ls[i], ks[j]), M.ctx.R(0)).constant_coefficient())
    return out


# ------------------------------------------------------------------------------------------------ IH summand
def ih_summand(M, zdeg, rnd, unit_index=0):
    """the indecomposable direct summand of M containing the generator unit_index (degree 0): primitive idempotent of
    End^0_Z(M) by iterated splitting (random elements, minimal polynomial, CRT)"""
    c = M.ctx
    E = hom(M, M, 0, zdeg)
    n = len(M.deg)
    basis = [tomat(c, Fm, n, n) for Fm in E]
    dimE = len(basis)
    # coordinates of an element of End^0 in the basis
    flatb = matrix(c.F, [flat_mat(c, B, M.deg, M.deg) for B in basis]).transpose()

    def coords(Mm):
        return flatb.solve_right(vector(c.F, flat_mat(c, Mm, M.deg, M.deg)))
    PR = PolynomialRing(c.F, "X")
    I = matrix.identity(c.R, n)
    e = I
    for it in range(30):
        # corner e End e: basis e B e
        cor = [e * B * e for B in basis]
        cm = matrix(c.F, [flat_mat(c, B, M.deg, M.deg) for B in cor])
        rk = cm.rank()
        if rk == 1:
            break
        split = False
        for att in range(10):
            y = sum((c.F(rnd.randrange(1, c.p)) * B for B in cor), 0 * I)
            # minimal polynomial of y in the algebra (unit e)
            pw = [e]
            vecs = [vector(c.F, flat_mat(c, e, M.deg, M.deg))]
            while True:
                nxt = pw[-1] * y
                v = vector(c.F, flat_mat(c, nxt, M.deg, M.deg))
                A_ = matrix(c.F, vecs).transpose()
                try:
                    sol = A_.solve_right(v)
                    if A_ * sol == v:
                        break
                except ValueError:
                    pass
                pw.append(nxt)
                vecs.append(v)
            mp = PR.gen() ** len(vecs) - sum(sol[i] * PR.gen() ** i for i in range(len(vecs)))
            fac = list(mp.factor())
            if len(fac) == 1:
                continue
            parts = [f ** m for f, m in fac]
            idems = []
            for pp in parts:
                rest = mp // pp
                g_, a_, b_ = pp.xgcd(rest)
                ep = (b_ * rest / g_.constant_coefficient()) % mp
                Em = sum((ep[i] * pw[i] for i in range(ep.degree() + 1)), 0 * I)
                idems.append(Em)
            # keep the idempotent containing the unit generator
            keep = [Em for Em in idems if Em[unit_index, unit_index].constant_coefficient() != 0]
            assert len(keep) == 1
            e = keep[0]
            assert e * e == e
            split = True
            break
        if not split:
            break
    return e


def flat_mat(c, Mm, dl, dk):
    out = []
    for l in range(Mm.nrows()):
        for k in range(Mm.ncols()):
            out.extend(c.coeffs(Mm[l, k], dk[k] - dl[l]) if dk[k] - dl[l] >= 0 else [])
    return out


def image_module(M, e, zdeg, name):
    """the direct summand e(M) as a Module: generators e(g_k) for k with independent constant columns"""
    c = M.ctx
    n = len(M.deg)
    E0 = matrix(c.F, n, n, lambda l, k: e[l, k].constant_coefficient() if M.deg[l] == M.deg[k] else 0)
    ks = []
    # choose columns of E0 spanning its image
    cur = matrix(c.F, 0, n)
    for k in range(n):
        trial = cur.stack(E0.column(k).row()) if cur.nrows() else E0.column(k).row()
        if trial.rank() > cur.nrows():
            cur = trial
            ks.append(k)
    deg = [M.deg[k] for k in ks]
    vecs = []
    for k in ks:
        col = e.column(k)          # coordinates in the g's
        vecs.append([sum(col[l] * M.vec[l][i] for l in range(n)) for i in range(len(M.pts))])
    C = {}
    for zi in M.C:
        tg = []
        for j, k in enumerate(ks):
            # z * b_j as GKM vector: z(proj(q)) * b_j(q)
            tg.append([M._z[zi](M.proj[q]) * vecs[j][i] for i, q in enumerate(M.pts)])
        C[zi] = express_all(c, deg, vecs, tg, [deg[j] + zdeg[zi] for j in range(len(ks))])
    return Module(c, name, deg, C, vecs, M.pts, M.proj)


# ------------------------------------------------------------------------------------------------ the two families
def setup_A(n, p):
    ctx = Ctx(n - 1, p)
    t = list(ctx.t) + [ctx.R(0)]       # t_n = 0

    def tw(i):
        return t[i - 1]

    def z1(x):
        a, b = int(x[0]), int(x[1])
        return tw(a) + tw(b)

    def z2(x):
        a, b = int(x[0]), int(x[1])
        return tw(a) * tw(b)
    return ctx, tw, [z1, z2], [1, 2]


def resolution_A(ctx, tw, blocks, name):
    """Y~ for K(L, pi): blocks = list of tuples of 1-based indices"""
    m = len(blocks)
    edges = {}
    proj = {}
    for choice in itertools.product(*blocks):
        for (j1, j2) in itertools.combinations(range(m), 2):
            q = (choice, (j1, j2))
            ed = []
            for j in range(m):
                for k in blocks[j]:
                    if k == choice[j]:
                        continue
                    ch2 = list(choice)
                    ch2[j] = k
                    ed.append((tw(k) - tw(choice[j]), (tuple(ch2), (j1, j2))))
            for l in range(m):
                if l in (j1, j2):
                    continue
                for jj in (j1, j2):
                    other = j2 if jj == j1 else j1
                    pair = tuple(sorted((l, other)))
                    ed.append((tw(choice[l]) - tw(choice[jj]), (choice, pair)))
            edges[q] = ed
            a, b = sorted((choice[j1], choice[j2]))
            proj[q] = "%d%d" % (a, b)
    return GKM(ctx, name, edges, proj)


def setup_D(n, p):
    ctx = Ctx(n, p)

    def chi(x):
        s = 1 if x[0] == "+" else -1
        return s * ctx.t[int(x[1:]) - 1]

    def z1(x):
        return chi(x)

    def z3(x):
        if x[0] == "-":
            return ctx.R(0)
        j = int(x[1:])
        return prod([-ctx.t[k - 1] - ctx.t[j - 1] for k in range(1, n + 1) if k != j])
    return ctx, chi, [z1, z3], [1, n - 1]


def resolution_D(ctx, chi, F, H, blocks, name):
    """Y~ for K(F, H, pi): H = list of (j, sign); blocks = list of tuples"""
    def lab(j, s):
        return ("+" if s > 0 else "-") + str(j)
    # base factors
    factors = []
    for B in blocks:
        if len(B) == 2:
            a, b = B
            pts = ["+", "-"]
            ed = {"+": [(chi(lab(a, 1)) + chi(lab(b, 1)), "-")], "-": [(chi(lab(a, 1)) + chi(lab(b, 1)), "+")]}
            lines = {"+": [lab(a, 1), lab(b, 1)], "-": [lab(a, -1), lab(b, -1)]}
            match = {("+", "-"): {lab(a, 1): lab(b, -1), lab(b, 1): lab(a, -1)},
                     ("-", "+"): {lab(b, -1): lab(a, 1), lab(a, -1): lab(b, 1)}}
        else:
            pts = [lab(j, s) for j in B for s in (1, -1)]
            ed = {}
            for x in pts:
                ed[x] = [(chi(y) - chi(x), y) for y in pts if y[1:] != x[1:]]
            lines = {x: [x] for x in pts}
            match = {(x, y): {x: y} for x in pts for y in pts if y[1:] != x[1:]}
        factors.append((pts, ed, lines, match))
    hl = [lab(j, s) for (j, s) in H]
    edges, proj = {}, {}
    for bp in itertools.product(*[f[0] for f in factors]):
        allines = list(hl)
        for f, x in zip(factors, bp):
            allines.extend(f[2][x])
        for ell in allines:
            q = (bp, ell)
            ed = []
            for ell2 in allines:
                if ell2 != ell:
                    ed.append((chi(ell2) - chi(ell), (bp, ell2)))
            for i, (f, x) in enumerate(zip(factors, bp)):
                for (w, y) in f[1][x]:
                    bp2 = list(bp)
                    bp2[i] = y
                    ell2 = f[3][(x, y)].get(ell, ell) if ell in f[2][x] else ell
                    ed.append((w, (tuple(bp2), ell2)))
            edges[q] = ed
            proj[q] = ell
    return GKM(ctx, name, edges, proj)


# ------------------------------------------------------------------------------------------------ components
def components_A(n):
    R2 = importlib.import_module("23_rank2")
    out = []
    for t in R2.model(n):
        blocks = [tuple(i + 1 for i in b) for b in t["blocks"]]
        fixed = sorted("%d%d" % tuple(sorted((a, b))) for B1, B2 in itertools.combinations(blocks, 2) for a in B1 for b in B2)
        nm = "K[" + "|".join("".join(str(i) for i in b) for b in blocks) + "]"
        small = not (len(blocks) >= 3 and any(len(b) >= 3 for b in blocks))
        out.append(dict(name=nm, blocks=blocks, codim=t["codim"], dim=t["dimK"], ip=t["ip"], fixed=fixed, small=small))
    return out


def components_D(n):
    MD = importlib.import_module("23_modelD")
    out = []
    for t in MD.model(n):
        H = [(j, s) for (j, s) in t["H"]]
        blocks = [tuple(b) for b in t["blocks"]]
        nm = "K[F%s|H%s|%s]" % ("".join(map(str, t["F"])), "".join(("+" if s > 0 else "-") + str(j) for j, s in H),
                                 "|".join("".join(map(str, b)) for b in blocks))
        nfac = len(blocks) + (1 if H else 0)
        small = not (any(len(b) >= 3 for b in blocks) and nfac >= 2)
        out.append(dict(name=nm, F=t["F"], H=H, blocks=blocks, codim=t["codim"], dim=t["dimK"], ip=t["ip"],
                        fixed=t["fixed"], small=small))
    return out


# ------------------------------------------------------------------------------------------------ lambda and relations
def solve_mult_dlog(eqs, alist, F):
    """the multiplicative system lambda_a lambda_p / lambda_q = r over GF(p)^*, p = 2q + 1 a safe prime: discrete logarithms
    to a generator g, then the linear system E x = log r modulo 2 and modulo q (fields), CRT.  Solvable in GF(p)^* (a
    sufficient condition for the isomorphism; over the algebraic closure the criterion would be weaker).  Returns
    (ok, message, lambda or None)."""
    from sage.all import GF as GF_, crt
    p = F.order()
    q = (p - 1) // 2
    assert 2 * q + 1 == p
    g = F.multiplicative_generator()
    aidx = {x: i for i, x in enumerate(alist)}
    rows, ys = [], []
    zero_bad = 0
    for (pth, aa, qq, r) in eqs:
        v = defaultdict(int)
        for b in pth:
            v[aidx[b]] += 1
        v[aidx[aa]] += 1
        for b in qq:
            v[aidx[b]] -= 1
        v = {k: c for k, c in v.items() if c}
        if v:
            rows.append(v)
            ys.append(int(F(r).log(g)))
        elif F(r) != 1:
            zero_bad += 1
    if zero_bad:
        return False, "%d equations with zero exponent and r != 1" % zero_bad, None
    sols = {}
    ranks = {}
    for m in (2, q):
        Fm = GF_(m)
        E = matrix(Fm, len(rows), len(alist), {(i, k): c for i, v in enumerate(rows) for k, c in v.items()})
        Y = vector(Fm, ys)
        rk = E.rank()
        ranks[m] = rk
        if E.augment(Y.column()).rank() != rk:
            return False, "inconsistent modulo %d (rank %d)" % (m, rk), None
        sols[m] = E.solve_right(Y)
    lam = {}
    for i, x in enumerate(alist):
        e = crt([int(sols[2][i]), int(sols[q][i])], [2, q])
        lam[x] = g ** e
    bad = 0
    for (pth, aa, qq, r) in eqs:
        val = lam[aa]
        for b in pth:
            val *= lam[b]
        for b in qq:
            val /= lam[b]
        if val != F(r):
            bad += 1
    return bad == 0, "%d equations, rank mod 2 %d, mod q %d (arrows %d; kernel %d); all equations verified: %s" % (
        len(rows), ranks[2], ranks[q], len(alist), len(alist) - ranks[q], bad == 0), (lam if bad == 0 else None)


def solve_lambda(eqs, alist, F):
    """lambda with lambda_a lambda_p / lambda_q = r for all equations (p, a, q, r), by Smith normal form; None if a needed
    root does not exist in F"""
    from sage.all import ZZ
    aidx = {x: i for i, x in enumerate(alist)}
    rows, rhs = [], []
    for (pth, aa, q, r) in eqs:
        v = [0] * len(alist)
        for b in pth:
            v[aidx[b]] += 1
        v[aidx[aa]] += 1
        for b in q:
            v[aidx[b]] -= 1
        if any(v):
            rows.append(v)
            rhs.append(F(r))
    E = matrix(ZZ, rows)
    Dm, U, V = E.smith_form()
    rk = E.rank()
    w = []
    for i in range(U.nrows()):
        val = F(1)
        for e in range(U.ncols()):
            if U[i, e]:
                val *= rhs[e] ** int(U[i, e])
        w.append(val)
    if any(w[i] != 1 for i in range(rk, len(w))):
        return None
    z = []
    for i in range(len(alist)):
        if i < rk:
            d = int(Dm[i, i])
            if d == 1:
                z.append(w[i])
            else:
                try:
                    z.append(w[i].nth_root(d))
                except ValueError:
                    return None
        else:
            z.append(F(1))
    lam = {}
    for b, x in enumerate(alist):
        val = F(1)
        for i in range(len(alist)):
            if V[b, i]:
                val *= z[i] ** int(V[b, i])
        lam[x] = val
    for (pth, aa, q, r) in eqs:
        val = lam[aa]
        for b in pth:
            val *= lam[b]
        for b in q:
            val /= lam[b]
        assert val == r
    return lam


def relation_test(D, tmap, cn, mods, homgen, lam, ctx, rnd):
    """Task 3: the quadratic relations R^perp of B^! (from the KLRW relations R of B) against the relations among the
    Yoneda composites of the geometric arrows in Ext^2 = Hom_Z^{h=2} (mod S_1 id on the diagonal)"""
    F = ctx.F
    tot = Counter()
    bad = []
    for key, paths in D["paths"].items():
        T1, T3 = [int(x) for x in key.split(",")]
        P = [tuple(x) for x in paths]
        pid = {pp: i for i, pp in enumerate(P)}
        Rrows = []
        for r in D["R"].get(key, []):
            v = [F(0)] * len(P)
            for term in r:
                v[pid[tuple(term[:6])]] += F(term[6])
            Rrows.append(v)
        Rm = matrix(F, Rrows) if Rrows else matrix(F, 0, len(P))
        Rperp = Rm.right_kernel()                  # functionals xi with xi(R) = 0  (standard pairing)
        # geometric composites: path (l1, l2) = letters (T1,T2),(T2,T3): rep arrows T2->T1 and T3->T2
        s3, s1 = tmap[T3], tmap[T1]
        n1, n3 = len(mods[s1].deg), len(mods[s3].deg)
        cols = []
        for pp in P:
            T2 = pp[1]
            s2 = tmap[T2]
            A_ = tomat(ctx, homgen[(s2, s1)], n1, len(mods[s2].deg))
            B_ = tomat(ctx, homgen[(s3, s2)], len(mods[s2].deg), n3)
            Cm = lam[(s2, s1)] * lam[(s3, s2)] * (A_ * B_)
            cols.append(flat_comp(ctx, Cm))
        extra = []
        if T1 == T3:
            for ti in ctx.t:
                extra.append(flat_comp(ctx, ti * matrix.identity(ctx.R, n1)))
        keys = sorted(set(k for c in cols + extra for k in c))
        kid = {k: i for i, k in enumerate(keys)}
        Mt = matrix(F, len(keys), len(cols) + len(extra), sparse=True)
        for j, c in enumerate(cols + extra):
            for k, v in c.items():
                Mt[kid[k], j] = v
        ker = Mt.right_kernel().basis()
        RG = matrix(F, [list(v[:len(P)]) for v in ker]).row_space() if ker else matrix(F, 0, len(P)).row_space()
        eq = (RG == Rperp)
        tot["pairs"] += 1
        tot["equal"] += 1 if eq else 0
        tot["dimRperp"] += Rperp.dimension()
        tot["dimRG"] += RG.dimension()
        tot["Rperp in RG"] += 1 if Rperp.is_subspace(RG) else 0
        if not eq:
            bad.append((s1, s3, Rperp.dimension(), RG.dimension()))
    log("RELATIONS (task 3): %d pairs (T1, T3) with paths of length 2; R^perp(KLRW, B^!) = geometric relations (with lambda): "
        "%d; R^perp contained in the geometric relations: %d; total dims R^perp %d, geometric %d" % (
            tot["pairs"], tot["equal"], tot["Rperp in RG"], tot["dimRperp"], tot["dimRG"]))
    if bad:
        log("   differing pairs (target, source, dim R^perp, dim geometric): %s" % bad[:10])
    return tot


def flat_comp(ctx, Mm):
    """sparse flattening of a polynomial matrix: dict (row, col, exponent) -> coefficient"""
    out = {}
    for l in range(Mm.nrows()):
        for k in range(Mm.ncols()):
            f = Mm[l, k]
            if f != 0:
                for e, c in f.dict().items():
                    out[(l, k, tuple(e))] = c
    return out


# ------------------------------------------------------------------------------------------------ main
def main():
    a = sys.argv[1:]
    typ, n, dump = a[0], int(a[1]), a[2]
    p = int(a[a.index("--p") + 1]) if "--p" in a else P_DEFAULT
    pairs_mode = a[a.index("--pairs") + 1] if "--pairs" in a else "arrows"
    out_json = a[a.index("--out") + 1] if "--out" in a else None
    rnd = random.Random(7)
    D = json.load(open(dump))
    assert int(D["p"]) == p
    if typ == "A":
        ctx, tw, zf, zdeg = setup_A(n, p)
        comps = components_A(n)
    else:
        ctx, chi, zf, zdeg = setup_D(n, p)
        comps = components_D(n)
    if "--allz" not in a:
        # Z-linearity is tested against z_1 only: z_1 takes pairwise different values (linear forms) at the fixed points of
        # X, so it generates Z (x) Frac(S) = prod_x Frac(S) e_x by interpolation, and an S-linear map between free (hence
        # torsion-free) modules commuting with z_1 commutes with all of Z.  (--allz: also the second generator; control.)
        zf, zdeg = zf[:1], zdeg[:1]
    log("%s %d: %d model components (%d with a non-small resolution); p = %d" % (
        typ, n, len(comps), sum(1 for c in comps if not c["small"]), p))
    # match KLRW types
    byk = defaultdict(list)
    for c in comps:
        byk[(tuple(c["fixed"]), c["codim"], tuple(c["ip"]))].append(c["name"])
    tmap = {}
    for T, info in D["types"].items():
        key = (tuple(sorted(info["fixed"])), info["ext"][0], tuple(info["ext"][1]))
        cand = byk.get(key, [])
        assert len(cand) == 1, (T, key, cand)
        tmap[int(T)] = cand[0]
    assert len(set(tmap.values())) == len(comps) == len(tmap)
    log("KLRW types matched to components (fixed set + Ext polynomial): %d / %d" % (len(tmap), len(comps)))
    cn = {c["name"]: c for c in comps}
    # modules
    mods = {}
    t1 = time.time()
    for c in comps:
        if typ == "A":
            Y = resolution_A(ctx, tw, c["blocks"], c["name"])
        else:
            Y = resolution_D(ctx, chi, c["F"], c["H"], c["blocks"], c["name"])
        Mo = module_from_gkm(Y, zf, zdeg)
        Mo._z = zf
        if not c["small"]:
            e = ih_summand(Mo, zdeg, rnd)
            Mo2 = image_module(Mo, e, zdeg, c["name"])
            log("   %s: H_T(Y~) Betti %s -> IH summand Betti %s" % (c["name"], Mo.betti(), Mo2.betti()))
            Mo = Mo2
        ip = c["ip"]
        assert Mo.betti() == ip, (c["name"], Mo.betti(), ip)
        mods[c["name"]] = Mo
        if len(mods) % 20 == 0:
            log("   %d / %d modules [%.0fs]" % (len(mods), len(comps), time.time() - t1))
    log("IH_T(K) modules built for all %d components; graded ranks = IP(K) for all [%.0fs]" % (len(comps), time.time() - t1))
    # arrows of KLRW (unordered pairs)
    kpairs = set()
    for (T1, T2, i) in D["letters"]:
        kpairs.add((tmap[T2], tmap[T1]))      # representation arrow T2 -> T1
    log("KLRW: %d representation arrows (%d unordered pairs)" % (len(kpairs), len(set(frozenset(x) for x in kpairs))))
    # which ordered pairs to test
    todo = set(kpairs)
    if pairs_mode in ("inclusions", "all"):
        for c1 in comps:
            for c2 in comps:
                if c1 is c2 or (c2["codim"] - c1["codim"]) % 2 == 0:
                    continue
                if pairs_mode == "all" or set(c1["fixed"]) <= set(c2["fixed"]) or set(c2["fixed"]) <= set(c1["fixed"]):
                    todo.add((c1["name"], c2["name"]))
    homdim = {}
    homgen = {}
    gmaps = {}
    t1 = time.time()
    for i, (s, tg) in enumerate(sorted(todo)):
        delta = (cn[s]["codim"] - cn[tg]["codim"] + 1) // 2
        B = hom(mods[s], mods[tg], delta, zdeg)
        homdim[(s, tg)] = len(B)
        if len(B) == 1:
            homgen[(s, tg)] = B[0]
            for d, Mm in reduce0(mods[s], mods[tg], B[0], delta).items():
                h = cn[s]["codim"] + 2 * d
                gmaps[(s, tg, h)] = Mm
        if (i + 1) % 100 == 0:
            log("   %d / %d pairs [%.0fs]" % (i + 1, len(todo), time.time() - t1))
    cnt = Counter((x in kpairs, v) for x, v in homdim.items())
    log("dim Hom^1_Z over the tested ordered pairs: KLRW arrows %s; other pairs %s" % (
        dict((v, k) for (ink, v), k in cnt.items() if ink), dict((v, k) for (ink, v), k in cnt.items() if not ink)))
    bad = [x for x in kpairs if homdim[x] != 1]
    extra = [x for x, v in homdim.items() if x not in kpairs and v != 0]
    log("   arrows with dim != 1: %d %s; non-arrow pairs with dim != 0: %d %s" % (len(bad), bad[:6], len(extra), extra[:6]))
    # geometric representation and comparison
    QV = importlib.import_module("23_quivrep")
    if "--check-round3" in a:
        # compare with the explicit maps of round 3 (restriction / Gysin / mu-maps through small resolutions, exact over Q)
        comps3, arrows3 = QV.build_geometry()
        spaces3, maps3 = QV.geometric_rep(comps3, arrows3)
        name3 = {}
        for c in comps:
            m3 = [k for k, v in comps3.items() if v["fixed"] == set(c["fixed"])]
            assert len(m3) == 1
            name3[c["name"]] = m3[0]
        prop, nonprop, zero = 0, 0, 0
        for (s, tg) in kpairs:
            ratios = set()
            okp = True
            for (s_, t_, h), Mm in gmaps.items():
                if (s_, t_) != (s, tg):
                    continue
                M3 = maps3.get((name3[s], name3[tg], h))
                if M3 is None:
                    okp = False
                    continue
                M3 = M3.change_ring(ctx.F)
                # the bases differ (generators chosen independently): compare ranks and, after change of basis, the
                # scalar -- use the invariant: Mm = c * P_t M3 P_s^{-1} with P from the two bases of IH; here only the
                # rank-1 blocks (1x1) are compared directly
                if Mm.nrows() == 1 and Mm.ncols() == 1:
                    if M3[0, 0] == 0 or Mm[0, 0] == 0:
                        okp = okp and (M3[0, 0] == 0) == (Mm[0, 0] == 0)
                    else:
                        ratios.add(Mm[0, 0] / M3[0, 0])
            if okp and len(ratios) <= 1:
                prop += 1
            else:
                nonprop += 1
        log("round-3 check (1x1 blocks only; generators of each IH chosen independently, so only 1x1 blocks are "
            "basis-free up to the vertex scalings): arrows with one ratio over all 1x1 degree blocks: %d, otherwise %d" % (
                prop, nonprop))
        maps3r = {(inv3[s], inv3[t], h): Mm.change_ring(ctx.F) for (s, t, h), Mm in maps3.items()
                  for inv3 in [{v: k for k, v in name3.items()}]}
        dims3 = {(nm, h): k for (n3, h), k in spaces3.items() for nm in [k2 for k2, v in name3.items() if v == n3]}
        dims3[([c["name"] for c in comps if c["codim"] == 0][0], 0)] = 1
        cover3 = [c["name"] for c in comps if c["codim"] == 0][0]
        alist3 = sorted(set((s, t) for (s, t, h) in list(maps3r) + list(gmaps)), key=str)
        ng, bG, eqs3, mm3 = QV.path_basis_compare(dims3, maps3r, gmaps, ctx.F, cover3, 9, log)
        ok3, msg3, _ = QV.solve_mult(eqs3, alist3, ctx.F, log)
        log("round-3 maps vs the Hom^1_Z generators, as representations: generated %s, basis %s, zero-pattern mismatches %d, "
            "%s -> ISOMORPHIC UP TO RESCALING: %s" % (not ng, not bG, mm3, msg3, ok3 and not ng and not bG and mm3 == 0))
    F = ctx.F
    spaces = {}
    for nm, Mo in mods.items():
        for d, k in enumerate(Mo.betti()):
            if k:
                spaces[(nm, cn[nm]["codim"] + 2 * d)] = k
    cover = [c["name"] for c in comps if c["codim"] == 0][0]
    N = {}
    for h, byT in D["K"].items():
        for T0, sols in byT.items():
            N[(tmap[int(T0)], int(h))] = sols
    N[(cover, 0)] = [None]
    dimsK = {k: len(v) for k, v in N.items()}
    okd = all(dimsK.get(k, 0) == v for k, v in spaces.items()) and all(spaces.get(k, 0) == v for k, v in dimsK.items())
    log("graded dimensions: KLRW Koszul spaces = dim IH(K_T) shifted, for all (T, h): %s" % okd)
    mapsK = {}
    for (n0, h), sols in N.items():
        if h == 0:
            continue
        for r, v in enumerate(sols):
            for (T0_, T1, li, i, cc) in v:
                n1 = tmap[T1]
                key = (n1, n0, h - 1)
                if key not in mapsK:
                    mapsK[key] = matrix(F, dimsK[(n0, h)], dimsK[(n1, h - 1)])
                mapsK[key][r, i] += cc
    kset = set(k for k, Mm in mapsK.items() if Mm != 0)
    gset = set(k for k, Mm in gmaps.items() if Mm != 0)
    log("non-zero (arrow, degree) blocks: KLRW %d, geometry %d, common %d" % (len(kset), len(gset), len(kset & gset)))
    rkeq = sum(1 for k in kset | gset if (mapsK[k].rank() if k in mapsK else 0) == (gmaps[k].rank() if k in gmaps else 0))
    log("   blocks with equal rank: %d of %d" % (rkeq, len(kset | gset)))
    alist = sorted(set((s, t) for (s, t, h) in list(mapsK) + list(gmaps)), key=str)
    hmax = max(h for (_, h) in spaces) + 1

    def compare(mG, tag):
        notgen, badG, eqs, mism = QV.path_basis_compare(dimsK, mapsK, mG, F, cover, hmax, log)
        ok, msg, lam_ = solve_mult_dlog(eqs, alist, F)
        compare.lam = lam_
        res = ok and not notgen and not badG and mism == 0
        log("%s: generated by the cover vector: %s; path basis a basis in R^G: %s; zero-pattern mismatches %d; %d equations; "
            "%s -> ISOMORPHIC UP TO RESCALING: %s" % (tag, not notgen, not badG, mism, len(eqs), msg, res))
        if notgen:
            log("   not generated at %s" % notgen[:5])
        if badG:
            log("   path basis dependent in R^G at %s" % badG[:5])
        compare.eqs = eqs
        return res
    iso = compare(gmaps, "geometry vs KLRW")
    eqs_main = compare.eqs
    # controls
    lam = {ar: F(rnd.randrange(1, p)) for ar in alist}
    gauge = {}
    for k, dm in dimsK.items():
        while True:
            Mg = matrix(F, dm, dm, lambda i, j: F(rnd.randrange(p)))
            if Mg.is_invertible():
                break
        gauge[k] = Mg
    mK2 = {(s, t, h): lam[(s, t)] * gauge[(t, h + 1)] * Mm * gauge[(s, h)].inverse() for (s, t, h), Mm in mapsK.items()}
    compare(mK2, "positive control (KLRW with random arrow scalars and gauge, as 'geometry')")
    keys = sorted([k for k in gmaps if gmaps[k] != 0 and any(k2[:2] == k[:2] and k2 != k and gmaps[k2] != 0 for k2 in gmaps)],
                  key=str)
    det = 0
    for kk in keys[:: max(1, len(keys) // 8)][:8]:
        mG3 = dict(gmaps)
        mG3[kk] = F(3) * gmaps[kk]
        det += 0 if compare(mG3, "negative control (geometry, block %s times 3 in one degree only)" % (kk,)) else 1
    log("negative controls detected: %d of %d" % (det, min(8, len(keys[:: max(1, len(keys) // 8)]))))
    lamv = None
    if iso:
        compare(gmaps, "geometry vs KLRW (again, to recover lambda)")
        lamv = compare.lam
        log("arrow scalars lambda in GF(p)^* (discrete logs, CRT mod 2 and q): %s; trivial rescalings: %d types" % (
            "ok" if lamv else "FAILED", len(comps)))
    if lamv and "R" in D:
        relation_test(D, tmap, cn, mods, homgen, lamv, ctx, rnd)
        log("negative control for the relations: all lambda = 1 (no rescaling)")
        relation_test(D, tmap, cn, mods, homgen, {k: F(1) for k in lamv}, ctx, rnd)
        k0 = sorted(lamv)[len(lamv) // 3]
        log("negative control for the relations: lambda of the arrow %s times 3" % (k0,))
        relation_test(D, tmap, cn, mods, homgen, {k: (3 * v if k == k0 else v) for k, v in lamv.items()}, ctx, rnd)
    if out_json:
        json.dump(dict(case="%s%d" % (typ, n), p=p, homdim={"%s->%s" % k: v for k, v in homdim.items()},
                       tmap={str(k): v for k, v in tmap.items()},
                       betti={nm: Mo.betti() for nm, Mo in mods.items()},
                       maps={"%s->%s@%d" % k: [[int(x) for x in row] for row in Mm.rows()] for k, Mm in gmaps.items()}),
                  open(out_json, "w"))
        log("written %s" % out_json)


if __name__ == "__main__":
    main()
