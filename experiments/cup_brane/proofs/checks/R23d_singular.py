"""
R23d (referee of 23, round 4, sections 16.2 / 16.4) -- independent models of IH_T(K) for the SINGULAR components with a
non-small resolution in 23_ihmod.py, compared with 23_ihmod's "unit summand of H_T(Y~)"; and an own Hom_Z solver.

    sage -python R23d_singular.py A 5 [--p P]     # sl_5 omega_2: the 10 K[B|i|j], |B| = 3 (Schubert varieties {V : V cap E != 0})
    sage -python R23d_singular.py D 4 [--p P]     # D_4 omega_1: the 8 cones over Q^4 (Schubert divisors of Q^6)

Own models (no code of 23_ihmod used for them):
  * type A: K = {V in Gr(2,n) : V cap E != 0}, E = <e_i, e_j> (i, j the two singletons).  SMALL resolution
    Y' = {(l, V) : l in P(E), l in V}  (fibre P^1 over V = E, of dimension 1 < codim(pt in K)/2 = 2), a P^{n-2}-bundle over
    P^1 -- a different resolution from 23's.  IH_T(K) = H_T(Y'), computed as a GKM module with my own code.
  * type D: K = cone with vertex v over Q^4 (smooth outside v; v is contracted by a cocharacter of T).  Braden-MacPherson
    canonical sheaf with v at the bottom: stalks S off v, B^v = projective cover of the image M_v of the GKM sections of
    the upper graph (the moment graph of Q^4) in (+)_{edges v-x} S/alpha_{vx};  IH_T(K) = Gamma(B) = Gamma_up x_{M_v} B^v.
    No resolution at all.
Both are graded free S-modules with the action of z_1 (type A: c_1 = t_a + t_b at ab, t_n = 0; type D: the hyperplane
class, +-t_j at e_{+-j}) -- the same Z-generator as 23_ihmod (which shows z_1 suffices).

Tests:
  1. graded rank of my module = IP(K) (23 Lemmas 3.3 / 4.2); for D: generators of B^v (local IH at the vertex);
  2. isomorphism my module ~ 23's unit summand as graded Z-modules: a random element of Hom^0_{z_1}(mine, theirs)
     (own solver) has an invertible reduction mod S_+ (and the same for the opposite direction);
  3. own Hom solver: dim Hom^delta_{z_1}(M, N) for every ordered inclusion pair with odd codimension difference that
     involves a singular K (my module for the singular one, 23's modules for the partners), against 23_ihmod.hom and
     against the KLRW arrows of the stored dump (23_data/koszulrep_*_p8388287.json).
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
from sage.all import GF, PolynomialRing, matrix, vector, random_matrix  # noqa: E402

T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


class Poly:
    """graded polynomial ring S = GF(p)[t_1..t_m] with monomial bases per degree"""

    def __init__(self, R):
        self.R, self.F = R, R.base_ring()
        self.t = R.gens()
        self._m = {}
        self._res = {}

    def mons(self, d):
        if d < 0:
            return []
        if d not in self._m:
            self._m[d] = [self.R(1)] if d == 0 else sorted(self.R.monomials_of_degree(d), reverse=True)
        return self._m[d]

    def vec(self, f, d):
        ms = self.mons(d)
        idx = {m: i for i, m in enumerate(ms)}
        v = [self.F(0)] * len(ms)
        for c, m in zip(f.coefficients(), f.monomials()) if f != 0 else []:
            v[idx[m]] += c
        return v

    def restrict(self, alpha, d):
        """matrix of S_d -> S_d / (alpha) ~ polynomials with t_u eliminated (u: last variable occurring in alpha)"""
        key = (alpha, d)
        if key not in self._res:
            coeffs = [alpha.monomial_coefficient(x) for x in self.t]
            u = max(i for i, c in enumerate(coeffs) if c)
            sub = {self.t[u]: -sum(coeffs[i] * self.t[i] for i in range(len(self.t)) if i != u) / coeffs[u]}
            imgs = [m.subs(sub) for m in self.mons(d)]
            ms = sorted(set(mm for f in imgs if f != 0 for mm in f.monomials()), reverse=True)
            idx = {m: i for i, m in enumerate(ms)}
            M = matrix(self.F, len(ms), len(imgs))
            for j, f in enumerate(imgs):
                if f != 0:
                    for c, mm in zip(f.coefficients(), f.monomials()):
                        M[idx[mm], j] += c
            self._res[key] = M
        return self._res[key]


class FreeMod:
    """graded free S-module given by generators of degrees deg and the z_1-matrix C (C[j][k] = coeff of g_j in z g_k)"""

    def __init__(self, P, deg, C, name):
        self.P, self.deg, self.C, self.name = P, deg, C, name

    def betti(self):
        c = Counter(self.deg)
        return [c[i] for i in range(max(self.deg) + 1)]


# ------------------------------------------------------------------------------------- GKM modules (own code)
def gkm_module(P, pts, edges, zval, name, maxdeg):
    """H_T of a smooth projective GKM variety with fixed points pts and T-curves edges = [(x, y, weight)]; zval[x] = the
    value of z_1 at the image of x.  Returns FreeMod (generators as GKM vectors)."""
    npt = len(pts)
    pid = {x: i for i, x in enumerate(pts)}

    def space(d):
        nm = len(P.mons(d))
        rows = []
        for (x, y, w) in edges:
            Rm = P.restrict(w, d)
            for r in range(Rm.nrows()):
                row = [P.F(0)] * (npt * nm)
                for j in range(nm):
                    c = Rm[r, j]
                    if c:
                        row[pid[x] * nm + j] += c
                        row[pid[y] * nm + j] -= c
                rows.append(row)
        if not rows:
            return [list(r) for r in matrix.identity(P.F, npt * nm).rows()]
        return [list(r) for r in matrix(P.F, rows).right_kernel_matrix().rows()]

    def to_polys(v, d):
        nm = len(P.mons(d))
        return [sum((v[i * nm + j] * P.mons(d)[j] for j in range(nm) if v[i * nm + j]), P.R(0)) for i in range(npt)]

    def coords(polys, d):
        out = []
        for f in polys:
            out.extend(P.vec(f, d))
        return out
    gens = []
    for d in range(maxdeg + 1):
        if len(gens) == npt:
            break
        full = space(d)
        sub = [coords([mono * f for f in g], d) for (e, g) in gens for mono in P.mons(d - e)]
        cur = matrix(P.F, sub) if sub else matrix(P.F, 0, npt * len(P.mons(d)))
        rk = cur.rank()
        for v in full:
            t = cur.stack(matrix(P.F, [v]))
            if t.rank() > rk:
                cur, rk = t, rk + 1
                gens.append((d, to_polys(v, d)))
        assert rk == len(full), (name, d)
    assert len(gens) == npt, ("not equivariantly formal", name, len(gens), npt)
    deg = [e for e, _ in gens]
    # z_1 action
    C = [[P.R(0)] * len(gens) for _ in gens]
    for k, (e, g) in enumerate(gens):
        tgt = coords([zval[x] * g[i] for i, x in enumerate(pts)], e + 1)
        cols, lab = [], []
        for l, (e2, g2) in enumerate(gens):
            for mono in P.mons(e + 1 - e2):
                cols.append(coords([mono * f for f in g2], e + 1))
                lab.append((l, mono))
        X = matrix(P.F, cols).transpose().solve_right(vector(P.F, tgt))
        for r, (l, mono) in enumerate(lab):
            if X[r]:
                C[l][k] += X[r] * mono
    return FreeMod(P, deg, C, name)


def main():
    a = sys.argv[1:]
    typ, n = a[0], int(a[1])
    p = int(a[a.index("--p") + 1]) if "--p" in a else 8388287
    IM = importlib.import_module("23_ihmod")
    rnd = random.Random(3)
    if typ == "A":
        ctx, tw, zf, zdeg = IM.setup_A(n, p)
        comps = IM.components_A(n)
    else:
        ctx, chi, zf, zdeg = IM.setup_D(n, p)
        comps = IM.components_D(n)
    zf, zdeg = zf[:1], zdeg[:1]
    P = Poly(ctx.R)
    log("%s %d, p = %d: %d components, %d with a non-small resolution in 23_ihmod" % (
        typ, n, p, len(comps), sum(1 for c in comps if not c["small"])))
    # 23's modules (all components; needed as partners)
    theirs = {}
    for c in comps:
        Y = IM.resolution_A(ctx, tw, c["blocks"], c["name"]) if typ == "A" else IM.resolution_D(ctx, chi, c["F"], c["H"], c["blocks"], c["name"])
        Mo = IM.module_from_gkm(Y, zf, zdeg)
        Mo._z = zf
        if not c["small"]:
            e = IM.ih_summand(Mo, zdeg, rnd)
            Mo = IM.image_module(Mo, e, zdeg, c["name"])
        theirs[c["name"]] = Mo
    log("23's modules built (23_ihmod code) [%.0fs]" % (time.time() - T0))
    mine = {}
    for c in comps:
        if c["small"]:
            continue
        if typ == "A":
            B = [b for b in c["blocks"] if len(b) == 3][0]
            sing = [b[0] for b in c["blocks"] if len(b) == 1]
            assert len(sing) == 2 and len(c["blocks"]) == 3
            i, j = sing
            pts, edges = [], []
            for aa in (i, j):
                for b in range(1, n + 1):
                    if b != aa:
                        pts.append((aa, b))
            for (aa, b) in pts:
                a2 = j if aa == i else i
                # l-direction: (aa, b) -> (a2, b) (b != a2) or (a2, aa) (b == a2), weight t_a2 - t_aa
                q = (a2, b) if b != a2 else (a2, aa)
                if (aa, b) < q:
                    edges.append(((aa, b), q, tw(a2) - tw(aa)))
                # V-direction: (aa, b) -> (aa, c), weight t_c - t_b
                for cc in range(1, n + 1):
                    if cc not in (aa, b) and b < cc:
                        edges.append(((aa, b), (aa, cc), tw(cc) - tw(b)))
            zval = {x: tw(x[0]) + tw(x[1]) for x in pts}
            Mm = gkm_module(P, pts, edges, zval, c["name"], n - 1)
        else:
            Mm = bm_cone_module(P, c, chi)
        mine[c["name"]] = Mm
        log("   %s: my module Betti %s, IP(K) %s, 23's unit summand Betti %s" % (
            c["name"], Mm.betti(), c["ip"], theirs[c["name"]].betti()))
    # ---------------------------------------------------------------- isomorphism tests
    ok_iso = 0
    for nm, Mm in mine.items():
        Th = theirs[nm]
        Tm = FreeMod(P, Th.deg, Th.C[0], nm)
        good = True
        for (X, Y) in ((Mm, Tm), (Tm, Mm)):
            Hb = hom_basis(P, X, Y, 0)
            if not Hb:
                good = False
                continue
            Fm = {}
            for Bm in Hb:
                c = P.F(rnd.randrange(1, p))
                for k, f in Bm.items():
                    Fm[k] = Fm.get(k, P.R(0)) + c * f
            # reduction mod S_+: block-diagonal by degree; invertible?
            if len(X.deg) != len(Y.deg):
                good = False
                continue
            M0 = matrix(P.F, len(Y.deg), len(X.deg), lambda l, k: Fm.get((l, k), P.R(0)).constant_coefficient()
                        if Y.deg[l] == X.deg[k] else 0)
            if not M0.is_invertible():
                good = False
        ok_iso += 1 if good else 0
        log("   %s: isomorphic to 23's unit summand (random degree-0 Z-maps both ways invertible mod S_+): %s" % (nm, good))
    log("ISOMORPHISM: %d of %d singular components" % (ok_iso, len(mine)))
    # negative control: my module of one singular K against 23's module of ANOTHER singular K (same Betti numbers)
    names = sorted(mine)
    negdet = 0
    for nm1, nm2 in list(zip(names, names[1:] + names[:1]))[:4]:
        Th = theirs[nm2]
        Tm = FreeMod(P, Th.deg, Th.C[0], nm2)
        Hb = hom_basis(P, mine[nm1], Tm, 0)
        inv = False
        if Hb and len(mine[nm1].deg) == len(Tm.deg):
            Fm = {}
            for Bm in Hb:
                c = P.F(rnd.randrange(1, p))
                for k, f in Bm.items():
                    Fm[k] = Fm.get(k, P.R(0)) + c * f
            M0 = matrix(P.F, len(Tm.deg), len(mine[nm1].deg), lambda l, k: Fm.get((l, k), P.R(0)).constant_coefficient()
                        if Tm.deg[l] == mine[nm1].deg[k] else 0)
            inv = M0.is_invertible()
        negdet += 0 if inv else 1
        log("   negative control: mine %s vs 23's %s: random degree-0 map invertible: %s" % (nm1, nm2, inv))
    log("negative controls detected: %d of 4" % negdet)
    # ---------------------------------------------------------------- Hom^1 dims with my solver
    dump = os.path.join(HERE, "23_data", "koszulrep_%s_p8388287.json" % ("A4_w2" if typ == "A" else "D4_w1"))
    D = json.load(open(dump))
    byk = defaultdict(list)
    for c in comps:
        byk[(tuple(c["fixed"]), c["codim"], tuple(c["ip"]))].append(c["name"])
    tmap = {int(T): byk[(tuple(sorted(info["fixed"])), info["ext"][0], tuple(info["ext"][1]))][0] for T, info in D["types"].items()}
    kpairs = set((tmap[T2], tmap[T1]) for (T1, T2, i) in D["letters"])
    cn = {c["name"]: c for c in comps}
    todo = []
    for s in mine:
        for c2 in comps:
            t = c2["name"]
            if t == s or (c2["codim"] - cn[s]["codim"]) % 2 == 0:
                continue
            if set(cn[s]["fixed"]) <= set(c2["fixed"]) or set(c2["fixed"]) <= set(cn[s]["fixed"]):
                todo.append((s, t))
                todo.append((t, s))
    todo = sorted(set(todo))
    agree23, agreeK, cnt = 0, 0, Counter()
    for (s, t) in todo:
        delta = (cn[s]["codim"] - cn[t]["codim"] + 1) // 2
        Ms = mine.get(s) or FreeMod(P, theirs[s].deg, theirs[s].C[0], s)
        Mt = mine.get(t) or FreeMod(P, theirs[t].deg, theirs[t].C[0], t)
        dm = len(hom_basis(P, Ms, Mt, delta))
        d23 = len(IM.hom(theirs[s], theirs[t], delta, zdeg))
        isarrow = (s, t) in kpairs
        cnt[(isarrow, dm)] += 1
        agree23 += 1 if dm == d23 else 0
        agreeK += 1 if dm == (1 if isarrow else 0) else 0
    log("HOM^1 (own solver, my modules for the singular K): %d ordered inclusion pairs with odd codim difference involving a "
        "singular K; (KLRW arrow?, dim): %s; equal to 23_ihmod.hom on 23's modules: %d; equal to the KLRW prediction "
        "(1 on arrows, 0 otherwise): %d" % (len(todo), dict(cnt), agree23, agreeK))
    log("done [%.0fs]" % (time.time() - T0))


def hom_basis(P, M, N, delta):
    """own solver: basis of {F : M -> N S-linear of degree delta, C_N F = F C_M}; F[(l, k)] polynomial of degree
    deg_M[k] + delta - deg_N[l]"""
    unk = []
    for l in range(len(N.deg)):
        for k in range(len(M.deg)):
            for mono in P.mons(M.deg[k] + delta - N.deg[l]):
                unk.append((l, k, mono))
    if not unk:
        return []
    rows = defaultdict(lambda: defaultdict(lambda: P.F(0)))
    for u, (l2, k2, mono) in enumerate(unk):
        # (C_N F)_{l, k2} += C_N[l][l2] * mono ; (F C_M)_{l2, k} += mono * C_M[k2][k]
        for l in range(len(N.deg)):
            f = N.C[l][l2]
            if f != 0:
                g = f * mono
                for c, m in zip(g.coefficients(), g.monomials()):
                    rows[(l, k2, m)][u] += c
        for k in range(len(M.deg)):
            f = M.C[k2][k]
            if f != 0:
                g = f * mono
                for c, m in zip(g.coefficients(), g.monomials()):
                    rows[(l2, k, m)][u] -= c
    rr = [r for r in rows.values() if any(r.values())]
    Mt = matrix(P.F, len(rr), len(unk), {(i, u): v for i, r in enumerate(rr) for u, v in r.items() if v})
    ker = Mt.right_kernel_matrix().rows()
    out = []
    for kv in ker:
        Fm = {}
        for u, x in enumerate(kv):
            if x:
                l, k, mono = unk[u]
                Fm[(l, k)] = Fm.get((l, k), P.R(0)) + x * mono
        out.append(Fm)
    return out


def bm_cone_module(P, c, chi):
    """D_n: the cone over the quadric Q_B (|B| = n-1) with vertex e_{sigma j}, (j, sigma) = the H-entry; BM canonical sheaf"""
    (j, sg), = c["H"]
    B = c["blocks"][0]
    v = ("+" if sg > 0 else "-") + str(j)
    U = [("+" if s > 0 else "-") + str(b) for b in B for s in (1, -1)]
    assert sorted(U + [v]) == sorted(c["fixed"])
    up_edges = [(x, y, chi(y) - chi(x)) for x, y in itertools.combinations(U, 2) if x[1:] != y[1:]]
    cone_w = {x: chi(x) - chi(v) for x in U}
    zval = {x: chi(x) for x in U + [v]}
    F = P.F
    nU = len(U)
    pid = {x: i for i, x in enumerate(U)}
    up = gkm_vectors(P, U, up_edges, c["name"] + "_up", 2 * len(B) - 2)
    dim = c["dim"]

    def up_space(d):
        """basis of (Gamma_up)_d as lists of polynomials (S-span of the free generators)"""
        out = []
        for (e, g) in up:
            for mono in P.mons(d - e):
                out.append([mono * f for f in g])
        return out

    def rv(polys, d):
        """r: Gamma_up -> (+)_x S/alpha_{vx}: coordinate vector in degree d"""
        out = []
        for x in U:
            Rm = P.restrict(cone_w[x], d)
            out.extend(list(Rm * vector(F, P.vec(polys[pid[x]], d))))
        return out
    # minimal generators of M_v = image of r
    bgen = []        # (deg, polys f_i in Gamma_up) with pi(b_i) = r(f_i)
    for d in range(dim + 1):
        imgs = [rv(f, d) for f in up_space(d)]
        if not imgs or not any(any(x) for x in imgs):
            continue
        sub = [rv([mono * ff for ff in f], d) for (e, f) in bgen for mono in P.mons(d - e)]
        cur = matrix(F, sub) if sub else matrix(F, 0, len(imgs[0]))
        rk = cur.rank()
        for f, im in zip(up_space(d), imgs):
            t = cur.stack(matrix(F, [im]))
            if t.rank() > rk:
                cur, rk = t, rk + 1
                bgen.append((d, f))
        if rk != matrix(F, imgs).rank():
            raise AssertionError("M_v not spanned")
    bdeg = [e for e, _ in bgen]

    # Gamma(B)_d = {(s_i in S_{d - bdeg_i}), f in Gamma_up,d : sum_i r(s_i f_i) = r(f)}; coordinates: s then f (point values)
    def elem_coords(s_list, fpolys, d):
        out = []
        for i, e in enumerate(bdeg):
            out.extend(P.vec(s_list[i], d - e) if d - e >= 0 else [])
        for x in U:
            out.extend(P.vec(fpolys[pid[x]], d))
        return out

    def gamma_space(d):
        unk = []
        for i, e in enumerate(bdeg):
            for mono in P.mons(d - e):
                unk.append(("s", i, mono))
        ups = up_space(d)
        for q, f in enumerate(ups):
            unk.append(("f", q, f))
        cols = []
        for u in unk:
            if u[0] == "s":
                _, i, mono = u
                cols.append(rv([mono * ff for ff in bgen[i][1]], d))
            else:
                cols.append([-x for x in rv(u[2], d)])
        if not cols:
            return []
        Mt = matrix(F, cols).transpose()
        ker = Mt.right_kernel_matrix().rows() if Mt.nrows() else matrix.identity(F, len(unk)).rows()
        out = []
        for kv in ker:
            s_list = [P.R(0)] * len(bdeg)
            fp = [P.R(0)] * nU
            for x, u in zip(kv, unk):
                if not x:
                    continue
                if u[0] == "s":
                    s_list[u[1]] += x * u[2]
                else:
                    for k in range(nU):
                        fp[k] += x * u[2][k]
            out.append((s_list, fp))
        return out
    gens = []
    for d in range(dim + 1):
        full = gamma_space(d)
        sub = [elem_coords([mono * s for s in sl], [mono * f for f in fp], d) for (e, (sl, fp)) in gens for mono in P.mons(d - e)]
        ncoord = sum(len(P.mons(d - e)) for e in bdeg if d - e >= 0) + nU * len(P.mons(d))
        cur = matrix(F, sub) if sub else matrix(F, 0, ncoord)
        rk = cur.rank()
        for (sl, fp) in full:
            t = cur.stack(matrix(F, [elem_coords(sl, fp, d)]))
            if t.rank() > rk:
                cur, rk = t, rk + 1
                gens.append((d, (sl, fp)))
        assert rk == len(full)
    deg = [e for e, _ in gens]
    zv = chi(v)
    C = [[P.R(0)] * len(gens) for _ in gens]
    for k, (e, (sl, fp)) in enumerate(gens):
        tgt = elem_coords([zv * s for s in sl], [zval[x] * fp[pid[x]] for x in U], e + 1)
        cols, lab = [], []
        for l, (e2, (sl2, fp2)) in enumerate(gens):
            for mono in P.mons(e + 1 - e2):
                cols.append(elem_coords([mono * s for s in sl2], [mono * f for f in fp2], e + 1))
                lab.append((l, mono))
        X = matrix(F, cols).transpose().solve_right(vector(F, tgt))
        for r, (l, mono) in enumerate(lab):
            if X[r]:
                C[l][k] += X[r] * mono
    M = FreeMod(P, deg, C, c["name"])
    M.bdeg = bdeg
    log("      BM: generators of B^v (local IH at the vertex %s) in degrees %s" % (v, bdeg))
    return M


def gkm_vectors(P, pts, edges, name, maxdeg):
    """free generators (deg, polynomial vector) of the GKM module (own code; same as in gkm_module)"""
    npt = len(pts)
    pid = {x: i for i, x in enumerate(pts)}
    gens = []
    for d in range(maxdeg + 1):
        if len(gens) == npt:
            break
        nm = len(P.mons(d))
        rows = []
        for (x, y, w) in edges:
            Rm = P.restrict(w, d)
            for r in range(Rm.nrows()):
                row = [P.F(0)] * (npt * nm)
                for j in range(nm):
                    cc = Rm[r, j]
                    if cc:
                        row[pid[x] * nm + j] += cc
                        row[pid[y] * nm + j] -= cc
                rows.append(row)
        full = [list(r) for r in matrix(P.F, rows).right_kernel_matrix().rows()]

        def to_polys(v):
            return [sum((v[i * nm + j] * P.mons(d)[j] for j in range(nm) if v[i * nm + j]), P.R(0)) for i in range(npt)]

        def coords(polys):
            out = []
            for f in polys:
                out.extend(P.vec(f, d))
            return out
        sub = [coords([mono * f for f in g]) for (e, g) in gens for mono in P.mons(d - e)]
        cur = matrix(P.F, sub) if sub else matrix(P.F, 0, npt * nm)
        rk = cur.rank()
        for v in full:
            t = cur.stack(matrix(P.F, [v]))
            if t.rank() > rk:
                cur, rk = t, rk + 1
                gens.append((d, to_polys(v)))
        assert rk == len(full)
    assert len(gens) == npt
    return gens


if __name__ == "__main__":
    main()
