"""
R23g -- independent check of 23 section 23.3 (E_6 omega_1): my own 27-dim representation, chart, the functions
Delta_{omega_i}(exp(z x)); checks (a) Chevalley/Serre relations, (b) z-degrees of Delta_i - 1 (claimed exactly 1..v_i,
v = (2,2,3,4,3,2)), (c) whether the 16 coefficient functions Poisson-commute on T^*X (canonical coordinates a_g,
p_g = <E_{-g},E_g> b_g) and are independent (Jacobian rank 16) at random points mod p -- i.e. whether Lambda is the zero
fibre of a complete integrable system; controls: the same code on T^*P^5 (sl_6 omega_1, GT: must commute) and a
non-highest-weight matrix coefficient (must not commute).  Optionally (--cells) my own decomposition of small cells
(R23g_decomp.py, GF(31991), minAssChar) with counts compared to 23's predictions/files.

    sage -python R23g_e6.py [--poisson] [--cells 0 1 2 ...] [--tmax S]
"""
import sys
import os
import time
import random
import json
import itertools
import importlib.util
from sage.all import QQ, GF, PolynomialRing, matrix, identity_matrix

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("kost", os.path.join(HERE, "R23g_kostant.py"))
KO = importlib.util.module_from_spec(spec)
spec.loader.exec_module(KO)
spec = importlib.util.spec_from_file_location("dec", os.path.join(HERE, "R23g_decomp.py"))
DEC = importlib.util.module_from_spec(spec)
spec.loader.exec_module(DEC)


class Minuscule:
    def __init__(self, t, n, k):
        self.C = KO.cartan(t, n)
        self.n = n
        self.k = k
        self.R = KO.positive_roots(self.C)
        W = KO.minuscule_weights(self.C, k)
        self.W = sorted(W, key=lambda b: (sum(b), b))
        self.idx = {b: i for i, b in enumerate(self.W)}
        d = len(self.W)
        self.E, self.F = [], []
        for i in range(n):
            Ei, Fi = matrix(QQ, d, d), matrix(QQ, d, d)
            for b in self.W:
                p = self.pair(b, i)
                if p == -1:   # mu + alpha_i is a weight: b - e_i
                    Ei[self.idx[tuple(b[j] - (j == i) for j in range(n))], self.idx[b]] = 1
                if p == 1:
                    Fi[self.idx[tuple(b[j] + (j == i) for j in range(n))], self.idx[b]] = 1
            self.E.append(Ei)
            self.F.append(Fi)
        self.Ep, self.Fp = {}, {}
        for i in range(n):
            r = tuple(int(j == i) for j in range(n))
            self.Ep[r], self.Fp[r] = self.E[i], self.F[i]
        for r in self.R:
            if r in self.Ep:
                continue
            # E_r = [E_i, E_{r - a_i}] for the LAST possible i (23 uses the first; any choice is fine)
            for i in reversed(range(n)):
                r0 = tuple(r[j] - (j == i) for j in range(n))
                if r0 in self.Ep:
                    self.Ep[r] = self.E[i] * self.Ep[r0] - self.Ep[r0] * self.E[i]
                    self.Fp[r] = self.Fp[r0] * self.F[i] - self.F[i] * self.Fp[r0]
                    break
            assert not self.Ep[r].is_zero()

    def pair(self, b, i):
        return int(i == self.k) - sum(self.C[i][j] * b[j] for j in range(self.n))

    def rv(self, g):
        if all(x >= 0 for x in g):
            return self.Ep[tuple(g)]
        return self.Fp[tuple(-x for x in g)]

    def check(self):
        ok = True
        n = self.n
        for i in range(n):
            for j in range(n):
                c = self.E[i] * self.F[j] - self.F[j] * self.E[i]
                if i != j:
                    ok &= c.is_zero()
                else:
                    # H_i acts by <mu, a_i^vee>
                    ok &= all(c[self.idx[b], self.idx[b]] == self.pair(b, i) for b in self.W) and c.is_diagonal()
                if i != j and self.C[i][j] == -1:
                    ok &= (self.E[i] ** 2 * self.E[j] - 2 * self.E[i] * self.E[j] * self.E[i] + self.E[j] * self.E[i] ** 2).is_zero()
                    ok &= (self.F[i] ** 2 * self.F[j] - 2 * self.F[i] * self.F[j] * self.F[i] + self.F[j] * self.F[i] ** 2).is_zero()
                if i != j and self.C[i][j] == 0:
                    ok &= (self.E[i] * self.E[j] - self.E[j] * self.E[i]).is_zero()
        return ok

    def tangent(self, b):
        out = []
        for r in self.R:
            for sg in (1, -1):
                g = tuple(sg * x for x in r)
                if sum(g[i] * self.pair(b, i) for i in range(self.n)) == -1:
                    out.append(g)
        return out


def chart(M, kpt, K0, funcs, control=False, Mgeo=None):
    """chart at weight index kpt of the geometry Mgeo (default M); functions computed in the representation M:
    (ring with a_g, b_g, z; X; list of (name, polynomial Delta - 1))"""
    Mg = Mgeo if Mgeo is not None else M
    b0 = Mg.W[kpt]
    T = sorted(Mg.tangent(b0))
    m = len(T)
    nm = lambda g: "_".join(str(x).replace("-", "m") for x in g)
    R = PolynomialRing(K0, ["a" + nm(g) for g in T] + ["b" + nm(g) for g in T] + ["z"], order="degrevlex")
    a, bb, z = R.gens()[:m], R.gens()[m:2 * m], R.gens()[-1]
    d = len(M.W)
    A = sum((a[q] * M.rv(g).change_ring(R) for q, g in enumerate(T)), matrix(R, d, d))
    assert (A * A * A).is_zero()
    ga = identity_matrix(R, d) + A + A * A / 2
    gai = identity_matrix(R, d) - A + A * A / 2
    assert (ga * gai).is_one()
    Xb = sum((bb[q] * M.rv(tuple(-x for x in g)).change_ring(R) for q, g in enumerate(T)), matrix(R, d, d))
    X = ga * Xb * gai
    X2 = X * X
    assert (X2 * X).is_zero()
    g1 = identity_matrix(R, d) + z * X + z * z * X2 / 2
    g1i = identity_matrix(R, d) - z * X + z * z * X2 / 2
    D = funcs(M, R, g1, g1i, control)
    scale = [(M.rv(tuple(-x for x in g)) * M.rv(g)).trace() for g in T]
    return R, T, a, bb, z, D, scale


def funcs_E6(M, R, g1, g1i, control):
    d = len(M.W)
    top, bot = [0, 1, 2], [d - 1, d - 2]
    assert sum(M.W[1]) == 1 and sum(M.W[2]) == 2 and sum(M.W[d - 2]) == 15
    th = max(M.R, key=sum)
    Et, Emt = M.rv(th).change_ring(R), M.rv(tuple(-x for x in th)).change_ring(R)
    D = [("D1", g1[0, 0]),
         ("D3", g1.matrix_from_rows_and_columns(top[:2], top[:2]).det()),
         ("D4", g1.matrix_from_rows_and_columns(top, top).det()),
         ("D6", g1i[d - 1, d - 1]),
         ("D5", g1i.matrix_from_rows_and_columns(bot, bot).det()),
         ("D2", (Emt * g1 * Et * g1i).trace() / (Emt * Et).trace())]
    if control:      # an extra function (corner matrix coefficient): a complete system plus it cannot commute
        D.append(("Xc", 1 + g1[0, d - 1]))
    return D


def funcs_A(M, R, g1, g1i, control):
    d = len(M.W)
    D = [("D%d" % j, g1.matrix_from_rows_and_columns(list(range(j)), list(range(j))).det()) for j in range(1, d)]
    if control:
        D.append(("Xc", 1 + g1[0, d - 1]))
    return D


def coeffs(R, z, D):
    out = []
    degs = {}
    nv = R.ngens()
    for name, f in D:
        f = f - 1
        by = {}
        for mon, cf in f.dict().items():
            ml = list(mon)
            by.setdefault(ml[-1], R(0))
            by[ml[-1]] += cf * R.monomial(*(ml[:-1] + [0]))
        degs[name] = sorted(e for e, v in by.items() if v != 0)
        out += [(name, e, v) for e, v in sorted(by.items()) if v != 0]
    return out, degs


def poisson_test(R, a, bb, scale, fs, K0, npts=3, seed=7):
    """max rank of Jacobian and number of non-zero brackets at random points (mod p)"""
    random.seed(seed)
    m = len(a)
    nz_total, ranks = 0, []
    grads = [[f.derivative(v) for v in list(a) + list(bb)] for (_, _, f) in fs]
    for _ in range(npts):
        pt = {v: K0(random.randrange(1, K0.characteristic())) for v in list(a) + list(bb)}
        pt[R.gens()[-1]] = K0(0)
        vals = [[K0(gr.subs(pt)) for gr in row] for row in grads]
        # d/dp_g = (1/scale_g) d/db_g
        J = matrix(K0, [row[:m] + [row[m + q] / K0(scale[q]) for q in range(m)] for row in vals])
        ranks.append(J.rank())
        nz = 0
        for i in range(len(fs)):
            for j in range(i + 1, len(fs)):
                br = sum(J[i, q] * J[j, m + q] - J[i, m + q] * J[j, q] for q in range(m))
                if br != 0:
                    nz += 1
        nz_total += nz
    return ranks, nz_total


def main():
    av = sys.argv[1:]
    K0 = GF(31991)
    t0 = time.time()
    if "--poisson" in av:
        for label, (t, n, k), kg, funcs, pts in [("E6 omega_1", ("E", 6, 0), 0, funcs_E6, [0, 5, 12, 20, 26]),
                                             ("A5: T^*Gr(3,6), functions in C^6 (GT, positive control)", ("A", 5, 0), 2, funcs_A, [0, 7, 13, 19])]:
            M = Minuscule(t, n, k)
            Mg = Minuscule(t, n, kg)
            print("%s: dim V = %d, relations %s, %d positive roots; geometry: %d fixed points" % (label, len(M.W), M.check(), len(M.R), len(Mg.W)))
            for kpt in pts:
                for control in (False, True):
                    R, T, a, bb, z, D, scale = chart(M, kpt, K0, funcs, control, Mgeo=Mg)
                    fs, degs = coeffs(R, z, D)
                    ranks, nz = poisson_test(R, a, bb, scale, fs, K0)
                    print("  chart %2d (dim cell %2d)%s: %d coefficient functions, z-degrees %s; Jacobian ranks %s; "
                          "non-zero brackets %d [%.0fs]" % (kpt, sum(Mg.W[kpt]), " CONTROL" if control else "",
                                                           len(fs), degs, ranks, nz, time.time() - t0))
                    sys.stdout.flush()
    if "--cells" in av:
        tmax = int(av[av.index("--tmax") + 1]) if "--tmax" in av else 600
        cells = []
        for x in av[av.index("--cells") + 1:]:
            if x.startswith("--"):
                break
            cells.append(int(x))
        M = Minuscule("E", 6, 0)
        pred = KO.per_cell("E", 6, 0)[2]
        for kpt in cells:
            tc = time.time()
            R, T, a, bb, z, D, scale = chart(M, kpt, K0, funcs_E6)
            fs, degs = coeffs(R, z, D)
            Rb = PolynomialRing(K0, [str(v) for v in list(a) + list(bb)], order="degrevlex")
            phi = R.hom(list(Rb.gens()) + [0], Rb)
            eqs = [phi(f) for (_, _, f) in fs]
            # cell: coordinates a_g with g a positive root?  repelling for antidominant lambda <=> <lambda, g> < 0 <=> g > 0
            av_ = Rb.gens()[:len(T)]
            cellv = [av_[q] for q, g in enumerate(T) if all(x >= 0 for x in g)]
            wt = {av_[q]: list(g) for q, g in enumerate(T)}
            comps, unf, maxdim = DEC.decompose_cell(Rb, cellv, list(Rb.gens()[len(T):]), eqs, wt, 16, tmax=tmax)
            seen = {}
            dup = 0
            for c in comps:
                E, dK = DEC.projection_ideal(c)
                key = (tuple(c["support"]), tuple(sorted(str(g) for g in E.groebner_basis())))
                dup += key in seen
                seen[key] = 1
            ncon = None
            if "--conormal" in av:
                Rbase = PolynomialRing(K0, [str(v) for v in av_], order="degrevlex")
                dualmap = {str(Rb.gens()[len(T) + q]): (str(av_[q]), scale[q]) for q in range(len(T))}
                scr = {str(Rb.gens()[len(T) + q]): (str(av_[(q + 1) % len(T)]), scale[(q + 1) % len(T)]) for q in range(len(T))}
                ncon, nctl, Ks = 0, 0, set()
                # weight coordinates of V = exp(A) v_mu (column kpt of exp(A)) in the base ring
                dW = len(M.W)
                Ab = sum((Rbase(str(av_[q])) * M.rv(g).change_ring(Rbase) for q, g in enumerate(T)), matrix(Rbase, dW, dW))
                gab = identity_matrix(Rbase, dW) + Ab + Ab * Ab / 2
                pcol = [gab[r_, kpt] for r_ in range(dW)]
                mykeys = []
                for i_, c in enumerate(comps):
                    IK, dK = DEC.K_ideal_full(c, Rbase, cellv, wt)
                    fx = tuple(sorted("%d" % r_ for r_ in range(dW) if IK.reduce(pcol[r_]) != 0))
                    mykeys.append((fx, int(dK)))
                    Ks.add(tuple(sorted(str(g) for g in IK.groebner_basis())))
                    ncon += DEC.conormal_test(IK, Rb, list(av_), eqs, dualmap)
                    if i_ < 40:
                        nctl += DEC.conormal_test(IK, Rb, list(av_), eqs, scr)
                print("   conormal (T^*_K X in Lambda): %d of %d; distinct K (full ideals): %d; control (duality shifted) "
                      "passes %d of %d" % (ncon, len(comps), len(Ks), nctl, min(40, len(comps))))
                fip = os.path.join(HERE, "23_data", "ip_E6_cells0_16.json")
                if os.path.exists(fip):
                    from collections import Counter as _C
                    theirs = _C((tuple(sorted(o["fixed"])), int(o["dimK"])) for o in json.load(open(fip))["comps"]
                                if o["cell"] == "%d" % kpt)
                    mine = _C(mykeys)
                    print("   keys (fixed points, dim K) = 23's (ip_E6_cells0_16.json): %s (%d distinct of %d)" % (
                        mine == theirs, len(mine), len(mykeys)))
            f23 = os.path.join(HERE, "23_data", "cells7", "E6_%d.json" % kpt)
            n23 = len(json.load(open(f23))["comps"]) if os.path.exists(f23) else None
            print("E6 cell %d (dim %d): found %d, predicted %d, 23 found %s, unfinished strata %d, max stratum dim %d, "
                  "duplicate K %d [%.0fs]" % (kpt, len(cellv), len(comps), pred[M.W[kpt]], n23, len(unf), maxdim, dup,
                                             time.time() - tc))
            sys.stdout.flush()
    print("total %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
