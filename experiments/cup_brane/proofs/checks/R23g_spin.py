"""
R23g -- independent recomputation of D_5 omega_5 cells (X = OGr(5,10) = D_5/P_5) with my own chart and a *different*
system of equations defining the same Lambda: H_i = Delta_{omega_i}(exp(z x)) computed in the fundamental representations
themselves -- Delta_1, Delta_2, Delta_3 as the 1x1, 2x2, 3x3 top minors in the vector representation V(omega_1), Delta_4,
Delta_5 as the top-left entries in the two half-spin representations (23 uses the compressions of x to the isotropic
flags, i.e. H_1, H_2, H_3, H_4 H_5, H_5^2, H_4^2).  Representations: my 0/1 minuscule modules (R23g_e6.Minuscule), root
vectors by the same bracket words in every module (so they are one Lie algebra element).  Decomposition: R23g_decomp
(GF(31991), minAssChar, no elimination / splitting, every prime kept).  Optional conormality test (canonical momenta
p_g = tr(x E_g), computed in the vector representation).

    sage -python R23g_spin.py [--cells IDX ...] [--tmax S] [--conormal] [--min-size m] [--strata-log FILE]
"""
import sys
import os
import time
import json
import importlib.util
from collections import Counter
from sage.all import GF, PolynomialRing, matrix, identity_matrix

HERE = os.path.dirname(os.path.abspath(__file__))


def _imp(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fn))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


E6M = _imp("r23g_e6", "R23g_e6.py")
KO = _imp("r23g_kost", "R23g_kostant.py")
DEC = _imp("r23g_dec", "R23g_decomp.py")


def expm_nil(X, z, R, d):
    out = identity_matrix(R, d)
    term = identity_matrix(R, d)
    k = 1
    while True:
        term = term * X * z / k
        if term.is_zero():
            return out
        out += term
        k += 1
        assert k < 10


def spin_chart(n, kpt, K0):
    Mg = E6M.Minuscule("D", n, n - 1)              # geometry: V(omega_n) (node n-1 in my labelling)
    reps = {"V": E6M.Minuscule("D", n, 0), "S+": E6M.Minuscule("D", n, n - 1), "S-": E6M.Minuscule("D", n, n - 2)}
    T = sorted(Mg.tangent(Mg.W[kpt]))
    m = len(T)
    assert m == n * (n - 1) // 2
    nm = lambda g: "_".join(str(x).replace("-", "m") for x in g)
    R = PolynomialRing(K0, ["a" + nm(g) for g in T] + ["b" + nm(g) for g in T] + ["z"], order="degrevlex")
    a, bb, z = R.gens()[:m], R.gens()[m:2 * m], R.gens()[-1]
    g1 = {}
    Xs = {}
    for key, M in reps.items():
        d = len(M.W)
        A = sum((a[q] * M.rv(g).change_ring(R) for q, g in enumerate(T)), matrix(R, d, d))
        ga = expm_nil(A, R(1), R, d)
        gai = expm_nil(-A, R(1), R, d)
        Xb = sum((bb[q] * M.rv(tuple(-x for x in g)).change_ring(R) for q, g in enumerate(T)), matrix(R, d, d))
        X = ga * Xb * gai
        Xs[key] = X
        g1[key] = expm_nil(X, z, R, d)
    V = g1["V"]
    D = [("D1", V[0, 0]), ("D2", V.matrix_from_rows_and_columns([0, 1], [0, 1]).det()),
         ("D3", V.matrix_from_rows_and_columns([0, 1, 2], [0, 1, 2]).det()),
         ("D4", g1["S-"][0, 0]), ("D5", g1["S+"][0, 0])]
    for key in ("V",):
        assert all(sum(reps[key].W[i]) == i for i in range(3))
    fs, degs = E6M.coeffs(R, z, D)
    scale = [(reps["V"].rv(tuple(-x for x in g)) * reps["V"].rv(g)).trace() for g in T]
    Rb = PolynomialRing(K0, [str(v) for v in list(a) + list(bb)], order="degrevlex")
    phi = R.hom(list(Rb.gens()) + [0], Rb)
    eqs = [phi(f) for (_, _, f) in fs]
    av = Rb.gens()[:m]
    cellv = [av[q] for q, g in enumerate(T) if all(x >= 0 for x in g)]
    wt = {av[q]: list(g) for q, g in enumerate(T)}
    # weight coordinates of the point (Pluecker-type: column kpt of exp(A) in V(omega_n))
    Rbase = PolynomialRing(K0, [str(v) for v in av], order="degrevlex")
    dW = len(Mg.W)
    Ab = sum((Rbase(str(av[q])) * Mg.rv(g).change_ring(Rbase) for q, g in enumerate(T)), matrix(Rbase, dW, dW))
    gab = expm_nil(Ab, Rbase(1), Rbase, dW)
    pcol = [gab[r_, kpt] for r_ in range(dW)]
    dual = {str(Rb.gens()[m + q]): (str(av[q]), scale[q]) for q in range(m)}
    return Mg, T, Rb, eqs, degs, cellv, wt, Rbase, pcol, dual


def label(Mg, k, n):
    """sign string of the weight (omega_n - b): eps coordinates of the weight times 2"""
    b = Mg.W[k]
    # omega_n = 1/2(1,...,1); alpha_i = e_i - e_{i+1} (node i, i < n-1), node n-1 = e_{n-1} + e_n
    v = [1] * n
    for node, c in enumerate(b):
        if node < n - 1:
            v[node] -= 2 * c
            v[node + 1] += 2 * c
        else:
            v[n - 2] -= 2 * c
            v[n - 1] -= 2 * c
    assert all(x in (1, -1) for x in v)
    return "".join("+" if x > 0 else "-" for x in v)


def main():
    av_ = sys.argv[1:]
    n = 5
    K0 = GF(31991)
    tmax = int(av_[av_.index("--tmax") + 1]) if "--tmax" in av_ else 600
    Mg0 = E6M.Minuscule("D", n, n - 1)
    pred = KO.per_cell("D", n, n - 1)[2]
    cells = list(range(len(Mg0.W)))
    if "--cells" in av_:
        cells = []
        for x in av_[av_.index("--cells") + 1:]:
            if x.startswith("--"):
                break
            cells.append(int(x))
    t0 = time.time()
    for kpt in cells:
        tc = time.time()
        Mg, T, Rb, eqs, degs, cellv, wt, Rbase, pcol, dual = spin_chart(n, kpt, K0)
        lab = label(Mg, kpt, n)
        if "--fork" in av_:
            sizes = None
            if "--sizes" in av_:
                sizes = [int(x) for x in av_[av_.index("--sizes") + 1].split(",")]
            comps, unf, maxdim, errs = DEC.decompose_cell_fork(Rb, cellv, list(Rb.gens()[len(T):]), eqs, wt,
                                                               n * (n - 1) // 2, tmax=tmax, verbose=True, sizes=sizes)
            if errs:
                print("   ERRORS: %s" % errs)
        else:
            comps, unf, maxdim = DEC.decompose_cell(Rb, cellv, list(Rb.gens()[len(T):]), eqs, wt, n * (n - 1) // 2,
                                                    tmax=tmax, verbose=True)
        keys = []
        ncon = 0
        Ks = set()
        for c in comps:
            IK, dK = DEC.K_ideal_full(c, Rbase, cellv, wt)
            Ks.add(tuple(sorted(str(g) for g in IK.groebner_basis())))
            fx = tuple(sorted(label(Mg, r_, n) for r_ in range(len(Mg.W)) if IK.reduce(pcol[r_]) != 0))
            keys.append((fx, int(dK)))
            if "--conormal" in av_:
                ncon += DEC.conormal_test(IK, Rb, list(Rb.gens()[:len(T)]), eqs, dual)
        f23 = None
        for d_ in ("cells7", "cells"):
            f = os.path.join(HERE, "23_data", d_, "Dspin_%d_%s.json" % (n, lab))
            if os.path.exists(f) and f23 is None:
                f23 = f
        n23 = len(json.load(open(f23))["comps"]) if f23 else None
        bydim = Counter(k[1] for k in keys)
        print("D5 cell %s (index %d, dim %d): equations %d (z-degrees %s); found %d, predicted %d, 23 found %s; unfinished "
              "strata %d; max stratum dim %d; distinct K %d; by dim K %s%s [%.0fs]" % (
                  lab, kpt, len(cellv), len(eqs), degs, len(comps), pred[Mg.W[kpt]], n23, len(unf), maxdim, len(Ks),
                  [bydim.get(i, 0) for i in range(11)], "; conormal %d" % ncon if "--conormal" in av_ else "",
                  time.time() - tc))
        if unf:
            print("   unfinished strata: %s" % unf)
        fip = os.path.join(HERE, "23_data", "ip_Dspin_5_combined.json")
        if os.path.exists(fip):
            theirs = Counter((tuple(sorted(o["fixed"])), int(o["dimK"])) for o in json.load(open(fip))["comps"]
                             if o["cell"] == lab)
            mine = Counter(keys)
            print("   keys = 23's keys (ip_Dspin_5_combined.json): %s; mine not in 23's: %d; 23's not in mine: %d" % (
                mine == theirs, sum((mine - theirs).values()), sum((theirs - mine).values())))
        sys.stdout.flush()
    print("total %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
