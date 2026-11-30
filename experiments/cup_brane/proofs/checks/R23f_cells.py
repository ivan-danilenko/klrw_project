"""
R23f (referee of 23 round 6) -- independent recomputation of the components of the GT zero fibre Lambda in T^*Gr(k,n)
whose projection K is generic in the repelling cell of the fixed point e_S (cocharacter <lambda, eps_i> = i).

    sage -python R23f_cells.py K N S [--prime P] [--json OUT]

Own code, written without importing any 23_* script.  Differences from 23_gtstrat2.py on purpose:
  * GT equations written by cyclicity: x = U C Psi (U n x k with U[S] = 1, Psi (n-k) x n with Psi U = 0); the leading block
    x_[m] is nilpotent iff the k x k matrix C (Psi E_m U) is nilpotent (E_m = projection to the first m coordinates); so the
    equations are the k char. coefficients of these k x k matrices, m = 1..n-1;
  * no torus slice, no linear elimination of fibre variables, no splitting: every support stratum of the cell coordinates
    is decomposed directly (Rabinowitsch variable z, z * prod(support) = 1), minAssGTZ over GF(P), default P = 31991;
  * the generic matroid of K is read off by reducing the Pluecker minors modulo the prime itself.
Output: per component: support, dim K, generic matroid (= fixed points), the cell check (Bruhat max of the matroid = S),
deg_M at every fixed point; counts by dim K; also counts of primes per stratum of dimension > N (must be 0) and the number of
pairs of distinct primes with the same K (non-Lagrangian sign, must be 0).
"""
import sys
import json
import time
import itertools
from collections import Counter
from sage.all import GF, PolynomialRing, matrix, identity_matrix
from sage.libs.singular.function_factory import singular_function, lib

lib("primdec.lib")
minAssGTZ = singular_function("minAssGTZ")
SLICE = False


def name(T):
    return "".join(str(i + 1) for i in T)


def main():
    a = sys.argv[1:]
    k, n = int(a[0]), int(a[1])
    S = sorted(int(ch) - 1 for ch in a[2])
    P = int(a[a.index("--prime") + 1]) if "--prime" in a else 31991
    global SLICE
    SLICE = "--slice" in a
    F = GF(P)
    N = k * (n - k)
    Jc = [j for j in range(n) if j not in S]
    # repelling coordinates of the chart at e_S: u_{j,a} with j not in S, j < S[a]  (weight eps_j - eps_{S_a}, pairs to j - S_a < 0)
    cell = [(j, a_) for j in Jc for a_ in range(k) if j < S[a_]]
    t0 = time.time()
    comps = []
    toobig = 0
    sameK = 0
    nstrata = 0
    subsets = [tuple(T) for T in itertools.combinations(range(n), k)]
    for size in range(len(cell) + 1):
        for Sup in itertools.combinations(cell, size):
            nstrata += 1
            # --slice (added for the 8-dimensional cell): torus normalisation by a spanning forest of the graph on [n] whose
            # edges are the support coordinates (weight eps_j - eps_{S_a}: edge j -- S_a); forest incidence vectors are part of
            # a basis of the root lattice (totally unimodular), so T -> (C^*)^Forest is onto with connected kernel and the
            # slice {forest coordinates = 1} meets every orbit of the stratum; components <-> components, dim - |Forest|.
            # Pluecker coordinates are T-eigenfunctions, so the generic matroid can be read on the slice.
            forest = []
            if SLICE:
                parent = list(range(n))

                def fr(x):
                    while parent[x] != x:
                        x = parent[x]
                    return x
                for (j, a_) in Sup:
                    x, y = fr(j), fr(S[a_])
                    if x != y:
                        parent[x] = y
                        forest.append((j, a_))
            Sup_free = [c for c in Sup if c not in forest]
            names = ["u%d_%d" % c for c in Sup_free] + ["c%d_%d" % (i, j) for i in range(k) for j in range(n - k)] + ["z"]
            R = PolynomialRing(F, names, order="degrevlex")
            g = R.gens()
            U = matrix(R, n, k)
            for a_, i in enumerate(S):
                U[i, a_] = 1
            for (j, a_) in forest:
                U[j, a_] = 1
            for t, (j, a_) in enumerate(Sup_free):
                U[j, a_] = g[t]
            NN = N - len(forest)
            C = matrix(R, k, n - k, list(g[len(Sup_free): len(Sup_free) + k * (n - k)]))
            Psi = matrix(R, n - k, n)
            for b, j in enumerate(Jc):
                Psi[b, j] = 1
                for a_, i in enumerate(S):
                    Psi[b, i] = -U[j, a_]
            assert (Psi * U).is_zero()
            eqs = []
            for m in range(1, n):
                E = matrix(R, n, n)
                for i in range(m):
                    E[i, i] = 1
                Mm = C * (Psi * E * U)
                cp = Mm.charpoly()
                eqs += [cp[k - j] for j in range(1, k + 1)]
            eqs = [e for e in eqs if e != 0]
            prod = R(1)
            for t in range(len(Sup_free)):
                prod *= g[t]
            I = R.ideal(eqs + [g[-1] * prod - 1])
            if I.is_one():
                continue
            d = I.dimension()
            if d > NN:
                toobig += 1
            if d < NN:
                continue
            primes = [R.ideal(Q) for Q in minAssGTZ(I)]
            base = list(g[:len(Sup_free)])
            fib = list(g[len(Sup_free):])
            found = []
            for Q in primes:
                dq = Q.dimension()
                if dq > NN:
                    toobig += 1
                if dq != NN:
                    continue
                Qgb = Q.groebner_basis()
                # generic matroid: Pluecker minors not in Q
                M = [T for T in subsets if Q.reduce(U.matrix_from_rows(list(T)).det()) != 0]
                KI = Q.elimination_ideal(fib)
                # (two extra free variables keep the ring multivariate; dim K = dim - 2)
                Rb = PolynomialRing(F, ["u%d_%d" % c for c in Sup_free] + ["dummy1", "dummy2"], order="degrevlex")
                KIb = Rb.ideal([Rb(str(f)) for f in KI.gens() if f != 0] or [Rb(0)])
                dimK = KIb.dimension() - 2 + len(forest)
                Kgb = sorted(str(f) for f in KIb.groebner_basis() if f != 0)
                found.append((M, dimK, Kgb))
            # distinct primes with the same K within the stratum (would contradict 'component = conormal of K')
            keys = Counter(tuple(x[2]) for x in found)
            sameK += sum(v - 1 for v in keys.values() if v > 1)
            for (M, dimK, Kgb) in found:
                mx = [T for T in M if all(all(x <= y for x, y in zip(T2, T)) for T2 in M)]
                deg = {}
                for T in M:
                    dd = 0
                    for i in T:
                        for j in range(n):
                            if j in T:
                                continue
                            dd += tuple(sorted(set(T) - {i} | {j})) in M
                    deg[name(T)] = dd
                comps.append(dict(cell=name(S), support=["u%d_%d" % c for c in Sup], forest=["u%d_%d" % c for c in forest], dimK=int(dimK),
                                  fixed=[name(T) for T in M], deg=deg, pmax_ok=(mx == [tuple(S)]), K=Kgb))
        print("  support size %d done: %d components so far [%.0fs]" % (size, len(comps), time.time() - t0))
        sys.stdout.flush()
    cd = Counter(c["dimK"] for c in comps)
    print("RESULT Gr(%d,%d) cell %s (dim %d) over GF(%d): %d components; strata %d; by dim K %s" % (
        k, n, name(S), len(cell), P, len(comps), nstrata, [cd.get(q, 0) for q in range(N + 1)]))
    sm = Counter(c["deg"][name(S)] == c["dimK"] for c in comps)
    print("  smooth at the cell point: %d; p_max = cell point: %d of %d; strata/primes of dim > N: %d; "
          "distinct primes with equal K: %d; total %.0fs" % (
              sm[True], sum(c["pmax_ok"] for c in comps), len(comps), toobig, sameK, time.time() - t0))
    if "--json" in a:
        json.dump(dict(k=k, n=n, S=name(S), prime=P, comps=comps), open(a[a.index("--json") + 1], "w"), indent=0)


if __name__ == "__main__":
    main()
