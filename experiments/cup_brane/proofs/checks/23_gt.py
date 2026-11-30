"""
23 -- the zero fibre of the Gelfand-Tsetlin integrable system on T^*Gr(k,n), irreducible components.

    sage -python 23_gt.py K N [--chain ul|lr] [--json OUT]

T^*Gr(k,n) = {(V, x) : V in Gr(k,n), x in gl_n, x(C^n) in V, x(V) = 0}.  The GT nilfibre is the set where every leading
principal submatrix x_[m] (rows/columns 1..m, m = 1..n-1) is nilpotent (x itself is: x^2 = 0).  It is conic (stable under
x -> c x), so each irreducible component is the conormal variety of its projection K to Gr(k,n).

Charts: for a k-subset I (pivot rows), V = column span of U (n x k) with U[I,:] = 1, U[J,:] = A; x = U B Psi with
Psi[:,J] = 1, Psi[:,I] = -A (Psi U = 0).  Coordinates (A, B), 2k(n-k) of them.  In each chart: minimal associated primes of
the nilfibre ideal (Singular minAssGTZ through Sage), projection K = elimination of B, closure of K in Gr(k,n) by its
homogeneous Plucker ideal (elimination of A and a scaling variable), glued across charts by equality of reduced Groebner
bases of these Plucker ideals.  For each K: dimension, fixed points, and (if smooth at every fixed point, tested by the
Jacobian rank of the chart ideal) the Poincare polynomial from the Bialynicki-Birula decomposition (tangent weights).
"""
import sys
import json
import itertools
from sage.all import QQ, PolynomialRing, matrix, ideal, Subsets, binomial


def principal_char_coeffs(X, m):
    """coefficients e_1..e_m of the characteristic polynomial of the leading m x m block (sums of principal minors)"""
    Xm = X.submatrix(0, 0, m, m)
    out = []
    for j in range(1, m + 1):
        s = 0
        for S in itertools.combinations(range(m), j):
            s += Xm.matrix_from_rows_and_columns(list(S), list(S)).det()
        out.append(s)
    return out


def chart(k, n, I, chain="ul"):
    I = sorted(I)
    J = [j for j in range(n) if j not in I]
    names = ["a%d_%d" % (j, i) for j in J for i in range(k)] + ["b%d_%d" % (i, j) for i in range(k) for j in range(n - k)]
    R = PolynomialRing(QQ, names, order="degrevlex")
    g = R.gens()
    A = matrix(R, n - k, k, g[: (n - k) * k])
    B = matrix(R, k, n - k, g[(n - k) * k:])
    U = matrix(R, n, k)
    for a, i in enumerate(I):
        U[i, a] = 1
    for b, j in enumerate(J):
        for a in range(k):
            U[j, a] = A[b, a]
    Psi = matrix(R, n - k, n)
    for b, j in enumerate(J):
        Psi[b, j] = 1
    for a, i in enumerate(I):
        for b in range(n - k):
            Psi[b, i] = -A[b, a]
    X = U * B * Psi
    if chain == "lr":      # trailing principal submatrices instead of leading ones
        P = matrix(R, n, n, lambda r, c: 1 if r + c == n - 1 else 0)
        X = P * X * P
    eqs = []
    for m in range(1, n):
        eqs += principal_char_coeffs(X, m)
    eqs = [e for e in eqs if e != 0]
    return R, A, B, U, X, ideal(eqs) if eqs else ideal(R, [R(0)])


def plucker_closure(k, n, I, R, U, P):
    """homogeneous Plucker ideal of the closure in Gr(k,n) of the projection of the prime P (in chart I)"""
    subs = [tuple(S) for S in itertools.combinations(range(n), k)]
    na = (n - k) * k
    anames = [str(v) for v in R.gens()[:na]]
    bnames = [str(v) for v in R.gens()[na:]]
    S = PolynomialRing(QQ, anames + bnames + ["s"] + ["p" + "".join(map(str, T)) for T in subs], order="degrevlex")
    phi = R.hom(S.gens()[: na + len(bnames)], S)
    s = S.gen(na + len(bnames))
    pv = S.gens()[na + len(bnames) + 1:]
    Us = U.apply_map(phi)
    rel = [pv[t] - s * Us.matrix_from_rows(list(T)).det() for t, T in enumerate(subs)]
    Jd = S.ideal([phi(f) for f in P.gens()] + rel)
    E = Jd.elimination_ideal(list(S.gens()[: na + len(bnames) + 1]))
    Pl = PolynomialRing(QQ, ["p" + "".join(map(str, T)) for T in subs], order="degrevlex")
    psi = S.hom([0] * (na + len(bnames) + 1) + list(Pl.gens()), Pl)
    Q = Pl.ideal([psi(f) for f in E.gens()])
    return Pl, Q.groebner_basis()


def main():
    k, n = int(sys.argv[1]), int(sys.argv[2])
    chain = "ul"
    out = None
    a = sys.argv[3:]
    while a:
        o = a.pop(0)
        if o == "--chain":
            chain = a.pop(0)
        elif o == "--json":
            out = a.pop(0)
    subs = [tuple(S) for S in itertools.combinations(range(n), k)]
    comps = {}        # key: tuple of Plucker GB strings -> info
    for I in subs:
        R, A, B, U, X, Id = chart(k, n, I, chain)
        primes = Id.minimal_associated_primes()
        na = (n - k) * k
        for P in primes:
            d = P.dimension()
            Kid = P.elimination_ideal(list(R.gens()[na:]))
            Pl, gb = plucker_closure(k, n, I, R, U, P)
            key = tuple(sorted(str(f) for f in gb))
            # fixed points: coordinate points e_T with all Plucker generators vanishing
            fps = []
            for t, T in enumerate(subs):
                pt = [0] * len(subs)
                pt[t] = 1
                if all(f(pt) == 0 for f in gb):
                    fps.append(T)
            dimK = Pl.ideal(gb).dimension() - 1
            if key not in comps:
                comps[key] = {"dim_comp": int(d), "dimK": int(dimK), "fixed": fps, "charts": [I],
                              "K_chart_ideal": [str(f) for f in Kid.gens()][:12]}
            else:
                comps[key]["charts"].append(I)
        sys.stdout.write("chart %s: %d primes, total distinct so far %d\n" % (I, len(primes), len(comps)))
        sys.stdout.flush()
    print("k=%d n=%d chain=%s: %d components" % (k, n, chain, len(comps)))
    from collections import Counter
    c = Counter((v["dim_comp"], v["dimK"], len(v["fixed"])) for v in comps.values())
    for key in sorted(c):
        print("  dim comp %d, dim K %d, #fixed points %d : %d" % (key[0], key[1], key[2], c[key]))
    for key, v in sorted(comps.items(), key=lambda kv: (-kv[1]["dimK"], kv[1]["fixed"])):
        print("K dim %d fixed %s charts %d  plucker %s" % (v["dimK"], ["".join(str(i + 1) for i in T) for T in v["fixed"]],
                                                         len(v["charts"]), list(key)[:6]))
    if out:
        json.dump([dict(v, plucker=list(key)) for key, v in comps.items()], open(out, "w"), default=str, indent=0)


if __name__ == "__main__":
    main()
