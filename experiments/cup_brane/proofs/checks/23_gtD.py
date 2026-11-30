"""
23 -- type D analogue of 23_gt.py: the zero fibre of the "highest-weight minor" integrable system on T^*Q^{2n-2}
(D_n, omega_1), irreducible components.

    sage -python 23_gtD.py N [--json OUT] [--flag std|rev]

Model (conjectural; 23 section 4).  C^{2n} with basis e_1..e_n, e_{-n}..e_{-1}, form <e_i, e_{-i}> = 1.
T^*Q = {(l, x) : l = [u] isotropic line, x = u ^ w, w in u^perp / u},  x(v) = <v,w> u - <v,u> w,  x^3 = 0.
Slice element g = exp(x / t) = 1 + x z + x^2 z^2 / 2  (z = 1/t; x^2 = -<w,w> u <u,.>).
Zero fibre: the principal minors of g on the isotropic flag F_i = <e_1..e_i> (i = 1..n) and on <e_1..e_{n-1}, e_{-n}>
are identically 1 in z (they are H_1, .., H_{n-2}, H_{n-1}H_n, H_n^2, H_{n-1}^2, H_i = <v*_{omega_i}, g v_{omega_i}>).
Charts: around each fixed point e_s (s in +-1..+-n): u = e_s + c e_{-s} + sum_j a_j e_j (j not +-s), c fixed by <u,u> = 0;
w = sum_j b_j e_j + d e_{-s}, d fixed by <u,w> = 0.  Components glued by the homogeneous ideal of the closure of their
projection to Q in P^{2n-1}.  --flag rev uses the flag e_n, e_n e_{n-1}, ... instead (relabelling test).
"""
import sys
import json
import itertools
from sage.all import QQ, PolynomialRing, matrix, identity_matrix


def labels(n):
    return list(range(1, n + 1)) + [-i for i in range(n, 0, -1)]


def run(n, flag="std"):
    L = labels(n)
    idx = {l: i for i, l in enumerate(L)}
    N = 2 * n
    comps = {}
    for s in L:
        others = [j for j in L if j not in (s, -s)]
        names = ["a%s" % str(j).replace("-", "m") for j in others] + ["b%s" % str(j).replace("-", "m") for j in others] + ["z"]
        R = PolynomialRing(QQ, names, order="degrevlex")
        a = dict(zip(others, R.gens()[:len(others)]))
        b = dict(zip(others, R.gens()[len(others):2 * len(others)]))
        z = R.gens()[-1]
        u = [R(0)] * N
        w = [R(0)] * N
        u[idx[s]] = R(1)
        for j in others:
            u[idx[j]] = a[j]
            w[idx[j]] = b[j]
        # <u,u> = 2 c + 2 sum_{pairs} a_j a_{-j} = 0
        pairs = [j for j in others if j > 0]
        u[idx[-s]] = -sum(a[j] * a[-j] for j in pairs)
        # <u,w> = d + sum_j a_j b_{-j} + c * 0 ... (w has no e_s component) = 0
        w[idx[-s]] = -sum(a[j] * b[-j] for j in others)
        G = matrix(R, N, N, lambda i, k: 1 if L[i] == -L[k] else 0)     # Gram matrix
        U = matrix(R, N, 1, u)
        Wv = matrix(R, N, 1, w)
        # x(v) = <v,w> u - <v,u> w  ->  matrix X = u (G w)^T - w (G u)^T
        X = U * (G * Wv).transpose() - Wv * (G * U).transpose()
        Gm = identity_matrix(R, N) + z * X + (z ** 2 / 2) * X * X
        if flag == "std":
            flags = [[idx[k] for k in range(1, i + 1)] for i in range(1, n + 1)] + [[idx[k] for k in range(1, n)] + [idx[-n]]]
        else:
            flags = [[idx[k] for k in range(n, n - i, -1)] for i in range(1, n + 1)] + [[idx[k] for k in range(n, 1, -1)] + [idx[-1]]]
        eqs = []
        for F in flags:
            dm = Gm.matrix_from_rows_and_columns(F, F).det() - 1
            # collect the coefficients of the powers of z
            byz = {}
            nv = R.ngens()
            for mon, cf in dm.dict().items():
                ml = list(mon)
                e = ml[nv - 1]
                byz.setdefault(e, R(0))
                byz[e] += cf * R.monomial(*(ml[:nv - 1] + [0]))
            eqs += [f for f in byz.values() if f != 0]
        Rs = PolynomialRing(QQ, names[:-1], order="degrevlex")
        phi = R.hom(list(Rs.gens()) + [0], Rs)
        Id = Rs.ideal([phi(f) for f in eqs]) if eqs else Rs.ideal([Rs(0)])
        primes = Id.minimal_associated_primes()
        na = len(others)
        for Pm in primes:
            dimc = Pm.dimension()
            # closure of the projection in P^{2n-1}: coordinates y_l = lambda * u_l
            S = PolynomialRing(QQ, names[:-1] + ["lam"] + ["y%s" % str(l).replace("-", "m") for l in L], order="degrevlex")
            psi = Rs.hom(S.gens()[:2 * na], S)
            lam = S.gen(2 * na)
            ys = S.gens()[2 * na + 1:]
            rel = [ys[i] - lam * psi(phi(u[i])) for i in range(N)]
            E = S.ideal([psi(f) for f in Pm.gens()] + rel).elimination_ideal(list(S.gens()[:2 * na + 1]))
            Y = PolynomialRing(QQ, ["y%s" % str(l).replace("-", "m") for l in L], order="degrevlex")
            pr = S.hom([0] * (2 * na + 1) + list(Y.gens()), Y)
            gb = Y.ideal([pr(f) for f in E.gens()]).groebner_basis()
            key = tuple(sorted(str(f) for f in gb))
            fps = []
            for l in L:
                pt = [0] * N
                pt[idx[l]] = 1
                if all(f(pt) == 0 for f in gb):
                    fps.append(l)
            dimK = Y.ideal(gb).dimension() - 1
            if key not in comps:
                comps[key] = {"dim_comp": int(dimc), "dimK": int(dimK), "fixed": fps, "charts": [s]}
            else:
                comps[key]["charts"].append(s)
        sys.stdout.write("chart %s: %d primes; distinct so far %d\n" % (s, len(primes), len(comps)))
        sys.stdout.flush()
    return comps


def main():
    n = int(sys.argv[1])
    flag = sys.argv[sys.argv.index("--flag") + 1] if "--flag" in sys.argv else "std"
    comps = run(n, flag)
    from collections import Counter
    print("D_%d omega_1, flag %s: %d components" % (n, flag, len(comps)))
    c = Counter((v["dim_comp"], v["dimK"], len(v["fixed"])) for v in comps.values())
    for k in sorted(c):
        print("  dim comp %d, dim K %d, #fixed %d : %d" % (k[0], k[1], k[2], c[k]))
    for key, v in sorted(comps.items(), key=lambda kv: (-kv[1]["dimK"], kv[1]["fixed"])):
        print("K dim %d fixed %s  ideal %s" % (v["dimK"], " ".join("%+d" % l for l in v["fixed"]), list(key)[:5]))
    if "--json" in sys.argv:
        json.dump([dict(v, ideal=list(k)) for k, v in comps.items()], open(sys.argv[sys.argv.index("--json") + 1], "w"),
                  indent=0)


if __name__ == "__main__":
    main()
