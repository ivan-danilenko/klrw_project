"""
R23 (referee) -- independent recomputation of the zero fibre Lambda of 23 section 2 and of its irreducible components.

    sage -python R23_zerofibre.py A K N [--alg char|gtz] [--chain lead|trail|perm:3,1,4,2] [--json OUT]
    sage -python R23_zerofibre.py D N   [--alg char|gtz] [--variant std|nospin|onlyFn|noexp|opp] [--json OUT]

Written from the text of 23 section 2 only (definition of Lambda), not from 23_gt.py / 23_gtD.py:
  type A:  T^*Gr(k,n) = {(V,x) : x(C^n) in V in ker x};  Lambda = {x_[m] nilpotent, m = 1..n-1}, x_[m] the leading
           m x m block (--chain trail: trailing blocks; perm: blocks on {w1..wm} for a permutation w).
           Generators used here: power sums tr(x_[m]^j), j = 1..m (the author uses the e_j; same radical over Q).
  type D:  T^*Q^{2n-2}, x = u ^ w, g = exp(x/t) = 1 + z x + z^2 x^2/2 (z = 1/t), Lambda = {det g|_F == 1 for
           F = <e_1..e_i> (i = 1..n) and F = <e_1..e_{n-1}, e_{-n}>} (variants for the sensitivity test:
           nospin = F_1..F_{n-1} only, onlyFn = drop <e_1..e_{n-1},e_{-n}>, noexp = g = 1 + z x).
Minimal primes: Singular minAssChar (characteristic sets; the author used minAssGTZ) unless --alg gtz.
Extra check not in 23: every component is the conormal variety of its projection K (Lagrangian test): with Darboux
coordinates of the chart (type A: Liouville form sum B_ab dA_ba; type D: sum b_{-j} da_j, derived in R23 section 1), the
(c+1)-minors of [Jac(I_K); covector] must lie in the prime (c = codim K in the chart).
Components are glued across charts by the reduced Groebner basis of the homogeneous ideal of the closure of K.
"""
import sys
import json
import time
import itertools
from sage.all import QQ, PolynomialRing, matrix, identity_matrix
from sage.libs.singular.function_factory import singular_function, lib

lib('primdec.lib')
minAssChar = singular_function('minAssChar')


def minprimes(I, alg):
    if alg == "gtz":
        return I.minimal_associated_primes()
    R = I.ring()
    return [R.ideal(list(p)) for p in minAssChar(I)]


def conormal_ok(P, avars, covec):
    """True iff the (c+1)-minors of [Jac(I_K); covec] (those using the covector row) lie in P, I_K = P cap Q[avars]"""
    R = P.ring()
    bvars = [v for v in R.gens() if v not in avars]
    IK = P.elimination_ideal(bvars)
    gens = [f for f in IK.gens() if f != 0]
    nv = len(avars)
    if not gens:
        c = 0
    else:
        c = nv - (IK.dimension() - len(bvars))  # dimension of IK in R counts the free b's
    if c == 0:
        # K is the whole chart: conormal = zero section, covector must vanish on the component
        return all(P.reduce(b) == 0 for b in covec), c
    J = matrix(R, [[f.derivative(v) for v in avars] for f in gens])
    G = P.groebner_basis()
    for rows in itertools.combinations(range(len(gens)), c):
        sub = J.matrix_from_rows(list(rows))
        M = sub.stack(matrix(R, [covec]))
        for cols in itertools.combinations(range(nv), c + 1):
            m = M.matrix_from_columns(list(cols)).det()
            if m != 0 and m.reduce(G) != 0:
                return False, c
    return True, c


def typeA(k, n, alg, chain):
    if chain == "lead":
        perm = list(range(n))
    elif chain == "trail":
        perm = list(range(n - 1, -1, -1))
    else:
        perm = [int(x) - 1 for x in chain.split(":")[1].split(",")]
    subs = list(itertools.combinations(range(n), k))
    comps = {}
    nprimes_tot = 0
    for I in subs:
        J = [j for j in range(n) if j not in I]
        an = ["A%d_%d" % (b, a) for b in range(n - k) for a in range(k)]
        bn = ["B%d_%d" % (a, b) for a in range(k) for b in range(n - k)]
        R = PolynomialRing(QQ, an + bn, order="degrevlex")
        A = matrix(R, n - k, k, R.gens()[:len(an)])
        B = matrix(R, k, n - k, R.gens()[len(an):])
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
                Psi[b, i] = -A[b, a]
        X = U * B * Psi
        assert (X * X).is_zero() and (Psi * U).is_zero()
        eqs = []
        for m in range(1, n):
            S = perm[:m]
            Xm = X.matrix_from_rows_and_columns(S, S)
            Y = identity_matrix(R, m)
            for j in range(1, m + 1):
                Y = Y * Xm
                eqs.append(Y.trace())
        eqs = [e for e in eqs if e != 0]
        I0 = R.ideal(eqs)
        primes = minprimes(I0, alg)
        nprimes_tot += len(primes)
        avars = list(R.gens()[:len(an)])
        # covector conjugate to A_{b,a} is B_{a,b}
        covec = [B[a, b] for b in range(n - k) for a in range(k)]
        # Pluecker closure
        pn = ["p" + "".join(str(i + 1) for i in T) for T in subs]
        S = PolynomialRing(QQ, an + bn + ["sc"] + pn, order="degrevlex")
        iota = R.hom(S.gens()[:len(an) + len(bn)], S)
        sc = S.gen(len(an) + len(bn))
        pv = S.gens()[len(an) + len(bn) + 1:]
        US = U.apply_map(iota)
        rel = [pv[t] - sc * US.matrix_from_rows(list(T)).det() for t, T in enumerate(subs)]
        Pl = PolynomialRing(QQ, pn, order="degrevlex")
        back = S.hom([0] * (len(an) + len(bn) + 1) + list(Pl.gens()), Pl)
        for P in primes:
            dimc = P.dimension()
            ok, c = conormal_ok(P, avars, covec)
            E = S.ideal([iota(f) for f in P.gens()] + rel).elimination_ideal(list(S.gens()[:len(an) + len(bn) + 1]))
            Q = Pl.ideal([back(f) for f in E.gens()])
            gb = tuple(sorted(str(f) for f in Q.groebner_basis()))
            fps = []
            for t, T in enumerate(subs):
                pt = [0] * len(subs)
                pt[t] = 1
                if all(Pl(f)(pt) == 0 for f in Q.gens()):
                    fps.append("".join(str(i + 1) for i in T))
            dimK = Q.dimension() - 1
            rec = comps.setdefault(gb, {"dimK": int(dimK), "fixed": fps, "charts": [], "dim_comp": [], "conormal": []})
            rec["charts"].append("".join(str(i + 1) for i in I))
            rec["dim_comp"].append(int(dimc))
            rec["conormal"].append(bool(ok))
        print("chart %s: %d minimal primes; distinct components so far %d" % (
            "".join(str(i + 1) for i in I), len(primes), len(comps)), flush=True)
    return comps, nprimes_tot


def labelsD(n):
    return list(range(1, n + 1)) + [-i for i in range(n, 0, -1)]


def typeD(n, alg, variant):
    L = labelsD(n)
    pos = {l: i for i, l in enumerate(L)}
    N = 2 * n
    comps = {}
    nprimes_tot = 0
    for s in L:
        oth = [j for j in L if j not in (s, -s)]
        an = ["a" + str(j).replace("-", "m") for j in oth]
        bn = ["b" + str(j).replace("-", "m") for j in oth]
        R = PolynomialRing(QQ, an + bn + ["z"], order="degrevlex")
        a = dict(zip(oth, R.gens()[:len(oth)]))
        b = dict(zip(oth, R.gens()[len(oth):2 * len(oth)]))
        z = R.gens()[-1]
        u = {l: R(0) for l in L}
        w = {l: R(0) for l in L}
        u[s] = R(1)
        for j in oth:
            u[j] = a[j]
            w[j] = b[j]
        u[-s] = -sum(a[j] * a[-j] for j in oth if j > 0)
        w[-s] = -sum(a[j] * b[-j] for j in oth)
        form = lambda v1, v2: sum(v1[l] * v2[-l] for l in L)
        assert form(u, u) == 0 and form(u, w) == 0
        # x e_m = <e_m, w> u - <e_m, u> w = w_{-m} u - u_{-m} w
        X = matrix(R, N, N, lambda i, m: u[L[i]] * w[-L[m]] - w[L[i]] * u[-L[m]])
        Gram = matrix(R, N, N, lambda i, m: 1 if L[i] == -L[m] else 0)
        assert (X.transpose() * Gram + Gram * X).is_zero()   # x in so(2n)
        assert (X * X * X).is_zero()
        if variant == "noexp":
            g = identity_matrix(R, N) + z * X
        else:
            g = identity_matrix(R, N) + z * X + (z ** 2 / 2) * X * X
        flags = [[pos[j] for j in range(1, i + 1)] for i in range(1, n + 1)]
        if variant == "opp":      # lowest-weight minors (w_0 omega_i): opposite isotropic flag e_{-1}, e_{-1} e_{-2}, ...
            flags = [[pos[-j] for j in range(1, i + 1)] for i in range(1, n + 1)]
            flags.append([pos[-j] for j in range(1, n)] + [pos[n]])
        elif variant in ("std", "noexp"):
            flags.append([pos[j] for j in range(1, n)] + [pos[-n]])
        elif variant == "nospin":
            flags = flags[:n - 1]
        elif variant == "onlyFn":
            pass
        eqs = []
        for F in flags:
            dm = g.matrix_from_rows_and_columns(F, F).det() - 1
            byz = {}
            nv = R.ngens()
            for mon, cf in dm.dict().items():
                ml = list(mon)
                e = ml[nv - 1]
                byz[e] = byz.get(e, R(0)) + cf * R.monomial(*(ml[:nv - 1] + [0]))
            eqs += [f for f in byz.values() if f != 0]
        Rs = PolynomialRing(QQ, an + bn, order="degrevlex")
        ev = R.hom(list(Rs.gens()) + [0], Rs)
        I0 = Rs.ideal([ev(f) for f in eqs]) if eqs else Rs.ideal([Rs(0)])
        primes = minprimes(I0, alg)
        nprimes_tot += len(primes)
        avars = list(Rs.gens()[:len(oth)])
        bb = dict(zip(oth, Rs.gens()[len(oth):]))
        covec = [bb[-j] for j in oth]       # Liouville form sum_j b_{-j} da_j
        yn = ["y" + str(l).replace("-", "m") for l in L]
        S = PolynomialRing(QQ, an + bn + ["lam"] + yn, order="degrevlex")
        iota = Rs.hom(S.gens()[:2 * len(oth)], S)
        lam = S.gen(2 * len(oth))
        ys = S.gens()[2 * len(oth) + 1:]
        rel = [ys[i] - lam * iota(ev(u[L[i]])) for i in range(N)]
        Y = PolynomialRing(QQ, yn, order="degrevlex")
        back = S.hom([0] * (2 * len(oth) + 1) + list(Y.gens()), Y)
        for P in primes:
            dimc = P.dimension()
            ok, c = conormal_ok(P, avars, covec)
            E = S.ideal([iota(f) for f in P.gens()] + rel).elimination_ideal(list(S.gens()[:2 * len(oth) + 1]))
            Q = Y.ideal([back(f) for f in E.gens()])
            gb = tuple(sorted(str(f) for f in Q.groebner_basis()))
            fps = []
            for l in L:
                pt = [0] * N
                pt[pos[l]] = 1
                if all(Y(f)(pt) == 0 for f in Q.gens()):
                    fps.append("%+d" % l)
            dimK = Q.dimension() - 1
            rec = comps.setdefault(gb, {"dimK": int(dimK), "fixed": fps, "charts": [], "dim_comp": [], "conormal": []})
            rec["charts"].append("%+d" % s)
            rec["dim_comp"].append(int(dimc))
            rec["conormal"].append(bool(ok))
        print("chart %+d: %d minimal primes; distinct components so far %d" % (s, len(primes), len(comps)), flush=True)
    return comps, nprimes_tot


def main():
    a = sys.argv[1:]
    alg = a[a.index("--alg") + 1] if "--alg" in a else "char"
    out = a[a.index("--json") + 1] if "--json" in a else None
    t0 = time.time()
    if a[0] == "A":
        k, n = int(a[1]), int(a[2])
        chain = a[a.index("--chain") + 1] if "--chain" in a else "lead"
        comps, npr = typeA(k, n, alg, chain)
        N = k * (n - k)
        tag = "Gr(%d,%d) chain %s" % (k, n, chain)
    else:
        n = int(a[1])
        variant = a[a.index("--variant") + 1] if "--variant" in a else "std"
        comps, npr = typeD(n, alg, variant)
        N = 2 * n - 2
        tag = "Q^%d (D_%d omega_1) variant %s" % (N, n, variant)
    from collections import Counter
    print("%s, alg %s: %d components (%d chart primes), %.1f s" % (tag, alg, len(comps), npr, time.time() - t0))
    lag = all(all(d == N for d in v["dim_comp"]) for v in comps.values())
    con = all(all(v["conormal"]) for v in comps.values())
    print("all chart pieces of dimension N = dim X = %d (Lagrangian dimension): %s" % (N, lag))
    print("every chart piece is the conormal of its projection: %s" % con)
    fs = Counter(tuple(v["fixed"]) for v in comps.values())
    print("distinct fixed-point sets: %d (max multiplicity %d)" % (len(fs), max(fs.values())))
    for f, m in fs.items():
        if m > 1:
            print("   fixed set shared by %d components: %s dims %s" % (
                m, " ".join(f), [v["dimK"] for v in comps.values() if tuple(v["fixed"]) == f]))
    c = Counter((v["dimK"], len(v["fixed"])) for v in comps.values())
    for key in sorted(c):
        print("  dim K %d, #fixed %d : %d" % (key[0], key[1], c[key]))
    for v in sorted(comps.values(), key=lambda v: (-v["dimK"], v["fixed"])):
        print("  K dim %d fixed %s | charts %d | comp dims %s | conormal %s" % (
            v["dimK"], " ".join(v["fixed"]), len(v["charts"]), sorted(set(v["dim_comp"])), all(v["conormal"])))
    if out:
        json.dump([dict(v, ideal=list(k)) for k, v in comps.items()], open(out, "w"), indent=0)


if __name__ == "__main__":
    main()
