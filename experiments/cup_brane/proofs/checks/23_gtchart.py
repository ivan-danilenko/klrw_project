"""
23, round 2 -- components of the GT zero fibre Lambda in ONE torus chart of T^*X, through the fixed point p of the chart,
optionally only those lying over the Schubert cell X_J^o of p (prediction P2 of 23 section 9.2: one red strand).

    sage -python 23_gtchart.py A K N S      [--cell] [--alg gtz|char] [--json OUT]   (X = Gr(K,N), p = e_S, S like 456)
    sage -python 23_gtchart.py Dspin N SIGNS [--cell] [--alg gtz|char] [--json OUT]  (X = OGr(N,2N), p = <e_{s_i i}>, SIGNS like --+--)

Type A: chart V = col span U, U[S] = 1, U[rest] = A; x = U B Psi (as 23_gt.chart, imported).  Lambda: the leading m x m
blocks of x nilpotent, m = 1..N-1 (23 section 2).  Type D spin: C^{2N}, basis e_1..e_N, e_{-N}..e_{-1}, <e_i, e_{-i}> = 1;
V = span u_i, u_i = e_{s_i i} + sum_j a_ij e_{-s_j j} (a skew: V Lagrangian); T^*_V = wedge^2 V: x = U B U^T Q, B skew;
Lambda: the compressions of x to F_m = <e_1..e_m> (m = 1..N) and to <e_1..e_{N-1}, e_{-N}> nilpotent (the highest-weight
minors of g = 1 + x/t = exp(x/t), x^2 = 0; as 23_gtD.py for omega_1).  For each prime: compression P x P nilpotent <=>
B (U^T Q P U) nilpotent (cyclicity), so only k x k characteristic polynomials are needed.
Cocharacter (23_hyp.py): type A <lambda, eps_i> = i, type D <lambda, eps_i> = i - N - 1; a chart coordinate is attracting if
its weight pairs positively.  --cell sets the attracting base coordinates to 0 (base inside X_J^o).
Output per component: dim, dim K (projection), smoothness of K at p (Jacobian rank at 0), generators of the ideal of K.
"""
import sys
import json
import time
import itertools
import importlib.util
import os
from collections import Counter
from sage.all import QQ, PolynomialRing, matrix, ideal

HERE = os.path.dirname(os.path.abspath(__file__))


def charcoeffs(M):
    n = M.nrows()
    cp = M.charpoly()
    return [cp[n - j] for j in range(1, n + 1)]


def chart_A(k, n, S, cell):
    spec = importlib.util.spec_from_file_location("gt", os.path.join(HERE, "23_gt.py"))
    GT = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(GT)
    I = sorted(S)
    J = [j for j in range(n) if j not in I]
    R, A, B, U, X, Id = GT.chart(k, n, I)
    na = (n - k) * k
    base = list(R.gens()[:na])
    att = []
    rep = []
    for b, j in enumerate(J):
        for a, i in enumerate(I):
            (att if j > i else rep).append(A[b, a])
    eqs = list(Id.gens())
    if cell:
        eqs += att
    return R, base, list(R.gens()[na:]), eqs, rep, att


def chart_Dspin(n, signs, cell):
    names = ["a%d_%d" % (i, j) for i in range(n) for j in range(i + 1, n)] + \
            ["b%d_%d" % (i, j) for i in range(n) for j in range(i + 1, n)]
    R = PolynomialRing(QQ, names, order="degrevlex")
    g = R.gens()
    m = n * (n - 1) // 2
    A = matrix(R, n, n)
    B = matrix(R, n, n)
    c = 0
    for i in range(n):
        for j in range(i + 1, n):
            A[i, j], A[j, i] = g[c], -g[c]
            B[i, j], B[j, i] = g[m + c], -g[m + c]
            c += 1
    labels = list(range(1, n + 1)) + [-i for i in range(n, 0, -1)]
    pos = {l: q for q, l in enumerate(labels)}
    U = matrix(R, 2 * n, n)
    for i in range(n):
        U[pos[signs[i] * (i + 1)], i] = 1
        for j in range(n):
            if j != i:
                U[pos[-signs[j] * (j + 1)], i] += A[i, j]
    Q = matrix(R, 2 * n, 2 * n)
    for l in labels:
        Q[pos[l], pos[-l]] = 1
    assert (U.transpose() * Q * U).is_zero(), "chart not Lagrangian"
    flags = [labels[:mm] for mm in range(1, n + 1)] + [list(range(1, n)) + [-n]]
    eqs = []
    for F in flags:
        P = matrix(R, 2 * n, 2 * n)
        for l in F:
            P[pos[l], pos[l]] = 1
        G = U.transpose() * Q * P * U
        eqs += [e for e in charcoeffs(B * G) if e != 0]
    lam = {}
    for i in range(1, n + 1):
        lam[i] = i - n - 1
        lam[-i] = -(i - n - 1)
    att, rep = [], []
    c = 0
    for i in range(n):
        for j in range(i + 1, n):
            w = lam[-signs[i] * (i + 1)] + lam[-signs[j] * (j + 1)]
            assert w != 0
            (att if w > 0 else rep).append(g[c])
            c += 1
    if cell:
        eqs += att
    return R, list(g[:m]), list(g[m:]), eqs, rep, att


def main():
    a = sys.argv[1:]
    t0 = time.time()
    cell = "--cell" in a
    alg = a[a.index("--alg") + 1] if "--alg" in a else "gtz"
    if a[0] == "A":
        k, n = int(a[1]), int(a[2])
        S = [int(ch) - 1 for ch in a[3]]
        R, base, fib, eqs, rep, att = chart_A(k, n, S, cell)
        N = k * (n - k)
        tag = "A_%d_%d_%s" % (k, n, a[3])
    else:
        n = int(a[1])
        signs = [1 if ch == "+" else -1 for ch in a[2]]
        R, base, fib, eqs, rep, att = chart_Dspin(n, signs, cell)
        N = n * (n - 1) // 2
        tag = "Dspin_%d_%s" % (n, a[2])
    tag += "_cell" if cell else ""
    print("%s: chart of dimension %d (%d base: %d repelling, %d attracting), %d equations%s" % (
        tag, len(base) + len(fib), len(base), len(rep), len(att), len(eqs), "; base restricted to the cell" if cell else ""))
    sys.stdout.flush()
    Id = R.ideal(eqs)
    if alg == "char":
        from sage.libs.singular.function_factory import singular_function, lib
        lib("primdec.lib")
        mac = singular_function("minAssChar")
        primes = [R.ideal(P) for P in mac(Id)]
    else:
        primes = Id.minimal_associated_primes()
    print("minimal primes: %d [%.0fs]" % (len(primes), time.time() - t0))
    sys.stdout.flush()
    nb = len(base)
    out = []
    for P in primes:
        d = P.dimension()
        if d != N:
            continue
        KI = P.elimination_ideal(fib)
        gens = [f for f in KI.gens() if f != 0]
        # dimension of K in the base (the ring still has the fibre variables, which are free for KI)
        dimK = KI.dimension() - len(fib)
        if gens:
            Jac = matrix(QQ, [[f.derivative(v).subs({w: 0 for w in R.gens()}) for v in base] for f in gens])
            rk = Jac.rank()
        else:
            rk = 0
        codim = (nb - (len(att) if cell else 0)) - dimK
        lin_extra = rk - (len(att) if cell else 0)
        smooth = (rk == nb - dimK)
        # number of independent linear forms vanishing on K = rank of the Jacobian at 0 (cone through 0)
        out.append(dict(dim=int(d), dimK=int(dimK), smooth=bool(smooth), jac_rank=int(rk),
                        K=[str(f) for f in KI.gens()][:30]))
    c = Counter((o["dimK"], o["smooth"]) for o in out)
    print("components of dimension %d (Lagrangian) through p%s: %d" % (N, " over the cell" if cell else "", len(out)))
    for key in sorted(c):
        print("  dim K %d %s: %d" % (key[0], "smooth at p" if key[1] else "SINGULAR at p", c[key]))
    print("by dim K (all): %s" % [sum(v for (dk, s), v in c.items() if dk == q) for q in range(N + 1)])
    print("by dim K (smooth at p): %s" % [c.get((q, True), 0) for q in range(N + 1)])
    for o in out:
        if not o["smooth"]:
            print("  singular: dim K %d, jac rank %d, K = %s" % (o["dimK"], o["jac_rank"], o["K"][:12]))
    print("total %.0fs" % (time.time() - t0))
    if "--json" in a:
        json.dump(dict(tag=tag, N=N, comps=out), open(a[a.index("--json") + 1], "w"), indent=0)


if __name__ == "__main__":
    main()
