"""
R23 (referee) -- is the family of functions defining Lambda in 23 section 2 an integrable system on T^*X at all?

    sage -python R23_integrable.py A K N      |      sage -python R23_integrable.py D N [--noexp]

In the chart at the base fixed point (type A: e_1 ^ .. ^ e_k; type D: e_{+1}) with Darboux coordinates (type A: Liouville
form sum B_ab dA_ba; type D: sum_j b_{-j} da_j), for the functions of 23 section 2 (the z-coefficients of the leading
principal minors det(1 + z x_[m]), resp. of det(exp(z x)|_F) on the isotropic flag):
  * the z-degree of every minor (BFN: H_i has degree v_i);
  * the rank of the Jacobian of all coefficients at a random rational point (an integrable system: N = dim X);
  * all pairwise canonical Poisson brackets (must vanish identically for a commutative family).
Also prints, for the explicit KL check of 23 section 1: P_{e, w} for the Schubert divisors of Gr(2,4) and Q^6.
"""
import sys
import itertools
from sage.all import QQ, PolynomialRing, matrix, identity_matrix, ZZ, WeylGroup
from sage.combinat.kazhdan_lusztig import KazhdanLusztigPolynomial


def zcoeffs(dm, R, z):
    nv = R.ngens()
    byz = {}
    for mon, cf in dm.dict().items():
        ml = list(mon)
        e = ml[nv - 1]
        byz[e] = byz.get(e, R(0)) + cf * R.monomial(*(ml[:nv - 1] + [0]))
    return byz


def run_A(k, n):
    I = list(range(k))
    J = [j for j in range(n) if j not in I]
    an = ["A%d_%d" % (b, a) for b in range(n - k) for a in range(k)]
    bn = ["B%d_%d" % (a, b) for a in range(k) for b in range(n - k)]
    R = PolynomialRing(QQ, an + bn + ["z"], order="degrevlex")
    g = R.gens()
    A = matrix(R, n - k, k, g[:len(an)])
    B = matrix(R, k, n - k, g[len(an):len(an) + len(bn)])
    z = g[-1]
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
    funcs, degs = [], []
    for m in range(1, n):
        dm = (identity_matrix(R, m) + z * X.matrix_from_rows_and_columns(list(range(m)), list(range(m)))).det()
        byz = zcoeffs(dm, R, z)
        degs.append(max(e for e, f in byz.items() if f != 0))
        funcs += [f for e, f in byz.items() if e > 0 and f != 0]
    pairs = [(R.gen(len(an) + a * (n - k) + b), R.gen(b * k + a)) for a in range(k) for b in range(n - k)]   # (B_ab, A_ba)
    v = [min(m, k, n - m) for m in range(1, n)]
    return R, funcs, degs, v, pairs, k * (n - k)


def run_D(n, noexp=False):
    L = list(range(1, n + 1)) + [-i for i in range(n, 0, -1)]
    pos = {l: i for i, l in enumerate(L)}
    N = 2 * n
    s = 1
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
    X = matrix(R, N, N, lambda i, m: u[L[i]] * w[-L[m]] - w[L[i]] * u[-L[m]])
    G = identity_matrix(R, N) + z * X + (0 if noexp else (z ** 2 / 2) * X * X)
    flags = [[pos[j] for j in range(1, i + 1)] for i in range(1, n + 1)] + [[pos[j] for j in range(1, n)] + [pos[-n]]]
    funcs, degs = [], []
    for F in flags:
        byz = zcoeffs(G.matrix_from_rows_and_columns(F, F).det(), R, z)
        degs.append(max(e for e, f in byz.items() if f != 0))
        funcs += [f for e, f in byz.items() if e > 0 and f != 0]
    pairs = [(b[-j], a[j]) for j in oth]
    v = [2] * (n - 2) + [2, 2, 2]     # H_1..H_{n-2}; H_{n-1}H_n; H_n^2; H_{n-1}^2
    return R, funcs, degs, v, pairs, 2 * n - 2


def main():
    a = sys.argv[1:]
    if a[0] == "A":
        R, funcs, degs, v, pairs, N = run_A(int(a[1]), int(a[2]))
        tag = "T^*Gr(%s,%s)" % (a[1], a[2])
    else:
        noexp = "--noexp" in a
        R, funcs, degs, v, pairs, N = run_D(int(a[1]), noexp)
        tag = "T^*Q^%d%s" % (2 * int(a[1]) - 2, " (g = 1 + z x)" if noexp else "")
    print("%s: z-degrees of the minors %s; BFN degrees v = %s; %d non-zero coefficient functions" % (
        tag, degs, v, len(funcs)))
    import random
    random.seed(1)
    vars_ = [p for pr in pairs for p in pr]
    pt = {x: QQ(random.randint(-9, 9)) / random.randint(1, 5) for x in vars_}
    sub = [pt.get(x, 0) for x in R.gens()]
    Jm = matrix(QQ, [[f.derivative(x)(sub) for x in vars_] for f in funcs])
    print("  rank of the Jacobian at a random point: %d (N = dim X = %d)" % (Jm.rank(), N))
    nz = 0
    for f, g in itertools.combinations(funcs, 2):
        br = sum(f.derivative(p) * g.derivative(q) - f.derivative(q) * g.derivative(p) for p, q in pairs)
        if br != 0:
            nz += 1
    print("  pairwise Poisson brackets non-zero: %d of %d" % (nz, len(funcs) * (len(funcs) - 1) // 2))


def kl_examples():
    q = PolynomialRing(ZZ, "q").gen()
    for ct, k in ((["A", 3], 2), (["D", 4], 1)):
        W = WeylGroup(ct, prefix="s")
        amb = W.domain()
        om = amb.fundamental_weights()[k]
        KL = KazhdanLusztigPolynomial(W, q)
        orb = {}
        for w in W:
            orb.setdefault(tuple(w.action(om).to_vector()), []).append(w)
        mx = {mu: max(ws, key=lambda w: w.length()) for mu, ws in orb.items()}
        mn = {mu: min(ws, key=lambda w: w.length()) for mu, ws in orb.items()}
        top = max(mn.values(), key=lambda w: w.length()).length()
        divs = [mu for mu in orb if mn[mu].length() == top - 1]
        base = tuple(om.to_vector())
        for mu in divs:
            print("KL %s omega_%d: Schubert divisor %s, P_{base, divisor}(q) = %s" % (ct, k, mu, KL.P(mx[base], mx[mu])))


if __name__ == "__main__":
    if sys.argv[1] == "KL":
        kl_examples()
    else:
        main()
