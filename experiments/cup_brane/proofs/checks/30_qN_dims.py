"""Front 30, sanity check (S1) of the quantum step q_N (30_canonical_basis_proof.md, Lemma 30.5).

q_N : (f (x) V(w) (x) V(w*))_0  ->  (V(N lam0) (x) V(w) (x) V(w*))_{N lam0},   y (x) m  |->  y v_{N lam0} (x) m.

Claim checked: with lam0 = rho, q_N is a bijection of weight spaces as soon as N >= max_i nu_i, nu = w + w*
(root coordinates); i.e. dim V(N rho)_{N rho - beta} = P(beta) (Kostant partition function) for every beta = lam + mu,
lam in wt V(w), mu in wt V(w*), lam + mu >= 0.  dim V(lam)_{lam-beta} by Kostant's multiplicity formula
  dim V(lam)_{lam-beta} = sum_{w in W} sign(w) P(w(lam+rho) - (lam+rho) + beta).
Also prints dim 𝕍_0 = sum P(lam+mu) (should be 34, 124, 143, 1120, 1630 for the cases below) and, for small N,
the dimension of the target weight space (expected to be smaller below the threshold).

Plain python3, no sage, a few seconds.  Usage: python3 -I proofs/checks/30_qN_dims.py
"""
import itertools
from functools import lru_cache


def cartan(typ, n):
    C = [[0] * n for _ in range(n)]
    for i in range(n):
        C[i][i] = 2
    if typ == "A":
        for i in range(n - 1):
            C[i][i + 1] = C[i + 1][i] = -1
    elif typ == "D":
        for i in range(n - 2):
            C[i][i + 1] = C[i + 1][i] = -1
        C[n - 3][n - 1] = C[n - 1][n - 3] = -1  # node n-1 (0-based n-1) attached to n-3
    else:
        raise ValueError(typ)
    return C


def positive_roots(C):
    n = len(C)
    roots = [tuple(1 if j == i else 0 for j in range(n)) for i in range(n)]
    seen = set(roots)
    frontier = list(roots)
    while frontier:
        new = []
        for r in frontier:
            for i in range(n):
                # <r, alpha_i^vee> = sum_j r_j C[i][j]  (symmetric Cartan matrix)
                p = sum(r[j] * C[i][j] for j in range(n))
                if p < 0:  # r + alpha_i is a root for simply-laced when <r,alpha_i^vee> = -1
                    s = tuple(r[j] + (1 if j == i else 0) for j in range(n))
                    if s not in seen:
                        seen.add(s)
                        new.append(s)
        frontier = new
    return sorted(seen)


def make_kostant(posroots):
    posroots = tuple(posroots)

    @lru_cache(maxsize=None)
    def P(gamma, k=0):
        # number of ways to write gamma as N-combination of posroots[k:]
        if all(g == 0 for g in gamma):
            return 1
        if k == len(posroots) or any(g < 0 for g in gamma):
            return 0
        r = posroots[k]
        tot = 0
        g = gamma
        while all(x >= 0 for x in g):
            tot += P(g, k + 1)
            g = tuple(a - b for a, b in zip(g, r))
        return tot

    return lambda gamma: P(tuple(gamma), 0)


def weyl_orbit_signed(C, lam_rho):
    """All (w(lam+rho), sign(w)) for w in W, lam+rho regular dominant (fundamental-weight coords)."""
    n = len(C)
    start = tuple(lam_rho)
    out = {start: 1}
    frontier = [start]
    while frontier:
        new = []
        for x in frontier:
            for i in range(n):
                if x[i] == 0:
                    continue
                # s_i x = x - x_i alpha_i ; alpha_i in fundamental-weight coords = row i of C
                y = tuple(x[j] - x[i] * C[i][j] for j in range(n))
                if y not in out:
                    out[y] = -out[x]
                    new.append(y)
        frontier = new
    return out


def fw_to_root(C, x):
    """weight in fundamental-weight coordinates -> root coordinates (rational; integral on the root lattice)."""
    from fractions import Fraction
    n = len(C)
    # solve C^T r = x  (alpha_i = sum_j C[i][j] w_j  => weight = sum r_i alpha_i has fw-coords sum_i r_i C[i][j])
    M = [[Fraction(C[i][j]) for i in range(n)] + [Fraction(x[j])] for j in range(n)]
    for col in range(n):
        piv = next(r for r in range(col, n) if M[r][col] != 0)
        M[col], M[piv] = M[piv], M[col]
        for r in range(n):
            if r != col and M[r][col] != 0:
                f = M[r][col] / M[col][col]
                M[r] = [a - f * b for a, b in zip(M[r], M[col])]
    return [M[i][n] / M[i][i] for i in range(n)]


def minuscule_weights(C, k):
    """Weights of the minuscule module V(omega_k) (fw coords), by the Weyl orbit of omega_k."""
    n = len(C)
    w = tuple(1 if j == k else 0 for j in range(n))
    orb = {w}
    frontier = [w]
    while frontier:
        new = []
        for x in frontier:
            for i in range(n):
                if x[i] != 0:
                    y = tuple(x[j] - x[i] * C[i][j] for j in range(n))
                    if y not in orb:
                        orb.add(y)
                        new.append(y)
        frontier = new
    return sorted(orb)


def run(name, typ, n, k, kstar, Nmax=4):
    C = cartan(typ, n)
    pos = positive_roots(C)
    P = make_kostant(pos)
    W1 = minuscule_weights(C, k)
    W2 = minuscule_weights(C, kstar)
    betas = []
    for a in W1:
        for b in W2:
            s = [x + y for x, y in zip(a, b)]
            r = fw_to_root(C, s)
            if all(x.denominator == 1 and x >= 0 for x in r):
                betas.append(tuple(int(x) for x in r))
    nu = [int(x) for x in fw_to_root(C, [(1 if j == k else 0) + (1 if j == kstar else 0) for j in range(n)])]
    dimV0 = sum(P(b) for b in betas)
    thr = max(nu)
    print(f"{name}: nu = {nu}, #pairs (lam,mu) with lam+mu >= 0: {len(betas)}, dim V_0 = sum P(lam+mu) = {dimV0}; "
          f"predicted threshold N >= max nu_i = {thr}")
    rho = [1] * n
    for N in range(1, Nmax + 1):
        lam = [N * r for r in rho]
        orb = weyl_orbit_signed(C, [l + 1 for l in lam])
        lam_rho_root = fw_to_root(C, [l + 1 for l in lam])
        orb_root = [(tuple(a - b for a, b in zip(fw_to_root(C, x), lam_rho_root)), s) for x, s in orb.items()]
        tot = 0
        bad = []
        for b in betas:
            m = 0
            for d, s in orb_root:  # d = w(lam+rho) - (lam+rho), root coords (<= 0)
                g = [int(x + y) for x, y in zip(d, b)]
                if all(x >= 0 for x in g):
                    m += s * P(g)
            tot += m
            if m != P(b):
                bad.append((b, m, P(b)))
        flag = "bijective" if tot == dimV0 and not bad else "NOT bijective"
        print(f"   N={N}: dim (V(N rho) x V x V*)_(N rho) = {tot}  ({flag}; {len(bad)} weights beta with dim < P(beta))")
        if N >= thr and bad:
            print("   !!! PREDICTION FAILED at N =", N, bad[:5])
    return dimV0


if __name__ == "__main__":
    # (name, type, rank, k, k*)  0-based nodes; D_n: nodes 0..n-1 with n-2, n-1 the spin nodes
    run("sl_4 w_2", "A", 3, 1, 1)
    run("D_4 w_1", "D", 4, 0, 0)
    run("sl_5 w_2", "A", 4, 1, 2)
    run("sl_6 w_2", "A", 5, 1, 3)
    run("D_5 w_1", "D", 5, 0, 0)
    run("sl_6 w_3", "A", 5, 2, 2)
    run("D_5 w_5", "D", 5, 4, 3)
