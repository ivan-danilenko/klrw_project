"""
23, round 2 -- number of indecomposable projective types of the cup block from the Grothendieck group:
    #types = dim (U(n^-) (x) V(omega) (x) V(omega^*))_0 = sum_{nu in wt V(omega), nu' in wt V(omega^*)} P(nu + nu'),
P = Kostant partition function (dim U(n^-)_{-beta}), all weights of the minuscule representations with multiplicity one.
(Webster: the non-cyclotomic KLRW algebra categorifies U(n^-) (x) V(lambda_1) (x) ... and the classes of its simple modules
form the dual canonical basis [1904.05415, introduction, citing Webmerged Prop. 4.39 and WebCB Th. 8.7]; the cup's types
are all the simples of its block, 21 section 4.2'.)  Pure Python, roots/weights in simple-root coordinates.

    python3 23_count.py
"""
import itertools
from functools import lru_cache
from fractions import Fraction


def cartan(t, n):
    C = [[0] * n for _ in range(n)]
    for i in range(n):
        C[i][i] = 2
    if t == "A":
        for i in range(n - 1):
            C[i][i + 1] = C[i + 1][i] = -1
    elif t == "D":
        for i in range(n - 2):
            C[i][i + 1] = C[i + 1][i] = -1
        C[n - 3][n - 1] = C[n - 1][n - 3] = -1
    elif t == "E":
        # Bourbaki: 1-3-4-5-6(-7-8), 2-4
        edges = [(1, 3), (3, 4), (4, 5), (5, 6), (2, 4)] + ([(6, 7)] if n >= 7 else []) + ([(7, 8)] if n >= 8 else [])
        for a, b in edges:
            C[a - 1][b - 1] = C[b - 1][a - 1] = -1
    return C


def positive_roots(C):
    n = len(C)
    simple = [tuple(1 if j == i else 0 for j in range(n)) for i in range(n)]
    roots = set(simple)
    frontier = list(simple)
    while frontier:
        new = []
        for r in frontier:
            for i in range(n):
                # simply laced: for a positive root r != alpha_i, r + alpha_i is a root iff <r, alpha_i^vee> = -1
                p = sum(r[j] * C[j][i] for j in range(n))
                if p == -1:
                    s = tuple(r[j] + (1 if j == i else 0) for j in range(n))
                    if s not in roots:
                        roots.add(s)
                        new.append(s)
        frontier = new
    nexp = {("A",): n * (n + 1) // 2}
    return sorted(roots)


def weights_minuscule(C, k):
    """weights of V(omega_k) as omega_k - (element of Q+), in simple-root coordinates of omega_k - mu"""
    n = len(C)
    out = {tuple([0] * n)}
    frontier = [tuple([0] * n)]
    # <omega_k - beta, alpha_i^vee> = delta_ik - sum_j beta_j C[j][i]
    while frontier:
        new = []
        for b in frontier:
            for i in range(n):
                pair = (1 if i == k else 0) - sum(b[j] * C[j][i] for j in range(n))
                if pair > 0:          # minuscule: pair = 1, mu - alpha_i is a weight
                    nb = tuple(b[j] + (1 if j == i else 0) for j in range(n))
                    if nb not in out:
                        out.add(nb)
                        new.append(nb)
        frontier = new
    return sorted(out)


def count(t, n, k, kstar):
    C = cartan(t, n)
    R = positive_roots(C)

    @lru_cache(maxsize=None)
    def P(beta, i=0):
        if all(x == 0 for x in beta):
            return 1
        if i >= len(R):
            return 0
        r = R[i]
        tot = 0
        b = list(beta)
        while all(x >= 0 for x in b):
            tot += P(tuple(b), i + 1)
            b = [x - y for x, y in zip(b, r)]
        return tot
    W1 = weights_minuscule(C, k)
    W2 = weights_minuscule(C, kstar)
    top1 = W1[-1] if False else max(W1, key=sum)      # omega - w0 omega
    # nu = omega_k - b1, nu' = omega_kstar - b2;  nu + nu' = (omega_k + omega_kstar) - b1 - b2 in Q+ coordinates:
    # omega_k + omega_kstar = (content of the black strands) = b1max + ... ; we use: nu + nu' = cont - b1 - b2 with
    # cont = the top element of W1 (= omega_k - w0 omega_k = omega_k + omega_kstar), sum over pairs
    cont = max(W1, key=sum)
    tot = 0
    for b1 in W1:
        for b2 in W2:
            beta = tuple(c - x - y for c, x, y in zip(cont, b1, b2))
            if all(x >= 0 for x in beta):
                tot += P(beta)
    return tot, len(W1), sum(cont)


if __name__ == "__main__":
    cases = [("A", 1, 0, 0, "sl_2 w1", 3), ("A", 2, 0, 1, "sl_3 w1", 7), ("A", 3, 0, 2, "sl_4 w1", 15),
             ("A", 3, 1, 1, "sl_4 w2", 34), ("A", 4, 1, 2, "sl_5 w2", 143), ("A", 5, 1, 3, "sl_6 w2", 561),
             ("D", 4, 0, 0, "D_4 w1", 124), ("D", 4, 3, 3, "D_4 w4", 124), ("D", 5, 0, 0, "D_5 w1", 449),
             ("A", 6, 1, 4, "sl_7 w2", 2122),
             ("A", 5, 2, 2, "sl_6 w3 (Gr(3,6))", None), ("D", 5, 4, 3, "D_5 w5 (OGr(5,10))", None),
             ("A", 7, 3, 3, "sl_8 w4 (Gr(4,8))", None), ("E", 6, 0, 5, "E_6 w1 (Cayley plane)", None),
             ("A", 6, 2, 3, "sl_7 w3 (Gr(3,7))", None), ("D", 6, 0, 0, "D_6 w1", None), ("D", 6, 5, 5, "D_6 w6", None)]
    for t, n, k, ks, lab, known in cases:
        c, nw, N = count(t, n, k, ks)
        print("%-24s #weights %3d, dim G/P %2d: sum P(nu + nu') = %8d   %s" % (
            lab, nw, N, c, "" if known is None else ("known %d: %s" % (known, "AGREE" if known == c else "DIFFER"))))
