"""
27 -- shared helpers: root systems (simply laced), minuscule weights, q-Kostant partition functions,
loading the per-type Ext polynomials of front 26 (`26_data/terms_CASE.json`).

Pure python3.  Roots and weights in simple-root coordinates (weights of V(omega) written as omega - beta, beta in Q+).

CASES: key -> (type, rank, k (0-based node of omega), k* (0-based node of omega^*), N = dim G/P)
"""
import json, gzip, os
from functools import lru_cache

HERE = os.path.dirname(os.path.abspath(__file__))

CASES = {
    # key        type rank  k  kstar  N
    "A1_w1": ("A", 1, 0, 0, 1),
    "A2_w1": ("A", 2, 0, 1, 2),
    "A3_w1": ("A", 3, 0, 2, 3),
    "A4_w1": ("A", 4, 0, 3, 4),
    "A3_w2": ("A", 3, 1, 1, 4),
    "A4_w2": ("A", 4, 1, 2, 6),
    "A5_w2": ("A", 5, 1, 3, 8),
    "A6_w2": ("A", 6, 1, 4, 10),
    "A5_w3": ("A", 5, 2, 2, 9),
    "A6_w3": ("A", 6, 2, 3, 12),
    "A7_w4": ("A", 7, 3, 3, 16),
    "D4_w1": ("D", 4, 0, 0, 6),
    "D5_w1": ("D", 5, 0, 0, 8),
    "D6_w1": ("D", 6, 0, 0, 10),
    "D5_w5": ("D", 5, 4, 3, 10),   # omega_5^* = omega_4 for D_5
    "D6_w6": ("D", 6, 5, 5, 15),
    "E6_w1": ("E", 6, 0, 5, 16),
}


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
                p = sum(r[j] * C[j][i] for j in range(n))
                if p == -1:
                    s = tuple(r[j] + (1 if j == i else 0) for j in range(n))
                    if s not in roots:
                        roots.add(s)
                        new.append(s)
        frontier = new
    return sorted(roots, key=lambda r: (sum(r), r))


def minuscule_betas(C, k):
    """weights of V(omega_k) as omega_k - beta; returns the list of beta (tuples), BFS order (by height)"""
    n = len(C)
    out = [tuple([0] * n)]
    seen = set(out)
    frontier = list(out)
    while frontier:
        new = []
        for b in frontier:
            for i in range(n):
                pair = (1 if i == k else 0) - sum(b[j] * C[j][i] for j in range(n))
                if pair > 0:
                    nb = tuple(b[j] + (1 if j == i else 0) for j in range(n))
                    if nb not in seen:
                        seen.add(nb)
                        out.append(nb)
                        new.append(nb)
        frontier = new
    return out


def omega_in_roots(C, k):
    """omega_k in simple-root coordinates (Fractions): C^{-1} e_k (C symmetric)"""
    from fractions import Fraction
    n = len(C)
    M = [[Fraction(C[i][j]) for j in range(n)] + [Fraction(1 if i == k else 0)] for i in range(n)]
    for c in range(n):
        p = next(r for r in range(c, n) if M[r][c] != 0)
        M[c], M[p] = M[p], M[c]
        pv = M[c][c]
        M[c] = [x / pv for x in M[c]]
        for r in range(n):
            if r != c and M[r][c] != 0:
                f = M[r][c]
                M[r] = [a - f * b for a, b in zip(M[r], M[c])]
    return [M[i][n] for i in range(n)]


def nu_of(C, k, ks):
    """nu = omega + omega^* in simple-root coordinates (integers)"""
    a = omega_in_roots(C, k)
    b = omega_in_roots(C, ks)
    s = [x + y for x, y in zip(a, b)]
    assert all(x.denominator == 1 for x in s)
    return tuple(int(x) for x in s)


def poly_add(a, b):
    n = max(len(a), len(b))
    return [(a[i] if i < len(a) else 0) + (b[i] if i < len(b) else 0) for i in range(n)]


def poly_mul(a, b):
    if not a or not b:
        return []
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                if y:
                    out[i + j] += x * y
    return out


def trim(p):
    p = list(p)
    while p and p[-1] == 0:
        p.pop()
    return p


def make_qkostant(roots):
    """returns P(beta) -> polynomial list in q, coefficient of q^m = number of Kostant partitions of beta with m parts"""
    R = list(roots)

    @lru_cache(maxsize=None)
    def P(beta, i):
        # partitions of beta using roots R[i:], beta tuple
        if all(x == 0 for x in beta):
            return (1,)
        if any(x < 0 for x in beta):
            return ()
        if i == len(R):
            return ()
        r = R[i]
        res = []
        m = 0
        b = beta
        while all(x >= 0 for x in b):
            sub = P(b, i + 1)
            if sub:
                res = poly_add(res, [0] * m + list(sub))
            m += 1
            b = tuple(x - y for x, y in zip(b, r))
        return tuple(trim(res))

    return lambda beta: list(P(tuple(beta), 0))


def load_terms(case):
    """front 26's per-type Ext polynomials (list of coefficient lists, index h); palindromic completion for
    files truncated at hmax (26_thresh.py), using Ext_T(t) = t^{2N} Ext_T(1/t) (26 Prop. 26.13)."""
    fn = os.path.join(HERE, "26_data", "terms_%s.json" % case)
    d = json.load(open(fn))
    N = CASES[case][4]
    out = []
    for T in d["types"]:
        e = list(T["ext"])
        e = e + [0] * (2 * N + 1 - len(e)) if len(e) < 2 * N + 1 else e[: 2 * N + 1]
        hmax = d.get("hmax", 2 * N)
        if hmax < 2 * N:
            # complete by palindromicity around N
            for h in range(hmax + 1, 2 * N + 1):
                e[h] = e[2 * N - h]
        out.append(e)
    return d, out
