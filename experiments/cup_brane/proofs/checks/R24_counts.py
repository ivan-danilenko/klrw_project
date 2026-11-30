#!/usr/bin/env python3
"""
R24 -- independent recount of the table under 24 Prop. 24.6:
    #types = dim (U(n^-) (x) V(omega) (x) V(omega^*))_0 = sum_{mu in W omega, mu' in W omega^*} P(mu + mu')
(P = Kostant partition function; minuscule => weights = W-orbit, multiplicity one), and 2|W/W_P| - 1.
Plain python3, own root system code from the Cartan matrix; memory << 1 GB.
"""
import sys
from fractions import Fraction
from functools import lru_cache


def cartan(t, n):
    C = [[2 if i == j else 0 for j in range(n)] for i in range(n)]
    if t == "A":
        E = [(i, i + 1) for i in range(n - 1)]
    elif t == "D":
        E = [(i, i + 1) for i in range(n - 2)] + [(n - 3, n - 1)]
    elif t == "E":          # Bourbaki: 1-3-4-5-6(-7), 2-4
        E = [(0, 2), (2, 3), (3, 4), (1, 3)] + [(k, k + 1) for k in range(4, n - 1)]
    for a, b in E:
        C[a][b] = C[b][a] = -1
    return C


def positive_roots(C):
    n = len(C)
    roots = [tuple(1 if j == i else 0 for j in range(n)) for i in range(n)]
    S = set(roots)
    fr = list(roots)
    while fr:
        nx = []
        for r in fr:
            for i in range(n):
                # <r, alpha_i^vee> = sum_j r_j C[j][i]; simply laced: r + alpha_i is a root iff <r,a_i> = -1
                p = sum(r[j] * C[j][i] for j in range(n))
                if p < 0:
                    s = tuple(r[j] + (1 if j == i else 0) for j in range(n))
                    if s not in S:
                        S.add(s)
                        nx.append(s)
        fr = nx
    return sorted(S)


def orbit(C, w):
    n = len(C)
    seen = {tuple(w)}
    fr = [tuple(w)]
    while fr:
        nx = []
        for v in fr:
            for i in range(n):
                if v[i] != 0:
                    u = tuple(v[j] - v[i] * C[i][j] for j in range(n))
                    if u not in seen:
                        seen.add(u)
                        nx.append(u)
        fr = nx
    return seen


def inv(M):
    n = len(M)
    A = [[Fraction(M[i][j]) for j in range(n)] + [Fraction(int(i == j)) for j in range(n)] for i in range(n)]
    for c in range(n):
        p = next(r for r in range(c, n) if A[r][c] != 0)
        A[c], A[p] = A[p], A[c]
        pv = A[c][c]
        A[c] = [x / pv for x in A[c]]
        for r in range(n):
            if r != c and A[r][c] != 0:
                f = A[r][c]
                A[r] = [a - f * b for a, b in zip(A[r], A[c])]
    return [row[n:] for row in A]


def count(t, n, k, kstar):
    C = cartan(t, n)
    R = positive_roots(C)
    Ci = inv(C)

    def to_roots(lam):                         # lam in fundamental-weight coords -> simple-root coords
        return tuple(sum(Fraction(lam[i]) * Ci[i][j] for i in range(n)) for j in range(n))
    w = [0] * n
    w[k - 1] = 1
    ws = [0] * n
    ws[kstar - 1] = 1
    O1 = orbit(C, w)
    O2 = orbit(C, ws)
    # dual check: O2 = -O1
    assert O2 == set(tuple(-x for x in v) for v in O1), "omega^* mismatch"

    targets = []
    for a in O1:
        for b in O2:
            g = to_roots([x + y for x, y in zip(a, b)])
            if all(x.denominator == 1 and x >= 0 for x in g):
                targets.append(tuple(int(x) for x in g))
    top = [max(g[j] for g in targets) for j in range(n)]
    # Kostant partition function on the box [0, top] by unbounded knapsack over the positive roots (small memory)
    strides = [1] * n
    for j in range(n - 2, -1, -1):
        strides[j] = strides[j + 1] * (top[j + 1] + 1)
    size = strides[0] * (top[0] + 1)
    f = [0] * size
    f[0] = 1
    import itertools
    pts = list(itertools.product(*[range(t_ + 1) for t_ in top]))      # lexicographic = increasing flat index
    for r in R:
        if any(r[j] > top[j] for j in range(n)):
            continue
        off = sum(r[j] * strides[j] for j in range(n))
        for p in pts:
            if all(p[j] >= r[j] for j in range(n)):
                idx = sum(p[j] * strides[j] for j in range(n))
                f[idx] += f[idx - off]
    tot = sum(f[sum(g[j] * strides[j] for j in range(n))] for g in targets)
    return len(O1), tot


CASES = [("sl_4 w2", "A", 3, 2, 2, 34), ("sl_5 w2", "A", 4, 2, 3, 143), ("sl_6 w2", "A", 5, 2, 4, 561),
         ("D_4 w1", "D", 4, 1, 1, 124), ("D_5 w1", "D", 5, 1, 1, 449), ("sl_6 w3", "A", 5, 3, 3, 1120),
         ("D_5 w5", "D", 5, 5, 4, 1630), ("sl_8 w4", "A", 7, 4, 4, 97301), ("D_6 w6", "D", 6, 6, 6, 32948),
         ("E_6 w1", "E", 6, 1, 6, 50604), ("E_7 w7", "E", 7, 7, 7, None)]

if __name__ == "__main__":
    for name, t, n, k, ks, claimed in CASES:
        dimV, tot = count(t, n, k, ks)
        print("%-8s dim V = %3d  2|W/W_P|-1 = %3d   #types = %7d   claimed in 24: %s   %s" % (
            name, dimV, 2 * dimV - 1, tot, claimed, "" if claimed is None else ("OK" if claimed == tot else "MISMATCH")))
        sys.stdout.flush()
