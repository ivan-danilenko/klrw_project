"""
R24b -- independent recomputation of the table of 24 s7:  C(g, w) = sum_{mu in W w} |W| / |W_{J(mu)}|,
J(mu) = {i : <mu, alpha_i^vee> <= 0}, and #types = dim (U(n^-) (x) V(w) (x) V(w^*))_0 = sum_{mu, nu in W w} P(mu - nu)
(P = Kostant partition function).  Plain python3; own root data (Cartan matrices, Bourbaki numbering), own Weyl orbits,
own |W_J| (type of each component of J), own Kostant partition function (dynamic programming over positive roots).
Also a brute-force cross-check of C for the small cases: enumerate W (as permutations of the orbit W w) and count the
distinct sets w.X_v, with X_v = {T-fixed points of the Schubert variety} = Bruhat interval below v in W w (minuscule:
lambda <= mu in Bruhat order iff mu - lambda in Q_+ along a chain ... here computed as the down-closure under the moves
mu -> mu - alpha_i with <mu, alpha_i^vee> = 1 reversed, i.e. the B-orbit closure combinatorics of a minuscule poset).

    python3 R24b_counts.py
"""
import itertools
from math import factorial
from collections import deque


def cartan(t, n):
    C = [[0] * n for _ in range(n)]
    for i in range(n):
        C[i][i] = 2
    edges = []
    if t == "A":
        edges = [(i, i + 1) for i in range(n - 1)]
    elif t == "D":
        edges = [(i, i + 1) for i in range(n - 2)] + [(n - 3, n - 1)]
    elif t == "E":   # Bourbaki: 1-3-4-5-6-(7)-(8), 2-4
        chain = [0, 2, 3] + list(range(4, n))
        edges = [(chain[k], chain[k + 1]) for k in range(len(chain) - 1)] + [(1, 3)]
    for i, j in edges:
        C[i][j] = C[j][i] = -1
    return C, edges


def weyl_order(t, n):
    return {"A": factorial(n + 1), "D": 2 ** (n - 1) * factorial(n),
            "E": {6: 51840, 7: 2903040, 8: 696729600}.get(n)}[t]


def sub_order(J, edges):
    """|W_J| for a subset J of an ADE diagram: product over components of the order of its type"""
    J = set(J)
    adj = {i: [j for a, b in edges for i2, j in ((a, b), (b, a)) if i2 == i and j in J] for i in J}
    seen, order = set(), 1
    for i in J:
        if i in seen:
            continue
        comp, dq = [], deque([i])
        seen.add(i)
        while dq:
            k = dq.popleft()
            comp.append(k)
            for j in adj[k]:
                if j not in seen:
                    seen.add(j)
                    dq.append(j)
        m = len(comp)
        deg = {k: len(adj[k]) for k in comp}
        br = [k for k in comp if deg[k] == 3]
        if not br:
            order *= factorial(m + 1)
            continue
        c = br[0]
        arms = []
        for j in adj[c]:
            L, prev, cur = 1, c, j
            while True:
                nxt = [x for x in adj[cur] if x != prev]
                if not nxt:
                    break
                prev, cur = cur, nxt[0]
                L += 1
            arms.append(L)
        arms.sort()
        if arms[0] == 1 and arms[1] == 1:
            order *= 2 ** (m - 1) * factorial(m)
        elif arms == [1, 2, 2]:
            order *= 51840
        elif arms == [1, 2, 3]:
            order *= 2903040
        elif arms == [1, 2, 4]:
            order *= 696729600
        else:
            raise ValueError(arms)
    return order


def orbit(C, w):
    n = len(C)
    start = tuple(w)
    seen = {start}
    dq = deque([start])
    while dq:
        mu = dq.popleft()
        for i in range(n):
            a = mu[i]
            if a:
                nu = tuple(mu[j] - a * C[i][j] for j in range(n))   # s_i mu = mu - <mu,a_i^v> alpha_i (alpha_i = row i)
                if nu not in seen:
                    seen.add(nu)
                    dq.append(nu)
    return seen


def to_roots(C, v):
    """fundamental-weight coordinates -> simple-root coordinates (exact rationals via Fraction)"""
    from fractions import Fraction
    n = len(C)
    M = [[Fraction(C[i][j]) for j in range(n)] + [Fraction(v[i])] for i in range(n)]
    # solve sum_i c_i alpha_i = v, alpha_i = row i of C:  C^T c = v (C symmetric)
    for col in range(n):
        piv = next(r for r in range(col, n) if M[r][col] != 0)
        M[col], M[piv] = M[piv], M[col]
        for r in range(n):
            if r != col and M[r][col] != 0:
                f = M[r][col] / M[col][col]
                M[r] = [a - f * b for a, b in zip(M[r], M[col])]
    return [M[i][n] / M[i][i] for i in range(n)]


def positive_roots(C):
    n = len(C)
    simple = [tuple(1 if j == i else 0 for j in range(n)) for i in range(n)]
    roots = set(simple)
    dq = deque(simple)
    while dq:
        r = dq.popleft()
        # <r, alpha_i^vee> = sum_j r_j C[j][i]
        for i in range(n):
            p = sum(r[j] * C[j][i] for j in range(n))
            if p < 0:   # r + alpha_i is a root (simply laced, string length 1)
                s = tuple(r[j] + (1 if j == i else 0) for j in range(n))
                if s not in roots:
                    roots.add(s)
                    dq.append(s)
    return sorted(roots)


def kostant_table(roots, box):
    """P(beta) for all 0 <= beta <= box (componentwise), dynamic programming"""
    n = len(box)
    dims = [b + 1 for b in box]
    size = 1
    for d in dims:
        size *= d
    strides = []
    s = 1
    for d in reversed(dims):
        strides.append(s)
        s *= d
    strides = list(reversed(strides))
    P = [0] * size
    P[0] = 1
    allidx = list(itertools.product(*[range(d) for d in dims]))
    for r in roots:
        if any(r[i] > box[i] for i in range(n)):
            continue
        off = sum(r[i] * strides[i] for i in range(n))
        for idx in allidx:   # lexicographic: idx - r processed before idx
            if all(idx[i] >= r[i] for i in range(n)):
                k = sum(idx[i] * strides[i] for i in range(n))
                P[k] += P[k - off]
    return P, strides


CASES = [("A", 2, 1), ("A", 3, 1), ("A", 3, 2), ("A", 4, 2), ("A", 5, 2), ("D", 4, 1), ("D", 5, 1), ("A", 5, 3),
         ("D", 5, 5), ("A", 7, 4), ("D", 6, 6), ("E", 6, 1), ("E", 7, 7)]
CLAIM = {  # 24 s7 table: (|W|, |W/W_P|, C, #types)
    ("A", 2, 1): (6, 3, 7, 7), ("A", 3, 1): (24, 4, 15, 15), ("A", 3, 2): (24, 6, 33, 34), ("A", 4, 2): (120, 10, 131, 143),
    ("A", 5, 2): (720, 15, 473, 561), ("D", 4, 1): (192, 8, 113, 124), ("D", 5, 1): (1920, 10, 373, 449),
    ("A", 5, 3): (720, 20, 883, 1120), ("D", 5, 5): (1920, 16, 1115, 1630), ("A", 7, 4): (40320, 70, 44929, 97301),
    ("D", 6, 6): (23040, 32, 13349, 32948), ("E", 6, 1): (51840, 27, 16363, 50604), ("E", 7, 7): (2903040, 56, 732949, 15302509)}


def schubert_bruteforce(C, edges, w, Wsize_limit=2000):
    """C by brute force: T-fixed points of X_v = {lambda in W w : lambda reachable from mu = v w by moves
    lambda -> lambda + alpha_i (<lambda, alpha_i^v> = -1)}, i.e. up to the highest weight w (X_e = point = {w}).
    Translate by all w in W (generated as permutations of the orbit) and count distinct subsets."""
    n = len(C)
    orb = sorted(orbit(C, w))
    ix = {m: k for k, m in enumerate(orb)}
    def refl(i, m):
        return tuple(m[j] - m[i] * C[i][j] for j in range(n))
    gens = [tuple(ix[refl(i, m)] for m in orb) for i in range(n)]
    # Schubert fixed-point sets: X_v^T = {lambda : lambda >= mu in the order generated by lambda -> s_i lambda higher}
    def up_closure(mu):
        S = {mu}
        dq = deque([mu])
        while dq:
            l = dq.popleft()
            for i in range(n):
                if l[i] == -1:   # s_i l = l + alpha_i is higher (closer to w)
                    m = refl(i, l)
                    if m not in S:
                        S.add(m)
                        dq.append(m)
        return frozenset(ix[x] for x in S)
    schub = [up_closure(mu) for mu in orb]
    # group W as permutations of the orbit
    ident = tuple(range(len(orb)))
    G = {ident}
    dq = deque([ident])
    while dq:
        g = dq.popleft()
        for s in gens:
            h = tuple(s[g[k]] for k in range(len(orb)))
            if h not in G:
                G.add(h)
                dq.append(h)
    sets = set()
    for g in G:
        for S in schub:
            sets.add(frozenset(g[k] for k in S))
    return len(G), len(sets)


print("%-8s %9s %6s %8s %10s %10s %6s %10s  %s" % ("case", "|W|", "|W/WP|", "2|W/WP|-1", "C", "#types", "C/#", "extra",
                                                  "agrees with 24"))
for t, n, k in CASES:
    C, edges = cartan(t, n)
    w = [1 if i == k - 1 else 0 for i in range(n)]
    orb = orbit(C, w)
    Wo = weyl_order(t, n)
    Cval = 0
    for mu in orb:
        J = [i for i in range(n) if mu[i] <= 0]
        Cval += Wo // sub_order(J, edges)
    # types: sum over mu, nu in orbit of P(mu - nu)
    roots = positive_roots(C)
    diffs = []
    for mu in orb:
        for nu in orb:
            r = to_roots(C, [a - b for a, b in zip(mu, nu)])
            diffs.append(r)
    box = [int(max(d[i] for d in diffs)) for i in range(n)]
    P, strides = kostant_table(roots, box)
    ntypes = 0
    for r in diffs:
        if all(x >= 0 and x.denominator == 1 for x in r):
            ntypes += P[sum(int(r[i]) * strides[i] for i in range(n))]
    claim = CLAIM[(t, n, k)]
    mine = (Wo, len(orb), Cval, ntypes)
    print("%-8s %9d %6d %8d %10d %10d %5.1f%% %10d  %s" % ("%s%d w%d" % (t, n, k), Wo, len(orb), 2 * len(orb) - 1, Cval,
                                                         ntypes, 100.0 * Cval / ntypes, ntypes - Cval,
                                                         "YES" if mine == claim else "NO: 24 has %s" % (claim,)),
          flush=True)
    if Wo <= 2000:
        Wb, Cb = schubert_bruteforce(C, edges, w)
        print("         brute force: |W| = %d, distinct W-translates of Schubert fixed-point sets = %d (%s)" % (
            Wb, Cb, "= C" if Cb == Cval and Wb == Wo else "MISMATCH"), flush=True)
