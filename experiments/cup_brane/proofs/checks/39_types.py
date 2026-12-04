"""
39 -- stage (a): types, states, count of simples, terms (26.6) as stored by 26, 2-path counts.  No product.

count_simples, root_system, weights: COPY of 36_types.py (SHA-256 at copying: see the header line printed), the
number dim (U(n^-) (x) V(omega) (x) V(omega*))_0 = sum_{lambda, mu} K(lambda + mu) from the root system alone.
The types are 26's (26_data/terms_CASE.json): whole types with their whole state, complements with their combination
(first state = source).  Terms m_T(h) = 26's Ext polynomials (26.6), completed by palindromicity m_T(h) = m_T(2N - h).
2-paths from the arrow list (39_data/cartan_CASE.json.gz if present, else 26's arrow list).

    python3 39_types.py CASE [--pred FILE]
"""
import os
import sys
import json
import gzip
import hashlib
import itertools
from fractions import Fraction
from functools import lru_cache
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
CASES = {"A3_w2": ("A", 3), "A4_w2": ("A", 4), "A5_w2": ("A", 5), "A5_w3": ("A", 5), "D4_w1": ("D", 4),
         "D5_w1": ("D", 5), "D6_w1": ("D", 6), "A6_w3": ("A", 6)}


def root_system(ct):
    typ, n = ct
    if typ == "D":
        dim = n
        e = lambda i: tuple(1 if k == i else 0 for k in range(dim))  # noqa: E731
        add = lambda a, b, s=1: tuple(x + s * y for x, y in zip(a, b))  # noqa: E731
        pos = []
        for i in range(n):
            for j in range(i + 1, n):
                pos.append(add(e(i), e(j), -1))
                pos.append(add(e(i), e(j)))
        simple = [add(e(k), e(k + 1), -1) for k in range(n - 1)] + [add(e(n - 2), e(n - 1))]
        return dim, pos, simple
    if typ == "A":
        dim = n + 1
        pos = [tuple((1 if k == i else 0) - (1 if k == j else 0) for k in range(dim)) for i in range(dim)
               for j in range(i + 1, dim)]
        simple = [tuple((1 if k == i else 0) - (1 if k == i + 1 else 0) for k in range(dim)) for i in range(n)]
        return dim, pos, simple
    raise ValueError(ct)


def weights(case):
    typ, n = CASES[case]
    k = int(case.split("_w")[1])
    if typ == "D" and k == 1:
        W = []
        for i in range(n):
            for s in (1, -1):
                W.append(tuple(s if j == i else 0 for j in range(n)))
        return W, W
    if typ == "A":
        dim = n + 1

        def lam(kk):
            out = []
            for S in itertools.combinations(range(dim), kk):
                out.append(tuple(Fraction(1 if j in S else 0) - Fraction(kk, dim) for j in range(dim)))
            return out
        return lam(k), lam(dim - k)
    raise NotImplementedError(case)


def count_simples(case):
    ct = CASES[case]
    dim, pos, simple = root_system(ct)
    Wl, Wm = weights(case)
    F = Fraction
    n = len(simple)
    M = [[F(simple[k][i]) for k in range(n)] for i in range(dim)]

    def coords(g):
        A = [row[:] + [F(g[i])] for i, row in enumerate(M)]
        r = 0
        piv = []
        for c in range(n):
            pr = next((i for i in range(r, dim) if A[i][c] != 0), None)
            if pr is None:
                continue
            A[r], A[pr] = A[pr], A[r]
            iv = 1 / A[r][c]
            A[r] = [x * iv for x in A[r]]
            for i in range(dim):
                if i != r and A[i][c] != 0:
                    f = A[i][c]
                    A[i] = [x - f * y for x, y in zip(A[i], A[r])]
            piv.append(c)
            r += 1
        for i in range(r, dim):
            if A[i][n] != 0:
                return None
        out = [F(0)] * n
        for i, c in enumerate(piv):
            out[c] = A[i][n]
        return tuple(out)
    posc = [coords(b) for b in pos]
    assert all(all(x >= 0 and x.denominator == 1 for x in c) for c in posc)
    posc = [tuple(int(x) for x in c) for c in posc]

    @lru_cache(maxsize=None)
    def K(g, i):
        if all(x == 0 for x in g):
            return 1
        if i == len(posc) or any(x < 0 for x in g):
            return 0
        tot = K(g, i + 1)
        g2 = tuple(a - b for a, b in zip(g, posc[i]))
        if all(x >= 0 for x in g2):
            tot += K(g2, i)
        return tot
    total = 0
    for la in Wl:
        for mu in Wm:
            g = coords(tuple(a + b for a, b in zip(la, mu)))
            if g is None or any(x < 0 or x.denominator != 1 for x in g):
                continue
            total += K(tuple(int(x) for x in g), 0)
    return total


def main():
    case = sys.argv[1]
    if "--pred" in sys.argv:
        pf = sys.argv[sys.argv.index("--pred") + 1]
        data = open(pf, "rb").read()
        print("# PREDICTION FILE %s SHA-256 %s" % (pf, hashlib.sha256(data).hexdigest()))
        for line in data.decode().splitlines():
            print("   | " + line)
    src = open(os.path.join(HERE, "36_types.py"), "rb").read()
    print("# count_simples copied from 36_types.py, SHA-256 %s" % hashlib.sha256(src).hexdigest())
    tl = json.load(open(os.path.join(HERE, "26_data", "terms_%s.json" % case)))
    ty = tl["types"]
    n = len(ty)
    nW = sum(1 for t in ty if t["member"])
    ns = count_simples(case)
    print("types %d (whole %d, complements %d); number of simples from the root system %d: %s" % (
        n, nW, n - nW, ns, "EQUAL" if ns == n else "DIFFERENT"))
    cov = tl["cover_type"]
    print("cover type %d, state %s; run-free: %s" % (cov, ty[cov]["member"] or ty[cov]["combination"][0][0],
                                                   all(a != b for a, b in zip(ty[cov]["member"].split(),
                                                                               ty[cov]["member"].split()[1:]))))
    Nd = tl.get("N") or (len(ty[cov]["ext"]) - 1)
    full = tl.get("terms_by_h_full")
    hmax_c = len(ty[0]["ext"]) - 1
    # terms per type, completed by palindromicity (m_T(h) = m_T(2N - h))
    twoN = 2 * tl["N"] if "N" in tl else None
    tot = Counter()
    for t in ty:
        e = t["ext"]
        for h, m in enumerate(e):
            tot[h] += m
            if twoN is not None and twoN - h > hmax_c:
                tot[twoN - h] += m
    byh = [tot[h] for h in range(max(tot) + 1)]
    print("terms by h (26's ext, completed by palindromicity): %s; total %d" % (byh, sum(byh)))
    if full:
        print("   = 26's terms_by_h_full: %s" % (byh == full))
    print("cover row: %s" % ty[cov]["ext"])
    combos = Counter(len(t["combination"]) for t in ty if not t["member"])
    print("complement combinations: number of states min %d max %d" % (min(combos), max(combos)) if combos else
          "no complements")
    # 2-paths
    p39 = os.path.join(HERE, "39_data", "cartan_%s.json.gz" % case)
    p26 = os.path.join(HERE, "26_data", "arrows_%s.json.gz" % case)
    src = p39 if os.path.exists(p39) else p26
    arrows = [tuple(a) for a in json.load(gzip.open(src, "rt"))["arrows"]]
    out = defaultdict(list)
    for a, b in arrows:
        out[a].append(b)
    nb = Counter()
    npaths = 0
    for T in range(n):
        for U in out[T]:
            for V in out[U]:
                nb[(T, V)] += 1
                npaths += 1
    indeg = Counter(b for a, b in arrows)
    print("arrows (%s): %d, with a complement end %d; 2-paths %d in %d blocks (T = V included: %d diagonal); max "
          "out-degree %d, max in-degree %d" % (os.path.basename(src), len(arrows),
                                              sum(1 for a, b in arrows if not (ty[a]["member"] and ty[b]["member"])),
                                              npaths, len(nb), sum(1 for (a, b) in nb if a == b),
                                              max(len(v) for v in out.values()), max(indeg.values())))


if __name__ == "__main__":
    main()
