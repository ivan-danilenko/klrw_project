#!/usr/bin/env python3
"""
R29 Part 2(c): combinatorial condition (M) for the extremal-word route to Conjecture 29.A:
  for every positive root beta and m >= 1 (with m*beta <= nu of the case, or m <= MMAX), the KR word l(beta)^m is the
  lexicographically SMALLEST good word (= KR word i_sigma, sigma a Kostant partition) of degree m*beta.
Good Lyndon words by Leclerc's recursion (own code, as in R29_lead.py); several alphabet orders.
    python3 R29_minword.py
"""
import sys, os, itertools, random
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from R29_lib import cartan, CASES

def run(t, n, alpha, mmax=3, nu=None):
    C = cartan(t, n)
    rank = {c: i for i, c in enumerate(alpha)}
    wk = lambda w: tuple(rank[x] for x in w)
    simple = [tuple(int(i == j) for j in range(n)) for i in range(n)]
    roots = set(simple); fr = list(simple)
    while fr:
        new = []
        for r in fr:
            for i in range(n):
                if sum(r[j] * C[j][i] for j in range(n)) == -1:
                    nr = tuple(r[j] + (j == i) for j in range(n))
                    if nr not in roots: roots.add(nr); new.append(nr)
        fr = new
    roots = sorted(roots, key=lambda r: (sum(r), r))
    lyn = {}
    for r in roots:
        if sum(r) == 1: lyn[r] = (r.index(1) + 1,); continue
        best = None
        for b1 in roots:
            b2 = tuple(r[j] - b1[j] for j in range(n))
            if b2 in lyn and b1 in lyn and wk(lyn[b1]) < wk(lyn[b2]):
                w = lyn[b1] + lyn[b2]
                if best is None or wk(w) > wk(best): best = w
        lyn[r] = best
    def kostant(beta):
        out = []
        def rec(rem, start, acc):
            if not any(rem): out.append(tuple(acc)); return
            for ri in range(start, len(roots)):
                r = roots[ri]
                if all(r[j] <= rem[j] for j in range(n)):
                    acc.append(ri); rec(tuple(rem[j] - r[j] for j in range(n)), ri, acc); acc.pop()
        rec(tuple(beta), 0, [])
        return out
    def kr(pi):
        cnt = Counter(pi)
        bl = sorted(((lyn[roots[ri]], m) for ri, m in cnt.items()), key=lambda wm: wk(wm[0]), reverse=True)
        return tuple(x for w, m in bl for _ in range(m) for x in w)
    bad, tot = [], 0
    rep = Counter()
    for r in roots:
        for m in range(1, mmax + 1):
            mb = tuple(m * x for x in r)
            if nu is not None and any(mb[j] > nu[j] for j in range(n)): continue
            words = [kr(pi) for pi in kostant(mb)]
            tot += 1
            mn = min(words, key=wk)
            if mn != lyn[r] * m: bad.append((r, m, lyn[r], mn))
            # adjacent equal letters inside l(beta)
            if any(a == b for a, b in zip(lyn[r], lyn[r][1:])): rep[r] += 1
    return tot, bad, len(rep)

for name in ["A5_w3", "D5_w5", "D6_w6", "A6_w3", "E6_w1", "A7_w4"]:
    t, n, k, ks = CASES[name]
    import R29_lib
    nu = R29_lib.Case(name).nu
    orders = [tuple(range(1, n + 1)), tuple(range(n, 0, -1))]
    rng = random.Random(3)
    for _ in range(3):
        o = list(range(1, n + 1)); rng.shuffle(o); orders.append(tuple(o))
    for o in orders:
        tot, bad, nrep = run(t, n, o, mmax=6, nu=nu)
        print("%-6s alphabet %-22s (root, m) pairs with m*root <= nu: %3d; l^m NOT minimal: %d %s; roots with adjacent equal letters in l: %d" % (
            name, o, tot, len(bad), bad[:2], nrep), flush=True)
