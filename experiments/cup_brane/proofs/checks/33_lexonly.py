#!/usr/bin/env python3
"""33 -- does the highest-word (lexicographic) bound alone force the peeling certificate for roots with >= 2 coefficients >= 2?
Pat_lex := {c >= 0 with the degree of gamma and x^c <= l(gamma)} (no module input).  Answer: no (Conjecture 33.C needs module input).
    python3 33_lexonly.py"""
# Is the lexicographic bound alone (all c >= 0 with the right degree and x^c <= l(gamma)) enough for the peeling?
import sys, importlib, itertools, random
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
L = importlib.import_module("33_lib")
def patlex(S, w):
    R = L.runs(w); xs = [x for x, _ in R]; b = len(xs)
    target = L.content(w, S.n)
    out = []
    # enumerate c with sum over positions of each letter fixed
    pos = {}
    for k, x in enumerate(xs): pos.setdefault(x, []).append(k)
    choices = []
    for x, ks in pos.items():
        tot = target[x - 1]
        comps = [c for c in itertools.product(range(tot + 1), repeat=len(ks)) if sum(c) == tot]
        choices.append((ks, comps))
    for combo in itertools.product(*[c for _, c in choices]):
        c = [0] * b
        for (ks, _), cc in zip(choices, combo):
            for k, v in zip(ks, cc): c[k] = v
        u = tuple(x for x, v in zip(xs, c) for _ in range(v))
        if S.A.key(u) <= S.A.key(w): out.append(tuple(c))
    return set(out)
for t, n, samp in [("D", 7, None), ("E", 6, None)]:
    orders = list(itertools.permutations(range(1, n + 1)))
    if samp: random.Random(1).shuffle(orders); orders = orders[:samp]
    fail = 0; tot = 0; ex = None
    for o in orders:
        S = L.System(t, n, o)
        for r in S.roots:
            if sum(r) == 1 or sum(1 for x in r if x >= 2) < 2: continue
            tot += 1
            w = S.lyn[r]; a = tuple(k for _, k in L.runs(w))
            P = patlex(S, w)
            ok, _ = L.peel_certificate(P, a)
            if not ok:
                fail += 1
                if ex is None: ex = (o, r, w, len(P))
    print(t, n, "roots with >= 2 coefficients >= 2 tested:", tot, "lex-only peeling fails:", fail, ex, flush=True)
