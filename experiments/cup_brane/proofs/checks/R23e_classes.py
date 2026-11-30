#!/usr/bin/env python3
"""
R23e -- number of invertible-swap classes of the block states (black c, c' different and non-adjacent; red W_k and black
c != k: psi^2 = 1, degree 0), i.e. the number of states at which an exactness check of e_s P_. has to be run; and in how many
classes the random states of 23 section 18.6 lie.   python3 R23e_classes.py
"""
import json, itertools, random, os
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
CASES = {"A3_w2": ("A", "W2 2 1 3 2 W2"), "D4_w1": ("D", "1 1 W1 2 3 4 2 W1"), "A4_w2": ("A", "1 2 W2 2 3 W3 4 3")}


def adj(t, c, e):
    return abs(c - e) == 1 if t == "A" else (c == 2) != (e == 2)


for case, (t, word) in CASES.items():
    toks = word.split()
    reds = [x for x in toks if x[0] == "W"]
    blacks = sorted(x for x in toks if x[0] != "W")
    n = len(toks)
    states = set()
    for rp in itertools.combinations(range(n), len(reds)):
        for w in set(itertools.permutations(blacks)):
            s, wi, ri = [], 0, 0
            for p in range(n):
                if p in rp:
                    s.append(reds[ri]); ri += 1
                else:
                    s.append(w[wi]); wi += 1
            states.add(tuple(s))
    par = {s: s for s in states}

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    for s in states:
        for i in range(n - 1):
            x, y = s[i], s[i + 1]
            ok = False
            if x[0] == "W" and y[0] == "W":
                ok = False
            elif x[0] == "W" or y[0] == "W":
                r, b = (x, y) if x[0] == "W" else (y, x)
                ok = int(r[1:]) != int(b)
            else:
                ok = x != y and not adj(t, int(x), int(y))
            if ok:
                s2 = list(s); s2[i], s2[i + 1] = y, x
                par[find(s)] = find(tuple(s2))
    cls = Counter(find(s) for s in states)
    chars = json.load(open(os.path.join(HERE, "23_data", "chars_%s.json" % case)))
    cover = [nm for nm, c in chars["components"].items() if c["codim"] == 0][0]
    supp = set(tuple(x.split()) for x in chars["chars"][cover])
    suppcls = set(find(s) for s in supp)
    print("%s: %d states, %d invertible-swap classes (largest %d); support of ch(L): %d states in %d classes" % (
        case, len(states), len(cls), max(cls.values()), len(supp), len(suppcls)))


# --- how many distinct classes do 23's sampled states (23_exactK.py --states random:N, seed 1) cover?
def sampled_classes(case, N):
    import random as _r
    t, word = CASES[case]
    toks = word.split(); reds = [x for x in toks if x[0] == "W"]; blacks = sorted(x for x in toks if x[0] != "W"); n = len(toks)
    states = set()
    for rp in itertools.combinations(range(n), len(reds)):
        for w in set(itertools.permutations(blacks)):
            s, wi, ri = [], 0, 0
            for p in range(n):
                if p in rp:
                    s.append(reds[ri]); ri += 1
                else:
                    s.append(w[wi]); wi += 1
            states.add(" ".join(s))
    par = {s: s for s in states}

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    for s in states:
        tk = s.split()
        for i in range(n - 1):
            x, y = tk[i], tk[i + 1]
            if x[0] == "W" and y[0] == "W":
                continue
            if x[0] == "W" or y[0] == "W":
                r_, b = (x, y) if x[0] == "W" else (y, x)
                ok = int(r_[1:]) != int(b)
            else:
                ok = x != y and not adj(t, int(x), int(y))
            if ok:
                t2 = list(tk); t2[i], t2[i + 1] = y, x
                par[find(s)] = find(" ".join(t2))
    chars = json.load(open(os.path.join(HERE, "23_data", "chars_%s.json" % case)))
    cover = [nm for nm, c in chars["components"].items() if c["codim"] == 0][0]
    supp = set(chars["chars"][cover])
    allst = sorted(states)
    rnd = _r.Random(1)
    samp = rnd.sample([s for s in allst if s not in supp], N)
    print("%s: 23's %d random states (seed 1) lie in %d distinct non-support classes" % (case, N, len(set(find(s) for s in samp))))


sampled_classes("D4_w1", 18)
sampled_classes("A4_w2", 10)
