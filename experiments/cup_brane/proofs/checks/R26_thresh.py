#!/usr/bin/env python3
"""
R26 -- referee: a threshold case (no block scan possible), with the referee's own code.
 1. exact wholeness ([q^0]G_ss = 1, all self-bijections) of every H_loc normal form listed by front 26
    (26_data/dfs_CASE.txt.gz) -- recount;
 2. isomorphism classes of the whole ones: invariant (delta(s, v), run pattern) for random sorted-thick v (one bijection
    per pair: the order-preserving one, which is the unique run-minimal element of the single double coset), then the exact
    test [q^0]G_{s, s'} != 0 (all bijections) inside each bucket against a representative; partition compared with
    26_data/iso_CASE.json.gz;
 3. completeness probe of front 26's enumeration: random words whose closed run pairs satisfy H_loc (random descent with
    backtracking, NOT restricted to normal forms), exact wholeness, and for each whole one: its lexicographic normal form
    must be in front 26's list (and be whole).

    python3 R26_thresh.py CASE [--sample N] [--seed S] [--skip-iso]
"""
import sys
import os
import gzip
import json
import time
import random
import importlib
from collections import defaultdict, Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
R = importlib.import_module("R26_gst")
log = R.log


def q0_self(case, states, chunk=1000):
    D = R.Deg(case)
    out = []
    for c0 in range(0, len(states), chunk):
        part = states[c0:c0 + chunk]
        X = D.self_degrees(part)
        for i, s in enumerate(part):
            out.append(R.q0_from_degs(case, s, s, list(X[i]))[0])
    return out


def lexnf(case, s):
    rest = list(s)
    out = []
    while rest:
        best = None
        for i, x in enumerate(rest):
            if all(case.commute(y, x) for y in rest[:i]):
                if best is None or x < rest[best]:
                    best = i
        out.append(rest.pop(best))
    return tuple(out)


def sorted_thick(case, rnd):
    cols = sorted(case.mult)
    rnd.shuffle(cols)
    blocks = [[c] * case.mult[c] for c in cols]
    # reds between blocks (gaps 0..len(blocks)), left red first
    g1 = rnd.randint(0, len(blocks))
    g2 = rnd.randint(g1, len(blocks))
    out = []
    for i in range(len(blocks) + 1):
        if i == g1:
            out.append(case.reds[0])
        if i == g2:
            out.append(case.reds[1])
        if i < len(blocks):
            out.extend(blocks[i])
    return tuple(out)


def delta_thick(case, s, v):
    """delta(s, v) = deg psi_d - N_v + N_s, d order-preserving on every colour"""
    tgt = defaultdict(list)
    for p, x in enumerate(v):
        tgt[x if x > 0 else ("r",)].append(p)
    cnt = Counter()
    w = []
    for p, x in enumerate(s):
        k = x if x > 0 else ("r",)
        w.append(tgt[k][cnt[k]])
        cnt[k] += 1
    dg = 0
    for a in range(len(s)):
        for b in range(a + 1, len(s)):
            if w[a] > w[b]:
                dg += case.d(s[a], s[b])
    return dg - R.N_of(v) + R.N_of(s)


def hloc_closed(case, word, final=False):
    """H_loc on all pairs of consecutive runs of the same colour that are closed in the prefix `word` (the last run of the
    word may still grow, so a pair ending with the last run is checked with the current length as a lower bound -- that
    check is only valid once closed; we check pairs whose second run is closed, i.e. not the final run)"""
    runs = []
    i = 0
    while i < len(word):
        j = i
        while word[i] > 0 and j + 1 < len(word) and word[j + 1] == word[i]:
            j += 1
        runs.append((word[i], i, j - i + 1))
        i = j + 1
    last = len(runs) - 1
    byc = defaultdict(list)
    for ri, r in enumerate(runs):
        if r[0] > 0:
            byc[r[0]].append((ri, r))
    for c, lst in byc.items():
        for (i1, r1), (i2, r2) in zip(lst, lst[1:]):
            if i2 == last and not final:
                continue
            u = word[r1[1] + r1[2]:r2[1]]
            if sum(case.d(c, x) for x in u) < r1[2] + r2[2]:
                return False
    return True


def random_hloc_word(case, rnd, maxtries=10000):
    letters = [c for c, m in case.mult.items() for _ in range(m)] + list(case.reds)
    n = len(letters)
    for _ in range(maxtries):
        left = Counter(c for c in letters if c > 0)
        reds = list(case.reds)
        word = []
        ok = True
        while len(word) < n:
            opts = [c for c in left if left[c] > 0]
            if reds:
                opts.append(reds[0])
            rnd.shuffle(opts)
            placed = False
            for x in opts:
                w2 = word + [x]
                if hloc_closed(case, w2):
                    word = w2
                    if x < 0 and reds and x == reds[0]:
                        reds.pop(0)
                    else:
                        left[x] -= 1
                    placed = True
                    break
            if not placed:
                ok = False
                break
        if ok and hloc_closed(case, word, final=True):      # the final run is closed
            return tuple(word)
    return None


def main():
    a = sys.argv[1:]
    name = a[0]
    nsample = int(a[a.index("--sample") + 1]) if "--sample" in a else 200
    seed = int(a[a.index("--seed") + 1]) if "--seed" in a else 11
    case = R.Case(name)
    rnd = random.Random(seed)
    forms = [case.parse(x) for x in gzip.open(os.path.join(HERE, "26_data", "dfs_%s.txt.gz" % name), "rt").read().split("\n")
             if x.strip()]
    log("%s: %d self-bijections; front 26's H_loc normal forms: %d" % (name, len(case.perms), len(forms)))
    q0 = q0_self(case, forms)
    whole = [s for s, v in zip(forms, q0) if v == 1]
    log("RESULT 1: exactly whole (own test): %d of %d (q0 distribution %s)" % (len(whole), len(forms), dict(Counter(q0))))
    wset = set(whole)
    fset = set(forms)
    if "--skip-iso" not in a:
        vs = [sorted_thick(case, rnd) for _ in range(60)]
        inv = defaultdict(list)
        for s in whole:
            inv[(R.runpat(s),) + tuple(delta_thick(case, s, v) for v in vs)].append(s)
        log("buckets: %d; sizes %s" % (len(inv), dict(sorted(Counter(len(v) for v in inv.values()).items()))))
        D = R.Deg(case)
        classes = []
        ntest = 0
        for key, mem in inv.items():
            rest = list(mem)
            while rest:
                rep = rest[0]
                X = D.pair_degrees([rep], rest)
                ntest += len(rest)
                same, other = [], []
                for j, t in enumerate(rest):
                    v, lo = R.q0_from_degs(case, rep, t, list(X[0, j]))
                    (same if v else other).append(t)
                classes.append(same)
                rest = other
        log("RESULT 2: isomorphism classes of whole normal forms (own): %d (exact tests %d)" % (len(classes), ntest))
        iso = json.load(gzip.open(os.path.join(HERE, "26_data", "iso_%s.json.gz" % name), "rt"))
        theirs = set(frozenset(case.parse(x) for x in c) for c in iso["classes"])
        mine = set(frozenset(c) for c in classes)
        log("RESULT 2: front 26's classes %d; identical partitions: %s" % (len(theirs), theirs == mine))
    # 3. completeness probe
    found = Counter()
    missing = []
    for i in range(nsample):
        w = random_hloc_word(case, rnd)
        if w is None:
            found["no word"] += 1
            continue
        v = q0_self(case, [w])[0]
        if v != 1:
            found["not whole"] += 1
            continue
        nf = lexnf(case, w)
        if nf in wset:
            found["whole, normal form in list and whole"] += 1
        elif nf in fset:
            found["whole, normal form in list but NOT whole"] += 1
            missing.append(case.fmt(w))
        else:
            found["whole, normal form NOT in list"] += 1
            missing.append(case.fmt(w))
    log("RESULT 3: random H_loc words (%d): %s; problems: %s" % (nsample, dict(found), missing[:5]))


if __name__ == "__main__":
    main()
