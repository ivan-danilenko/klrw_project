#!/usr/bin/env python3
"""
26 -- enumeration of the commutation classes of whole states without listing the block (pure python3).

Words are generated letter by letter in LEXICOGRAPHIC NORMAL FORM of their commutation class (trace monoid: two adjacent
letters commute iff they are different and their crossing has psi^2 = 1, i.e. black c, c' non-adjacent, or a red W_k and a
black c != k; reds never commute), with the local criterion H_loc of Theorem 26.5 checked on every pair of consecutive runs
of the same colour as soon as the second run is closed:
        c^(a) u c^(b)  (u without c):   wt_c(u) := sum_{x in u} d(c, x) = <wt(u), alpha_c^vee>  >=  a + b.
Appending a to a normal-form word w keeps it in normal form iff every letter of the maximal suffix of w commuting with a is
smaller than a (Anisimov-Knuth).  H_loc only involves pairs of runs inside the prefix, so a prefix violating it is pruned.

    python3 26_dfs.py CASE [--check]      --check: compare with the brute-force whole states of 26_whole.py (small cases)
Output: 26_data/dfs_CASE.txt (one normal form per line) and counts.
"""
import sys
import os
import time
import importlib
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
W = importlib.import_module("26_whole")
T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


def enumerate_whole(case, out=None, maxcount=None):
    ncol = dict(case.ncol)
    cols = sorted(ncol)
    reds = case.reds
    nlet = case.nblack + 2
    # letters: ("b", c) or ("r", 0/1); order key: reds 0, black c -> c
    d = case.d

    def tok(l):
        return l[1] if l[0] == "b" else reds[l[1]]

    def commutes(x, y):
        if x[0] == "r" and y[0] == "r":
            return False
        tx, ty = tok(x), tok(y)
        return tx != ty and d(tx, ty) == 0

    def key(l):
        return 0 if l[0] == "r" else l[1]
    left = dict(ncol)
    word = []
    nodes = [0]
    found = [0]
    stats = Counter()

    def closed_ok(word):
        """check H_loc for the last closed run of the word (the run ending at position len-2, when the last letter differs)
        against the previous run of the same colour"""
        n = len(word)
        # run ending at n-2
        j = n - 2
        c = word[j]
        if c[0] != "b":
            return True
        i = j
        while i - 1 >= 0 and word[i - 1] == c:
            i -= 1
        b = j - i + 1
        # previous run of colour c
        wt = 0
        p = i - 1
        while p >= 0 and word[p] != c:
            wt += d(c[1], tok(word[p]))
            p -= 1
        if p < 0:
            return True
        a = 0
        while p >= 0 and word[p] == c:
            a += 1
            p -= 1
        return wt >= a + b

    def final_ok(word):
        return closed_ok(word + [("end",)]) if word else True

    def rec():
        nodes[0] += 1
        n = len(word)
        if n == nlet:
            if final_ok(word):
                found[0] += 1
                s = tuple(tok(l) for l in word)
                stats[W.runlens(s)] += 1
                if out is not None:
                    out.write(case.fmt(s) + "\n")
            return
        nred = sum(1 for l in word if l[0] == "r")
        cand = [("b", c) for c in cols if left[c]] + ([("r", nred)] if nred < 2 else [])
        for a in cand:
            # normal form test
            ok = True
            p = n - 1
            while p >= 0 and commutes(word[p], a):
                if key(word[p]) > key(a):
                    ok = False
                    break
                p -= 1
            if not ok:
                continue
            word.append(a)
            if a[0] == "b":
                left[a[1]] -= 1
            good = True
            if n >= 1 and word[n - 1] != a:
                good = closed_ok(word)
            if good:
                rec()
            if a[0] == "b":
                left[a[1]] += 1
            word.pop()
    rec()
    return found[0], nodes[0], stats


if __name__ == "__main__":
    a = sys.argv[1:]
    name = a[0]
    case = W.Case(name)
    import gzip
    path = os.path.join(HERE, "26_data", "dfs_%s.txt.gz" % name)
    with gzip.open(path, "wt") as f:
        n, nodes, st = enumerate_whole(case, f)
    log("%s: whole normal forms (H_loc) %d; DFS nodes %d; by run pattern %s" % (name, n, nodes, dict(sorted(st.items()))))
    if "--check" in a:
        whole, ns, _ = W.whole_in_block(case)
        nf = set(W.lexnf(case, s) for s in whole)
        mine = set(case.parse(x) for x in gzip.open(path, "rt").read().split("\n") if x)
        log("brute force: %d whole states, %d commutation classes (lexnf); DFS normal forms %d; equal sets: %s; "
            "DFS normal forms that are whole literally: %d" % (len(whole), len(nf), len(mine), nf == mine,
                                                               len(mine & set(whole))))
