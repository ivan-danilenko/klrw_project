"""
R18: Lemma 2.1 of 18 (free linkers) -- pure combinatorics, plain python3.

(1) every stack word w = w'.m (m maximal in an order ideal) of the minuscule posets below and of their duals
    (reversed words, red = opposition), with every colour at most twice and m with a twin: number of linkers,
    existence of a free linker, pairing identity at every slot;
(2) brute force: all words of length <= L in the given types, every colour at most twice, last slot with exactly
    one twin, any red colour, satisfying the pairing identity at a, at m and at the linkers (Lemma 2.1's hypotheses):
    count of linkers and existence of a free linker; and how often a free linker fails to exist when the hypotheses
    are dropped.

    python3 R18_freelinker.py
"""
import itertools
from collections import Counter


def edges(t, n):
    E = set()
    if t == "A":
        E = {frozenset((i, i + 1)) for i in range(1, n)}
    elif t == "D":
        E = {frozenset((i, i + 1)) for i in range(1, n - 1)} | {frozenset((n - 2, n))}
    elif t == "E":
        E = {frozenset(e) for e in [(1, 3), (3, 4), (4, 5), (5, 6), (2, 4)]}
        if n >= 7:
            E.add(frozenset((6, 7)))
        if n >= 8:
            E.add(frozenset((7, 8)))
    return E


def cartan(i, j, E):
    return 2 if i == j else (-1 if frozenset((i, j)) in E else 0)


def minuscule_word(t, n, k, E):
    lam = {i: (1 if i == k else 0) for i in range(1, n + 1)}
    word = []
    while True:
        cand = [i for i in range(1, n + 1) if lam[i] == 1]
        if not cand:
            break
        i = cand[0]
        word.append(i)
        for j in range(1, n + 1):
            lam[j] -= cartan(i, j, E)
        assert all(v <= 1 for v in lam.values())
    return word


def opposition(t, n, k):
    if t == "A":
        return n + 1 - k
    if t == "D":
        if n % 2 == 1 and k in (n - 1, n):
            return 2 * n - 1 - k
        return k
    if t == "E" and n == 6:
        return {1: 6, 6: 1, 3: 5, 5: 3, 2: 2, 4: 4}[k]
    return k


def heap_less(word, E):
    n = len(word)
    less = set()
    for j in range(n):
        for i in range(j):
            if word[i] == word[j] or frozenset((word[i], word[j])) in E:
                less.add((i, j))
    changed = True
    while changed:
        changed = False
        for (a, b) in list(less):
            for (c, d) in list(less):
                if b == c and (a, d) not in less:
                    less.add((a, d)); changed = True
    return less


def ideals(n, less):
    out, seen, frontier = [frozenset()], {frozenset()}, [frozenset()]
    while frontier:
        new = []
        for J in frontier:
            for q in range(n):
                if q not in J and all(a in J for (a, b) in less if b == q):
                    J2 = J | {q}
                    if J2 not in seen:
                        seen.add(J2); out.append(J2); new.append(J2)
        frontier = new
    return out


def pairing(w, j, red, E):
    """1-based slot j"""
    cj = w[j - 1]
    A = sum(1 for y in range(1, j) if frozenset((w[y - 1], cj)) in E)
    N = sum(1 for y in range(1, j) if w[y - 1] == cj)
    return (1 if cj == red else 0) + A - 2 * N


def analyse(w, red, E):
    """w with last slot m having exactly one twin a. returns (a, linkers, free linkers)"""
    m = len(w)
    c = w[-1]
    (a,) = [y for y in range(1, m) if w[y - 1] == c]
    lk = [z for z in range(a + 1, m) if frozenset((w[z - 1], c)) in E]
    free = []
    for z in lk:
        cz = w[z - 1]
        if cz == red:
            continue
        if any((w[y - 1] == cz or frozenset((w[y - 1], cz)) in E) for y in range(1, z) if y != a):
            continue
        free.append(z)
    return a, lk, free


def part1():
    cases = [("A", n, 2) for n in range(3, 12)] + [("A", n, n - 1) for n in range(3, 10)] + \
            [("D", n, 1) for n in range(4, 10)] + [("D", 4, 3), ("D", 4, 4), ("D", 5, 4), ("D", 5, 5), ("D", 6, 5),
                                                  ("D", 6, 6), ("D", 7, 7)] + \
            [("E", 6, 1), ("E", 6, 6), ("E", 7, 7), ("A", 6, 3), ("A", 7, 3), ("A", 7, 4)]
    tot = Counter()
    for (t, n, k) in cases:
        E = edges(t, n)
        full = minuscule_word(t, n, k, E)
        for side, word, red in (("L", full, k), ("R", list(reversed(full)), opposition(t, n, k))):
            less = heap_less(word, E)
            cnt = Counter()
            bad_pair = 0
            for I in ideals(len(word), less):
                if not I:
                    continue
                elems = sorted(I)
                if max(Counter(word[q] for q in elems).values()) > 2:
                    continue
                maxima = [q for q in elems if not any((q, r) in less for r in elems)]
                for mq in maxima:
                    rest = [q for q in elems if q != mq]          # in heap order: a linear extension
                    w = [word[q] for q in rest] + [word[mq]]
                    bad_pair += sum(1 for j in range(1, len(w) + 1) if pairing(w, j, red, E) != 1)
                    if w.count(w[-1]) != 2:
                        cnt["no twin"] += 1
                        continue
                    a, lk, free = analyse(w, red, E)
                    cnt["twin"] += 1
                    cnt["linkers=%d" % len(lk)] += 1
                    cnt["free>=1" if free else "NO FREE LINKER"] += 1
                    if not free:
                        print("   NO FREE LINKER:", t, n, k, side, "".join(map(str, w)), "red", red)
            print("%s%d omega_%d side %s (red %d): %s  pairing violations %d" % (t, n, k, side, red, dict(cnt), bad_pair))
            tot.update(cnt)
    print("TOTAL part 1:", dict(tot))


def words_mult2(cols, L):
    """all words of length L over cols, every colour at most twice"""
    def rec(prefix, cnt):
        if len(prefix) == L:
            yield tuple(prefix)
            return
        for c in cols:
            if cnt[c] < 2:
                cnt[c] += 1
                prefix.append(c)
                yield from rec(prefix, cnt)
                prefix.pop()
                cnt[c] -= 1
    yield from rec([], Counter())


def part2(types, Lmax):
    for (t, n) in types:
        E = edges(t, n)
        cols = list(range(1, n + 1))
        res = Counter()
        for L in range(3, Lmax + 1):
            for w in words_mult2(cols, L):
                if w.count(w[-1]) != 2:
                    continue
                for red in cols:
                    a, lk, free = analyse(w, red, E)
                    hyp = all(pairing(w, j, red, E) == 1 for j in [a, len(w)] + lk)
                    if hyp:
                        res["hyp"] += 1
                        res["hyp linkers=%d" % len(lk)] += 1
                        if not free:
                            res["hyp NO FREE"] += 1
                            print("   COUNTEREXAMPLE to Lemma 2.1:", t, n, "".join(map(str, w)), "red", red)
                    else:
                        res["nohyp"] += 1
                        if not free:
                            res["nohyp no free"] += 1
        print("%s%d, length <= %d: %s" % (t, n, Lmax, dict(res)))


if __name__ == "__main__":
    part1()
    part2([("A", 3), ("A", 4), ("D", 4), ("D", 5)], 7)
    part2([("A", 5), ("E", 6)], 6)
