"""
17 -- small test words for the edge with N >= 2 twins / without free linker (pure python, formula.Stack).

A word w (colours, innermost first) with red colour k is admissible if
  * the pairing identity  delta_{c(m),k} + A_m - 2 N_m = 1  holds at the last slot m (Q linear, 14 Lemma 4.1),
  * the first slot has the red colour (otherwise slot 1 is a spectator of the red strand),
  * it has no cyclic configuration (cyclefree.find_cycle; the tree formula is then a differential, C1').
For each arc (a, m), a in Same, the linkers (a < z < m, c(z) ~ c(m)) and whether they are free (no slot of colour c(z)
inner to z).  "allpair": the pairing identity at every slot (minuscule-type word).

    python3 17_words.py TYPE RANK LEN N [allpair]
"""
import os
import sys
import itertools

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from formula import Stack                      # noqa: E402
from cyclefree import find_cycle               # noqa: E402


def dynkin(ct):
    t, n = ct
    E = set()
    if t == "A":
        for i in range(1, n):
            E.add(frozenset((i, i + 1)))
    elif t == "D":
        for i in range(1, n - 1):
            E.add(frozenset((i, i + 1)))
        E.add(frozenset((n - 2, n)))
    elif t == "E":
        for a, b in [(1, 3), (3, 4), (4, 5), (5, 6), (2, 4)] + ([(6, 7)] if n >= 7 else []) + ([(7, 8)] if n >= 8 else []):
            E.add(frozenset((a, b)))
    return E


def pairing(word, red, E, j):
    c = word[j - 1]
    A = sum(1 for i in range(j - 1) if frozenset((word[i], c)) in E)
    N = sum(1 for i in range(j - 1) if word[i] == c)
    return (1 if c == red else 0) + A - 2 * N


def arcs(word, E):
    m = len(word)
    c = word[-1]
    same = [a for a in range(1, m) if word[a - 1] == c]
    out = []
    for a in same:
        lk = [z for z in range(a + 1, m) if frozenset((word[z - 1], c)) in E]
        free = [z for z in lk if not any(word[y - 1] == word[z - 1] for y in range(1, z))]
        out.append((a, lk, free))
    return same, out


def scan(ct, length, N, allpair=False, limit=None):
    E = dynkin(ct)
    cols = list(range(1, ct[1] + 1))
    res = []
    for red in cols:
        for word in itertools.product(cols, repeat=length):
            if word[0] != red:
                continue
            c = word[-1]
            if sum(1 for x in word[:-1] if x == c) != N:
                continue
            if pairing(word, red, E, length) != 1:
                continue
            if allpair and any(pairing(word, red, E, j) != 1 for j in range(1, length + 1)):
                continue
            st = Stack(list(ct), list(word))
            if find_cycle(st) is not None:
                continue
            same, ar = arcs(word, E)
            res.append((red, "".join(map(str, word)), same, ar))
            if limit and len(res) >= limit:
                return res
    return res


if __name__ == "__main__":
    ct = (sys.argv[1], int(sys.argv[2]))
    L, N = int(sys.argv[3]), int(sys.argv[4])
    allp = "allpair" in sys.argv
    out = scan(ct, L, N, allp)
    print("%s%d length %d N=%d%s: %d words" % (ct[0], ct[1], L, N, " (pairing at every slot)" if allp else "", len(out)))
    for red, w, same, ar in out:
        print("  red %d  %s  Same=%s  arcs %s" % (red, w, same, "; ".join("(%d,m): linkers %s free %s" % (a, lk, fr) for a, lk, fr in ar)))
