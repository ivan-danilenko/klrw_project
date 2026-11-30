"""
R22 -- number of states and of classes of states (degree-0 isomorphisms e(..ab..) = e(..ba..): distinct
non-adjacent black colours, or a black strand and a red strand of another colour) of a 22 brane file, pure Python
(the same equivalence as 20_lib.state_classes, reimplemented), and the size of the class of L.

    python3 R22_classes.py FILE...
"""
import sys
import json
import gzip
import itertools


def adjacency(cartan):
    t, n = cartan[0], int(cartan[1])
    if t == "A":
        return {frozenset((i, i + 1)) for i in range(1, n)}
    if t == "D":
        return {frozenset((i, i + 1)) for i in range(1, n - 1)} | {frozenset((n - 2, n))}
    raise ValueError(t)


def main(path):
    raw = json.load(gzip.open(path, "rt"))
    E = adjacency(raw["cartan"])
    blacks = sorted(c for _, c in raw["elements"])
    reds = [("W", raw["kL"]), ("W", raw["kR"])]
    n = len(blacks) + 2
    states = set()
    for rp in itertools.combinations(range(n), 2):
        others = [i for i in range(n) if i not in rp]
        for perm in set(itertools.permutations(blacks)):
            seq = [None] * n
            seq[rp[0]], seq[rp[1]] = reds
            for i, c in zip(others, perm):
                seq[i] = ("V", c)
            states.add(tuple(seq))
    states = sorted(states)
    idx = {s: i for i, s in enumerate(states)}
    parent = list(range(len(states)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def swappable(a, b):
        if a[0] == "W" and b[0] == "W":
            return False
        if a[0] == "W" or b[0] == "W":
            red, bl = (a, b) if a[0] == "W" else (b, a)
            return red[1] != bl[1]
        return a[1] != b[1] and frozenset((a[1], b[1])) not in E

    for i, s in enumerate(states):
        for p in range(n - 1):
            if swappable(s[p], s[p + 1]):
                t = list(s)
                t[p], t[p + 1] = t[p + 1], t[p]
                a, b = find(i), find(idx[tuple(t)])
                if a != b:
                    parent[a] = b
    roots = {}
    for i in range(len(states)):
        roots.setdefault(find(i), []).append(i)
    # the class of L: W_L w W_R, w the colour word of a linear extension (the elements are listed in one)
    Ls = tuple([reds[0]] + [("V", c) for _, c in raw["elements"]] + [reds[1]])
    Lc = roots[find(idx[Ls])]
    print("%s: %d states, %d classes; class of L has %d states" % (raw["tag"], len(states), len(roots), len(Lc)))


if __name__ == "__main__":
    for p in sys.argv[1:]:
        main(p)
