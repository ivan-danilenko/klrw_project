"""
10 -- artificial one-step examples: S_1 = (left X + [p], right Y) -> S_0 = (left X, right [p] + Y).

    sage -python 10_artificial.py NAME TYPE RANK kL kR "X" c_p "Y"      e.g.  three_linkers D 4 2 1 "" 2 "1 3 4 2"

X = left stack word (innermost first, elements below p), Y = right stack word (outermost first,
elements above p).  Poset order: the heap order of the word X + [p] + Y (p_i < p_j iff i < j and a chain
of equal/adjacent colours joins them).  Envelopes from the tree formula; then 10_local2.run (shift by
the degree principle, Ext generator, normal form N).  Prints the minuscule identities of p.
"""
import sys
import os
import json
import importlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("10_lib")
L2 = importlib.import_module("10_local2")
from degree_model import edges as dyn_edges  # noqa: E402


def spec_from(name, T, r, kL, kR, X, cp, Y):
    word = list(X) + [cp] + list(Y)
    n = len(word)
    names = ["p%d" % (i + 1) for i in range(n)]
    E = dyn_edges([T, r])
    rel = lambda a, b: a == b or frozenset((a, b)) in E
    below = {q: set() for q in names}
    for j in range(n):
        for i in range(j):
            if rel(word[i], word[j]):
                below[names[j]].add(names[i])
    changed = True
    while changed:
        changed = False
        for q in names:
            new = set(below[q])
            for z in list(below[q]):
                new |= below[z]
            if new != below[q]:
                below[q] = new
                changed = True
    less = [(a, b) for b in names for a in below[b]]
    m = len(X)
    p = names[m]
    Xn, Yn = names[:m], names[m + 1:]
    spec = dict(name=name, ct=[T, r], kL=kL, kR=kR, elements=[(x, c) for x, c in zip(names, word)], less=less,
                envelopes=[(Xn, [p] + Yn), (Xn + [p], Yn)])
    # minuscule identities of p
    adj = lambda a: frozenset((a, cp)) in E
    idX = (1 if cp == kL else 0) + sum(1 for c in X if adj(c)) - 2 * sum(1 for c in X if c == cp)
    idY = (1 if cp == kR else 0) + sum(1 for c in Y if adj(c)) - 2 * sum(1 for c in Y if c == cp)
    return spec, idX, idY


if __name__ == "__main__":
    name, T, r, kL, kR, X, cp, Y = sys.argv[1:9]
    X = [int(c) for c in X.split()]
    Y = [int(c) for c in Y.split()]
    spec, idX, idY = spec_from(name, T, int(r), int(kL), int(kR), X, int(cp), Y)
    path = os.path.join(L.DATA10, "spec_%s.json" % name)
    json.dump(spec, open(path, "w"), indent=1)
    L.log("artificial case %s: %s, red %s|%s, X %s, p colour %s, Y %s; minuscule identities X: %d, Y: %d (1 = minuscule-like)"
          % (name, [T, r], kL, kR, X, cp, Y, idX, idY))
    C = L.Case(spec=spec)
    C.use_tree = True
    L2.SHORT = True
    L2.run(C, 1, name)
