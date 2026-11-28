"""
Word lists for 11 (pure Python).  Classes of (red, word) with red = first letter, up to heap
equivalence (commutation of non-adjacent letters) and diagram automorphisms; non-degenerate
(every letter equal or adjacent to an earlier letter, so no elementary move is invertible, 06 §7.1).

    python3 11_words.py TYPE RANK MAXLEN [MINMULT]      prints  TYPE RANK RED WORD  lines
"""
import sys, itertools, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from degree_model import edges as dynkin_edges


def autos(typ, n):
    if typ == "A":
        return [{c: c for c in range(1, n + 1)}, {c: n + 1 - c for c in range(1, n + 1)}]
    if typ == "D" and n == 4:
        out = []
        for p in itertools.permutations([1, 3, 4]):
            out.append({1: p[0], 2: 2, 3: p[1], 4: p[2]})
        return out
    if typ == "D":
        return [{c: c for c in range(1, n + 1)}, {**{c: c for c in range(1, n - 1)}, n - 1: n, n: n - 1}]
    return [{c: c for c in range(1, n + 1)}]


def heapkey(w, adj):
    w = list(w)
    out = []
    while w:
        best = None
        for i, c in enumerate(w):
            if all(not (adj(c, d) or c == d) for d in w[:i]):
                if best is None or c < w[best]:
                    best = i
        out.append(w.pop(best))
    return tuple(out)


def word_classes(typ, n, maxlen, minmult=3, minlen=3):
    E = dynkin_edges([typ, n])
    adj = lambda a, b: frozenset((a, b)) in E
    out = {}
    for L in range(minlen, maxlen + 1):
        for w in itertools.product(range(1, n + 1), repeat=L):
            if max(w.count(c) for c in set(w)) < minmult:
                continue
            if any(not any(w[i] == w[j] or adj(w[i], w[j]) for j in range(i)) for i in range(1, L)):
                continue
            red = w[0]
            key = min((a[red], heapkey(tuple(a[c] for c in w), lambda x, y: adj(x, y))) for a in autos(typ, n))
            # keep a representative whose first letter is the red colour
            if key not in out:
                out[key] = w
    return sorted(out.values(), key=lambda w: (len(w), w))


if __name__ == "__main__":
    typ, n, maxlen = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    minmult = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    ws = word_classes(typ, n, maxlen, minmult)
    for w in ws:
        print(typ, n, w[0], "".join(map(str, w)))
    print("#", len(ws), "classes", file=sys.stderr)
