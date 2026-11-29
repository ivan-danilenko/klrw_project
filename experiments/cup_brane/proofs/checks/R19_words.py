"""
R19 (referee of 19) -- list the F1 stack words of minuscule cases (12_lib default chains, both stacks of every
adjacent step, and the prefixes w_{<=b} of class-C words), with my own test of (H) (19 Sec. 1.2, read from the text).
    sage -python R19_words.py TYPE RANK NODE [maxlen]
"""
import sys, os, importlib
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L12 = importlib.import_module("12_lib")
from degree_model import edges as dynkin_edges  # noqa


def adjf(E):
    return lambda c1, c2: frozenset((c1, c2)) in E


def is_F1(w):
    c = w[-1]
    cnt = Counter(w)
    return cnt[c] == 2 and all(v == 1 for k, v in cnt.items() if k != c)


def H_check(w, red, E):
    """(H) of 19 Sec 1.2, my reading.  Returns (ok, info)."""
    adj = adjf(E)
    n = len(w); c = w[-1]
    a = [s for s in range(1, n) if w[s - 1] == c][0]
    lk = [y for y in range(a + 1, n) if adj(w[y - 1], c)]
    if len(lk) != 2:
        return False, "(i) linkers %s" % lk
    z, zp = lk
    for x in lk:
        if w[x - 1] == red:
            return False, "(ii) linker %d has red colour" % x
        for y in range(1, x):
            if y != a and (w[y - 1] == w[x - 1] or adj(w[y - 1], w[x - 1])):
                return False, "(ii) linker %d not free (slot %d)" % (x, y)
    inner = [y for y in range(1, a) if adj(w[y - 1], c)] + (["W"] if c == red else [])
    if len(inner) != 1:
        return False, "(iii) strands l with q_{a l} != 1 inner to a: %s" % inner
    return True, "a=%d z=%d z'=%d l0=%s" % (a, z, zp, inner[0])


def pairing(w, red, E):
    adj = adjf(E)
    bad = []
    for j in range(1, len(w) + 1):
        cj = w[j - 1]
        A = sum(1 for y in range(1, j) if adj(w[y - 1], cj))
        N = sum(1 for y in range(1, j) if w[y - 1] == cj)
        if (1 if cj == red else 0) + A - 2 * N != 1:
            bad.append(j)
    return bad


def stack_words(t, rank, node):
    P = L12.Poset.minuscule(t, rank, node)
    out = []
    for i, (J, p) in enumerate(P.adjacent_steps()):
        Kp = frozenset(P.elems) - frozenset(J) - {p}
        right = list(reversed(P.linext(Kp))) + [p]
        left = P.linext(J) + [p]
        out.append((i, tuple(P.colour[q] for q in left), P.kL, tuple(P.colour[q] for q in right), P.kR))
    return P, out


if __name__ == "__main__":
    t, rank, node = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    maxlen = int(sys.argv[4]) if len(sys.argv) > 4 else 99
    E = dynkin_edges([t, rank])
    P, steps = stack_words(t, rank, node)
    seen = {}
    for i, lw, kL, rw, kR in steps:
        for side, w, red in (("L", lw, kL), ("R", rw, kR)):
            cands = [("stack", w)]
            # class-C prefixes w_{<=b}
            cnt = Counter(w)
            if cnt[w[-1]] == 1 and sum(1 for v in cnt.values() if v == 2) == 1 and all(v <= 2 for v in cnt.values()):
                cc = [k for k, v in cnt.items() if v == 2][0]
                b = max(s for s in range(1, len(w) + 1) if w[s - 1] == cc)
                cands.append(("C-prefix", w[:b]))
            for kind, u in cands:
                if is_F1(u) and len(u) <= maxlen:
                    key = (u, red)
                    if key not in seen:
                        ok, info = H_check(u, red, E)
                        seen[key] = (kind, side, i, ok, info, pairing(u, red, E))
    for (u, red), (kind, side, i, ok, info, pb) in sorted(seen.items(), key=lambda kv: (len(kv[0][0]), kv[0])):
        print("%-14s red %d  %-8s side %s step %3d  (H) %-5s %s  pairing-failures %s" % (
            "".join(map(str, u)), red, kind, side, i, ok, info, pb))
