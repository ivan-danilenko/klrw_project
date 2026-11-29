"""
R13 referee: which configurations live at the failing sources of the D_6 piece D6w6_14__4-7-10-12-13-14 (step 14)
and of the E_6 piece E6w1_15__7-11-12-14-15 (step 15)?  13 §4.3/§4.4(2) puts both in the "cycle through a block"
family.  Enumerate, at the failing source I, every pure pair configuration Q rooted at an arc (j,k) (j not in I),
pairs (a<b<k) with a not in I, b in I, connected through links OR blocks (so blocked members are not missed), and
print links, blocks and the first Betti number of the link graph.  Pure Python apart from the word data.

    python3 R13_d6check.py
"""
import sys, os, itertools, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from degree_model import edges as dyn_edges     # noqa: E402


def interl(p, q):
    (a, b), (a2, b2) = sorted((p, q))
    return a < a2 < b < b2


def run(path, k, sources):
    d = json.load(open(path))
    ct, word = d["cartan_type"], d["word"]
    E = dyn_edges(ct)
    col = lambda s: word[s - 1]
    adj = lambda c, c2: frozenset((c, c2)) in E
    print("== %s (%s%s, word %s), step %d" % (os.path.basename(path), ct[0], ct[1], "".join(map(str, word)), k))
    for I in sources:
        I = frozenset(I)
        c = col(k)
        print("  source %s:" % sorted(I))
        for j in [a for a in range(1, k) if col(a) == c and a not in I]:
            arc = (j, k)
            P = [(a, b) for a in range(1, k) for b in range(a + 1, k)
                 if col(a) == col(b) and a not in I and b in I and a != j]
            seen = set()
            out = []

            def rel(p, q):
                if not interl(p, q):
                    return None
                if col(p[0]) == col(q[0]):
                    return "block"
                return "link" if adj(col(p[0]), col(q[0])) else None

            def grow(Q):
                key = tuple(sorted(Q))
                if key in seen:
                    return
                seen.add(key)
                out.append(key)
                used = {x for p in Q for x in p}
                for p in P:
                    if p[0] in used or p[1] in used:
                        continue
                    if any(rel(p, q) for q in Q):
                        grow(Q + [p])
            grow([arc])
            for Q in out:
                L = [(p, q) for p, q in itertools.combinations(Q, 2) if rel(p, q) == "link"]
                B = [(p, q) for p, q in itertools.combinations(Q, 2) if rel(p, q) == "block"]
                if len(L) + len(B) < len(Q):          # trees through links only and no block: skip
                    if not B:
                        continue
                b1 = len(L) - len(Q) + 1
                print("    arc %s  Q %s  links %d  blocks %s  b1(links) %d" % (arc, list(Q), len(L), B, b1))


if __name__ == "__main__":
    run(os.path.join(HERE, "08_data/pieces08/D6w6_14__4-7-10-12-13-14.json"), 14,
        [(7, 10, 12, 13, 14), (4, 7, 10, 12, 13, 14)])
    run(os.path.join(HERE, "08_data/pieces08/E6w1_15__7-11-12-14-15.json"), 15, [(7, 11, 12, 14, 15)])
