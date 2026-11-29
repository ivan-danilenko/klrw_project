"""
R08 referee: brute-force checks of 11 Lemma 4.5 and Lemma 4.11 (pure Python).

Lemma 4.5:  forests of the single arc (j, m) at I (own enumeration from Def. 4.5, R08_excluded.forests)
            == admissible tree configurations of the prefix at V = (I - m) + j with mover j
            (formula.Stack.admissible of the prefix), with the same parents and connectors.
Lemma 4.11: unblocked sets of exchange pairs at I containing (j, m)  <->  unblocked configurations of the
            prefix at V with mover j (any link graph), with the same link graph (mover <-> (j, m)).

    python3 R08_lemmas.py [N]
"""
import sys, os, random, itertools
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from formula import Stack                     # noqa: E402
from degree_model import edges as dyn_edges   # noqa: E402
import R08_excluded as X                      # noqa: E402

TYPES = [("A", 2), ("A", 3), ("A", 4), ("D", 4), ("D", 5), ("E", 6)]


def interl(p, q):
    (a, b), (a2, b2) = sorted((p, q))
    return a < a2 < b < b2


def link_edges(word, E, nodes, mover=None):
    """nodes: pairs; mover: slot j (a node 'M') or None. Returns (blocked, set of edges)."""
    col = lambda s: word[s - 1]
    adj = lambda c, d: frozenset((c, d)) in E
    edges = set()
    for p in nodes:
        if mover is not None and p[0] < mover < p[1]:
            if col(p[0]) == col(mover):
                return True, None
            if adj(col(p[0]), col(mover)):
                edges.add(frozenset(("M", p)))
    for p, q in itertools.combinations(nodes, 2):
        if interl(p, q):
            if col(p[0]) == col(q[0]):
                return True, None
            if adj(col(p[0]), col(q[0])):
                edges.add(frozenset((p, q)))
    return False, edges


def main(N=3000, seed=11):
    rng = random.Random(seed)
    st = Counter()
    bad = []
    for _ in range(N):
        ct = rng.choice(TYPES)
        E = dyn_edges(ct)
        nodes = sorted({x for e in E for x in e})
        m = rng.randint(4, 10)
        word = [rng.choice(nodes) for _ in range(m)]
        if word[:-1].count(word[-1]) < 1:
            continue
        I = frozenset(s for s in range(1, m) if rng.random() < 0.5) | {m}
        pre = Stack(list(ct), word[:-1])
        for j in [a for a in range(1, m) if word[a - 1] == word[-1] and a not in I]:
            V = (I - {m}) | {j}
            # Lemma 4.5
            mine = {}
            for F in X.forests(word, E, I, j):
                mine[tuple(sorted(F))] = F
            adm = pre.admissible(V, j)
            st["4.5 instances"] += 1
            if set(mine) != set(adm):
                bad.append(("4.5 sets", ct, word, sorted(I), j, sorted(set(mine) ^ set(adm))))
                continue
            for F, parent in adm.items():
                # connectors from the tree formula vs Def. 4.5 (root child: j; else slot of parent inside)
                for q, (par, conn) in parent.items():
                    exp = j if par == "mover" else (par[1] if par[0] < q[0] else par[0])
                    if conn != exp:
                        bad.append(("4.5 connector", ct, word, sorted(I), j, F, q, conn, exp))
                st["4.5 forests"] += 1
            # Lemma 4.11
            pairsI = [(a, b) for a in range(1, m + 1) for b in range(a + 1, m + 1)
                      if word[a - 1] == word[b - 1] and a not in I and b in I]
            others = [p for p in pairsI if p != (j, m) and j not in p and m not in p]
            for k in range(0, 4):
                for F in itertools.combinations(others, k):
                    sl = [x for p in F for x in p]
                    if len(set(sl)) < len(sl):
                        continue
                    b1, e1 = link_edges(word, E, list(F) + [(j, m)])
                    b2, e2 = link_edges(word[:-1], E, list(F), mover=j)
                    st["4.11 sets"] += 1
                    if b1 != b2:
                        bad.append(("4.11 blocked", ct, word, sorted(I), j, F, b1, b2))
                        continue
                    if not b1:
                        e2m = {frozenset((x if x != "M" else (j, m)) for x in e) for e in e2}
                        if e1 != e2m:
                            bad.append(("4.11 links", ct, word, sorted(I), j, F))
                        st["4.11 unblocked"] += 1
    print(dict(st), "failures:", len(bad))
    for b in bad[:10]:
        print("  ", b)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3000)
