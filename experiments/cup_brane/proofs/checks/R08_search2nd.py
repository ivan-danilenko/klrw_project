"""
R08 referee: search for words in which the last colour c occurs at most 3 times but an excluded slot of the
second kind (11 Prop. 4.6 / Lemma R.1) exists, with a cycle-free prefix.  There the transport formula and
H (= H+, since c < 4 times) may differ.  Pure Python.     python3 R08_search2nd.py
"""
import sys, os, random, itertools
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..")); sys.path.insert(0, HERE)
from formula import Stack
from cyclefree import find_cycle
from degree_model import edges as dyn_edges
import R08_excluded as X

rng = random.Random(7)
found = {}
for it in range(200000):
    ct = rng.choice([("A", 3), ("A", 4), ("D", 4), ("A", 2)])
    E = dyn_edges(ct)
    nodes = sorted({x for e in E for x in e})
    m = rng.randint(7, 10)
    w = [rng.choice(nodes) for _ in range(m)]
    c = w[-1]
    if w.count(c) != 3:
        continue
    # cheap necessary condition: a neighbour colour at least 4 times
    if not any(w.count(d) >= 4 for d in nodes if frozenset((c, d)) in E):
        continue
    key = (ct, tuple(w))
    if key in found:
        continue
    hit = None
    for v in itertools.product((0, 1), repeat=m - 1):
        I = frozenset(s + 1 for s in range(m - 1) if v[s]) | {m}
        st, f = Counter(), []
        X.scan_word(w, E, I, st, f, ct)
        if st.get("second kind"):
            hit = sorted(I); break
    if hit is None:
        continue
    pre_cyc = find_cycle(Stack(list(ct), w[:-1])) is not None
    w_cyc = find_cycle(Stack(list(ct), w)) is not None
    found[key] = (hit, pre_cyc, w_cyc)
    print(ct, "".join(map(str, w)), "vertex", hit, "prefix cyclic", pre_cyc, "word cyclic", w_cyc, flush=True)
    if len(found) >= 25:
        break
