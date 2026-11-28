"""
08 -- find words realising given configuration types (proofs/08_cyclic_normal_form.md, §10).  Pure Python.

    python3 08_typesearch.py OUT.txt N_PER_TYPE SEED

Random words (A_3, A_4, D_4; lengths 9-12; red = first letter) ; for every mover j a BFS over the connected
unblocked families F (pairs disjoint, not containing j) up to 5 pairs; each configuration is classified by
08_dataset.classify_config.  For every wanted type (4-cycle T/B/N with a tail, tadpoles, 6-cycles, two
cycles) the first N_PER_TYPE instances (at most 2 per word) are written as lines
    TYPE RANK RED WORD TOP  # type, mover, pairs
with TOP = {j} u {b_p} (the minimal vertex of the configuration), for 08_pieces_list.py.
"""
import sys
import random
import importlib
import os
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
C8 = importlib.import_module("08_comb")
DS = importlib.import_module("08_dataset")

WANT = ["4cycle-through-mover+tail1", "4cycle-through-mover+tail2", "tadpole-4cycle-tail1", "tadpole-4cycle-tail2",
        "6cycle-through-mover+tail0", "tadpole-6cycle-tail1", "multi"]


def families(W, j, maxp=5):
    pairs = [p for p in W.stack.pairs if j not in p]
    seen = {()}
    front = [()]
    while front:
        new = []
        for F in front:
            used = {x for p in F for x in p}
            for p in pairs:
                if p in F or p[0] in used or p[1] in used:
                    continue
                G = tuple(sorted(F + (p,)))
                if G in seen or len(G) > maxp:
                    continue
                seen.add(G)
                links, blocks = DS.link_graph(W, j, G)
                if blocks:
                    continue
                info = DS.classify_config(W, j, G)
                if not info["connected"]:
                    continue
                new.append(G)
                yield G, info
        front = new


def bucket(t):
    if t.startswith("multi"):
        return "multi"
    return t


if __name__ == "__main__":
    out, nper, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    rng = random.Random(seed)
    found = defaultdict(list)
    tries = 0
    while any(len(found[t]) < nper for t in WANT) and tries < 20000:
        tries += 1
        ct = rng.choice([["A", 3], ["A", 4], ["D", 4]])
        m = rng.randint(9, 12)
        w = [rng.randint(1, ct[1]) for _ in range(m)]
        W = C8.WordData(ct, w[0], w)
        perword = defaultdict(int)
        for j in W.slots:
            for F, info in families(W, j):
                b = bucket(info["type"])
                if b in WANT and len(found[b]) < nper and perword[b] < 2:
                    # prefer the smallest words: skip if j or a pair uses the last slots unnecessarily? keep simple
                    top = sorted({j} | {q for p, q in F})
                    found[b].append((ct, w, j, F, top, info["type"]))
                    perword[b] += 1
    with open(out, "w") as f:
        for t in WANT:
            for ct, w, j, F, top, tt in found[t]:
                f.write("%s %d %d %s %s  # %s mover %d pairs %s\n" % (ct[0], ct[1], w[0], "".join(map(str, w)),
                                                                   ",".join(map(str, top)), tt, j, list(F)))
    for t in WANT:
        print(t, len(found[t]))
    print("tries", tries)
