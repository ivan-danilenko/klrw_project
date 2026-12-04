"""
R39 -- sanity check of the size estimates behind 39 section 4 (cost model for D_6 omega_6): from the arrow lists alone
(39_data/cartan_A6_w3.json.gz for sl_7 omega_3, 29_data/arrows_D6_w6.json.gz for D_6 omega_6), count the ordered
arrows, the 2-paths T -> U -> V and the blocks (T, V) joined by a 2-path (T = V included), split by whole / complement
ends.  Is the arrow relation symmetric?  (No timing; combinatorics only.)

    python3 R39_cost.py
"""
import os
import gzip
import json
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))


def jload(p):
    with gzip.open(p, "rt") as f:
        return json.load(f)


def count(name, arrows, n, nW):
    out = defaultdict(set)
    for a in arrows:
        out[a[0]].add(a[1])
    sym = all(t in out[u] for t in out for u in out[t])
    npaths = 0
    blocks = Counter()
    for T in range(n):
        seen = set()
        for U in out[T]:
            for V in out[U]:
                npaths += 1
                seen.add(V)
        for V in seen:
            kind = ("W" if T < nW and V < nW else "C") if T != V else ("D" if T < nW else "CD")
            blocks[kind] += 1
    print("%s: %d types (%d whole), %d ordered arrows (symmetric: %s), %d 2-paths, %d blocks %s" % (
        name, n, nW, len(arrows), sym, npaths, sum(blocks.values()), dict(blocks)))


def main():
    c = jload(os.path.join(HERE, "39_data", "cartan_A6_w3.json.gz"))
    arrA = [tuple(x[:2]) for x in c["arrows"]]
    n = 1 + max(max(a) for a in arrA)
    count("A6_w3", arrA, n, 6636)
    ar = jload(os.path.join(HERE, "29_data", "arrows_D6_w6.json.gz"))
    ty = jload(os.path.join(HERE, "29_data", "types_D6_w6.json.gz"))
    nW = len(ty["whole"])
    arrD = [tuple(x[:2]) for x in ar["arrows"]]
    # the D_6 omega_6 file stores every arrow once, with T < U ([q^1]C' is symmetric): symmetrise
    assert all(a < b for a, b in arrD)
    arrD = arrD + [(b, a) for a, b in arrD]
    count("D6_w6 (arrow list symmetrised)", arrD, ar["n"], nW)


if __name__ == "__main__":
    main()
