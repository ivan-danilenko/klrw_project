"""
R42 -- how many relation blocks of D_6 w6 the production skips because a type with K > 0 (shifted source, 42 §2.3) is
an end or a middle (42 claims about 1.1 %).  Blocks = ordered pairs (T, V) of types with at least one common neighbour U
in 29's arrow graph (undirected, as in 42_rel.Pipe.blocks); skipped iff T, V or some middle U has K > 0 (42's decomposition
file, field K).  Also the number of blocks per kind (W: both ends whole, T != V; D: T = V whole; C: the rest).
Reads data files only.

    python3 R42_kpos.py
"""
import os
import gzip
import json
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))


def jload(p):
    op = gzip.open if p.endswith(".gz") else open
    with op(p, "rt") as f:
        return json.load(f)


def main():
    ty = jload(os.path.join(HERE, "29_data", "types_D6_w6.json.gz"))
    nW = len(ty["whole"])
    dec = jload(os.path.join(HERE, "42_data", "decomp_D6_w6.json.gz"))["rows"]
    kpos = set(int(T) for T, r in dec.items() if int(r["K"]) > 0)
    ar = jload(os.path.join(HERE, "29_data", "arrows_D6_w6.json.gz"))["arrows"]
    nb = defaultdict(set)
    for x, y, _ in ar:
        nb[x].add(y)
        nb[y].add(x)
    N = 32948
    st = Counter()
    for T in range(N):
        skip = {}
        for U in nb[T]:
            for V in nb[U]:
                skip[V] = skip.get(V, False) or (T in kpos or U in kpos or V in kpos)
        for V, s in skip.items():
            kind = "D" if (T == V and T < nW) else ("W" if (T < nW and V < nW) else "C")
            st["blocks %s" % kind] += 1
            st["blocks"] += 1
            if s:
                st["skipped"] += 1
                st["skipped %s" % kind] += 1
    print("K > 0 types: %d %s" % (len(kpos), sorted(kpos)))
    for k, v in sorted(st.items()):
        print("   %10d  %s" % (v, k))
    print("skipped fraction: %.4f %%" % (100.0 * st["skipped"] / st["blocks"]))


if __name__ == "__main__":
    main()
