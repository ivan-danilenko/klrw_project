"""
R37 -- side check at D_6 w6 (states and arrow list of 29_data only; no element is computed): at whole pairs (T, V, all
middles whole) the numbers k (2-paths, from the arrow file) and b = #(delta = 2 double cosets s_T -> s_V)
(= dim B_2(T,V) by 37 Lemma 37.0 when min delta >= 1, which is checked) are both local.  Degree-2 generation needs
b <= k; the shape rule (31 Conj. 31.3) needs b in {0, 1, k-1, k}.  Counted on a random sample (or all) of the whole
pairs.  Also: the number of delta = 2 cosets with a same-colour inversion (Lemma 37.6: at most one without).

    sage -python R37_shape_d6.py [--sample K | --all] [--seed S]
"""
import os
import sys
import json
import gzip
import time
import random
from collections import Counter, defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R37_lib as L  # noqa: E402
RL = L.RL
T0 = time.time()


def parse(text):
    return tuple(-int(t[1:]) if t[0] == "W" else int(t) for t in text.split())


def main():
    A = json.load(gzip.open(os.path.join(HERE, "29_data", "arrows_D6_w6.json.gz"), "rt"))
    Ty = json.load(gzip.open(os.path.join(HERE, "29_data", "types_D6_w6.json.gz"), "rt"))
    n, nW = A["n"], Ty["nwhole"]
    out = defaultdict(set)
    for a, b, m in A["arrows"]:
        out[a].add(b)
        out[b].add(a)
    st = [parse(s) for s in Ty["whole"]]
    adj = RL.edges(("D", 6))
    wp = []
    for T in range(nW):
        mids = defaultdict(list)
        for U in out[T]:
            for V in out[U]:
                if V != T:
                    mids[V].append(U)
        for V, Us in mids.items():
            if V < nW and all(U < nW for U in Us):
                wp.append((T, V, len(Us)))
    seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 3799
    if "--all" not in sys.argv:
        K = int(sys.argv[sys.argv.index("--sample") + 1]) if "--sample" in sys.argv else 20000
        wp = random.Random(seed).sample(wp, K)
    c = Counter()
    bad = []
    for i, (T, V, k) in enumerate(wp):
        cs = L.cosets(adj, st[T], st[V])
        md = min(x["delta"] for x in cs)
        b = sum(1 for x in cs if x["delta"] == 2)
        ninv = sum(1 for x in cs if x["delta"] == 2 and x["ncc"])
        c["pairs"] += 1
        c["min delta >= 1" if md >= 1 else "min delta <= 0"] += 1
        c["b <= k" if b <= k else "b > k (degree-2 generation would FAIL)"] += 1
        sh = "Z" if b == 0 else ("P" if b == 1 else ("F" if b == k else ("C" if b == k - 1 else "OUTSIDE")))
        c["shape " + sh] += 1
        c["inversion-free delta=2 cosets: %d" % (b - ninv)] += 1
        if sh == "OUTSIDE" or b > k:
            if len(bad) < 10:
                bad.append((T, V, k, b, Ty["whole"][T], Ty["whole"][V]))
        if (i + 1) % 20000 == 0:
            print("[%6.1fs] %d / %d %s" % (time.time() - T0, i + 1, len(wp), dict(c)), flush=True)
    print("[%6.1fs] D6_w6 whole pairs examined: %d" % (time.time() - T0, len(wp)))
    for kk, vv in sorted(c.items()):
        print("   %s: %d" % (kk, vv))
    for x in bad:
        print("   EXAMPLE", x)


if __name__ == "__main__":
    main()
