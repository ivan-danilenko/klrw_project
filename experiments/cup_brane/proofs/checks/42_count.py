"""
42 -- counts for the D_6 omega_6 production plan (no algebra): types (whole / integral complement / Laurent), ordered
arrows, 2-paths T -> U -> V, blocks (T, V) by kind (W: both whole, T != V; D: T = V whole; C: an end a complement),
2-paths per block, maximal in/out degree; the same for any case with a 39-style cartan file.

Data (read-only): 29_data/types_D6_w6.json.gz (type order: whole, new (integral complements), new_laurent),
29_data/arrows_D6_w6.json.gz (entries [T, U, [q^1]C'] with T < U; [q^1]C' symmetric, 29_f4.py).

    python3 42_count.py [--out 42_data/count_D6_w6.json]
"""
import os
import sys
import json
import gzip
import time
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
T0 = time.time()


def log(*a):
    import resource
    print("[%7.1fs]" % (time.time() - T0), *a,
          "{%.2f GB}" % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30), flush=True)


def load_d6():
    ty = json.load(gzip.open(os.path.join(HERE, "29_data", "types_D6_w6.json.gz"), "rt"))
    nW = len(ty["whole"])
    nI = len(ty["new"])
    nL = len(ty["new_laurent"])
    ar = json.load(gzip.open(os.path.join(HERE, "29_data", "arrows_D6_w6.json.gz"), "rt"))
    vals = Counter(a[2] for a in ar["arrows"])
    arrows = set()
    for T, U, c in ar["arrows"]:
        assert c == 1
        arrows.add((T, U))
        arrows.add((U, T))
    return ty, nW, nI, nL, sorted(arrows), vals


def main():
    ty, nW, nI, nL, arrows, vals = load_d6()
    n = nW + nI + nL
    whole = np.zeros(n, dtype=bool)
    whole[:nW] = True
    log("D6_w6: %d types = %d whole + %d integral complements + %d Laurent; %d ordered arrows ([q^1]C' values %s)" % (
        n, nW, nI, nL, len(arrows), dict(vals)))
    out = defaultdict(list)
    for a, b in arrows:
        out[a].append(b)
    deg = Counter(len(v) for v in out.values())
    log("max out-degree %d, mean %.2f" % (max(deg), len(arrows) / n))
    kinds = Counter()
    paths = Counter()
    kpaths = Counter()
    hist = Counter()
    per_T = np.zeros(n, dtype=np.int64)        # number of 2-paths starting at T
    blocks_T = np.zeros(n, dtype=np.int64)
    for T in range(n):
        mids = defaultdict(int)
        for U in out[T]:
            for V in out[U]:
                mids[V] += 1
        per_T[T] = sum(mids.values())
        blocks_T[T] = len(mids)
        for V, k in mids.items():
            if T == V:
                kd = "D" if whole[T] else "C"
            elif whole[T] and whole[V]:
                kd = "W"
            else:
                kd = "C"
            kinds[kd] += 1
            kpaths[kd] += k
            hist[k] += 1
        paths["all"] += per_T[T]
    log("2-paths: %d; blocks: %d (W %d, D %d, C %d); 2-paths by kind %s" % (
        paths["all"], sum(kinds.values()), kinds["W"], kinds["D"], kinds["C"], dict(kpaths)))
    log("blocks by number of middles k: %s" % dict(sorted(hist.items())[:20]))
    log("2-paths per first type: mean %.1f, max %d; whole first types %d paths, complement first types %d paths" % (
        per_T.mean(), per_T.max(), per_T[:nW].sum(), per_T[nW:].sum()))
    res = dict(n=n, nW=nW, nI=nI, nL=nL, arrows=len(arrows), paths=int(paths["all"]),
               blocks=dict(kinds), paths_by_kind=dict(kpaths), k_hist={str(k): v for k, v in hist.items()},
               paths_wholeT=int(per_T[:nW].sum()), paths_complT=int(per_T[nW:].sum()),
               blocks_wholeT=int(blocks_T[:nW].sum()), blocks_complT=int(blocks_T[nW:].sum()))
    if "--out" in sys.argv:
        p = sys.argv[sys.argv.index("--out") + 1]
        json.dump(res, open(p, "w"), indent=1)
        log("wrote", p)


if __name__ == "__main__":
    main()
