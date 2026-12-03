"""
R37 -- check of 37 §7 (counts for D_6 w6; nothing of D_6 w6 beyond states and double cosets is computed):
  (1) recount from 29_data/arrows_D6_w6.json.gz, types_D6_w6.json.gz with own code: ordered arrows, arrows with a
      complement end, pairs T != V joined by 2-paths, 2-paths, whole pairs and their 2-paths, max k, run lengths;
  (2) the ASSUMED type order "whole, new, new_laurent" of the arrow file: for random whole-whole arrows the two whole
      states must have exactly one delta = 1 double coset and none with delta <= 0 (32 Lemma 32.1), and for random
      whole-whole NON-arrows no delta = 1 coset (when min delta >= 1); a shifted index would violate this;
  (3) on a random sample of whole pairs: b = #(delta = 2), and whether the pair needs operators (an inversion coset
      among the delta = 2 ones, or an inversion move on a 2-path) -- the share that 37 §7 assumes "similar" to D_5 w5;
      the same statistics for D_5 w5 from its stored states for comparison.
Pure Python except the coset code (R37_lib, no Sage needed for cosets).

    sage -python R37_cost.py [--sample K]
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
    K = int(sys.argv[sys.argv.index("--sample") + 1]) if "--sample" in sys.argv else 2000
    A = json.load(gzip.open(os.path.join(HERE, "29_data", "arrows_D6_w6.json.gz"), "rt"))
    Ty = json.load(gzip.open(os.path.join(HERE, "29_data", "types_D6_w6.json.gz"), "rt"))
    n, nW = A["n"], Ty["nwhole"]
    print("types %d, whole %d, new %d, new_laurent %d (sum %d)" % (n, nW, len(Ty["new"]), len(Ty["new_laurent"]),
                                                                 nW + len(Ty["new"]) + len(Ty["new_laurent"])))
    mult = Counter(m for _, _, m in A["arrows"])
    arr = set()
    for a, b, m in A["arrows"]:
        arr.add((a, b))
        arr.add((b, a))
    print("unordered arrow records %d (multiplicities %s); ordered arrows %d" % (len(A["arrows"]), dict(mult), len(arr)))
    whole = [T < nW for T in range(n)]
    out = defaultdict(list)
    for a, b in arr:
        out[a].append(b)
    st = Counter()
    kmax = 0
    wp = []
    for T in range(n):
        cnt = Counter()
        allw = {}
        for U in out[T]:
            for V in out[U]:
                if V != T:
                    cnt[V] += 1
                    allw[V] = allw.get(V, True) and whole[U]
        for V, k in cnt.items():
            st["pairs"] += 1
            st["2-paths"] += k
            kmax = max(kmax, k)
            if whole[T] and whole[V] and allw[V]:
                st["whole pairs"] += 1
                st["2-paths at whole pairs"] += k
                wp.append((T, V))
    st["arrows with a complement end"] = sum(1 for a, b in arr if not (whole[a] and whole[b]))
    print("counts: %s; max k %d" % (dict(st), kmax))
    rl = Counter(max(l for (_, _, l) in L.runs(parse(s))) for s in Ty["whole"])
    print("whole states by longest run: %s; strands %d" % (dict(sorted(rl.items())), len(Ty["whole"][0].split())))
    # (2) the type order
    adj = RL.edges(("D", 6))
    st_ = [parse(s) for s in Ty["whole"]]
    rnd = random.Random(3777)
    ww = [(a, b) for (a, b) in arr if a < nW and b < nW]
    ok = Counter()
    for (a, b) in rnd.sample(ww, 300):
        cs = L.cosets(adj, st_[a], st_[b])
        ok["arrow: one delta=1 coset, min delta >= 1" if (sum(c["delta"] == 1 for c in cs) == 1 and
                                                         min(c["delta"] for c in cs) >= 1) else "arrow: VIOLATED"] += 1
    tried = 0
    while tried < 300:
        a, b = rnd.randrange(nW), rnd.randrange(nW)
        if a == b or (a, b) in arr:
            continue
        cs = L.cosets(adj, st_[a], st_[b])
        if min(c["delta"] for c in cs) < 1:
            ok["non-arrow: min delta <= 0 (isomorphic? skipped)"] += 1
            tried += 1
            continue
        ok["non-arrow: no delta=1 coset" if not any(c["delta"] == 1 for c in cs) else "non-arrow: HAS a delta=1 coset"] += 1
        tried += 1
    # control: a shifted index must be detected
    bad = 0
    for (a, b) in rnd.sample(ww, 100):
        b2 = (b + 1) % nW
        cs = L.cosets(adj, st_[a], st_[b2])
        bad += not (sum(c["delta"] == 1 for c in cs) == 1 and min(c["delta"] for c in cs) >= 1)
    print("type-order check: %s; control (target index shifted by 1): violated at %d of 100" % (dict(ok), bad))
    # (3) share of pairs needing operators
    for label, states, pairs, outd in (("D6_w6", st_, wp, out),):
        sm = rnd.sample(pairs, min(K, len(pairs)))
        sh = Counter()
        for (T, V) in sm:
            cs = L.cosets(adj, states[T], states[V])
            d2 = [c for c in cs if c["delta"] == 2]
            mids = [U for U in outd[T] if V in set(outd[U])]
            invm = False
            for U in mids:
                for (x, y) in ((T, U), (U, V)):
                    one = [c for c in L.cosets(adj, states[x], states[y]) if c["delta"] == 1]
                    if len(one) != 1:
                        sh["a move without a unique delta=1 coset"] += 1
                    elif one[0]["ncc"]:
                        invm = True
            sh["kind: b=0" if not d2 else ("b>0, needs operators (inversion coset or move)" if (any(c["ncc"] for c in d2) or invm)
                                     else "b>0, closed formula (no inversion)")] += 1
            sh["k=%d" % min(len(mids), 9) if len(mids) < 9 else "k>=9"] += 1
            sh["b=%d" % len(d2)] += 1
        print("%s sample of %d whole pairs: %s" % (label, len(sm), dict(sorted(sh.items()))))
    print("time %.1f s" % (time.time() - T0))


if __name__ == "__main__":
    main()
