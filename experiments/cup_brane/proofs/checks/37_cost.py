#!/usr/bin/env python3
"""
37 -- counts for the cost estimate of the local rule at D_6 w6 (nothing of D_6 w6 is computed except these counts):
from 29_data/arrows_D6_w6.json.gz (arrow pairs) and 29_data/types_D6_w6.json.gz (type list: 'whole' states first,
then 'new', then 'new_laurent' -- the order of the arrow file is ASSUMED to be this one, as in 34 §5):
  * ordered arrows, pairs (T, V), T != V, joined by 2-paths, 2-paths T -> U -> V with T != V;
  * the same split by whole pairs (T, V and every middle whole) and pairs with a complement;
  * run lengths of the whole states; largest number of 2-paths at one pair.
For comparison the same counts for the stored cases from the part-file arrow lists (R32_lib.load_case is NOT used, to
stay pure Python: the arrows are read from 34_data/cartan_CASE.json.gz).

    python3 37_cost.py
"""
import os
import sys
import json
import gzip
import time
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
T0 = time.time()


def runs_of(text):
    s = text.split()
    out = []
    i = 0
    while i < len(s):
        if s[i].startswith("W"):
            i += 1
            continue
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        out.append(j - i + 1)
        i = j + 1
    return out


def count(n, arrows, whole):
    out = defaultdict(list)
    for a, b in arrows:
        out[a].append(b)
    st = Counter()
    kmax = 0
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
    st["arrows (ordered)"] = len(arrows)
    st["max 2-paths at one pair"] = kmax
    st["types"] = n
    st["whole types"] = sum(whole)
    st["sum deg^2"] = sum(len(out[U]) ** 2 for U in range(n))
    return st


def main():
    for case in ["A3_w2", "A4_w2", "D4_w1", "D5_w1", "A5_w2", "A5_w3", "D5_w5"]:
        c = json.load(gzip.open(os.path.join(HERE, "34_data", "cartan_%s.json.gz" % case), "rt"))
        st = count(c["ntypes"], [tuple(a) for a in c["arrows"]], c["whole"])
        print("%s: %s" % (case, dict(st)), flush=True)
    A = json.load(gzip.open(os.path.join(HERE, "29_data", "arrows_D6_w6.json.gz"), "rt"))
    Ty = json.load(gzip.open(os.path.join(HERE, "29_data", "types_D6_w6.json.gz"), "rt"))
    n = A["n"]
    nW = Ty["nwhole"]
    assert n == nW + len(Ty["new"]) + len(Ty["new_laurent"])
    arr = set()
    for a, b, m in A["arrows"]:
        assert m == 1
        arr.add((a, b))
        arr.add((b, a))
    whole = [T < nW for T in range(n)]
    st = count(n, sorted(arr), whole)
    print("D6_w6: %s" % dict(st), flush=True)
    ca = sum(1 for (a, b) in arr if not (whole[a] and whole[b]))
    print("D6_w6: ordered arrows with a complement end: %d of %d" % (ca, len(arr)))
    for case in ["A5_w3", "D5_w5"]:
        c = json.load(gzip.open(os.path.join(HERE, "34_data", "cartan_%s.json.gz" % case), "rt"))
        w = c["whole"]
        print("%s: ordered arrows with a complement end: %d of %d" % (
            case, sum(1 for a, b in c["arrows"] if not (w[a] and w[b])), len(c["arrows"])))
    rl = Counter()
    for s in Ty["whole"]:
        rl[max(runs_of(s))] += 1
    print("D6_w6 whole states by longest run: %s" % dict(sorted(rl.items())))
    nstr = len(Ty["whole"][0].split())
    print("D6_w6 strands per state: %d" % nstr)
    print("time %.1f s" % (time.time() - T0))


if __name__ == "__main__":
    main()
