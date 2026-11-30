"""
R23f -- compare the referee's own cell computation (R23f_data/cells_3_6_S.json, GF(31991)) with
  (a) 23's components (23_data/gr36_components.json, GF(32003)): per cell, multiset of keys (fixed-point set, dim K),
      and equality of the ideals of K (reduced Groebner bases in the same cell chart, compared as point sets of
      generators after renaming 23's a{j}_{a} -> my u{j}_{a});
  (b) the KLRW data (21_data/r8_types_A5_w3.json): the dictionary envelope -> fixed point recomputed here from the
      weights mu_J = omega_3 - sum alpha_{c(b)}, the KLRW per-cell count (# types with Bruhat-max of F_T = S), and the keys.

    python3 R23f_compare.py
"""
import os
import json
import glob
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
N = 9


def gale_le(S, T):
    return all(a <= b for a, b in zip(sorted(S), sorted(T)))


def dictionary(d):
    col = dict((e, c) for e, c in d["elements"])
    out = {}
    for k, J in d["ideals"].items():
        # weight vector in eps-coordinates: omega_3 = e1+e2+e3, alpha_c = e_c - e_{c+1}
        w = [0, 1, 1, 1, 0, 0, 0]
        for e in J:
            c = col[e]
            w[c] -= 1
            w[c + 1] += 1
        assert sorted(w[1:]) == [0, 0, 0, 1, 1, 1], w
        out[int(k)] = "".join(str(i) for i in range(1, 7) if w[i] == 1)
    return out


def main():
    D = json.load(open(os.path.join(HERE, "21_data", "r8_types_A5_w3.json")))
    G = json.load(open(os.path.join(HERE, "23_data", "gr36_components.json")))["comps"]
    E = dictionary(D)
    print("dictionary (recomputed from weights):", " ".join("%d:%s" % (k, E[k]) for k in sorted(E)))
    # KLRW keys and per-cell counts
    tkeys = Counter()
    tcell = Counter()
    for r in D["rows"]:
        F = tuple(sorted(E[int(k)] for k in r["fixed_points"]))
        mx = [S for S in F if all(gale_le(T, S) for T in F)]
        mn = [S for S in F if all(gale_le(S, T) for T in F)]
        assert len(mx) == 1 and len(mn) == 1
        tkeys[(F, N - r["ext"][0])] += 1
        tcell[mx[0]] += 1
    tot = Counter()
    for f in sorted(glob.glob(os.path.join(HERE, "R23f_data", "cells_3_6_*.json"))):
        M = json.load(open(f))
        S = M["S"]
        mine = Counter((tuple(sorted(c["fixed"])), c["dimK"]) for c in M["comps"])
        theirs_c = [c for c in G if c["cell"] == S]
        theirs = Counter((tuple(sorted(c["fixed"])), c["dimK"]) for c in theirs_c)
        klrw = Counter({k: v for k, v in tkeys.items() if [x for x in k[0] if all(gale_le(y, x) for y in k[0])] == [S]})
        # ideals of K: 23 stores the GB of K in the cell chart in variables a{j}_{a}; mine u{j}_{a} on the support only,
        # so compare via the key (fixed set, dim) -> my K generators vs theirs restricted (set non-support vars to 0)
        same_ideal = 0
        theirs_by_key = {(tuple(sorted(c["fixed"])), c["dimK"]): c for c in theirs_c}
        for c in M["comps"]:
            key = (tuple(sorted(c["fixed"])), c["dimK"])
            t = theirs_by_key.get(key)
            if t is None:
                continue
            sup = set(v.replace("u", "a") for v in c["support"])
            tg = []
            for g in t["K"]:
                if g.strip() in t["anames"] and g.strip() not in sup:
                    continue          # the linear generators = non-support coordinates
                tg.append(g.replace("a", "u").replace(" ", ""))
            if sorted(tg) == sorted(x.replace(" ", "") for x in c["K"]):
                same_ideal += 1
        ok_t = (mine == theirs)
        ok_k = (mine == klrw)
        tot["comps"] += sum(mine.values())
        tot["ok23"] += ok_t
        tot["okklrw"] += ok_k
        tot["cells"] += 1
        print("cell %s: mine %d, 23 %d, KLRW count %d; key multisets equal to 23: %s, to KLRW: %s; distinct keys mine %d; "
              "K ideals literally equal to 23's (same GB string) %d / %d" % (
                  S, sum(mine.values()), len(theirs_c), tcell[S], ok_t, ok_k, len(mine), same_ideal, sum(mine.values())))
    print("TOTAL over %d recomputed cells: %d components; cells with key multiset = 23: %d, = KLRW: %d" % (
        tot["cells"], tot["comps"], tot["ok23"], tot["okklrw"]))
    print("KLRW per-cell counts (Bruhat max of F_T):", dict(sorted(tcell.items(), key=lambda x: (sum(int(c) for c in x[0]), x[0]))))


if __name__ == "__main__":
    main()
