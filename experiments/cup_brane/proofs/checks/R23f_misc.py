"""
R23f -- recomputation of the numerical side claims of 23 sections 20.1, 20.4 that are not in any log:
  * "sharpness": among the 2778 singular (type, fixed point) pairs, those where all KLRW survivors sit in ONE degree with
    total multiplicity >= 2, and those with some repeated degree (but not all in one degree);
  * "the generic matroid alone separates 1118 of the 1120 components" (distinct fixed-point sets);
  * the number of distinct Ext polynomials;
  * the components by dim K (KLRW: N - h_0).
    python3 R23f_misc.py
"""
import os
import json
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
N = 9


def dictionary(d):
    col = dict((e, c) for e, c in d["elements"])
    out = {}
    for k, J in d["ideals"].items():
        w = [0, 1, 1, 1, 0, 0, 0]
        for e in J:
            c = col[e]
            w[c] -= 1
            w[c + 1] += 1
        out[int(k)] = "".join(str(i) for i in range(1, 7) if w[i] == 1)
    return out


def main():
    D = json.load(open(os.path.join(HERE, "21_data", "r8_types_A5_w3.json")))
    E = dictionary(D)
    one_deg = rep = sing = 0
    fsets = Counter()
    exts = Counter()
    dims = Counter()
    for r in D["rows"]:
        F = sorted(E[int(k)] for k in r["fixed_points"])
        d = N - r["ext"][0]
        fsets[tuple(F)] += 1
        exts[(r["ext"][0], tuple(map(tuple, r["ext"][1])))] += 1
        dims[d] += 1
        for k in r["fixed_points"]:
            p = E[int(k)]
            P = set(int(x) for x in p)
            deg = 0
            for i in P:
                for j in range(1, 7):
                    if j not in P and "".join(str(x) for x in sorted(P - {i} | {j})) in F:
                        deg += 1
            if deg == d:
                continue
            sing += 1
            surv = Counter()
            for h, a_, m in r["env"][str(k)]["surviving"]:
                surv[h] += m
            if len(surv) == 1 and sum(surv.values()) >= 2:
                one_deg += 1
            elif any(v >= 2 for v in surv.values()):
                rep += 1
    print("singular pairs %d; all survivors in one degree with multiplicity >= 2: %d; some repeated degree (not all in one): %d"
          % (sing, one_deg, rep))
    print("distinct fixed-point sets among the 1120 types: %d; sets carried by 2+ types: %s" % (
        len(fsets), [(k if len(k) < 20 else "all 20 points", v) for k, v in fsets.items() if v > 1]))
    print("distinct Ext polynomials: %d" % len(exts))
    print("types by d = N - h_0: %s" % [dims.get(q, 0) for q in range(N + 1)])


if __name__ == "__main__":
    main()
