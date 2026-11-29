"""
21 -- Task B: what the components of a stored brane do on indecomposable summands.

    sage -python 21_compB.py 15_data/brane_A3_w2.json

Every component d : v -> w (an element of e_v A e_w of q-degree 1) is classified by its origin
  'delta0'   : tree-formula term of an envelope without pairs (elementary move),
  'exchange' : tree-formula term with pairs (coefficient r_c t_cc' ..., labels exchanged),
  'glue-k'   : component of a gluing map S_k -> S_m of order k = |J_k| - |J_m|,
and, for every pair of summands g of v, g' of w (types T, T', normalised positions a, a'), by its restriction
c_g d c'_g' in Hom(P_T, P_T'):
  'iso'   : T = T', a = a'  and the coefficient of g_T is non-zero (a cancelling isomorphism),
  'arrow' : a' = a - 1 and the restriction is a non-zero element of B_1(T, T'),
  'zero'  : otherwise zero.
Reports counts per origin.
"""
import os
import sys
import importlib
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
TOP = importlib.import_module("21_top")
log = TOP.log


def main(path, seed=11):
    R = TOP.run(path, seed=seed)
    Lx, types, summ, type_of, shift = R["Lx"], R["types"], R["summ"], R["type_of"], R["shift"]
    br, verts, st_of, dq, comps = R["br"], R["verts"], R["st_of"], R["dq"], R["comps"]
    env = br["env"]
    ideal = br["ideal"]
    F = Lx.F
    # origin of each component
    origin = {}
    for k in sorted(env):
        for U in env[k].vertices():
            kinds = defaultdict(set)
            for (U2, sg, mono, sign) in env[k].d_terms(U):
                exch = any(a != b for a, b in sg.items())
                kinds[U2].add("exchange" if exch else "delta0")
            for U2, ks in kinds.items():
                origin[((k, U), (k, U2))] = "+".join(sorted(ks))
    stats = defaultdict(Counter)
    ex_pairs = Counter()
    for (va, wb, x) in comps:
        if va[0] == wb[0]:
            o = origin.get((va, wb), "?")
        else:
            o = "glue-%d" % (len(ideal[va[0]]) - len(ideal[wb[0]]))
        s, t = st_of[va], st_of[wb]
        m = dq[va] - dq[wb]
        xv = Lx.vec(x, s, t, m)
        kinds = Counter()
        for (i, T, a) in summ[va]:
            for (j, T2, a2) in summ[wb]:
                na, na2 = a - shift.get(T, 0), a2 - shift.get(T2, 0)
                _, r1, c1, _ = type_of[(s, i)]
                _, r2, _, c2 = type_of[(t, j)]
                sT, sT2 = types[T][0], types[T2][0]
                deg = r1 + m - r2
                y = Lx.mul(c1, xv, sT, s, t, r1, m)
                z = Lx.mul(y, c2, sT, t, sT2, r1 + m, -r2)
                if not any(z):
                    kinds["zero"] += 1
                    continue
                if T == T2 and a == a2:
                    kinds["iso"] += 1
                elif na - na2 == 1:
                    kinds["arrow"] += 1
                    if o.startswith("exchange"):
                        ex_pairs[(len(TOP.colstate(sT)), "same state" if sT == sT2 else "different states")] += 1
                else:
                    kinds["other(%d)" % (na - na2)] += 1
        stats[o]["components"] += 1
        for kk, c in kinds.items():
            stats[o][kk] += c
        if kinds["iso"]:
            stats[o]["components with an iso"] += 1
        if not kinds["iso"] and not kinds["arrow"]:
            stats[o]["components with neither iso nor arrow (only degree-2 restrictions between shifted summands)"] += 1
    for o in sorted(stats):
        log("  %-16s %s" % (o, dict(stats[o])))
    return stats


if __name__ == "__main__":
    main(sys.argv[1])
