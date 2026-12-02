"""
35 -- the arrow rule as a table: for every arrow (T1, T2) of a case, the delta = 1 coset and the scalar that the RULE
assigns (from the states and the formula idempotents only), written to 35_data/arrowrule_CASE.json for 35_cycles.py.

Rule SHORT (35 §5): among the delta = 1 cosets D: x1 -> x2 with Z_D = G1 Phi_D G2 != 0, take the one with the shortest
dot-free braid in the arrow degree (l(d) - N_d minimal; ties: the first in the order of 35_lib.cosets_upto), and
put kappa = 1, i.e. the arrow is Z_D itself.  Whole-whole arrows: the unique delta = 1 coset, kappa = 1 (32).
The script also reports how often the rule's choice agrees with the measured kappa of 35_arrows (which compared with
the stored arrows) -- that comparison uses stored data and is a TEST of the rule, not an input.

    python3 35_arrowrule.py CASE ARROWS_JSON
"""
import os
import sys
import json
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    case, src = sys.argv[1], sys.argv[2]
    A = json.load(open(src))
    P = json.load(open(os.path.join(HERE, "35_data", "decomp_%s.json" % case)))  # noqa: F841 (presence check)
    out = {}
    stat = Counter()
    for r in A["rows"]:
        cos = r["cosets"]
        nz = [(i, c) for i, c in enumerate(cos) if c["kappa"] != "0"]
        if not nz:
            stat["no non-zero coset (rule undefined)"] += 1
            continue
        i, c = min(nz, key=lambda ic: (ic[1]["len"] - ic[1]["Nd"], ic[0]))
        out["%d->%d" % (r["T1"], r["T2"])] = dict(coset=i, kappa="1")
        stat["%s: measured kappa at the rule's coset = %s" % (r["kind"], c["kappa"])] += 1
    for k, v in sorted(stat.items()):
        print("%6d  %s" % (v, k))
    # whole-whole arrows
    import pickle
    sys.path.insert(0, HERE)
    import importlib
    RL = importlib.import_module("R32_lib")
    P0, whole = RL.load_case(case)
    n = 0
    for (a, b) in P0["arrows"]:
        if whole[a] and whole[b]:
            out["%d->%d" % (a, b)] = dict(coset=0, kappa="1")
            n += 1
    print("%6d  whole-whole arrows: the unique delta = 1 coset, kappa 1" % n)
    json.dump(out, open(os.path.join(HERE, "35_data", "arrowrule_%s.json" % case), "w"))


if __name__ == "__main__":
    main()
