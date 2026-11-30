"""
23, round 2 -- test of prediction P2 (23 section 9.2): the minimal resolution of the one-stack cube C(w_J) (one red
strand; 21_probe.py env mode) has types <-> components K of Lambda with p_J in K inside the Schubert variety X_J, and
Ext(L_w, L_K) = eta_{K, p_J}(t) = t^{dim K} l_{K,p_J}(t^{-2}).

    python3 23_onered.py ROWS.json A|D N P [--rows-key rows]      (P = fixed point label, e.g. 34, -1)

Compares the multiset of Ext polynomials of the distinct probe types (footprints) with the multiset of predicted ones
(only multisets: a one-stack cube has no envelope sets to identify types).  Also prints the alternative "K cap X_J^o for all
K through p_J" count.  Pure Python.
"""
import sys
import os
import json
import importlib.util
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("hyp", os.path.join(HERE, "23_hyp.py"))
HY = importlib.util.module_from_spec(spec)
spec.loader.exec_module(HY)


def main():
    rowsp, kind, n, p = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    key = sys.argv[sys.argv.index("--rows-key") + 1] if "--rows-key" in sys.argv else "rows"
    rows = json.load(open(rowsp))[key]
    byfp = {}
    for r in rows:
        surv = r["surviving"] if not isinstance(r["surviving"], str) else eval(r["surviving"])
        if r["footprint"] in byfp or not surv:
            continue
        byfp[r["footprint"]] = surv
    got = Counter()
    nonlin = 0
    for surv in byfp.values():
        if len(set(a - h for (h, a, m) in surv)) > 1:
            nonlin += 1
        pol = Counter()
        for (h, a, m) in surv:
            pol[h] += m
        got[tuple(sorted(pol.items()))] += 1
    comps, N = HY.gr_A(n) if kind == "A" else HY.gr_D(n)
    bru = HY.bruhat(kind, n)
    pred = Counter()
    through = 0
    for c in comps:
        if p in c["per"]:
            through += 1
            if all(bru(q, p) for q in c["per"]):
                pred[tuple(sorted(c["per"][p][1].items()))] += 1
    tot_g = sum(sum(m for _, m in k) * v for k, v in got.items())
    tot_p = sum(sum(m for _, m in k) * v for k, v in pred.items())
    print("%s: computed %d types (%d non-linear), %d minimal summands; P2 predicts %d types, %d summands "
          "(components through p: %d)" % (os.path.basename(rowsp), sum(got.values()), nonlin, tot_g, sum(pred.values()),
                                          tot_p, through))
    for k in sorted(set(got) | set(pred), key=lambda k: (len(k), k)):
        flag = "" if got[k] == pred[k] else "   <-- DIFFER"
        print("  %-34s computed %3d  predicted %3d%s" % (HY.fmt(Counter(dict(k))), got[k], pred[k], flag))
    print("P2 %s" % ("AGREES (multiset of Ext polynomials)" if got == pred else "FAILS"))


if __name__ == "__main__":
    main()
