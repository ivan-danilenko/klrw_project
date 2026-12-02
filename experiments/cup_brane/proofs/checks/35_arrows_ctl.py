"""
35 -- negative controls for Rule SHORT (35 §5.1), on a random sample of arrows with a complement end:
  (n1) the rule's element with the complement idempotent(s) left out (Phi_{D*} alone) == stored arrow?   (should fail)
  (n2) the rule's element with the coset chosen as the LONGEST non-zero one instead of the shortest       (should fail
       where there are >= 2 non-zero cosets with different kappa or where the element differs)
  (n3) 2 * rule's element == stored arrow?                                                                 (must fail)
  (p)  the rule itself again (positive, as a consistency check of this script)
Uses 35_data/arrows_CASE_p1.json (coset list of 35_arrows) and the formula idempotents.

    sage -python 35_arrows_ctl.py CASE N
"""
import os
import sys
import json
import time
import random
import importlib
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
X = importlib.import_module("35_lib")
I = importlib.import_module("35_idem")
RL = X.RL
T0 = time.time()


def main():
    case, N = sys.argv[1], int(sys.argv[2])
    F = X.Fam(case)
    dec = json.load(open(os.path.join(HERE, "35_data", "decomp_%s.json" % case)))
    rows = {r["U"]: r for r in dec["rows"]}
    A = json.load(open(os.path.join(HERE, "35_data", "arrows_%s_p1.json" % case)))
    O = X.Ops(case, len(F.state[0]), keep=False)
    R = O.rep
    G = I.build_all(O, F, rows)
    sample = random.Random(353).sample(A["rows"], min(N, len(A["rows"])))
    st = Counter()
    for r in sample:
        T1, T2 = r["T1"], r["T2"]
        x1, x2 = F.state[T1], F.state[T2]
        alpha = R.sym(R.from_json(x1, F.P0["arrow_json"]["%d->%d" % (T1, T2)]), x1)
        cos = [c for c in X.cosets_upto(O.adj, x1, x2, 1) if c["delta"] == 1]
        nz = [i for i, c in enumerate(r["cosets"]) if c["kappa"] != "0"]
        i = min(nz, key=lambda j: (r["cosets"][j]["len"] - r["cosets"][j]["Nd"], j))
        il = max(nz, key=lambda j: (r["cosets"][j]["len"] - r["cosets"][j]["Nd"], -j))

        def Z(k, with_g=True):
            z = O.phi_M(x1, x2, cos[k]["d"])
            if with_g and not F.whole[T1]:
                z = R.sym(R.comp(G[T1], z), x1)
            if with_g and not F.whole[T2]:
                z = R.sym(R.comp(z, G[T2]), x1)
            return z
        z = Z(i)
        st["(p) rule == stored: %s" % R.equal(z, alpha)] += 1
        st["(n1) idempotent(s) left out: detected (!= stored) %s" % (not R.equal(Z(i, False), alpha))] += 1
        st["(n3) twice the rule's element: detected %s" % (not R.equal({k: 2 * v for k, v in z.items()}, alpha))] += 1
        if il != i:
            st["(n2) longest non-zero coset instead: detected %s" % (not R.equal(Z(il), alpha))] += 1
        else:
            st["(n2) not applicable (one non-zero coset)"] += 1
    print("[%.0fs] %s: %d sampled arrows" % (time.time() - T0, case, len(sample)))
    for k, v in sorted(st.items()):
        print("%6d  %s" % (v, k))


if __name__ == "__main__":
    main()
