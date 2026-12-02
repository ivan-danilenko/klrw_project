"""
35 -- summaries of the json outputs (no computation in the algebra): arrows (coset / kappa patterns), idempotent scalars.

    python3 35_summ.py arrows 35_data/arrows_CASE_p1.json
    python3 35_summ.py lambdas 35_data/idem_CASE_params_0_N.json
"""
import sys
import json
from collections import Counter


def arrows(path):
    A = json.load(open(path))
    st = Counter()
    pat = Counter()
    for r in A["rows"]:
        cos = r["cosets"]
        ks = [c["kappa"] for c in cos]
        nz = [i for i, k in enumerate(ks) if k != "0"]
        pat[(r["kind"], len(cos), tuple(ks))] += 1
        # rule SHORT
        if nz:
            i = min(nz, key=lambda j: (cos[j]["len"] - cos[j]["Nd"], j))
            st["%s SHORT: kappa %s" % (r["kind"], ks[i])] += 1
            j = min(range(len(cos)), key=lambda j: (cos[j]["len"] - cos[j]["Nd"], j))
            st["%s SHORTEST (zero allowed) is non-zero: %s" % (r["kind"], ks[j] != "0")] += 1
            lead = [k for k, c in zip(ks, cos) if c["lead"]]
            st["%s LEAD: kappa %s" % (r["kind"], lead[0] if lead else "-")] += 1
            st["%s number of non-zero cosets %d of %d" % (r["kind"], len(nz), len(cos))] += 1
            st["%s non-zero kappas %s" % (r["kind"], sorted(ks[k] for k in nz))] += 1
            st["%s inversions in the SHORT coset: %s" % (r["kind"], cos[i]["ncc"] > 0)] += 1
        else:
            st["%s ALL ZERO" % r["kind"]] += 1
    for k, v in sorted(st.items()):
        print("%6d  %s" % (v, k))
    print("most common patterns (kind, #cosets, kappas in coset order):")
    for k, v in pat.most_common(25):
        print("%6d  %s" % (v, k))


def lambdas(path):
    A = json.load(open(path))
    c = Counter()
    for r in A["rows"]:
        for V, s in r["summands"].items():
            c[(s["whole"], s["lam"], s.get("closed_ok"))] += 1
    for k, v in sorted(c.items(), key=lambda kv: -kv[1]):
        print("%6d  whole=%s lambda=%s closed_ok=%s" % (v, k[0], k[1], k[2]))


if __name__ == "__main__":
    {"arrows": arrows, "lambdas": lambdas}[sys.argv[1]](sys.argv[2])
