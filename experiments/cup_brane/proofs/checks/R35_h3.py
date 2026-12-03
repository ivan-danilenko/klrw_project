"""
R35 -- (H3) of 35 Theorem 35.2 at the COMPLEMENT summands of 26's source states (own coset enumeration, R35_lib):
for every complement U and every complement summand V of its source state x (list from 35_data/decomp_CASE.json,
read-only), the double cosets x -> s_V and s_V -> x with delta = 0 and their same-colour inversions.

    python3 R35_h3.py CASE
"""
import os
import sys
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import R35_lib as L  # noqa: E402


def main():
    case = sys.argv[1]
    C = L.Case(case, parts=False)
    dec = L.jload(os.path.join(L.CK, "35_data", "decomp_%s.json" % case))["rows"]
    st = Counter()
    ex = []
    for r in dec:
        U = r["U"]
        x = C.state[U]
        for e in r["source_summands"]:
            V = e["V"]
            if C.whole[V]:
                continue
            s = C.state[V]
            a = [c for c in L.double_cosets(C.adj, x, s) if c["delta"] <= 0]
            b = [c for c in L.double_cosets(C.adj, s, x) if c["delta"] <= 0]
            neg = any(c["delta"] < 0 for c in a + b)
            n0 = sum(1 for c in a if c["delta"] == 0)
            bad_a = sum(1 for c in a if c["delta"] == 0 and c["ncc"] > 0)
            bad_b = sum(1 for c in b if c["delta"] == 0 and c["ncc"] > 0)
            h3 = bad_a == 0 and bad_b == 0
            st["complement summands"] += 1
            st["(H3) holds (all delta=0 cosets x<->s_V inversion-free): %s" % h3] += 1
            st["delta<0 cosets present: %s" % neg] += 1
            st["#delta=0 cosets x->s_V = %d, of which with an inversion %d" % (n0, bad_a)] += 1
            if not h3 and len(ex) < 5:
                ex.append((U, L.fmt(x), V, L.fmt(s), [(c["d"], c["ncc"]) for c in a if c["delta"] == 0]))
    for k, v in sorted(st.items()):
        print("%5d  %s" % (v, k))
    for e in ex:
        print("example: U=%d x=%s  V=%d s_V=%s  delta=0 cosets (d, ncc): %s" % e)


if __name__ == "__main__":
    main()
