"""
R42 -- explains the negative-control outcomes of R42_klrw.py (control: the first stored row with its first non-zero
coefficient, at position j, raised by 1; the check is that the modified combination does NOT vanish).  Since the stored
rows span the whole relation space (rank over QQ = k - #rows, checked exactly in R42_klrw.py), the modified row vanishes
iff the unit vector e_j lies in the row space, i.e. iff the 2-path through the j-th middle is itself zero.  Here, from the
data only (own exact RREF over QQ), the number of blocks per kind and part where e_j lies in the row space: this must
equal the number of "control ... does not vanish: False" in each log.

    python3 R42_ctrl.py SAMPLE.json N_PARTS
"""
import sys
import json
import importlib
import os
from fractions import Fraction
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
S1 = importlib.import_module("R42_stage1")


def main():
    S = json.load(open(sys.argv[1]))
    n = int(sys.argv[2])
    for grp in ("main", "D", "S"):
        for pi in range(n):
            st = Counter()
            for key in S["groups"][grp][pi::n]:
                b = S["blocks"][key]
                T, V = key.split(",")
                kind = "S" if (b["kind"] == "C" and T == V) else b["kind"]
                if not b["r"]:
                    continue
                k = len(b["m"])
                rows = [[Fraction(x) for x in r] for r in b["r"]]
                j = next(i for i, c in enumerate(rows[0]) if c)
                e = [Fraction(int(i == j)) for i in range(k)]
                inspan = len(S1.ech(rows + [e], k)) == len(S1.ech(rows, k))
                st["[%s] control vacuous (e_j in the row space: the 2-path through middle j is 0): %s" % (kind, inspan)] += 1
            if st:
                print("group %s part %d/%d:" % (grp, pi, n))
                for kk, v in sorted(st.items()):
                    print("   %5d  %s" % (v, kk))


if __name__ == "__main__":
    main()
