"""
R37 -- 37 §5's computed patterns, re-derived from the referee's own coordinate matrices (R37_data/rule_<tag>.jsonl):
  * (I2) pairs (every delta = 2 coset inversion-free; then b <= 1): no zero coordinate (shape P, Obs. 37.5(a));
  * (P) blocks: no zero 2-path; (C) blocks (b = k-1 >= 2): is there an inversion-free coset D_0, and how many paths
    have a non-zero D_0-coordinate (37: exactly 2); (F) blocks: D_0 present? paths meeting it;
  * every coordinate in {0, 1, -1}.
Pure Python.

    python3 R37_patterns.py TAG [TAG ...]
"""
import os
import sys
import json
from collections import Counter
from fractions import Fraction
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R37_lib as L  # noqa: E402  (only open_jsonl)


def main():
    for tag in sys.argv[1:]:
        st = Counter()
        for line in L.open_jsonl(os.path.join(HERE, "R37_data", "rule_%s.jsonl" % tag)):
            r = json.loads(line)
            k, b = r["k"], r["b"]
            if not b:
                continue
            X = [[Fraction(x) for x in row] for row in r["X"]]
            st["coordinates in {0, +-1}" if all(x in (0, 1, -1) for row in X for x in row) else "a coordinate NOT in {0, +-1}"] += 1
            free = [j for j, n in enumerate(r["ncc2"]) if n == 0]
            shp = "P" if b == 1 else ("F" if b == k else ("C" if b == k - 1 else "other"))
            if all(n == 0 for n in r["ncc2"]):
                st["(I2) pairs: b = %d" % b] += 1
                st["(I2) pairs: zero coordinate present" if any(x == 0 for row in X for x in row) else
                   "(I2) pairs: no zero coordinate"] += 1
            if shp == "P":
                st["P: no zero 2-path" if all(any(row) for row in X) else "P: a ZERO 2-path"] += 1
            if shp in ("C", "F"):
                if free:
                    j = free[0]
                    nz = sum(1 for row in X if row[j])
                    st["%s k=%d: D_0 present, met by %d paths" % (shp, k, nz)] += 1
                else:
                    st["%s k=%d: no inversion-free coset (inversion move present: %s)" % (shp, k, bool(r["inv_moves"]))] += 1
        print(tag)
        for kk, vv in sorted(st.items()):
            print("   %s: %d" % (kk, vv))


if __name__ == "__main__":
    main()
