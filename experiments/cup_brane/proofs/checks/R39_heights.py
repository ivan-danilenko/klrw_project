"""
R39 -- heights of the reconstructed rational constants of 39 (relation rows of 39_data/rel_CASE.json.gz and component
coefficients of 39_data/kosz_CASE.json.gz).  Context: every such constant was obtained by rational reconstruction from
a residue mod P = 2^31 - 1.  If a reconstructed c/d (|c|, |d| <= h) differs from the true a/b, then a d - b c is a
non-zero multiple of P, so max(|a|, |b|) >= P / (2 h): a wrong lift forces a true constant of height >= P / (2 h).
This script only records the distribution of heights (a heuristic, not a proof).

    python3 R39_heights.py CASE
"""
import os
import sys
import json
import gzip
from fractions import Fraction
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
P = 2147483647


def jload(p):
    with gzip.open(p, "rt") as f:
        return json.load(f)


def main():
    case = sys.argv[1]
    rel = jload(os.path.join(HERE, "39_data", "rel_%s.json.gz" % case))
    kinds = rel.get("kinds", {})
    hist = Counter()
    hk = Counter()
    nrows = Counter()
    hmax = 0
    for key, rows in rel["rel"].items():
        kd = kinds.get(key, "?") if isinstance(kinds, dict) else "?"
        for row in rows:
            nrows[kd] += 1
            for U, c in row:
                f = Fraction(c)
                h = max(abs(f.numerator), f.denominator)
                hmax = max(hmax, h)
                hist[h] += 1
                hk[(kd, h)] += 1
    print("relation rows by kind:", dict(nrows))
    print("height of the relation coefficients (max(|num|, den)): distribution", sorted(hist.items()))
    print("by kind:", sorted(hk.items()))
    print("maximal height h = %d; a wrong lift would need a true coefficient of height >= P/(2h) = %.3g" % (
        hmax, P / (2.0 * hmax)))
    kz = jload(os.path.join(HERE, "39_data", "kosz_%s.json.gz" % case))
    hc = Counter()
    for comp in kz["components"]:
        f = Fraction(comp[2])
        hc[max(abs(f.numerator), f.denominator)] += 1
    print("height of the component coefficients: distribution", sorted(hc.items()))


if __name__ == "__main__":
    main()
