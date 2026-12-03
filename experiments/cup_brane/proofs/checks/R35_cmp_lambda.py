"""
R35 -- compare the referee's splitting scalars lambda_V (all parameters kept; R35_data/idem_CASE_params.json, own code,
right-insertion words) with front 35's (35_data/idem_CASE_params_0_N.json, read-only), summand by summand; and check
that each is a signed monomial.  For whole summands (inversion-free delta = 0 move) lambda does not depend on the reduced
word (32 Lemma 32.B), so the two must agree exactly; for complement summands lambda depends on the chosen cosets and
words and is only compared for information.

    sage -python R35_cmp_lambda.py CASE
"""
import os
import sys
import json
import glob
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import R35_lib as L  # noqa: E402


def main():
    case = sys.argv[1]
    mine = json.load(open(os.path.join(L.CK, "R35_data", "idem_%s_params.json" % case)))
    theirs = json.load(open(sorted(glob.glob(os.path.join(L.CK, "35_data", "idem_%s_params_0_*.json" % case)))[0]))
    P = L.Poly(L.CTYPE[case], 3, keep=True, frac=True)
    F = P.B
    th = {r["U"]: r for r in theirs["rows"]}
    st = Counter()
    for r in mine["rows"]:
        U = r["U"]
        for V, lam in r["lam"].items():
            whole = r["info"][V].get("ncc") is not None and "cosets_le0" in r["info"][V]
            a = F(lam)
            b = F(th[U]["summands"][V]["lam"])
            n, d = a.numerator(), a.denominator()
            mono = len(n.monomials()) == 1 and len(d.monomials()) == 1
            kind = "whole" if whole else "complement"
            st["%s summand: own lambda a signed monomial: %s" % (kind, mono)] += 1
            if a == b:
                st["%s summand: own lambda == front 35's" % kind] += 1
            elif a == -b:
                st["%s summand: own lambda == - front 35's" % kind] += 1
            else:
                st["%s summand: own lambda / front 35's = %s" % (kind, a / b)] += 1
        st["types: own formula == stored (params kept): %s" % r["equal"]] += 1
    for k, v in sorted(st.items()):
        print("%5d  %s" % (v, k))


if __name__ == "__main__":
    main()
