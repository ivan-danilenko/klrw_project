"""
R35 -- the splitting scalars lambda_V of 35 Thm 35.2(a) at ALL whole summands of the source states, with ALL
PARAMETERS KEPT, by the referee's own code (R35_lib, right-insertion words): lambda_V := 1.(b_V a_V) (b_V a_V = lambda_V
g_t; checked to be a constant on test polynomials of M_t), compared with front 35's values (35_data/
idem_CASE_params_0_N.json, read-only).  Since the delta = 0 move is inversion-free (it is D_0), lambda does not depend
on the reduced word (32 Lemma 32.B), so the two must agree exactly.

    sage -python R35_lam.py CASE
"""
import os
import sys
import glob
import json
import time
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import R35_lib as L  # noqa: E402

T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


def main():
    case = sys.argv[1]
    C = L.Case(case, parts=False)
    P = L.Poly(C.ct, C.L, keep=True)
    F = P.B.fraction_field()
    dec = L.jload(os.path.join(L.CK, "35_data", "decomp_%s.json" % case))["rows"]
    th = {r["U"]: r for r in json.load(open(sorted(glob.glob(os.path.join(L.CK, "35_data",
                                                                            "idem_%s_params_0_*.json" % case)))[0]))["rows"]}
    st = Counter()
    examples = []
    for r in dec:
        U = r["U"]
        x = C.state[U]
        for e in r["source_summands"]:
            V = e["V"]
            if not C.whole[V]:
                continue
            t = C.state[V]
            D = [c for c in L.double_cosets(C.adj, x, t) if c["delta"] == 0]
            assert len(D) == 1
            d = D[0]["d"]
            a = P.pushpull(x, t, d)
            b = P.pushpull(t, x, L.inverse(d))
            lam = a(b(P.R(1)))
            c = P.is_const(lam)
            tests = L.run_symmetric_tests(P, t, nrand=1, deg=2)
            okg = c is not None and all(a(b(f)) == c * f for f in tests)
            mono = c is not None and len(c.monomials()) == 1 and abs(c.monomial_coefficient(c.monomials()[0])) == 1
            other = F(th[U]["summands"][str(V)]["lam"])
            st["b a = lambda g_t (constant) on tests: %s" % okg] += 1
            st["lambda a signed monomial: %s" % mono] += 1
            st["lambda == front 35's: %s" % (F(c) == other)] += 1
            if len(examples) < 4:
                examples.append((U, V, str(c)))
    for k, v in sorted(st.items()):
        log("  %5d  %s" % (v, k))
    for ex in examples:
        log("  example: U=%d V=%d lambda = %s" % ex)
    log("done")


if __name__ == "__main__":
    main()
