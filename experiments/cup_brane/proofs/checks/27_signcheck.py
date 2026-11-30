"""
27 -- re-evaluate a quantum-group output file with the sign-corrected statement  E_T(-q) = (-q)^N [b_T](x)
(x normalised by the coefficient 1 at v_omega (x) v'_{-omega}; equivalently [L] = sum_lambda (-q)^{ht(lambda - w_0 omega)}
1 (x) v_lambda (x) v'_{-lambda}); for N even this is the comparison made inside 27_qgroup*.py.
    python3 27_signcheck.py CASE ...
"""
import sys, os, json, importlib.util
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("lib27", os.path.join(HERE, "27_lib.py"))
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
for case in sys.argv[1:]:
    N = L.CASES[case][4]
    q = json.load(open(os.path.join(HERE, "27_data", "qgroup_%s.json" % case)))
    d, exts = L.load_terms(case)
    ok = 0
    tot = [0] * (2 * N + 1)
    for T, cf in enumerate(q["coefficients_x"]):
        E = [0] * (2 * N + 1)
        good = True
        for e, c in cf.items():
            e = int(e)
            h = N - e                  # q = v^{-1}: v^e = q^{-e}; times q^N
            if not 0 <= h <= 2 * N:
                good = False
                continue
            E[h] += (-1) ** N * (-1) ** h * c
        tot = [a + b for a, b in zip(tot, E)]
        ok += good and E == exts[T][:2 * N + 1]
    print("%s (N = %d): E_T(-q) = (-q)^N [b_T](x) for %d / %d types; totals %s = %d" % (case, N, ok, len(exts), tot, sum(tot)))
