"""
22 -- Round 2 benchmark: exact particular solutions of the local systems of the lift.

    sage -python 22_bench_solve.py SYSTEM.sobj [...]        (systems saved by 22_profile.py --dump DIR MIN)

For each saved system (M sparse over QQ, b): (a) Sage's M.solve_right(b) over QQ (what 22_brane.py did before Round
2); (b) Sage's sparse echelon form of [M | b] over GF(p); (c) Sage's dense echelon form over GF(p) (LinBox, p < 2^23);
(d) 22_brane.Brane._solve_modp = 15_lib.solve_mod_p (sparse elimination, singletons first, Markowitz-like pivots)
lifted to QQ and checked exactly (M x = b over QQ).  (b), (c) only decide consistency (no lift).
"""
import os
import sys
import time
import importlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
BR = importlib.import_module("22_brane")
from sage.all import load, GF, matrix, previous_prime  # noqa: E402


def modp_matrix(M, b, p, sparse):
    Fp = GF(p)
    nc = M.ncols()
    d = {(i, j): Fp(v.numerator()) / Fp(v.denominator()) for (i, j), v in M.dict().items()}
    for i, v in b.dict().items():
        d[(i, nc)] = Fp(v.numerator()) / Fp(v.denominator())
    return matrix(Fp, M.nrows(), nc + 1, d, sparse=sparse)


def main(paths):
    skip_slow = "--fast" in paths
    paths = [p for p in paths if p != "--fast"]
    for path in paths:
        M, b = load(path)
        nc = M.ncols()
        out = ["%s: %d x %d, %d entries" % (os.path.basename(path), M.nrows(), nc, len(M.dict()))]
        t0 = time.time()
        try:
            M.solve_right(b)
            ok = True
        except ValueError:
            ok = False
        out.append("(a) QQ solve_right %.2f s (%s)" % (time.time() - t0, ok))
        if not skip_slow:
            for lab, sparse, p in (("(b) sparse GF(p) echelon", True, previous_prime(2 ** 30)),
                                   ("(c) dense GF(p) echelon", False, previous_prime(2 ** 23))):
                A = modp_matrix(M, b, p, sparse)
                t0 = time.time()
                piv = A.echelon_form().pivots()
                out.append("%s %.2f s (%s)" % (lab, time.time() - t0, not (piv and piv[-1] == nc)))
        cols = [dict() for _ in range(nc)]
        for (i, j), v in M.dict().items():
            cols[j][i] = v
        bidx = dict(b.dict())
        t0 = time.time()
        x = BR.Brane._solve_modp(None, cols, bidx)
        out.append("(d) 15_lib.solve_mod_p + exact check %.2f s (%s)" % (
            time.time() - t0, "solution, exact check passed" if isinstance(x, list) else x))
        print("; ".join(out), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
