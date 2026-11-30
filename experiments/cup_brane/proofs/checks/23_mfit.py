#!/usr/bin/env python3
"""
23, round 5 -- the Laurent monomials m_alpha of the arrows (forced by homogeneity, 23_closedD.py / 23_closedA3.py) as
"local" quantities: fit  m_alpha = const + sum_{crossing types tau} n_tau(w_alpha) v_tau + mu_{source} - mu_{target}
exactly over Q (n_tau = number of crossings of type tau in the canonical braid w_alpha, read from the KLRW source state;
crossing types = unordered pairs of strand labels: black colours, red W_k).  Lemma 18.3 says such a fit always exists;
reported: exactness, the solution with the natural ansatz (v(c, W_c) = -u_c/2, v(c,c') = -(t_{c c'} or t_{c' c})/2 for
adjacent colours, v(c, c) = -r_c, others 0, const = u_k/2) when it is exact.  Pure python3 + sympy.

    python3 23_mfit.py FILE        (23_data/closed_A3_w2.json or 23_data/closedD_CASE.json)
"""
import json
import sys
from collections import Counter
import sympy


def main():
    d = json.load(open(sys.argv[1]))
    A, types = d["arrows"], d["types"]
    params = sorted(set(p for a in A.values() for p in (a.get("laurent_of_lambda") or a.get("laurent") or {})))
    rows, ctypes = [], set()
    for k, a in A.items():
        src = types[a["klrw_from"]]["state"].replace("V", "").split()
        st = list(src)
        cr = Counter()
        for i in a["basis_braid"]:
            x, y = st[i - 1], st[i]
            cr[tuple(sorted([x, y]))] += 1
            st[i - 1], st[i] = y, x
        mono = a.get("laurent_of_lambda") if "laurent_of_lambda" in a else a.get("laurent", {})
        rows.append((a["klrw_from"], a["klrw_to"], cr, [mono.get(p, 0) for p in params]))
        ctypes |= set(cr)
    ctypes = sorted(ctypes)
    nodes = sorted(types)
    ni = {nm: i for i, nm in enumerate(nodes)}
    M = sympy.zeros(len(rows), len(ctypes) + len(nodes) + 1)
    for r, (f, t, cr, m) in enumerate(rows):
        for j, c in enumerate(ctypes):
            M[r, j] = cr.get(c, 0)
        M[r, len(ctypes) + ni[f]] += 1
        M[r, len(ctypes) + ni[t]] -= 1
        M[r, -1] = 1
    print("%s: %d arrows, parameters %s, crossing types %s; rank of the design matrix %d of %d unknowns" % (
        sys.argv[1], len(rows), params, ctypes, M.rank(), M.cols))
    allok = True
    for pi, p in enumerate(params):
        b = sympy.Matrix([row[3][pi] for row in rows])
        try:
            M.gauss_jordan_solve(b)
            ok = True
        except ValueError:
            ok = False
        allok &= ok
        print("   %s: exact local fit (crossing counts + potential + constant): %s" % (p, ok))
    print("RESULT local fit exact for all parameters: %s" % allok)


if __name__ == "__main__":
    main()
