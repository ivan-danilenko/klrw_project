"""
17 -- Task A: the normalisation ideal of the rightward edge, decided at the levels |I| <= 1 (exact over QQ).

The equations of d_L R + R d_R = 0 at the sources |I| <= 1 involve only the components R(I -> K) with |I| <= 1, so
they form a closed subsystem: an edge with bare coefficient nu exists only if this subsystem is solvable (necessary
condition; sufficiency is checked by the full lift, 17_lift.py).  Ansatz: every colour-preserving bijection (not only
monotone ones), every monomial of the degree (no dot cap is hit: the script reports the maximal number of dots).
Every monomial of total degree <= maxdeg in the given parameters is tested (multiples of found ones skipped).

    python3 17_h0scan.py TYPE RANK RED WORD maxdeg=4 params=r_3,t_3_5,...
"""
import os
import sys
import time
import itertools
import importlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("17_lib")
LF = importlib.import_module("17_lift")
SP = importlib.import_module("17_sparse")
log = L.log


def h0_exact(st, nu, joint=1, maxdots=12):
    Lf = LF.Lifter(st, nu, maxdots, monotone=False)
    CL = sorted(st.CL(), key=lambda I: (len(I), sorted(I)))
    block = [I for I in CL if len(I) <= joint]
    var, cols, rhs, fixed = Lf.build(block, fix_bare=True)
    if fixed is None:
        return None, 0, 0
    n = len(var)
    md = max((LF.dotdeg(list(el)[0][1]) for (_, _, el) in var), default=0)
    cols2 = [dict() if j in fixed else cols[j] for j in range(n)]
    x = SP.exact_on_support(None, cols2, rhs, [j for j in range(n) if j not in fixed])
    return x is not None, n, md


def main(ct, red, word, params, maxdeg):
    t0 = time.time()
    st = L.Stack(ct, red, word)
    D = st.S.D
    found = []
    ntest = 0
    for d in range(0, maxdeg + 1):
        for comb in itertools.combinations_with_replacement(params, d):
            mono = "*".join(comb) if comb else "1"
            md = D(mono)
            if any(md.quo_rem(D(f))[1].is_zero() for f in found):
                continue
            ok, n, mdots = h0_exact(st, mono)
            ntest += 1
            if ok:
                found.append(mono)
                log("  %s red %d: nu = %s SOLVABLE at levels <= 1 (%d unknowns, max dots %d) [%.1fs]" % (
                    L.wstr(word), red, mono, n, mdots, time.time() - t0))
    log("H0-SCAN %s red %d params %s maxdeg %d: %d monomials tested; minimal solvable: %s [%.1fs]" % (
        L.wstr(word), red, params, maxdeg, ntest, found, time.time() - t0))
    return found


if __name__ == "__main__":
    ct = [sys.argv[1], int(sys.argv[2])]
    red = int(sys.argv[3])
    word = [int(ch) for ch in sys.argv[4]]
    kw = dict(a.split("=", 1) for a in sys.argv[5:] if "=" in a)
    main(ct, red, word, kw["params"].split(","), int(kw.get("maxdeg", 4)))
