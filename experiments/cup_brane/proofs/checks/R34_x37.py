#!/usr/bin/env python3
"""
R34 (referee of 34) -- cross-check of front 34's reconstruction with front 37's local rule (task D; both unrefereed,
neither treated as ground truth): at every whole pair (T,V), T != V, recorded in 37_data/rule_CASE.json.gz
(rec[T,V] = middles U and coordinates X(U) in a basis of B_2(T,V); R_37(T,V) = {mu : sum mu_U X(U) = 0}, in the Phi
normalisation of the arrows), is there ONE arrow sign change eps with eps.R'(T,V) = R_37(T,V) at all these pairs?
Sign equations from the P/C blocks (own GF(2) solve, sage), then eps applied and every block compared exactly.
Reports agreement or the first disagreement.

    sage -python R34_x37.py CASE [--tag TAG]
"""
import os
import sys
import time
from fractions import Fraction
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R34_lib as RL  # noqa: E402
from R34_recon import frref, fsame  # noqa: E402

T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


def kernel_rows(Us, X):
    """left kernel {mu : sum mu_U X(U) = 0} as rows {U: Fraction}"""
    from sage.all import matrix, QQ
    k = len(Us)
    b = len(X[0]) if X else 0
    if b == 0:
        return [{U: Fraction(1)} for U in Us]
    Mx = matrix(QQ, k, b, [[QQ(Fraction(x)) for x in row] for row in X])
    K = Mx.left_kernel().basis_matrix()
    out = []
    for i in range(K.nrows()):
        out.append({Us[t]: Fraction(int(K[i, t].numerator()), int(K[i, t].denominator())) for t in range(k)
                    if K[i, t] != 0})
    return out


def main():
    case = sys.argv[1]
    tag = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else ""
    M = RL.Model(case)
    rec, bits, D = M.read_recon(os.path.join(HERE, "34_data", "recon_%s%s.json.gz" % (case, ("_" + tag) if tag else "")))
    bv = lambda j: int(bits[j])  # noqa: E731
    r37 = RL.jl(os.path.join(HERE, "37_data", "rule_%s.json.gz" % case))["rec"]
    A = M.aidx
    eqs = []
    st = Counter()
    first_bad = []
    R37 = {}
    for key, e in r37.items():
        T, V = (int(x) for x in key.split(","))
        Us = e["U"]
        if Us != M.mids.get((T, V)):
            st["middles differ"] += 1
            first_bad.append(("mids", T, V))
            continue
        R = kernel_rows(Us, e["X"])
        R37[(T, V)] = R
        sh = M.shape[(T, V)]
        dimR = {"Z": len(Us), "F": 0, "P": len(Us) - 1, "C": 1}[sh]
        if len(R) != dimR:
            st["dimension differs from the shape"] += 1
            first_bad.append(("dim", T, V, sh, len(R)))
            continue
        st["pairs %s" % sh] += 1
        if sh in ("Z", "F"):
            continue
        U0 = Us[0]
        if sh == "P":
            E = frref(R, Us[1:] + [U0])
            for r, U in zip(E, Us[1:]):
                if set(r) - {U, U0} or abs(r.get(U0, 0)) != 1:
                    st["P block: coefficient not +-1"] += 1
                    first_bad.append(("P", T, V))
                    continue
                sbit = 0 if r[U0] == -1 else 1
                eqs.append(([A[(T, U)], A[(U, V)], A[(T, U0)], A[(U0, V)]], sbit ^ bv(M.bitof[(T, V, U)])))
        else:
            r = R[0]
            for U in Us[1:]:
                c = r.get(U, 0) / r[U0] if r.get(U0, 0) else None
                if c is None or abs(c) != 1:
                    st["C block: coefficient not +-1"] += 1
                    first_bad.append(("C", T, V))
                    continue
                eqs.append(([A[(T, U)], A[(U, V)], A[(T, U0)], A[(U0, V)]], (0 if c == 1 else 1) ^ bv(M.bitof[(T, V, U)])))
    log("%s: 37's whole pairs %d; %s; sign equations %d; first problems %s" % (case, len(r37), dict(st), len(eqs),
                                                                              first_bad[:5]))
    cons, eps, rk = RL.gf2_solve(eqs, len(M.arrows))
    log("one global arrow sign change: consistent %s (rank %d)" % (cons, rk))
    if not cons:
        # locate a first disagreement: add the equations pair by pair until inconsistent (bisection on the list)
        lo, hi = 0, len(eqs)
        while hi - lo > 1:
            mid = (lo + hi) // 2
            ok, _, _ = RL.gf2_solve(eqs[:mid], len(M.arrows))
            if ok:
                lo = mid
            else:
                hi = mid
        log("first inconsistent equation index %d: arrows %s" % (hi - 1, [M.arrows[a] for a in eqs[hi - 1][0]]))
        return
    cmp = Counter()
    s = lambda T, U, V: (-1) ** (eps[A[(T, U)]] + eps[A[(U, V)]])  # noqa: E731
    bad = []
    for (T, V), R in R37.items():
        Rp = M.block_rows(T, V, bv)
        Rt = [{U: c * s(T, U, V) for U, c in r.items()} for r in Rp]
        ok = fsame(Rt, R)
        cmp["equal" if ok else "DIFFERENT"] += 1
        if not ok and len(bad) < 5:
            bad.append((T, V))
    log("eps applied, blocks compared exactly with R_37: %s; first differences %s" % (dict(cmp), bad))
    log("RESULT %s: front 34's R' and front 37's rule %s at the %d whole pairs" % (
        case, "AGREE up to one arrow sign change" if not cmp.get("DIFFERENT") and not first_bad else "DISAGREE",
        len(R37)))


if __name__ == "__main__":
    main()
