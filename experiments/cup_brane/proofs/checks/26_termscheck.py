#!/usr/bin/env python3
"""
26 (round 2) -- checks of a terms file written by 26_thresh.py (P26.4 of 26 section 10.0): non-negativity, every type
occurs, parity (each E_U = t^z P(t^2)), palindromicity type by type on the computed levels (E_{N+j} = E_{N-j} for the
levels j >= 1 that were computed), cover Ext = P(G/P)(t^2), totals; distribution of the Ext polynomials.

    python3 26_termscheck.py FILE
"""
import sys
import json
import gzip
from collections import Counter


def main():
    f = sys.argv[1]
    d = json.load(gzip.open(f, "rt") if f.endswith(".gz") else open(f))
    N, H = d["N"], d["hmax"]
    E = [t["ext"] for t in d["types"]]
    neg = sum(1 for e in E for x in e if x < 0)
    zero = sum(1 for e in E if not any(e))
    par = sum(1 for e in E if len(set(h % 2 for h, x in enumerate(e) if x)) > 1)
    pal_levels = [j for j in range(1, N + 1) if N + j <= H]
    pal = sum(1 for e in E if any(e[N + j] != e[N - j] for j in pal_levels))
    kmin = Counter(min(h for h, x in enumerate(e) if x) for e in E if any(e))
    print("%s: %s, N = %d, levels 0..%d, %d types (%d whole)" % (f.split("/")[-1], d["case"], N, H, len(E), d["nwhole"]))
    print("negative coefficients %d; types with E_U = 0 on the computed levels %d; types with both parities %d" % (
        neg, zero, par))
    print("palindromicity type by type on the levels N +- j, j in %s: types violating %d" % (pal_levels, pal))
    P = d["poincare_G_P"]
    pe = [0] * (H + 1)
    for i, x in enumerate(P):
        if 2 * i <= H:
            pe[2 * i] = x
    print("cover Ext %s = P(G/P)(t^2) %s: %s" % (d["cover_ext"], pe, d["cover_ext"] == pe))
    tot = d["terms_by_h_full"] or d["terms_by_h_computed"]
    print("terms by h: %s; total %d" % (tot, sum(tot)))
    print("first level h with E_U != 0 (= 'codimension'), number of types: %s" % dict(sorted(kmin.items())))
    schubert_check(d, E, N, H)


def schubert_check(d, E, N, H):
    """24 Prop. 24.6: the 2|W/W_P| - 1 types of Irr T^+- have Ext = t^{codim X_mu} IP(X_mu)(t^2).  Without a KL computation
    only the rationally smooth Schubert varieties are tested: for minuscule G/P (simply laced) X_mu is rationally smooth
    iff its Poincare polynomial P(X_mu) = sum_{nu >= mu} q^{l(nu)} is palindromic (Carrell-Peterson), and then IP = P.
    Prediction: each such t^{N - l(mu)} P(X_mu)(t^2) occurs among the Ext polynomials at least twice (T^+ and T^-), once
    for the top cell (the cover).  Compared on the computed levels h <= H."""
    import importlib
    import os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    W = importlib.import_module("26_whole")
    case = W.Case(d["case"])
    wts = W.minuscule_weights(case.C, case.k)                 # beta = omega - weight, in simple roots
    ell = {b: sum(b) for b in wts}
    assert max(ell.values()) == N
    mult = Counter(tuple(e[:H + 1]) for e in E)
    tested = ok = smooth = 0
    fails = []
    for b in wts:
        P = [0] * (ell[b] + 1)
        for b2 in wts:
            if all(x <= y for x, y in zip(b2, b)):
                P[ell[b2]] += 1
        if P != P[::-1]:
            continue
        smooth += 1
        poly = [0] * (H + 1)
        z = N - ell[b]
        for i, x in enumerate(P):
            if z + 2 * i <= H:
                poly[z + 2 * i] += x
        need = 1 if ell[b] == N else 2
        tested += 1
        if mult.get(tuple(poly), 0) >= need:
            ok += 1
        else:
            fails.append((b, P, mult.get(tuple(poly), 0)))
    print("Schubert types (24 Prop. 24.6), rationally smooth X_mu only: %d of %d Schubert varieties are rationally smooth; "
          "their polynomials t^codim P(X_mu)(t^2) occur with the predicted multiplicity (>= 2, top >= 1) on the levels "
          "h <= %d: %d of %d%s" % (smooth, len(wts), H, ok, tested, (" FAILS %s" % fails[:3]) if fails else ""))


if __name__ == "__main__":
    main()
