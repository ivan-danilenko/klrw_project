#!/usr/bin/env python3
"""
R34 (referee of 34) -- EXACT re-decision of the non-affine admissible sets reported by 34 at D_5 w5 (task A/E): at a
pair (T,W), with every D(T) taken from the complete reconstruction (recon_D5_w5; = stored up to signs), enumerate ALL
coset representatives of GF(2)^{bits(p)} modulo the local gauge Gamma_p (sign changes preserving D(T), D(W)), decide
admissibility by an EXACT rank over Q for every representative (no modular shortcut), and report |Adm/Gamma_p| and
whether Adm is an affine subspace of the full local space.  Own code (R34_lib, R34_brute).

    sage -python R34_nonaff.py CASE T,W [T,W ...] [--tag TAG] [--qmax 14]
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R34_lib as RL  # noqa: E402
import R34_brute as BR  # noqa: E402

T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


def main():
    case = sys.argv[1]
    a = sys.argv
    tag = a[a.index("--tag") + 1] if "--tag" in a else ""
    qmax = int(a[a.index("--qmax") + 1]) if "--qmax" in a else 14
    prs = [tuple(int(x) for x in s.split(",")) for s in a[2:] if "," in s and not s.startswith("--")]
    M = RL.Model(case)
    _, bits, D = M.read_recon(os.path.join(HERE, "34_data", "recon_%s%s.json.gz" % (case, ("_" + tag) if tag else "")))
    A = M.aidx
    for (T, W) in prs:
        npth, rows0, flips, fb, miss = M.pair_template(T, W, lambda j: 0, set(M.bits_of_pair(T, W)), D)
        assert not miss
        e = len(fb)
        r0 = npth - M.c3.get((T, W), 0)
        la = {}
        for j in fb:
            (t, v, u, u0) = M.bits[j]
            for ar in ((t, u), (u, v), (t, u0), (u0, v)):
                la.setdefault(A[ar], len(la))
        cons = []
        for X in ([T, W] if W in M.out[T] else []):
            for cc in BR.comps(D[X], M.N[X]):
                for u, u2 in zip(cc, cc[1:]):
                    row = 0
                    for ar in ((X, u), (u, X), (X, u2), (u2, X)):
                        la.setdefault(A[ar], len(la))
                        row ^= 1 << la[A[ar]]
                    cons.append(row)
        gens = BR.orth(cons, len(la)) if cons else [1 << i for i in range(len(la))]
        Gp = []
        for g in gens:
            y = 0
            for t_, j in enumerate(fb):
                (t, v, u, u0) = M.bits[j]
                if sum((g >> la[A[ar]]) & 1 for ar in ((t, u), (u, v), (t, u0), (u0, v))) & 1:
                    y |= 1 << t_
            if y:
                Gp.append(y)
        Gp = list(BR.reduce_basis(Gp).values())
        comp = BR.complement(Gp, e)
        q = len(comp)
        if q > qmax:
            log("(%d,%d): %d bits, local gauge dim %d, quotient dim %d > %d: skipped" % (T, W, e, len(Gp), q, qmax))
            continue
        adm = []
        for m in range(2 ** q):
            y = 0
            for i in range(q):
                if (m >> i) & 1:
                    y ^= comp[i]
            rows = [dict(r) for r in rows0]
            for (i, k, t_) in flips:
                if (y >> t_) & 1:
                    rows[i][k] = -rows[i][k]
            if RL.qrank(rows, npth) == r0:
                adm.append(y)
        if not adm:
            log("(%d,%d): EMPTY" % (T, W))
            continue
        a0 = adm[0]
        diffs = list(BR.reduce_basis([x ^ a0 for x in adm]).values())
        L = list(BR.reduce_basis(list(Gp) + diffs).values())
        aff = (len(adm) == 2 ** (len(L) - len(Gp)))
        # the true bits of R' at this pair (in the quotient: reduce modulo Gp and compare)
        yR = 0
        for t_, j in enumerate(fb):
            if bits[j] == "1":
                yR |= 1 << t_
        piv = BR.reduce_basis(Gp)

        def red(v):
            while v:
                h = v.bit_length() - 1
                if h in piv:
                    v ^= piv[h]
                else:
                    break
            return v
        # reduce fully (all pivot bits)
        def nf(v):
            out = 0
            for h in sorted(piv, reverse=True):
                if (v >> h) & 1:
                    v ^= piv[h]
            return v
        R_in = any(nf(yR ^ x) == 0 for x in adm)
        log("(%d,%d): %d bits, local gauge dim %d, quotient dim %d; EXACT admissible classes %d -> %s (affine span of "
            "the classes has dim %d); R' admissible here: %s" % (T, W, e, len(Gp), q, len(adm),
                                                                  "AFFINE" if aff else "NOT AFFINE", len(L) - len(Gp),
                                                                  R_in))


if __name__ == "__main__":
    main()
