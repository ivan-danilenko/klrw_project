"""
08 -- which one-step homotopy h produces N_T^mon?  (proofs/08_cyclic_normal_form.md, §8)

    sage -python 08_hsolve.py TYPE RANK RED WORD [--nt FILE] [--noplus]

06 Prop. 5.2 (*): for w = w'.c (last slot m), with Gamma = (zeta_m on C_R, 1 on C_L, h : C_R -> C_L),

    zeta_I F(I -> K) = Phi_m(I)[K = I - m] + sum_J d'_R(I -> J) h(J -> K) - sum_J h(I -> J) d'_L(J -> K)

for m in I, m not in K.  Here F, d'_R, d'_L are all read off the stored N_T^mon differential of w (d'_R,
d'_L = its terms that fix slot m, with m on the right resp. on the left; F = its terms from C_R to C_L).
Writing h = h+ + dh (h+ = the formula H+ of 06 Def. 8.1, 06_lib.step_formula_row with SHARED), the
equation is LINEAR in dh; dh runs over the complete ansatz (all homogeneous elements, dots allowed, of
the degree of h).  Prints whether dh = 0 works (then the division with H+ gives N_T^mon), else the
dimension of the solution space and an l1-minimal integral dh, term by term.
"""
import os
import sys
import json
import time
import importlib
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("06_lib")
A8 = importlib.import_module("08_alg")
from sage.all import QQ, matrix, vector  # noqa: E402


def main():
    args = sys.argv[1:]
    plus = "--noplus" not in args
    only_res = "--residual-only" in args
    comps = None
    if "--comps" in args:
        k = args.index("--comps")
        comps = set()
        for c in args[k + 1].split(";"):
            a, b = c.split(">")
            comps.add((frozenset(int(x) for x in a.split(",")), frozenset(int(x) for x in b.split(",") if x)))
        del args[k:k + 2]
    auto = "--auto" in args
    args = [a for a in args if a not in ("--noplus", "--residual-only", "--auto", "--tight")]
    nt = None
    if "--nt" in args:
        k = args.index("--nt")
        nt = args[k + 1]
        del args[k:k + 2]
    L.SHARED = plus
    ct = [args[0], int(args[1])]
    red = int(args[2])
    wstr = args[3]
    word = tuple(int(c) for c in wstr)
    if nt is None:
        nt = os.path.join(HERE, "08_data", "%s%d_W%d_%s_mon_dotted_R3.json" % (ct[0], ct[1], red, wstr))
    S = L.Setup(ct, red, word)
    m = S.m
    t0 = time.time()
    data = json.load(open(nt))
    dR = defaultdict(lambda: defaultdict(lambda: S.KLRW.zero()))
    dL = defaultdict(lambda: defaultdict(lambda: S.KLRW.zero()))
    F = defaultdict(lambda: S.KLRW.zero())
    for src, tgt, sg, mono, c in data["terms"]:
        I, K = frozenset(src), frozenset(tgt)
        e = S.D(QQ(c))
        for nm, p in mono.items():
            e *= S.D(nm) ** p
        el = e * S.term_element(sorted(I), sorted(K), tuple(sg))
        if m in I and m not in K:
            F[I, K] += el
        elif sg[m - 1] == m and (m in I) == (m in K):
            (dR if m in I else dL)[I][K] += el
        else:
            raise RuntimeError("term moving slot m inside C_R or C_L: %s" % ((sorted(I), sorted(K), sg),))
    degA = L.deg_mixed(S, m - 1)
    rows = {I: L.step_formula_row(S, I, m) for I in L.subsets(m) if m in I}
    # residual with h = h+
    res = defaultdict(lambda: S.KLRW.zero())
    for I, row in rows.items():
        zeta = row[I]
        for K in L.subsets(m, len(I) - 1):
            if m in K:
                continue
            res[I, K] += zeta * F.get((I, K), S.KLRW.zero())
        res[I, I - {m}] -= S.sign0(I, m) * S.Phi(I, m)
        for J, a in dR.get(I, {}).items():
            for K, h in rows[J].items():
                if K != J:
                    res[I, K] -= a * h
        for J, h in row.items():
            if J == I:
                continue
            for K, b in dL.get(J, {}).items():
                res[I, K] += h * b
    res = {k: v for k, v in res.items() if not v.is_zero()}
    if res and data.get("kernel_terms"):
        # N_T^mon is not unique: is some member of p + span(kernel) the quotient?  (only kernel vectors
        # supported on C_R -> C_L are used; they change F and nothing else)
        kcols = []
        n_skip = 0
        for kv in data["kernel_terms"]:
            kel = defaultdict(lambda: S.KLRW.zero())
            ok = True
            for src, tgt, sg, mono, dots, v in kv:
                I, K = frozenset(src), frozenset(tgt)
                if not (m in I and m not in K):
                    ok = False
                    break
                e = S.D(QQ(v))
                for nm, pw in list(mono.items()) + list(dots.items()):
                    e *= S.D(nm) ** pw
                kel[I, K] += rows[I][I] * (e * S.term_element(sorted(I), sorted(K), tuple(sg)))
            if not ok:
                n_skip += 1
                continue
            col = {}
            for IK, el in kel.items():
                for c, v in L.coords(el).items():
                    col[(IK, c)] = col.get((IK, c), 0) + int(v)
            kcols.append(col)
        rhs0 = {}
        for IK, el in res.items():
            for c, v in L.coords(el).items():
                rhs0[(IK, c)] = -int(v)
        sol = A8.solve_affine(kcols, rhs0) if kcols else None
        print("  N_T^mon has a %d-dim kernel (%d vectors on C_R -> C_L, %d others): some member of the family is the quotient: %s" % (
            len(data["kernel_terms"]), len(kcols), n_skip, sol is not None), flush=True)
        if sol is not None:
            print("  ==> the division with H%s gives a member of the N_T^mon family (kernel coordinates %s)" % (
                "+" if plus else "", [str(x) for x in sol[0]]))
            return
    print("%s%d red %d %s, %s: residual of (*) with h = h%s: %d components non-zero [%.0fs]" % (
        ct[0], ct[1], red, wstr, os.path.basename(nt), "+" if plus else "", len(res), time.time() - t0), flush=True)
    if not res:
        print("  ==> the division with H%s gives exactly this N_T^mon" % ("+" if plus else ""))
        return
    if only_res:
        for (I, K), el in list(res.items())[:6]:
            for sigma, w, coeff in L.terms_of(S, I, K, el):
                print("    residual %s -> %s : sigma %-26s %s" % (L.fmt_set(I), L.fmt_set(K), L.cycles_str(sigma), coeff))
        return
    # unknowns dh(I -> J), m in I, m not in J, |J| = |I|
    if "--tight" in sys.argv and comps is None:
        comps = set()
        srcs = {I for (I, K) in res}
        tgts = {K for (I, K) in res}
        for I in srcs:
            for J in dR.get(I, {}):
                for K in tgts:
                    if m not in K and len(K) == len(J):
                        comps.add((J, K))
        for K in tgts:
            preds = {J for J, row in dL.items() if K in row}
            for I in srcs:
                for J in preds:
                    if len(J) == len(I):
                        comps.add((I, J))
        comps = {(I, J) for (I, J) in comps if I in rows}
        print("  restricting dh to the %d components that can meet the residual" % len(comps), flush=True)
    if auto and comps is None:
        # unknown components: (I, J) with I a source and J a target of a residual component, |J| = |I|
        comps = set()
        srcs = {I for (I, K) in res}
        tgts = {K for (I, K) in res}
        for I in rows:
            for J in L.subsets(m, len(I)):
                if m in J:
                    continue
                if (I in srcs or any(I - {x} in srcs for x in I)) and (any(J - {x} in tgts for x in J) or any(J | {x} in tgts for x in range(1, m + 1))):
                    comps.add((I, J))
        print("  restricting dh to %d components near the residual" % len(comps), flush=True)
    vars_ = []
    for I in rows:
        for J in L.subsets(m, len(I)):
            if m in J:
                continue
            if comps is not None and (I, J) not in comps:
                continue
            for b in S.basis(I, J, degA(I) - S.deg(J)):
                vars_.append((I, J, b))
    cols = []
    for (I, J, b) in vars_:
        col = {}
        # + sum_{I2} dR(I2 -> I) dh(I -> J)  contributes to (I2, J)
        for I2 in rows:
            a = dR.get(I2, {}).get(I)
            if a is not None:
                for k, v in L.coords(a * b).items():
                    key = ((I2, J), k)
                    col[key] = col.get(key, 0) + int(v)
        # - dh(I -> J) dL(J -> K)
        for K, a in dL.get(J, {}).items():
            for k, v in L.coords(b * a).items():
                key = ((I, K), k)
                col[key] = col.get(key, 0) - int(v)
        cols.append({k: v for k, v in col.items() if v})
    rhs = {}
    for IK, el in res.items():
        for k, v in L.coords(el).items():
            rhs[(IK, k)] = int(v)
    print("  unknowns dh: %d [%.0fs]" % (len(vars_), time.time() - t0), flush=True)
    sol = A8.solve_affine(cols, rhs)
    if sol is None:
        print("  ==> NO homotopy h of this degree produces this N_T^mon with the diagonal zeta_m")
        return
    y0, kb = sol
    print("  ==> solvable; solution space of dh: dimension %d" % len(kb), flush=True)
    # an integral l1-small representative
    import numpy as np
    import scipy.sparse as sp
    from cupbrane import solve_integer
    rowidx = {}
    for col in cols:
        for k in col:
            rowidx.setdefault(k, len(rowidx))
    for k in rhs:
        rowidx.setdefault(k, len(rowidx))
    ii, jj, vv = [], [], []
    for c_, col in enumerate(cols):
        for k, v in col.items():
            ii.append(rowidx[k]); jj.append(c_); vv.append(v)
    A = sp.csr_matrix((vv, (ii, jj)), shape=(len(rowidx), len(cols)), dtype=np.int64)
    bvec = sp.csc_matrix(([rhs[k] for k in rhs], ([rowidx[k] for k in rhs], [0] * len(rhs))), shape=(len(rowidx), 1), dtype=np.int64)
    x = solve_integer(A, bvec)
    if x is None:
        print("  (no integral solution found by the l1 solver)")
        return
    print("  l1-minimal integral dh: %d terms" % int(np.count_nonzero(x)))
    for k in np.nonzero(x)[0]:
        I, J, b = vars_[k]
        for sigma, w, coeff in L.terms_of(S, I, J, S.D(int(x[k])) * b):
            print("    dh %s -> %s : sigma %-26s %s" % (L.fmt_set(I), L.fmt_set(J), L.cycles_str(sigma), coeff))


if __name__ == "__main__":
    main()
