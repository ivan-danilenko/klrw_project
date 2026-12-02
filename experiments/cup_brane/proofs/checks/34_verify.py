#!/usr/bin/env python3
"""
34 -- VERIFICATION ONLY (reads stored truth; kept apart from the products-free scripts 34_lib / 34_prop).

Compares the reconstruction R' of 34_prop.py (34_data/recon_CASE[_TAG].json.gz: absolute sign bits + all D(T)) with the
stored relation spaces R of the referee of 31 (R31_data/rel_CASE.json.gz, from R26b's klrw products, canonical
normalisation; read-only), as EQUALITY UP TO GAUGE: is there an arrow sign change eps with eps.R' = R?
  * off-diagonal: the stored block must have the shape of the template and coefficients +-1; its absolute bits b are read
    in the template's convention; condition b_j = b'_j + eps(T,U_i) + eps(U_i,V) + eps(T,U_0) + eps(U_0,V);
  * diagonal: RREF of D'(T) and D(T) in the same column order; same pivots, same supports and the same absolute values are
    required; then sign(b_uv / a_uv) = delta_u + delta_v with delta_U = eps(T,U) + eps(U,T);
  * one affine GF(2) system in eps (union-find solver of 34_lib); consistent <=> R' and R are isomorphic by an arrow
    sign change.
Optionally (--R31b) the same against 31's own relation file 31_data/rel_CASE.json[.gz] (other code, same products).

    python3 34_verify.py CASE [--tag TAG] [--src r31|31]
"""
import os
import sys
import json
import gzip
from fractions import Fraction
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import importlib  # noqa: E402
L = importlib.import_module("34_lib")
log = L.log


def main():
    case = sys.argv[1]
    tag = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else ""
    fn = os.path.join(HERE, "34_data", "recon_%s%s.json.gz" % (case, ("_" + tag) if tag else ""))
    rec = L.jload(fn)
    log("VERIFICATION of %s against the stored relation spaces (R31_data/rel_%s.json.gz)" % (fn, case))
    if not rec["complete"]:
        log("   reconstruction incomplete: only the determined part is compared")
    if "--control-flip-bit" in sys.argv:          # negative control of the verifier: one bit of R' flipped
        j = int(sys.argv[sys.argv.index("--control-flip-bit") + 1])
        b = list(rec["bits"])
        b[j] = "1" if b[j] == "0" else "0"
        rec["bits"] = "".join(b)
        log("CONTROL: bit %d of R' flipped" % j)
    if "--control-flip-D" in sys.argv:            # negative control: one 2-cycle's sign flipped in D'(T)
        T = sys.argv[sys.argv.index("--control-flip-D") + 1]
        rows = rec["D"][T]
        sup = sorted(set(u for r in rows for u, _ in r))
        U = sup[0] if sup else None
        rec["D"][T] = [[[u, (c[1:] if c.startswith("-") else "-" + c) if u == U else c] for u, c in r] for r in rows]
        log("CONTROL: in D'(%s) the 2-cycle through %s has its sign flipped" % (T, U))
    C = L.Case(case, use_rule=False)
    tr = L.jload(os.path.join(HERE, "R31_data", "rel_%s.json.gz" % case))
    tmids = {tuple(int(x) for x in k.split(",")): v for k, v in tr["mids"].items()}
    trel = {tuple(int(x) for x in k.split(",")): [{int(U): Fraction(c) for U, c in r} for r in v]
            for k, v in tr["rel"].items()}
    na = len(C.arrows)
    S = L.Solver(na)
    A = C.aidx
    st = Counter()
    bad = []
    # ---- off-diagonal blocks
    tb = {}
    for (T, V), Us in C.mids.items():
        if T == V:
            continue
        assert tmids.get((T, V), []) == Us, (T, V)
        sh = C.shape[(T, V)][0]
        R = trel.get((T, V), [])
        k = len(Us)
        if sh == "Z":
            ok = (L.qrank(R) == k)
            st["Z blocks " + ("equal" if ok else "DIFFERENT")] += 1
            continue
        if sh == "F":
            st["F blocks " + ("equal" if not R else "DIFFERENT")] += 1
            continue
        if sh == "P":
            # B_2(T,V) one-dimensional: p_U -> lam_U, lam = kernel of the relation rows
            ker = L.left_kernel([{i: r.get(U, Fraction(0)) for i, r in enumerate(R)} for U in Us])
            if len(ker) != 1 or len(R) != k - 1:
                st["P blocks DIFFERENT (rank)"] += 1
                continue
            lam = [ker[0].get(i, Fraction(0)) for i in range(k)]
            ratios = [lam[i] / lam[0] if lam[0] else None for i in range(k)]
        else:
            if len(R) != 1 or any(R[0].get(U, 0) == 0 for U in Us):
                st["C blocks DIFFERENT (support)"] += 1
                continue
            ratios = [R[0][U] / R[0][Us[0]] for U in Us]
        if any(r is None or abs(r) != 1 for r in ratios[1:]):
            st["%s blocks with a coefficient not +-1" % sh] += 1
            bad.append((T, V, [str(r) for r in ratios]))
            continue
        for i, U in enumerate(Us[1:], 1):
            # template: P row p_U - sigma p_U0 with sigma = (-1)^bit, i.e. p_U = sigma p_U0 -> sigma = lam_U/lam_U0;
            #           C row p_U0 + c_U p_U with c_U = (-1)^bit -> c_U = R_U / R_U0
            tb[(T, V, U)] = 0 if ratios[i] == 1 else 1
        st["%s blocks read" % sh] += 1
    bits = rec["bits"]
    nq = 0
    for j, (T, V, U, U0) in enumerate(C.bits):
        if bits[j] == "?" or (T, V, U) not in tb:
            st["bits not compared"] += 1
            continue
        c = tb[(T, V, U)] ^ int(bits[j])
        S.add([A[(T, U)], A[(U, V)], A[(T, U0)], A[(U0, V)]], c)
        nq += 1
    log("off-diagonal: %s; sign equations %d; inconsistent so far %d" % (dict(st), nq, S.inconsistent))
    # ---- diagonal blocks
    dst = Counter()
    for T in range(C.n):
        Ds = rec["D"].get(str(T))
        if Ds is None:
            dst["D unknown in R'"] += 1
            continue
        Dp = [{int(U): Fraction(c) for U, c in r} for r in Ds]
        Dt = trel.get((T, T), [])
        NT = C.N[T]
        order = {U: i for i, U in enumerate(NT)}
        a = L.rref([{order[U]: c for U, c in r.items()} for r in Dp])[1]
        b = L.rref([{order[U]: c for U, c in r.items()} for r in Dt])[1]
        if len(a) != len(b):
            dst["DIFFERENT dimension"] += 1
            bad.append(("dim", T))
            continue
        if [min(r) for r in a] != [min(r) for r in b] or [sorted(r) for r in a] != [sorted(r) for r in b]:
            dst["DIFFERENT pivots/supports"] += 1
            bad.append(("supp", T))
            continue
        if any(abs(ra[v]) != abs(rb[v]) for ra, rb in zip(a, b) for v in ra):
            dst["DIFFERENT absolute values"] += 1
            bad.append(("abs", T, [{NT[v]: str(c) for v, c in r.items()} for r in a][:3],
                        [{NT[v]: str(c) for v, c in r.items()} for r in b][:3]))
            continue
        for ra, rb in zip(a, b):
            u = min(ra)
            for v in ra:
                if v == u:
                    continue
                c = 0 if rb[v] / ra[v] > 0 else 1
                U, Vv = NT[u], NT[v]
                S.add([A[(T, U)], A[(U, T)], A[(T, Vv)], A[(Vv, T)]], c)
        dst["D(T) equal up to coordinate signs (sign conditions added)"] += 1
    log("diagonal: %s; inconsistent after the diagonal conditions %d" % (dict(dst), S.inconsistent))
    S.eliminate_residual()
    ok = (S.inconsistent == 0 and not bad and dst.get("D unknown in R'", 0) == 0 and st.get("bits not compared", 0) == 0)
    if ok:
        verdict = "EQUALS the stored R up to an arrow sign change (complete comparison)"
    elif S.inconsistent == 0 and not bad:
        verdict = ("is INCOMPLETE; its determined part (%d bits, %d diagonal spaces) AGREES with the stored R up to an "
                   "arrow sign change" % (nq, dst.get("D(T) equal up to coordinate signs (sign conditions added)", 0)))
    else:
        verdict = "does NOT match the stored R up to an arrow sign change"
    log("RESULT %s%s: R' %s; system: %d equations, inconsistent %d; problems %s" % (
        case, (" [" + tag + "]") if tag else "", verdict, S.neq, S.inconsistent, bad[:5]))


if __name__ == "__main__":
    main()
