#!/usr/bin/env python3
"""
R31 -- the diagonal relation spaces D(T) (relations among the 2-cycles alpha_TU alpha_UT at a type T) against the degree-3
numbers (31 §3.4: "local rigidity", "not linearly forced"), exact over Q, from R31_data/rel_CASE.json.gz.

For a type T and an affected pair (T,W) (W an out-neighbour) let Q_W = span of all degree-3 relation rows of (T,W) except
D(T) (x) alpha_TW, and Z_W = {d in Q^{N(T)} : d (x) alpha_TW in Q_W}; symmetrically Z'_X for in-neighbours X (pair (X,T)).
For a replacement D' of D(T) of the same dimension, the rank at (T,W) is rank Q_W + dim D' - dim(D' cap Z_W).  Hence:
  * K(T) := sum_W (D cap Z_W) + sum_X (D cap Z'_X).  If K(T) != D(T), then D' := K(T) + (a generic complement) has the
    same intersections with every Z_W, Z'_X as D (generically), so dim A_3 is unchanged at EVERY pair: an UNDETECTED
    perturbation.  This script constructs such a D' and verifies "undetected" by exact ranks at all affected pairs.
  * Z(T) := intersection of all Z_W, Z'_X (31's Z(T)); D(T) <= Z(T) would mean "linearly forced".
Also: negative control (D' = D: undetected, as it must be), 31's two perturbation kinds (one 2-cycle sign; random space
on the same support) and a rescaling of one 2-cycle by 2.

    python3 R31_diag.py CASE [--types N]
"""
import os
import sys
import json
import random
from fractions import Fraction
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from R31_lib import rank, left_kernel, log, rref  # noqa: E402
from R31_ruleg import build  # noqa: E402


def span_rows(vs):
    return rref(vs)[1]


def intersect(A, B, n):
    """subspaces of Q^n given by spanning lists of dicts -> basis of the intersection"""
    if not A or not B:
        return []
    # x = sum a_i A_i = sum b_j B_j: kernel of [A; -B]
    vecs = list(A) + [{k: -c for k, c in b.items()} for b in B]
    ker = left_kernel(vecs)
    out = []
    for r in ker:
        v = defaultdict(Fraction)
        for i, a in r.items():
            if i < len(A):
                for k, c in A[i].items():
                    v[k] += a * c
        v = {k: c for k, c in v.items() if c}
        if v:
            out.append(v)
    return span_rows(out)


def sum_comb(B, rng):
    v = defaultdict(Fraction)
    for b in B:
        f = rng.randint(-3, 3)
        for k, c in b.items():
            v[k] += f * c
    return {k: c for k, c in v.items() if c}


def main():
    a = sys.argv[1:]
    case = a[0]
    rng = random.Random(31)
    arrows, mids, Rel, bits = build(case)
    out, inn = defaultdict(list), defaultdict(list)
    for (x, y) in arrows:
        out[x].append(y)
        inn[y].append(x)

    def pair_rows(T, W, R_):
        ps = sorted(set((U, V) for U in out[T] for V in out[U] if W in out[V]))
        idx = {p: i for i, p in enumerate(ps)}
        rows = []         # (row, tag) tag = ('L', V) for R(T,V) (x) alpha_VW, ('R', U) for alpha_TU (x) R(U,W)
        for V in sorted(set(v for _, v in ps)):
            for (r, _) in R_.get((T, V), []):
                row = {idx[(U, V)]: c for U, c in r.items() if (U, V) in idx}
                if row:
                    rows.append((row, ("L", V)))
        for U in sorted(set(u for u, _ in ps)):
            for (r, _) in R_.get((U, W), []):
                row = {idx[(U, V)]: c for V, c in r.items() if (U, V) in idx}
                if row:
                    rows.append((row, ("R", U)))
        return ps, idx, rows

    def dimA3(T, W, R_):
        ps, idx, rows = pair_rows(T, W, R_)
        return len(ps) - rank([r for r, _ in rows])

    c3 = {}

    def affected(T):
        return [(T, W) for W in out[T]] + [(X, T) for X in inn[T]]

    res = Counter()
    examples = []
    types = sorted(T for T in out if Rel.get((T, T)))
    if "--types" in a:
        types = types[:int(a[a.index("--types") + 1])]
    for T in types:
        D = [r for r, _ in Rel[(T, T)]]
        NT = sorted(out[T])
        n = len(NT)
        for pr in affected(T):
            if pr not in c3:
                c3[pr] = dimA3(pr[0], pr[1], Rel)
        Zs = []
        Ks = []
        KW = []
        for (x, y) in affected(T):
            ps, idx, rows = pair_rows(x, y, Rel)
            if x == T:
                other = [r for r, tag in rows if tag != ("L", T)]
                E = [{idx[(U, T)]: Fraction(1)} if (U, T) in idx else {} for U in NT]
            else:
                other = [r for r, tag in rows if tag != ("R", T)]
                E = [{idx[(T, U)]: Fraction(1)} if (T, U) in idx else {} for U in NT]
            ker = left_kernel(other + E)
            Zw = span_rows([{NT[i - len(other)]: c for i, c in r.items() if i >= len(other)} for r in ker])
            Zw = [z for z in Zw if z]
            Zs.append(Zw)
            kw = intersect([{u: c for u, c in d.items()} for d in D], Zw, n)
            KW.append(kw)
            Ks.extend(kw)
        K = span_rows(Ks) if Ks else []
        Z = Zs[0]
        for Zw in Zs[1:]:
            Z = intersect(Z, Zw, n) if Z else []
        dD, dK, dZ = len(span_rows(D)), len(K), len(Z)
        DinZ = rank(Z + D) == dZ if Z else (dD == 0)
        ZinD = rank(D + Z) == dD
        res["D in Z" if DinZ else "D not in Z"] += 1
        res["Z in D" if ZinD else "Z NOT in D"] += 1
        res["K = D" if dK == dD else "K < D"] += 1
        # rigidity certificate: D = sum of those Z_W that lie inside D.  Then every D' != D of the same dimension misses
        # some such Z_W, so dim(D' cap Z_W) < dim Z_W = dim(D cap Z_W) and the rank at that pair grows: detected.
        inside = [v for Zw in Zs if Zw and rank(D + Zw) == dD for v in Zw]
        cert = rank(inside) == dD if dD else True
        if not cert:
            # second certificate: D = intersection of the Z_W containing D (then D' must lie in each of them, so D' <= D)
            cont = [Zw for Zw in Zs if Zw and rank(Zw + D) == len(Zw)]
            if cont:
                I = cont[0]
                for Zw in cont[1:]:
                    I = intersect(I, Zw, n)
                cert = len(I) == dD
                if cert:
                    res["rigidity certificate 2 (D = intersection of the Z_W containing D)"] += 1
        res["rigidity certificate (D = sum of the Z_W inside D)" if cert else "no rigidity certificate"] += 1
        # negative control: unperturbed
        Rc = dict(Rel)
        if any(dimA3(x, y, Rc) != c3[(x, y)] for (x, y) in affected(T)):
            res["CONTROL unperturbed: detected (!)"] += 1
        else:
            res["control unperturbed: not detected (ok)"] += 1
        supp = sorted(set(u for d in D for u in d))

        def test(D2, kind):
            if rank(D2) != dD or rank(D2 + D) == dD:
                return None            # not a perturbation of the same dimension
            R2 = dict(Rel)
            R2[(T, T)] = [(d, {}) for d in D2]
            det = any(dimA3(x, y, R2) != c3[(x, y)] for (x, y) in affected(T))
            res[(kind, "detected" if det else "UNDETECTED")] += 1
            return det
        # 31's kinds
        for U in supp:
            test([{u: (-c if u == U else c) for u, c in d.items()} for d in D], "sign of one 2-cycle")
            test([{u: (2 * c if u == U else c) for u, c in d.items()} for d in D], "one 2-cycle times 2")
        for _ in range(2):
            test([{u: Fraction(rng.choice([-2, -1, 1, 2])) for u in supp} for _d in D], "random, same support")
        # adversarial: rotate one D cap Z_W inside Z_W (random subspace of Z_W of the same dimension), keep the others,
        # fill up generically to dim D
        for w1 in range(len(Zs)):
            if KW[w1] and len(Zs[w1]) > len(KW[w1]):
                for _ in range(2):
                    rot = [{k: v for k, v in sum_comb(Zs[w1], rng).items()} for _i in range(len(KW[w1]))]
                    base = rot + [v for w2, kw in enumerate(KW) if w2 != w1 for v in kw]
                    bb = span_rows(base)
                    if len(bb) > dD:
                        continue
                    D2 = bb + [{u: Fraction(rng.randint(-3, 3)) for u in NT} for _i in range(dD - len(bb))]
                    det = test(D2, "rotate one D cap Z_W inside Z_W")
                    if det is False and len(examples) < 5:
                        examples.append(dict(T=T, dimD=dD, dimK=dK, N=n,
                                             D=[{str(u): str(c) for u, c in d.items()} for d in D],
                                             Dprime=[{str(u): str(c) for u, c in d.items()} for d in D2]))
        # the predicted undetected family
        if dK < dD:
            for _ in range(3):
                comp = [{u: Fraction(rng.randint(-3, 3)) for u in NT} for _i in range(dD - dK)]
                D2 = K + comp
                det = test(D2, "K + generic complement")
                if det is False and len(examples) < 5:
                    examples.append(dict(T=T, dimD=dD, dimK=dK, N=n, D=[{str(u): str(c) for u, c in d.items()} for d in D],
                                         Dprime=[{str(u): str(c) for u, c in d.items()} for d in D2]))
    log("%s: types with diagonal relations %d; %s" % (case, len(types), sorted(res.items(), key=str)))
    for ex in examples[:2]:
        log("   undetected perturbation at T=%d (dim D %d, dim K %d, |N(T)| %d): D = %s ; D' = %s" % (
            ex["T"], ex["dimD"], ex["dimK"], ex["N"], ex["D"], ex["Dprime"]))
    json.dump(dict(case=case, result={str(k): v for k, v in res.items()}, examples=examples),
              open(os.path.join(HERE, "R31_data", "diag_%s.json" % case), "w"))


if __name__ == "__main__":
    main()
