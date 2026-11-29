"""
08 -- the H+ division at a minuscule threshold, on a local piece (proofs/08_cyclic_normal_form.md, §8).

    sage -python 08_local_division.py TYPE RANK RED WORD TOP [--prime]

The word w = w'.c must have a cycle-free prefix w' (true for the minimal cyclic ideals).  The piece P is the
smallest set of vertices containing TOP and closed under (a) the targets of all homogeneous basis elements of
homological degree -1 (dots allowed) and (b) the targets of the rows of h+ (06_lib.step_formula_row, the
homotopy of the last slot m; with --prime the variant H+' of 08_hplus2.py).  On P: N_T^mon (08_pieces.solve_piece,
gauge G if needed); then the residual of 06 Prop. 5.2 (*) with h = h+ and F, d'_R, d'_L read off N_T^mon,
for every I in P containing m.  Residual 0 means: on P, N_T^mon is the quotient of the H+ division.
"""
import os
import sys
import time
import importlib
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("06_lib")
A8 = importlib.import_module("08_alg")
C8 = importlib.import_module("08_comb")
PC = importlib.import_module("08_pieces")
from sage.all import QQ  # noqa: E402


def main():
    args = sys.argv[1:]
    prime = "--prime" in args
    args = [a for a in args if a not in ("--prime", "--solve")]
    ct = [args[0], int(args[1])]
    red = int(args[2])
    word = [int(c) for c in args[3]]
    top = frozenset(int(x) for x in args[4].split(","))
    L.SHARED = True
    if prime:
        HP2 = importlib.import_module("08_hplus2")
        L._hanging_parents = HP2.hanging_parents_shared
    t0 = time.time()
    S = L.Setup(ct, red, tuple(word))
    m = S.m
    C = A8.Ctx(ct, red, word)
    W = C.W
    assert not C8.WordData(ct, red, word[:-1]).is_cyclic(), "the prefix is cyclic"
    P = {top}
    front = [top]
    hrows = {}
    while front:
        new = []
        for I in front:
            tg = set(c[1] for c in W.candidates(-1, sources=[I], dots=True))
            if m in I:
                hrows[I] = L.step_formula_row(S, I, m)
                tg |= set(hrows[I])
            for J in tg:
                if J not in P:
                    P.add(J)
                    new.append(J)
        front = new
    print("%s%d red %d %s, top %s: closed piece (d-targets and h+%s-targets) of %d vertices [%.0fs]" % (
        ct[0], ct[1], red, args[3], sorted(top), "'" if prime else "", len(P), time.time() - t0), flush=True)
    res, base, cands, gauge = PC.solve_piece(C, P)
    print("  N_T^mon on the piece: %s, kernel %d%s [%.0fs]" % (res["status"], len(res["K"]), " (gauge G)" if gauge else "", time.time() - t0), flush=True)
    if res["status"] != "solved":
        return
    # assemble N_T^mon with the 06 Setup's elements
    dR = defaultdict(lambda: defaultdict(lambda: S.KLRW.zero()))
    dL = defaultdict(lambda: defaultdict(lambda: S.KLRW.zero()))
    F = defaultdict(lambda: S.KLRW.zero())

    def put(I, K, sg, el):
        if m in I and m not in K:
            F[I, K] += el
        elif sg[m - 1] == m and (m in I) == (m in K):
            (dR if m in I else dL)[I][K] += el
        else:
            raise RuntimeError("term moving m inside C_R/C_L")

    for (I, J, s, mono, sign) in base:
        e = S.D(sign)
        for nm, p in mono:
            e *= S.D(nm) ** p
        put(I, J, s, e * S.term_element(sorted(I), sorted(J), tuple(s)))
    for i, v in res["p"].items():
        I, J, s, mono, dm = cands[i]
        e = S.D(QQ(v))
        for nm, p in list(mono) + list(dm):
            e *= S.D(nm) ** p
        put(I, J, s, e * S.term_element(sorted(I), sorted(J), tuple(s)))
    # residual
    resid = defaultdict(lambda: S.KLRW.zero())
    for I, row in hrows.items():
        zeta = row[I]
        Ks = {K for (I2, K) in F if I2 == I} | {I - {m}}
        for K in Ks:
            resid[I, K] += zeta * F.get((I, K), S.KLRW.zero())
        resid[I, I - {m}] -= S.sign0(I, m) * S.Phi(I, m)
        for J, a in dR.get(I, {}).items():
            if J not in hrows:
                raise RuntimeError("missing h-row")
            for K, h in hrows[J].items():
                if K != J:
                    resid[I, K] -= a * h
        for J, h in row.items():
            if J == I:
                continue
            for K, b in dL.get(J, {}).items():
                resid[I, K] += h * b
    bad = {k: v for k, v in resid.items() if not v.is_zero()}
    print("  residual of (*) with h = h+%s on the piece: %d of %d components non-zero [%.0fs]" % (
        "'" if prime else "", len(bad), len(resid), time.time() - t0), flush=True)
    for (I, K), el in list(bad.items())[:8]:
        for sigma, w, coeff in L.terms_of(S, I, K, el):
            print("    residual %s -> %s : sigma %-28s %s" % (L.fmt_set(I), L.fmt_set(K), L.cycles_str(sigma), coeff))
    if bad and "--solve" in sys.argv:
        solve_dh(S, P, hrows, dR, dL, bad, m)




def solve_dh(S, P, hrows, dR, dL, bad, m):
    """dh on the components that can meet the residual (as 08_hsolve --tight), complete ansatz."""
    degA = L.deg_mixed(S, m - 1)
    srcs = {I for (I, K) in bad}
    tgts = {K for (I, K) in bad}
    comps = set()
    for I in srcs:
        for J in dR.get(I, {}):
            for K in tgts:
                if m not in K and len(K) == len(J) and J in hrows:
                    comps.add((J, K))
    for K in tgts:
        preds = {J for J, row in dL.items() if K in row}
        for I in srcs:
            for J in preds:
                if len(J) == len(I):
                    comps.add((I, J))
    vars_ = []
    for (I, J) in comps:
        for b in S.basis(I, J, degA(I) - S.deg(J)):
            vars_.append((I, J, b))
    cols = []
    for (I, J, b) in vars_:
        col = {}
        for I2 in hrows:
            a = dR.get(I2, {}).get(I)
            if a is not None:
                for k, v in L.coords(a * b).items():
                    col[((I2, J), k)] = col.get(((I2, J), k), 0) + int(v)
        for K, a in dL.get(J, {}).items():
            for k, v in L.coords(b * a).items():
                col[((I, K), k)] = col.get(((I, K), k), 0) - int(v)
        cols.append({k: v for k, v in col.items() if v})
    rhs = {}
    for IK, el in bad.items():
        for k, v in L.coords(el).items():
            rhs[(IK, k)] = int(v)
    sol = A8.solve_affine(cols, rhs)
    print("  dh: %d components, %d unknowns: %s" % (len(comps), len(vars_), "NOT solvable" if sol is None else "solvable, solution space dim %d" % len(sol[1])), flush=True)
    if sol is None:
        return
    y0, kb = sol
    for (I, J, b), v in zip(vars_, y0):
        if v:
            for sigma, w, coeff in L.terms_of(S, I, J, S.D(QQ(v)) * b):
                print("    dh %s -> %s : sigma %-28s %s" % (L.fmt_set(I), L.fmt_set(J), L.cycles_str(sigma), coeff), flush=True)


if __name__ == "__main__":
    main()
