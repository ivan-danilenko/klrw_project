"""
23, round 7 -- direct test of "T^*_K X is contained in Lambda" for components K given by their prime ideal in the chart of
their cell point (R23f's open item G2: conormality, here as a containment, which together with dim T^*_K X = N and Lambda
pure of dimension N makes T^*_K X a component).

At a smooth point V of K the conormal space is spanned by the gradients of generators f_i of I(K) in the chart
coordinates; in the canonical fibre coordinates of the chart (the fibre coordinate dual to the base coordinate a is b(a))
the conormal vectors are sum_i s_i grad f_i.  So T^*_K X subset Lambda  <=>  every GT equation g(A, B) with
B := sum_i s_i grad f_i(A) reduces to 0 modulo I(K) (a prime ideal; identities on the dense smooth part hold on K), as a
polynomial in the s_i.  Duality of the chart coordinates (checked below by the test itself on known components and on
negative controls):
    type A    : b_{i,j'} dual to a_{J[j'], i}     (x = U B Psi, pairing tr(B dA));
    spinor    : b_ij dual to a_ij;
    quadric   : b_j dual to a_{-j}              (x = u ^ w, pairing <w, du>);
    E_6       : b_g dual to a_g.

    sage -python 23_conormal.py CASE CELLFILE [--first N] [--control]
--control: replace every component's ideal by the ideal of a different component of the same cell with the same
           dimension (expected to fail).
"""
import sys
import os
import json
import random
import importlib.util
from collections import Counter
from sage.all import GF, PolynomialRing

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("c7", os.path.join(HERE, "23_cells7.py"))
C7 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C7)
PR = 32003


def chart_and_dual(case, cell, K0):
    parts = case.split("_")
    if parts[0] == "A":
        k, n = int(parts[1]), int(parts[2])
        S = [int(ch) - 1 for ch in cell]
        R, base, fib, eqs, W, att, minors = C7.chart_A(k, n, S, K0)
        J = [j for j in range(n) if j not in S]
        dual = {}
        for i in range(k):
            for jp in range(n - k):
                dual[str(R("a%d_%d" % (J[jp], i)))] = R("b%d_%d" % (i, jp))
        return R, base, fib, eqs, dual
    if parts[0] == "Dspin":
        n = int(parts[1])
        R, base, fib, eqs, W, att, minors = C7.chart_Dspin(n, [1 if ch == "+" else -1 for ch in cell], K0)
        dual = {str(a): b for a, b in zip(base, fib)}
        return R, base, fib, eqs, dual
    if parts[0] == "Dq":
        n = int(parts[1])
        R, base, fib, eqs, W, att, minors = C7.chart_Dq(n, int(cell), K0)
        nm = lambda j: str(j).replace("-", "m")
        dual = {}
        for a in base:
            j = str(a)[1:].replace("m", "-")
            j = int(j)
            dual[str(a)] = R("b%s" % nm(-j))
        return R, base, fib, eqs, dual
    if parts[0] == "E6":
        R, base, fib, eqs, W, att, minors = C7.chart_E6(int(cell), K0)
        dual = {str(a): b for a, b in zip(base, fib)}
        return R, base, fib, eqs, dual
    raise SystemExit("unknown case")


def check(case, cell, comp_K, anames, K0, scramble=None):
    R, base, fib, eqs, dual = chart_and_dual(case, cell, K0)
    if scramble is not None:            # control: a wrong duality (a random permutation of the dual coordinates)
        keys = sorted(dual)
        vals = [dual[k] for k in keys]
        scramble.shuffle(vals)
        dual = dict(zip(keys, vals))
    gens_s = comp_K
    m = len(gens_s)
    S = PolynomialRing(K0, [str(v) for v in base] + ["s%d" % i for i in range(max(m, 1))], order="degrevlex")
    Ab = {str(v): S(str(v)) for v in base}
    fK = [S(g) for g in gens_s]
    sv = [S("s%d" % i) for i in range(m)]
    # B = sum_i s_i grad f_i : the fibre coordinate dual to a gets sum_i s_i df_i/da
    sub = {}
    for v in base:
        sub[str(v)] = Ab[str(v)]
    bval = {}
    sc = {}
    if case.startswith("E6"):
        sc = {str(a): K0(C7.chart_E6.__globals__["_imp"]("e6", "23_e6.py").pairing_scale(str(a))) for a in base}
    for a in base:
        bval[str(dual[str(a)])] = sum((sv[i] * fK[i].derivative(Ab[str(a)]) for i in range(m)), S(0)) * (1 / sc[str(a)] if str(a) in sc else 1)
    phi = R.hom([sub[str(v)] if str(v) in sub else bval[str(v)] for v in R.gens()], S)
    IK = S.ideal(fK) if fK else S.ideal([S(0)])
    bad = 0
    for g in eqs:
        h = phi(g)
        if h != 0 and IK.reduce(h) != 0:
            bad += 1
    return bad == 0


def main():
    a = sys.argv[1:]
    case, cellfile = a[0], a[1]
    d = json.load(open(cellfile))
    cell = os.path.basename(cellfile).split("_")[-1].replace(".json", "")
    comps = d["comps"]
    if "--first" in a:
        comps = comps[:int(a[a.index("--first") + 1])]
    K0 = GF(PR)
    res = Counter()
    rng = random.Random(1)
    for i, c in enumerate(comps):
        K = c["K"]
        if "--control" in a:
            # K cut by one more coordinate hyperplane a_v = 0 (v a coordinate not vanishing on K): a smaller T-stable
            # subvariety, which is a component only by accident
            Ra = PolynomialRing(K0, d["anames"], order="degrevlex")
            IKa = Ra.ideal([Ra(f) for f in K])
            cand = [v for v in d["anames"] if IKa.reduce(Ra(v)) != 0]
            if not cand:
                continue
            v = rng.choice(cand)
            K = [str(f) for f in (IKa + Ra.ideal([Ra(v)])).radical().groebner_basis()]
        res[check(case, cell, K, d["anames"], K0, random.Random(i) if "--control-pairing" in a else None)] += 1
    print("%s cell %s: T^*_K X in Lambda for %s components%s" % (case, cell, dict(res), (" (control: K cut by a coordinate hyperplane)" if "--control" in a else "") + (" (control: scrambled duality)" if "--control-pairing" in a else "")))


if __name__ == "__main__":
    main()
