"""
23, round 6 -- local structure of the components K of Lambda in T^*Gr(3,6) at their SINGULAR fixed points.

For a component K (ideal in the chart of its cell point S, 23_data/gr36_components.json) and a fixed point p of K, the ideal
of K cap U_p in the chart coordinates b{j}_{a} of p is obtained by elimination: V = column span of U_S, and in the chart of p
U_p = U_S (U_S[p,:])^{-1}, i.e. b_{j,a} = (U_S adj(U_S[p,:]))[j,a] / det(U_S[p,:]) with det = p_p inverted.
Then the reduced Groebner basis is split into variable-disjoint factors (K cap U_p = C^free x prod C_i), and each factor C_i
(an affine cone, homogeneous ideal) is tested for an isolated singularity (singular locus = the vertex).

    sage -python 23_gr36local.py [--first N] [--out 23_data/gr36_singfactors.json]

Over GF(32003), like the components.  Output per singular pair: the factors (variables, generators, dimension, isolated?).
"""
import sys
import os
import json
import time
from collections import Counter
from sage.all import GF, PolynomialRing, matrix

HERE = os.path.dirname(os.path.abspath(__file__))
P = 32003
k, n = 3, 6


def cvars(S):
    return ["a%d_%d" % (j, a_) for j in range(n) if j not in S for a_ in range(k)]


def local_ideal(comp, p):
    S = [int(x) - 1 for x in comp["cell"]]
    pp = [int(x) - 1 for x in p]
    an = comp["anames"]
    bn = ["b%d_%d" % (j, a_) for j in range(n) if j not in pp for a_ in range(k)]
    R = PolynomialRing(GF(P), an + bn + ["z"], order="degrevlex")
    A = {v: R(v) for v in an}
    U = matrix(R, n, k)
    for a_, i in enumerate(sorted(S)):
        U[i, a_] = 1
    for j in range(n):
        if j not in S:
            for a_ in range(k):
                U[j, a_] = A["a%d_%d" % (j, a_)]
    Up = U.matrix_from_rows(pp)
    D = Up.det()
    Nm = U * Up.adjugate()
    gens = [R(f) for f in comp["K"]] + [R("z") * D - 1]
    for j in range(n):
        if j in pp:
            continue
        for a_ in range(k):
            gens.append(R("b%d_%d" % (j, a_)) * D - Nm[j, a_])
    I = R.ideal(gens)
    E = I.elimination_ideal([R(v) for v in an] + [R("z")])
    Rb = PolynomialRing(GF(P), bn, order="degrevlex")
    Ib = Rb.ideal([Rb(str(f)) for f in E.gens() if f != 0])
    return Rb, Ib


def factors(Rb, Ib):
    G = [g for g in Ib.groebner_basis()]
    zero = [g for g in G if g.degree() == 1 and len(g.monomials()) == 1]
    zvars = set(str(g.variables()[0]) for g in zero)
    rest = [g for g in G if g not in zero]
    allv = [str(v) for v in Rb.gens()]
    live = [v for v in allv if v not in zvars]
    # union-find on the live variables of the remaining generators
    par = {v: v for v in live}

    def f(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    for g in rest:
        vs = [str(v) for v in g.variables()]
        assert all(v in par for v in vs), "generator in a zero variable after reduction"
        for v in vs[1:]:
            par[f(v)] = f(vs[0])
    groups = {}
    for v in live:
        groups.setdefault(f(v), []).append(v)
    out = []
    free = []
    for r, vs in groups.items():
        gs = [g for g in rest if str(g.variables()[0]) in vs]
        if not gs:
            free += vs
            continue
        Rf = PolynomialRing(GF(P), vs, order="degrevlex")
        If = Rf.ideal([Rf(str(g)) for g in gs])
        d = If.dimension()
        # singular locus: ideal + the (m-d)-minors of the Jacobian
        J = matrix(Rf, [[g.derivative(v) for v in Rf.gens()] for g in If.gens()])
        c = len(vs) - d
        mins = J.minors(c) if c <= min(J.nrows(), J.ncols()) else []
        Sg = If + Rf.ideal(mins) if mins else If
        dsing = Sg.dimension()
        out.append(dict(vars=vs, gens=[str(g) for g in If.gens()], dim=int(d), sing_dim=int(dsing),
                        isolated=bool(dsing <= 0), degrees=sorted(int(g.degree()) for g in If.gens())))
    return sorted(zvars), free, out


def main():
    a = sys.argv[1:]
    G = json.load(open(os.path.join(HERE, "23_data", "gr36_components.json")))
    comps = G["comps"]
    t0 = time.time()
    pairs = [(ci, p) for ci, c in enumerate(comps) for p in c["fixed"] if p not in c["smooth_at"]]
    if "--first" in a:
        pairs = pairs[:int(a[a.index("--first") + 1])]
    res = []
    kinds = Counter()
    for q, (ci, p) in enumerate(pairs):
        Rb, Ib = local_ideal(comps[ci], p)
        zv, free, fac = factors(Rb, Ib)
        dsum = len(free) + sum(x["dim"] for x in fac)
        assert dsum == comps[ci]["dimK"], "local dimension %d != dim K %d at %s" % (dsum, comps[ci]["dimK"], p)
        res.append(dict(comp=ci, point=p, zero=zv, free=free, factors=fac))
        for x in fac:
            kinds[(len(x["vars"]), x["dim"], tuple(x["degrees"]), x["isolated"])] += 1
        if (q + 1) % 200 == 0:
            print("  %d pairs [%.0fs]" % (q + 1, time.time() - t0))
            sys.stdout.flush()
    print("singular pairs: %d [%.0fs]" % (len(res), time.time() - t0))
    print("factor kinds (variables, dim, generator degrees, isolated singularity): count")
    for kk, v in sorted(kinds.items()):
        print("  %s: %d" % (kk, v))
    nfac = Counter(len(r["factors"]) for r in res)
    print("number of singular factors per pair: %s" % sorted(nfac.items()))
    allis = sum(1 for r in res if all(x["isolated"] for x in r["factors"]))
    print("pairs whose factors all have isolated singularities: %d of %d" % (allis, len(res)))
    if "--out" in a:
        json.dump(dict(prime=P, pairs=res), open(a[a.index("--out") + 1], "w"), indent=0)


if __name__ == "__main__":
    main()
