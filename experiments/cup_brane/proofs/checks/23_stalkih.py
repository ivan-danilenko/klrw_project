"""
23, round 3 -- local intersection cohomology l_{K,p}(s) at the chart point p of the components K found by 23_gtstrat.py
(K is a cone with vertex p: its ideal is homogeneous, the scalars lie in the torus).

Method, per component:
 1. the reduced Groebner basis splits K = (linear coordinate subspace) x (free coordinates) x prod_f K_f, the K_f in
    pairwise disjoint sets of variables (support graph of the reduced GB); l_K = prod_f l_{K_f} (Kunneth);
 2. a factor K_f whose singular locus is the vertex only (Singular slocus) is the affine cone over a SMOOTH projective
    T-variety Y_f with isolated fixed points (the coordinate points in Y_f; the torus weights of the variables are pairwise
    distinct); its Poincare polynomial P(Y_f) is computed by Bialynicki-Birula (tangent weights at the fixed points, read off
    the Jacobian, which is T-equivariant), and l = truncation to s^k, 2k < dim K_f, of (1 - s) P(Y_f) (IC stalk at the vertex
    of a cone over a smooth projective variety = primitive cohomology in low degrees; 23 Lemma 4.2's argument);
 3. any other factor is reported as UNRESOLVED with its data (no guess is made).
Then eta at p for J = everything (all weights repelling) is t^{dim K} l(t^{-2}) (costalk), compared with the multiset of
Ext polynomials of the certified KLRW stack (23_tripred.types_of).

    sage -python 23_stalkih.py COMPS.json [--klrw 21_data/r6_missing_....json]
"""
import sys
import json
import importlib.util
import os
from collections import Counter, defaultdict
from sage.all import QQ, PolynomialRing
from sage.libs.singular.function_factory import singular_function, lib

lib("sing.lib")
slocus = singular_function("slocus")
HERE = os.path.dirname(os.path.abspath(__file__))


WEIGHT = {}


def set_weights(D):
    """torus characters of the chart coordinates, paired with the generic cocharacter lambda_i = 10^i (0-based):
    type A (23_gt.chart names a{j}_{b}, j global 0-based row, b column of S): eps_j - eps_{S_b};
    spinor (23_gtchart.chart_Dspin names a{i}_{j}, 0-based): -s_i eps_i - s_j eps_j."""
    tag = D["tag"]
    parts = tag.split("_")
    if parts[0] == "A":
        S = sorted(int(ch) - 1 for ch in parts[3])
        for nm in D["anames"]:
            j, b = nm[1:].split("_")
            WEIGHT[nm] = 10 ** int(j) - 10 ** S[int(b)]
    else:
        signs = [1 if ch == "+" else -1 for ch in parts[2]]
        for nm in D["anames"]:
            i, j = (int(x) for x in nm[1:].split("_"))
            WEIGHT[nm] = -signs[i] * 10 ** i - signs[j] * 10 ** j


def weight(name, lam=None):
    return WEIGHT[name]


def bb_poly(R, I, vars_, lam):
    """Poincare polynomial (coefficient list in s) of Y = Proj(R/I) by BB, assuming Y smooth (checked at fixed points)"""
    gens = [g for g in I.gens() if g != 0]
    P = Counter()
    d = I.dimension()
    for v in vars_:
        pt = {u: (1 if u == v else 0) for u in vars_}
        if any(g.subs(pt) != 0 for g in gens):
            continue
        normal = set()
        for g in gens:
            for u in vars_:
                if g.derivative(u).subs(pt) != 0:
                    normal.add(u)
        tang = [u for u in vars_ if u not in normal and u != v]
        assert len(tang) == d - 1, "Y not smooth at a fixed point"
        npos = sum(1 for u in tang if weight(str(u), lam) - weight(str(v), lam) > 0)
        P[npos] += 1
    return [P.get(i, 0) for i in range(d)]


def ell_of_factor(R, I, vars_, lam):
    d = I.dimension()
    sl = R.ideal(slocus(I))
    if sl.dimension() > 0:
        return None, d
    P = bb_poly(R, I, vars_, lam)
    l = []
    for kk in range(d):
        if 2 * kk >= d:
            break
        l.append(P[kk] - (P[kk - 1] if kk >= 1 else 0))
    return l, d


def lmul(a, b):
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i + j] += x * y
    return out


def analyse(names, gb, lam):
    R = PolynomialRing(QQ, names, order="degrevlex")
    G = [R(g) for g in gb]
    lin = [g for g in G if g.degree() == 1]
    assert all(len(g.monomials()) == 1 for g in lin), "non-coordinate linear form"
    rest = [g for g in G if g.degree() > 1]
    used = sorted(set(str(v) for g in rest for v in g.variables()))
    par = {u: u for u in used}

    def find(x):
        while par[x] != x:
            x = par[x]
        return x
    for g in rest:
        vs = [str(v) for v in g.variables()]
        for u in vs[1:]:
            par[find(u)] = find(vs[0])
    groups = defaultdict(list)
    for u in used:
        groups[find(u)].append(u)
    ell = [1]
    facs = []
    unresolved = []
    for root, vs in groups.items():
        Rf = PolynomialRing(QQ, vs, order="degrevlex")
        If = Rf.ideal([Rf(str(g)) for g in rest if str(g.variables()[0]) in vs])
        l, d = ell_of_factor(Rf, If, list(Rf.gens()), lam)
        facs.append(dict(nvars=len(vs), dim=int(d), ngens=len(If.gens()), degs=sorted(int(g.degree()) for g in If.gens()),
                         ell=l))
        if l is None:
            unresolved.append(dict(vars=vs, gens=[str(g) for g in If.gens()], dim=int(d)))
        else:
            ell = lmul(ell, l)
    return ell, facs, unresolved


def main():
    a = sys.argv[1:]
    D = json.load(open(a[0]))
    n = D["n"]
    set_weights(D)
    lam = {i: 10 ** i for i in range(1, n + 1)}
    out = []
    unres = 0
    for c in D["comps"]:
        if c.get("ell_known"):         # local IH supplied with a proof (e.g. the determinantal divisor, small resolution)
            ell, facs, un = c["ell_known"], [], []
        elif c["smooth"]:
            ell, facs, un = [1], [], []
        else:
            ell, facs, un = analyse(D["anames"], c["K"], lam)
        if un:
            unres += 1
            print("UNRESOLVED component (dim K %d, support %s): factors %s; unresolved %s" % (
                c["dimK"], c["support"], facs, un))
        out.append(dict(dimK=c["dimK"], ell=None if un else ell, facs=facs))
    cnt = Counter((o["dimK"], tuple(o["ell"]) if o["ell"] else None) for o in out)
    print("%d components; local IH resolved for %d, unresolved %d" % (len(out), len(out) - unres, unres))
    byl = defaultdict(Counter)
    for (dk, l), v in cnt.items():
        byl[l][dk] += v
    for l in sorted(byl, key=lambda x: (x is None, len(x or ()), x or ())):
        print("  l = %s: %d components, by dim K %s" % (l, sum(byl[l].values()), dict(sorted(byl[l].items()))))
    if "--klrw" in a:
        spec = importlib.util.spec_from_file_location("tp", os.path.join(HERE, "23_tripred.py"))
        TP = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(TP)
        ts = TP.types_of(a[a.index("--klrw") + 1])
        kl = Counter()
        for r in ts:
            cc = Counter()
            for h, ap, m in r["surviving"]:
                cc[h] += m
            kl[tuple(sorted(cc.items()))] += 1
        mo = Counter()
        for o in out:
            if o["ell"] is None:
                continue
            eta = Counter()
            for kk, c in enumerate(o["ell"]):
                if c:
                    eta[o["dimK"] - 2 * kk] += c
            mo[tuple(sorted(eta.items()))] += 1
        print("COMPARISON with the certified KLRW stack: %d types vs %d components (%d resolved)" % (
            sum(kl.values()), len(out), len(out) - unres))
        allk = set(kl) | set(mo)
        nd = 0
        for key in sorted(allk):
            if kl[key] != mo[key]:
                nd += 1
                print("  Ext polynomial %s: KLRW %d, model %d" % (key, kl[key], mo[key]))
        print("  Ext-polynomial classes: %d, differing %d; summands KLRW %d, model %d" % (
            len(allk), nd, sum(sum(c for _, c in k) * v for k, v in kl.items()),
            sum(sum(c for _, c in k) * v for k, v in mo.items())))
        byh_k, byh_m = Counter(), Counter()
        for k, v in kl.items():
            for h, c in k:
                byh_k[h] += c * v
        for k, v in mo.items():
            for h, c in k:
                byh_m[h] += c * v
        N = D["N"]
        print("  by h: KLRW %s" % [byh_k[h] for h in range(N + 1)])
        print("  by h: model %s" % [byh_m[h] for h in range(N + 1)])
    if "--json" in a:
        json.dump(out, open(a[a.index("--json") + 1], "w"), indent=0)


if __name__ == "__main__":
    main()
