"""
23, round 3 -- components of the GT zero fibre Lambda of T^*Gr(k,n) in ONE torus chart (at the fixed point e_S), computed
stratum by stratum: for every support pattern Sup of the base matrix A (which chart coordinates are non-zero) the torus is
used to set the coordinates on a spanning forest F of the bipartite graph of Sup to 1, the other coordinates of Sup are
inverted (Rabinowitsch variable z), and the minimal primes of the remaining ideal are computed (Singular minAssGTZ).
A component of Lambda (pure of dimension N = k(n-k), 23 section 3.2) has a well-defined generic support, so

   components of Lambda in the chart  <->  disjoint union over Sup of the components of dimension N - |F| of the slice.

(The torus acts on the coordinates a_{jb} with the characters eps_{S_b} - eps_j; for a forest these are part of a basis of the
character lattice (incidence matrices of graphs are totally unimodular), so the stabiliser of the slice is a connected
torus and every component of the stratum is the torus-saturation of exactly one component of the slice.)

Chart and equations as 23_gt.chart (V = column span of U, U[S] = 1, U[rest] = A; x = U B Psi); x_[m] nilpotent for
m = 1..n-1 is imposed through the k x k matrices B Psi P_m U (cyclicity: P x P nilpotent <=> B Psi P U nilpotent).
For every component: the ideal of K (closure of the projection; T-homogenised from the slice and saturated), dim K,
smoothness of K at the chart point (K is a cone with vertex there: smooth <=> linear), the support pattern.

    sage -python 23_gtstrat.py K N S [--json OUT] [--max-support M] [--only PATTERNIDX]
"""
import sys
import json
import time
import itertools
from collections import Counter
from sage.all import QQ, PolynomialRing, matrix
from sage.libs.singular.function_factory import singular_function, lib

lib("primdec.lib")
minAssGTZ = singular_function("minAssGTZ")


def setup(k, n, S):
    I = sorted(S)
    J = [j for j in range(n) if j not in I]
    names = ["a%d_%d" % (j + 1, I[b] + 1) for j in J for b in range(k)]
    bnames = ["b%d_%d" % (I[b] + 1, j + 1) for b in range(k) for j in J]
    return I, J, names, bnames


def equations(k, n, S, R, avals, bvars):
    """the k x k GT conditions with A given by avals (dict (row, col) -> ring element)"""
    I, J, _, _ = setup(k, n, S)
    A = matrix(R, n - k, k, lambda r, c: avals.get((r, c), R(0)))
    B = matrix(R, k, n - k, bvars)
    U = matrix(R, n, k)
    for a, i in enumerate(I):
        U[i, a] = 1
    for b, j in enumerate(J):
        for a in range(k):
            U[j, a] = A[b, a]
    Psi = matrix(R, n - k, n)
    for b, j in enumerate(J):
        Psi[b, j] = 1
    for a, i in enumerate(I):
        for b in range(n - k):
            Psi[b, i] = -A[b, a]
    eqs = []
    for m in range(1, n):
        P = matrix(R, n, n, lambda r, c: 1 if (r == c and r < m) else 0)
        M = B * Psi * P * U
        cp = M.charpoly()
        eqs += [cp[k - j] for j in range(1, k + 1)]
    return [e for e in eqs if e != 0]


def forest(cells, nr, nc):
    """spanning forest of the bipartite graph rows 0..nr-1, cols 0..nc-1 (edge (r, c) = cell); also, for every non-forest
    edge, its fundamental cycle as a list of (cell, sign)"""
    par = {}

    def find(x):
        while par.setdefault(x, x) != x:
            x = par[x]
        return x
    F, rest = [], []
    for (r, c) in cells:
        a, b = find(("r", r)), find(("c", c))
        if a == b:
            rest.append((r, c))
        else:
            par[a] = b
            F.append((r, c))
    adj = {}
    for (r, c) in F:
        adj.setdefault(("r", r), []).append((("c", c), (r, c)))
        adj.setdefault(("c", c), []).append((("r", r), (r, c)))

    def path(u, v):
        prev = {u: None}
        st = [u]
        while st:
            x = st.pop()
            for y, e in adj.get(x, []):
                if y not in prev:
                    prev[y] = (x, e)
                    st.append(y)
        out = []
        x = v
        while prev[x] is not None:
            x0, e = prev[x]
            out.append(e)
            x = x0
        return out[::-1]
    cyc = {}
    for (r, c) in rest:
        # a_{rc} * prod over the forest path c -> r of a^{+-1}: alternate signs so that the monomial is torus invariant
        p = path(("c", c), ("r", r))
        sg = -1
        lst = [((r, c), 1)]
        for e in p:
            lst.append((e, sg))
            sg = -sg
        cyc[(r, c)] = lst
    return F, rest, cyc


def main():
    a = sys.argv[1:]
    k, n = int(a[0]), int(a[1])
    S = [int(ch) - 1 for ch in a[2]]
    msup = int(a[a.index("--max-support") + 1]) if "--max-support" in a else None
    t0 = time.time()
    I, J, anames, bnames = setup(k, n, S)
    nr, nc = n - k, k
    N = k * (n - k)
    cells_all = [(r, c) for r in range(nr) for c in range(nc)]
    Rfull = PolynomialRing(QQ, anames, order="degrevlex")
    aF = {(r, c): Rfull.gen(r * nc + c) for (r, c) in cells_all}
    comps = []
    npat = 0
    for size in range(len(cells_all) + 1):
        if msup is not None and size > msup:
            break
        tsize = time.time()
        found = 0
        for Sup in itertools.combinations(cells_all, size):
            npat += 1
            F, rest, cyc = forest(Sup, nr, nc)
            target = N - len(F)
            vn = ["c%d_%d" % e for e in rest] + bnames + ["z"]
            R = PolynomialRing(QQ, vn, order="degrevlex")
            g = R.gens()
            av = {e: R(1) for e in F}
            for i, e in enumerate(rest):
                av[e] = g[i]
            bv = list(g[len(rest): len(rest) + len(bnames)])
            z = g[-1]
            eqs = equations(k, n, S, R, av, bv)
            prod = R(1)
            for i in range(len(rest)):
                prod *= g[i]
            Id = R.ideal(eqs + [z * prod - 1])
            if Id.is_one():
                continue
            primes = [R.ideal(P) for P in minAssGTZ(Id)]
            for P in primes:
                d = P.dimension()
                if d != target:
                    assert d < target, "component of dimension %d > %d: Lambda not isotropic?" % (d, target)
                    continue
                elim = P.elimination_ideal(bv + [z])
                # homogenise: c_e -> torus-invariant Laurent monomial in the full a's; then saturate
                Rl = PolynomialRing(QQ, anames + ["w"], order="degrevlex")
                aw = {e: Rl.gen(e[0] * nc + e[1]) for e in cells_all}
                w = Rl.gen(len(anames))
                den = Rl(1)
                for e in Sup:
                    den *= aw[e]
                imgs = []
                for e in rest:
                    num, dn = Rl(1), Rl(1)
                    for (f, sg) in cyc[e]:
                        if sg > 0:
                            num *= aw[f]
                        else:
                            dn *= aw[f]
                    imgs.append((num, dn))
                gens = []
                for f in elim.gens():
                    if f == 0:
                        continue
                    # f(c) with c_e = num_e/dn_e: clear denominators
                    D = max([0] + [f.degree(R.gen(i)) for i in range(len(rest))])
                    tot = Rl(0)
                    for mono, coef in f.dict().items():
                        term = Rl(coef)
                        for i in range(len(rest)):
                            ex = mono[i]
                            term *= imgs[i][0] ** ex * imgs[i][1] ** (D - ex)
                        tot += term
                    gens.append(tot)
                zeros = [aw[e] for e in cells_all if e not in Sup]
                Jl = Rl.ideal(gens + zeros + [w * den - 1])
                KI = Jl.elimination_ideal([w])
                Ra = PolynomialRing(QQ, anames, order="degrevlex")
                KI = Ra.ideal([Ra(str(f)) for f in KI.gens()]) if KI.gens() else Ra.ideal([Ra(0)])
                dimK = KI.dimension()
                lin = all(f.degree() <= 1 for f in KI.groebner_basis()) if KI != Ra.ideal([Ra(0)]) else True
                comps.append(dict(support=[list(e) for e in Sup], forest=len(F), dimK=int(dimK), smooth=bool(lin),
                                  K=[str(f) for f in KI.groebner_basis()] if KI != Ra.ideal([Ra(0)]) else []))
                found += 1
        print("support size %d: %d components so far (+%d)  [%.0fs, this size %.0fs]" % (
            size, len(comps), found, time.time() - t0, time.time() - tsize))
        sys.stdout.flush()
    c = Counter((o["dimK"], o["smooth"]) for o in comps)
    print("%s: %d support patterns; components of Lambda through e_%s: %d" % ("Gr(%d,%d)" % (k, n), npat, a[2], len(comps)))
    print("by dim K (all): %s" % [sum(v for (dk, s), v in c.items() if dk == q) for q in range(N + 1)])
    print("by dim K (smooth at p): %s" % [c.get((q, True), 0) for q in range(N + 1)])
    print("total %.0fs" % (time.time() - t0))
    if "--json" in a:
        json.dump(dict(k=k, n=n, S=a[2], N=N, anames=anames, comps=comps), open(a[a.index("--json") + 1], "w"), indent=0)


if __name__ == "__main__":
    main()
