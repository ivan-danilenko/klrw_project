"""
R23c (referee of 23 round 3, section 14.4) -- completeness of 23's list of components of Lambda cap T^*U (Gr(3,6), chart at
456) for every component whose projection to the quotient torus of its support is a HYPERSURFACE (dim K = |S| - 1), for
every support S, without any primary decomposition.

For a support S (edges of K_{3,3}), the slice a_F = 1 (spanning forest) and the moment-map reduction of R23c_gr36full.py
(b on S given by a circulation v, b off S free), restrict the quotient-torus coordinates c to a random affine line and
eliminate the fibre (chart sum r_i v_i = 1: v != 0, which removes the conormal of C^S itself).  The eliminant g(s) vanishes
exactly at the points A of the line over which Lambda_A has a point with v != 0.  A component Z of Lambda with generic
support S and dim K = |S| - 1 projects onto a hypersurface of the quotient torus, so its K meets a generic line in points
that are roots of g.  Every root of g must therefore be explained by a known K' (any of 23's 354 components, of any
support, that meets the line: the gcd of the generators of I_K' restricted to the line) or by the boundary c_e = 0.
TEST: squarefree(g) divides the product of those gcds and of the c_e.  If it does, no component of this kind is missing
for S (a missing one would add roots: generic line).  Over GF(q), q = 1000003; seeds as given.

    sage -python R23c_gr36lines.py 23_data/gr36_all_456.json [--seeds 1,2] [--min-size M]
"""
import sys
import os
import time
import json
import random
import itertools
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R23c_gr36 as G  # noqa: E402
import R23c_gr36full as GF_  # noqa: E402
from sage.all import GF, PolynomialRing, gcd, prod  # noqa: E402

q = 1000003
F_ = GF(q)


def line_test(S, rnd, comps23, Rb):
    rS, F = G.rank_of(S)
    rest = [e for e in S if e not in F]
    if not rest:
        return None                      # forest: no quotient torus, nothing to test (TEST 1 covers it)
    cyc = GF_.fundamental_cycles(S, F)
    free_b = [e for e in G.EDGES if e not in S]
    vn = ["v%d_%d" % e for e in rest]
    bn = ["b%d_%d" % (e[1], e[0]) for e in free_b]
    R1 = PolynomialRing(F_, vn + bn + ["s"], order="degrevlex")
    s_ = R1("s")
    cv = {e: F_(rnd.randrange(1, q)) + F_(rnd.randrange(1, q)) * s_ for e in rest}
    vv = {e: R1(n) for e, n in zip(rest, vn)}
    aval = {e: cv.get(e, R1(1)) for e in S}
    A = [[aval.get((r, c), R1(0)) for c in range(3)] for r in range(3)]
    B = [[R1(0)] * 3 for _ in range(3)]
    for e in free_b:
        B[e[1]][e[0]] = R1("b%d_%d" % (e[1], e[0]))
    y = {e: R1(0) for e in S}
    for e, circ in cyc.items():
        for ed, w in circ.items():
            y[ed] += w * cv[e] * vv[e]
    for e in S:
        B[e[1]][e[0]] = y[e] if e in F else vv[e]
    polys = G.gt_polys(A, B, R1)
    lin = [polys[i] for i in (0, 1, 3, 6, 9)]
    assert all(f == 0 for f in lin)
    chart = sum(F_(rnd.randrange(1, q)) * v for v in vv.values()) - 1
    E = [f for f in polys if f != 0] + [chart]
    El = R1.ideal(E).elimination_ideal([R1(n) for n in vn + bn])
    S1 = PolynomialRing(F_, "s")
    gens = [S1(str(g)) for g in El.gens() if g != 0]
    if not gens:
        return ("dominant", None)        # a component projects onto the whole quotient torus (should not happen)
    g = gens[0]
    for h in gens[1:]:
        g = gcd(g, h)
    if g.degree() == 0:
        return ("empty", 0)
    sqf = prod(f for f, e in g.factor())
    ev = {Rb(G.NAME[e]): S1(str(aval[e])) if e in aval else S1(0) for e in G.EDGES}
    known = S1(1)
    for c in comps23:
        hs = [S1(Rb(x).subs(ev)) for x in c["K"]]
        hs = [h for h in hs if h != 0]
        if not hs:
            continue                     # the whole line lies in K' (K' contains C^S) -- no constraint
        gg = hs[0]
        for h in hs[1:]:
            gg = gcd(gg, h)
        if gg.degree() > 0:
            known *= gg
    for e in rest:
        known *= S1(str(cv[e]))
    ok = (known % sqf) == 0
    return ("ok" if ok else "UNEXPLAINED ROOTS", sqf.degree())


def main():
    a = sys.argv[1:]
    D = json.load(open(a[0]))
    comps23 = D["comps"]
    Rb = PolynomialRing(F_, [G.NAME[e] for e in G.EDGES])
    seeds = [int(x) for x in a[a.index("--seeds") + 1].split(",")] if "--seeds" in a else [1, 2]
    msize = int(a[a.index("--min-size") + 1]) if "--min-size" in a else 0
    t0 = time.time()
    res = Counter()
    bad = []
    tested = 0
    for k in range(msize, 10):
        for S in itertools.combinations(G.EDGES, k):
            rS, _ = G.rank_of(S)
            if len(S) - 1 <= rS:
                continue                 # hypersurface type impossible or toric (TEST 2)
            tested += 1
            for sd in seeds:
                r = line_test(list(S), random.Random(1000 * sd + tested), comps23, Rb)
                res[r[0]] += 1
                if r[0] not in ("ok", "empty"):
                    bad.append(([G.NAME[e] for e in S], sd, r))
        print("  supports of size %d done; results so far %s  [%.0fs]" % (k, dict(res), time.time() - t0))
        sys.stdout.flush()
    print("supports tested (|S| >= rank + 2): %d, %d seeds each; results %s" % (tested, len(seeds), dict(res)))
    for b in bad[:20]:
        print("   %s" % (b,))
    # how many of 23's components are of hypersurface type (dim K = |S| - 1 > rank): these are covered by the test
    cov = [c for c in comps23 if c["dimK"] == len(c["support"]) - 1 and
           G.rank_of([(int(x[1]), int(x[3])) for x in c["support"]])[0] < c["dimK"]]
    print("23's components of hypersurface type (dim K = |S| - 1 > rank of S): %d, by dim %s" % (
        len(cov), [sum(1 for c in cov if c["dimK"] == d) for d in range(10)]))
    print("total %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
