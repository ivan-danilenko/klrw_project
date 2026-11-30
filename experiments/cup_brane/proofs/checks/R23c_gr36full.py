"""
R23c (referee of 23 round 3, section 14.4) -- independent computation of the components of Lambda cap T^*U (Gr(3,6), chart
at 456) whose K has generic support S (default: the full support, all 9 coordinates of A non-zero), the stratum where 23
needed its extra tricks (minor refinement, C = AB, the chart at 124).

Reduction (own derivation): on Lambda the T-moment map diag(x) vanishes (the linear GT equations tr x_[m] = 0, m = 1..5,
and tr x = 0 give x_ii = 0), i.e. sum_e chi_e a_e b_{e*} = 0.  Normalise a_F = 1 on a spanning forest F of S (the incidence
matrix is totally unimodular, so the slice is the quotient by T); the remaining a_e (e in S \\ F) are the coordinates c_e of
the quotient torus.  Then the moment-map equations say: y_e = a_e b_{e*} is a circulation of the graph S, determined by its
values on the non-forest edges: b_{e*} = v_e (e not in F), b_{f*} = sum over the fundamental cycles of +-c_e v_e (f in F),
and b_{e*} free for e not in S -- polynomial in (c, v), no denominators.  The remaining GT equations (p_2, p_3 of the
leading blocks) give an ideal in (c, v); a component of Lambda with generic support S other than the zero section
corresponds to a component of this ideal (c in torus, v != 0) of dimension 9 - r_S, and dim K = r_S + dim of its
projection to the c-space.  v != 0 is imposed by a random affine chart sum r_i v_i = 1 of the projectivised fibre (the
fibres are cones); dimensions drop by one.  Minimal primes by Singular minAssGTZ over GF(q), q = 1000003 (23 used 32003),
or minAssChar (--char-sets).  No torus normalisation tricks, no splitting, no minor strata.

    sage -python R23c_gr36full.py [--support a0_0,a0_1,...] [--q Q] [--char-sets]
"""
import sys
import os
import time
import random
import itertools
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R23c_gr36 as G  # noqa: E402
from sage.all import GF, PolynomialRing  # noqa: E402
from sage.libs.singular.function_factory import singular_function, lib  # noqa: E402

lib("primdec.lib")
minAssGTZ = singular_function("minAssGTZ")
minAssChar = singular_function("minAssChar")


def fundamental_cycles(S, F):
    """for every non-forest edge e: the signed circulation of the cycle e + path in F (dict edge -> +-1)"""
    adj = {}
    for (r, c) in F:
        adj.setdefault(("r", r), []).append((("c", c), (r, c)))
        adj.setdefault(("c", c), []).append((("r", r), (r, c)))
    out = {}
    for e in S:
        if e in F:
            continue
        r0, c0 = e
        # path in F from ('c', c0) to ('r', r0)
        prev = {("c", c0): None}
        todo = [("c", c0)]
        while todo:
            x = todo.pop()
            for (y, ed) in adj.get(x, []):
                if y not in prev:
                    prev[y] = (x, ed)
                    todo.append(y)
        assert ("r", r0) in prev, "edge not in a cycle"
        # circulation: sum over edges incident to each vertex = 0 (vertex sums, both sides +): alternate signs
        circ = {e: 1}
        x = ("r", r0)
        sign = -1
        while prev[x] is not None:
            y, ed = prev[x]
            circ[ed] = circ.get(ed, 0) + sign
            sign = -sign
            x = y
        out[e] = circ
    return out


def main():
    a = sys.argv[1:]
    q = int(a[a.index("--q") + 1]) if "--q" in a else 1000003
    S = [G.EDGES[[G.NAME[e] for e in G.EDGES].index(n)] for n in a[a.index("--support") + 1].split(",")] \
        if "--support" in a else list(G.EDGES)
    rnd = random.Random(int(a[a.index("--seed") + 1]) if "--seed" in a else 5)
    t0 = time.time()
    rS, F = G.rank_of(S)
    rest = [e for e in S if e not in F]
    cyc = fundamental_cycles(S, F)
    # check: the circulations satisfy the vertex-sum condition
    for e, circ in cyc.items():
        for v in [("r", i) for i in range(3)] + [("c", j) for j in range(3)]:
            s = sum(w for (ed, w) in circ.items() if (v[0] == "r" and ed[0] == v[1]) or (v[0] == "c" and ed[1] == v[1]))
            assert s == 0, (e, circ, v)
    free_b = [e for e in G.EDGES if e not in S]
    cn = ["c%d_%d" % e for e in rest]
    vn = ["v%d_%d" % e for e in rest]
    bn = ["b%d_%d" % (e[1], e[0]) for e in free_b]
    F_ = GF(q)
    R = PolynomialRing(F_, cn + vn + bn + ["z"], order="degrevlex")
    cv = {e: R(n) for e, n in zip(rest, cn)}
    vv = {e: R(n) for e, n in zip(rest, vn)}
    aval = {e: cv.get(e, R(1)) for e in S}
    A = [[aval.get((r, c), R(0)) for c in range(3)] for r in range(3)]
    B = [[R(0)] * 3 for _ in range(3)]
    for e in free_b:
        B[e[1]][e[0]] = R("b%d_%d" % (e[1], e[0]))
    y = {e: R(0) for e in S}
    for e, circ in cyc.items():
        for ed, w in circ.items():
            y[ed] += w * cv[e] * vv[e]          # y_e = a_e b_e*; on the non-forest edge e: c_e v_e
    for e in S:
        if e in F:
            B[e[1]][e[0]] = y[e]                # a_f = 1
        else:
            B[e[1]][e[0]] = vv[e]
            assert y[e] == cv[e] * vv[e]
    polys = G.gt_polys(A, B, R)
    lin = polys[0:1] + polys[1:2] + polys[3:4] + polys[6:7] + polys[9:10]     # p_1 of x_[1..5]
    assert all(f == 0 for f in lin), "moment-map reduction failed"
    eqs = [f for f in polys if f != 0]
    fib = list(vv.values()) + [R(n) for n in bn]
    chart = sum(F_(rnd.randrange(1, q)) * x for x in fib) - 1
    if "--line" in a:
        # --line: restrict c to a random affine LINE c = c0 + s c1 of the quotient torus; the eliminant g(s) vanishes
        # exactly at the intersections with the projections of the components that are hypersurfaces in the quotient torus
        # (lower-dimensional projections miss a generic line).  Compare the squarefree part of g with the product of the
        # known full-support divisors of 23 (the nine 2-minors, det A, the extra cubic) restricted to the line: equal radical
        # <=> no further divisor (a further one would add roots; generic line).
        R1 = PolynomialRing(F_, vn + bn + ["s"], order="degrevlex")
        s_ = R1("s")
        sub = {}
        for n in cn:
            sub[R(n)] = F_(rnd.randrange(1, q)) + F_(rnd.randrange(1, q)) * s_
        for n in vn + bn:
            sub[R(n)] = R1(n)
        sub[R("z")] = R1(0)
        phi = R.hom([sub[x] for x in R.gens()], R1)
        # chart on the circulation part v only: removes the conormal of the coordinate subspace C^S itself (v = 0 there),
        # keeps every other component (a non-zero conormal vector of K inside C^S has v != 0)
        chart_v = sum(F_(rnd.randrange(1, q)) * x for x in vv.values()) - 1
        E1 = [f for f in (phi(f) for f in eqs + [chart_v]) if f != 0]
        El = R1.ideal(E1).elimination_ideal([R1(n) for n in vn + bn])
        S1 = PolynomialRing(F_, "s")
        gens = [S1(str(g)) for g in El.gens() if g != 0]
        from sage.all import gcd, matrix, prod
        g = gens[0]
        for h in gens[1:]:
            g = gcd(g, h)
        sqf = prod(f for f, e in g.factor())
        av = {}
        for e in G.EDGES:
            av[e] = S1(str(sub[R(cv[e])])) if e in cv else (S1(1) if e in S else S1(0))
        M = matrix(S1, 3, 3, [av[(r, c)] for r in range(3) for c in range(3)])
        known = []
        for rr in itertools.combinations(range(3), 2):
            for cc in itertools.combinations(range(3), 2):
                known.append(("minor %s %s" % (rr, cc), M.matrix_from_rows_and_columns(list(rr), list(cc)).det()))
        known.append(("det A", M.det()))
        for e in G.EDGES:
            M2 = M.__copy__()
            M2[e[0], e[1]] = 0
            known.append(("det A with %s = 0" % G.NAME[e], M2.det()))
        # the boundary of the quotient torus (the inversion of the c's is dropped on the line): c_e = 0 <-> {a_e = 0}
        for e in rest:
            known.append(("coordinate hyperplane %s = 0" % G.NAME[e], av[e]))
        # (on a line the restriction of an irreducible hypersurface is a product of points: only ROOT SETS are compared)
        sqf = prod(f for f, e in g.factor())
        # 23's components with generic support S whose projection to the quotient torus is a hypersurface
        # (dim K = |S| - 1), restricted to the line, plus the boundary c_e = 0 of the quotient torus
        import json
        D23 = json.load(open(os.path.join(HERE, "23_data", "gr36_all_456.json")))
        Sn = sorted(G.NAME[e] for e in S)
        Rb = PolynomialRing(F_, [G.NAME[e] for e in G.EDGES])
        ev = {Rb(G.NAME[e]): av[e] for e in G.EDGES}
        theirs = []
        for c in D23["comps"]:
            if sorted(c["support"]) == Sn and c["dimK"] == len(S) - 1:
                nonlin = [Rb(x) for x in c["K"] if Rb(x).degree() > 1]
                assert len(nonlin) == 1, c["K"]
                theirs.append(nonlin[0].subs(ev))
        # components with a strictly bigger generic support whose K meets C^S in a hypersurface of C^S also jump on S:
        # only the full-support divisors can (a full-support K of dim <= 7 meets C^S in dim <= 6); add their restrictions
        bigger = []
        if len(S) < 9:
            for c in D23["comps"]:
                if len(c["support"]) == 9 and c["dimK"] == 8:
                    h = [Rb(x) for x in c["K"]][0].subs(ev)
                    if h != 0 and S1(h).degree() > 0:
                        bigger.append(h)
        theirs = theirs + bigger
        bound = [av[e] for e in rest]
        rad = prod(f for f, e in prod(S1(h) for h in theirs + bound).factor())
        print("support %s, random line: eliminant degree %d, squarefree part degree %d; 23's components with this support and "
              "dim K = |S| - 1 (+ restrictions of full-support divisors): %d (+%d); radical of the eliminant = product of their restrictions "
              "and the %d boundary c_e: %s  [%.0fs]"
              % (Sn, g.degree(), sqf.degree(), len(theirs) - len(bigger), len(bigger), len(bound), sqf.monic() == rad.monic(),
                 time.time() - t0))
        return
    if "--plane" in a:
        # --plane: count the components whose projection to the quotient torus is a HYPERSURFACE (dim K = r_S + |S| - r_S
        # - 1): restrict c to a random affine 2-plane c = c0 + s c1 + u c2 (Bertini), eliminate the fibre coordinates,
        # factor the gcd of the eliminant (its codimension-one part): number of distinct irreducible factors
        R2 = PolynomialRing(F_, vn + bn + ["s", "u"], order="degrevlex")
        s_, u_ = R2("s"), R2("u")
        sub = {}
        for n in cn:
            sub[R(n)] = F_(rnd.randrange(1, q)) + F_(rnd.randrange(1, q)) * s_ + F_(rnd.randrange(1, q)) * u_
        for n in vn + bn:
            sub[R(n)] = R2(n)
        sub[R("z")] = R2(0)
        phi = R.hom([sub[x] for x in R.gens()], R2)
        E2 = [phi(f) for f in eqs + [chart]]
        E2 = [f for f in E2 if f != 0]
        I2 = R2.ideal(E2)
        El = I2.elimination_ideal([R2(n) for n in vn + bn])
        S2 = PolynomialRing(F_, ["s", "u"])
        gens = [S2(str(g)) for g in El.gens() if g != 0]
        from sage.all import gcd
        g = gens[0]
        for h in gens[1:]:
            g = gcd(g, h)
        fac = [(f, e) for f, e in g.factor() if f.degree() > 0]
        print("support %s: plane section of the hypersurface part of the projection: %d distinct irreducible factors, "
              "degrees %s  [%.0fs]" % ([G.NAME[e] for e in S], len(fac), sorted(f.degree() for f, e in fac), time.time() - t0))
        # identify: the 2 x 2 minors, det A and the extra cubics det(A with one entry 0) restricted to the plane
        Rs = PolynomialRing(F_, ["s", "u"])
        av = {}
        for e in G.EDGES:
            if e in cv:
                av[e] = Rs(str(sub[R(cv[e])]))
            elif e in S:
                av[e] = Rs(1)
            else:
                av[e] = Rs(0)
        from sage.all import matrix
        M = matrix(Rs, 3, 3, [av[(r, c)] for r in range(3) for c in range(3)])
        cands = {}
        for rr in itertools.combinations(range(3), 2):
            for cc in itertools.combinations(range(3), 2):
                cands["minor rows %s cols %s" % (rr, cc)] = M.matrix_from_rows_and_columns(list(rr), list(cc)).det()
        cands["det A"] = M.det()
        for e in G.EDGES:
            M2 = M.__copy__()
            M2[e[0], e[1]] = 0
            cands["det A with %s = 0" % G.NAME[e]] = M2.det()
        for e in rest:              # boundary of the quotient torus (inversion dropped on the plane): c_e = 0 <-> {a_e = 0}
            cands["coordinate hyperplane %s = 0" % G.NAME[e]] = av[e]
        found = []
        for f, ex in fac:
            hit = [nm for nm, h in cands.items() if h != 0 and (h % Rs(str(f))) == 0 and h.degree() == f.degree()]
            found.append(hit[0] if hit else "UNKNOWN factor of degree %d" % f.degree())
        print("  factors identified: %s" % found)
        return
    z = R("z")
    pc = R(1)
    for x in cv.values():
        pc *= x
    I = R.ideal(eqs + [chart, z * pc - 1])
    d = I.dimension()
    target = 9 - rS - 1
    print("support %s (|S| = %d, rank %d): ring %d variables, %d GT equations; dim of the ideal %d (target %d)  [%.0fs]" % (
        [G.NAME[e] for e in S], len(S), rS, R.ngens(), len(eqs), d, target, time.time() - t0))
    sys.stdout.flush()
    P = minAssChar(I) if "--char-sets" in a else minAssGTZ(I)
    P = [R.ideal(p) for p in P]
    print("minimal primes: %d; dimensions %s  [%.0fs]" % (len(P), sorted(p.dimension() for p in P), time.time() - t0))
    from collections import Counter
    bydim = Counter()
    for p in P:
        if p.dimension() != target:
            print("   prime of dimension %d != target" % p.dimension())
            continue
        E = p.elimination_ideal(fib + [z])
        dproj = E.dimension() - 1          # z eliminated; E lives in the c's (and z gone): dimension in c-space
        # E is an ideal of R; its dimension counts the free variables v, b, z as well -> subtract them
        dproj = E.dimension() - len(fib) - 1
        bydim[rS + dproj] += 1
    print("components of Lambda with generic support S (zero section excluded): %d; by dim K %s  [%.0fs]" % (
        sum(bydim.values()), [bydim.get(k, 0) for k in range(10)], time.time() - t0))


if __name__ == "__main__":
    main()
