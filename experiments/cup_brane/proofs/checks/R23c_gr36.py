"""
R23c (referee of 23 round 3, section 14.4) -- independent recount of parts of the chart of Lambda subset T^*Gr(3,6) at the
fixed point 456, by a method different from 23_gtstrat2.py: no primary decomposition of Lambda at all.

Chart (own code): V = column span of [A; I] (A = (a_rc), rows r <-> e_1..e_3, columns c <-> e_4..e_6),
x = [A; I] B [I, -A]; Liouville pairing tr(B dA), so b_cr is dual to a_rc.  Lambda = {x_[m] nilpotent, m = 1..5};
since rank x <= 3, x_[m] nilpotent <=> p_k(x_[m]) = tr(x_[m]^k) = 0 for k = 1..min(m,3) (Newton, char 0).

Every component of Lambda is T-stable; if Lambda is conic Lagrangian (the model's standing assumption; dim Lambda <= 9 was
computed by 23) the components are exactly the conormals T^*_K with K irreducible, T-stable, through 0, and T^*_K subset
Lambda.  Let S = generic support of K (a set of edges of the bipartite graph K_{3,3}: a_rc <-> edge (r, c)); the
characters eps_r - eps_{c+3} have rank r_S = #vertices - #components; K cap (C^*)^S is a T-stable subvariety, i.e. the
preimage of a subvariety Y of the quotient torus (C^*)^S / T of dimension |S| - r_S, and dim K = r_S + dim Y.
  * Y = everything: K = C^S, a coordinate subspace.  These are exactly the K smooth at 0 (a T-stable cone smooth at its
    vertex is a T-stable linear subspace; the 9 characters are distinct).  TEST 1: for all 512 S, is the conormal
    {A supported on S, b_cr = 0 for (r, c) in S} contained in Lambda?
  * Y = a point: K = closure of one T-orbit (toric).  The conormal fibre at a point a of the orbit is
    {b_{e*} free for e not in S} + {b_{e*} = y_e / a_e : y in the cycle space of the graph S} (dual of the orbit tangent).
    TEST 2: for all S with r_S < |S|, normalise a_F = 1 on a spanning forest F (the incidence matrix is totally unimodular,
    so the slice is the quotient), and solve for the remaining a_e in C^* the condition "fibre subset Lambda" -- a
    zero-dimensional system whose points are the toric components with generic support S.
  * For dim K <= 4 there is no other case (r_S < dim K < |S| needs |S| >= r_S + 2 >= dim K + 1 with r_S <= 3, impossible
    for subgraphs of K_{3,3}; checked by enumeration below), so TESTS 1 + 2 give ALL components with dim K <= 4.

    sage -python R23c_gr36.py [--compare 23_data/gr36_all_456.json] [--toric-max-size M]
"""
import sys
import json
import itertools
import time
from collections import Counter, defaultdict
from sage.all import QQ, PolynomialRing, matrix, Ideal

EDGES = [(r, c) for r in range(3) for c in range(3)]      # a_rc
NAME = {e: "a%d_%d" % (e[0], e[1]) for e in EDGES}        # same naming as 23_gt.py (row j of A, column i)


def rank_of(S):
    verts = set()
    comp = {}

    def find(x):
        while comp[x] != x:
            x = comp[x]
        return x
    for (r, c) in S:
        for v in (("r", r), ("c", c)):
            if v not in comp:
                comp[v] = v
            verts.add(v)
    forest = []
    for (r, c) in S:
        x, y = find(("r", r)), find(("c", c))
        if x != y:
            comp[x] = y
            forest.append((r, c))
    return len(forest), forest


def cycle_basis(S, forest):
    """basis of {y in Q^S : sum_{e incident to v} y_e = 0 for every vertex v} (circulations, rows -> columns, signs by side)"""
    S = list(S)
    idx = {e: i for i, e in enumerate(S)}
    verts = sorted(set([("r", r) for (r, c) in S] + [("c", c) for (r, c) in S]))
    M = matrix(QQ, len(verts), len(S))
    for j, (r, c) in enumerate(S):
        M[verts.index(("r", r)), j] = 1
        M[verts.index(("c", c)), j] = 1
    return [list(v) for v in M.right_kernel().basis()]


def gt_polys(A, B, R):
    """p_k of the leading m x m blocks of x = [A; I] B [I, -A], k <= min(m, 3)"""
    U = matrix(R, 6, 3)
    Psi = matrix(R, 3, 6)
    for r in range(3):
        for c in range(3):
            U[r, c] = A[r][c]
            Psi[r, 3 + c] = -A[r][c]
        U[3 + r, r] = 1
        Psi[r, r] = 1
    Bm = matrix(R, 3, 3, [B[c][r] for c in range(3) for r in range(3)])
    X = U * Bm * Psi
    out = []
    for m in range(1, 6):
        Y = X.matrix_from_rows_and_columns(list(range(m)), list(range(m)))
        P = Y
        for k in range(1, min(m, 3) + 1):
            if k > 1:
                P = P * Y
            out.append(P.trace())
    return out


def test_coordinate(S):
    """is the conormal of C^S contained in Lambda?"""
    free_a = [NAME[e] for e in S]
    free_b = ["b%d_%d" % (c, r) for (r, c) in EDGES if (r, c) not in S]
    names = free_a + free_b if free_a + free_b else ["dummy"]
    R = PolynomialRing(QQ, names)
    A = [[R(names[free_a.index(NAME[(r, c)])]) if (r, c) in S else R(0) for c in range(3)] for r in range(3)]
    B = [[R(0)] * 3 for _ in range(3)]       # B[c][r] = b_cr, dual to a_rc
    for (r, c) in EDGES:
        if (r, c) not in S:
            B[c][r] = R("b%d_%d" % (c, r))
    return all(f == 0 for f in gt_polys(A, B, R))


def test_toric(S):
    """number of T-orbits O with generic support S and T^*_{closure O} subset Lambda; None if not zero-dimensional"""
    S = list(S)
    rS, F = rank_of(S)
    rest = [e for e in S if e not in F]
    cyc = cycle_basis(S, F)
    assert len(cyc) == len(S) - rS
    cn = ["c%d_%d" % e for e in rest]
    sn = ["s%d" % k for k in range(len(cyc))]
    bn = ["b%d_%d" % (c, r) for (r, c) in EDGES if (r, c) not in S]
    R = PolynomialRing(QQ, cn + sn + bn)
    cv = {e: R(n) for e, n in zip(rest, cn)}
    a = {e: (cv[e] if e in cv else R(1)) for e in S}
    prodc = R(1)
    for e in rest:
        prodc *= cv[e]
    A = [[a[(r, c)] if (r, c) in S else R(0) for c in range(3)] for r in range(3)]
    B = [[R(0)] * 3 for _ in range(3)]
    for (r, c) in EDGES:
        if (r, c) not in S:
            B[c][r] = R("b%d_%d" % (c, r))
    for j, e in enumerate(S):
        # b_{e*} = y_e / a_e, scaled by prodc (a common non-zero factor of the whole cycle-space part)
        y = sum(R(sn[k]) * QQ(cyc[k][j]) for k in range(len(cyc)))
        B[e[1]][e[0]] = y * (prodc // a[e]) if e in cv else y * prodc
    polys = gt_polys(A, B, R)
    # coefficients with respect to the fibre parameters s, b -> polynomials in the c's
    Rc = PolynomialRing(QQ, cn + ["zinv"]) if cn else None
    conds = []
    fib = [R(n) for n in sn + bn]
    for f in polys:
        if f == 0:
            continue
        d = defaultdict(lambda: Rc(0)) if Rc else defaultdict(int)
        for mono, coef in f.dict().items():
            key = tuple(mono[len(cn):])
            cm = coef
            if Rc:
                t = Rc(coef)
                for i in range(len(cn)):
                    t *= Rc.gen(i) ** mono[i]
                d[key] += t
            else:
                d[key] += coef
        conds += [v for v in d.values() if v != 0]
    if not cn:
        return (0 if conds else 1), rS
    zc = Rc.gen(len(cn))
    pc = Rc(1)
    for i in range(len(cn)):
        pc *= Rc.gen(i)
    I = Rc.ideal(conds + [zc * pc - 1])
    if I.is_one():
        return 0, rS
    if I.dimension() != 0:
        return None, rS
    return I.radical().vector_space_dimension(), rS


def bridgeless(S):
    """every edge lies on a cycle (the orbit closure in C^S has no free coordinate)"""
    rS = rank_of(S)[0]
    return all(rank_of([f for f in S if f != e])[0] == rS for e in S)


def test_product(S0, Fr):
    """TEST 3: K = C^Fr x (closure of one T-orbit with generic support S0, S0 bridgeless); number of such orbits with
    T^*_K subset Lambda (a_Fr symbolic, a_S0 normalised on a spanning forest, the rest unknown in C^*)"""
    S0 = list(S0)
    rS, F = rank_of(S0)
    rest = [e for e in S0 if e not in F]
    cyc = cycle_basis(S0, F)
    cn = ["c%d_%d" % e for e in rest]
    fn = [NAME[e] for e in Fr]
    sn = ["s%d" % k for k in range(len(cyc))]
    bn = ["b%d_%d" % (c, r) for (r, c) in EDGES if (r, c) not in S0 and (r, c) not in Fr]
    R = PolynomialRing(QQ, cn + fn + sn + bn)
    cv = {e: R(n) for e, n in zip(rest, cn)}
    a = {e: (cv[e] if e in cv else R(1)) for e in S0}
    for e in Fr:
        a[e] = R(NAME[e])
    prodc = R(1)
    for e in rest:
        prodc *= cv[e]
    A = [[a[(r, c)] if (r, c) in a else R(0) for c in range(3)] for r in range(3)]
    B = [[R(0)] * 3 for _ in range(3)]
    for (r, c) in EDGES:
        if (r, c) not in S0 and (r, c) not in Fr:
            B[c][r] = R("b%d_%d" % (c, r))
    for j, e in enumerate(S0):
        y = sum(R(sn[k]) * QQ(cyc[k][j]) for k in range(len(cyc)))
        B[e[1]][e[0]] = y * (prodc // a[e]) if e in cv else y * prodc
    polys = gt_polys(A, B, R)
    Rc = PolynomialRing(QQ, cn + ["zinv"])
    conds = []
    for f in polys:
        if f == 0:
            continue
        d = defaultdict(lambda: Rc(0))
        for mono, coef in f.dict().items():
            t = Rc(coef)
            for i in range(len(cn)):
                t *= Rc.gen(i) ** mono[i]
            d[tuple(mono[len(cn):])] += t
        conds += [v for v in d.values() if v != 0]
    zc = Rc.gen(len(cn))
    pc = Rc(1)
    for i in range(len(cn)):
        pc *= Rc.gen(i)
    I = Rc.ideal(conds + [zc * pc - 1])
    if I.is_one():
        return 0
    if I.dimension() != 0:
        return None
    return I.radical().vector_space_dimension()


def main():
    a = sys.argv[1:]
    t0 = time.time()
    if "--products" in a:
        # TEST 3: all components whose K is (coordinate space) x (T-orbit closure without free coordinates)
        subsets = [S for k in range(10) for S in itertools.combinations(EDGES, k)]
        cnt = Counter()
        lst = []
        nz = 0
        for S0 in subsets:
            if rank_of(S0)[0] == len(S0) or not bridgeless(S0):
                continue
            comp = [e for e in EDGES if e not in S0]
            for k in range(len(comp) + 1):
                for Fr in itertools.combinations(comp, k):
                    n = test_product(S0, Fr)
                    if n is None:
                        nz += 1
                        continue
                    if n:
                        d = rank_of(S0)[0] + len(Fr)
                        cnt[d] += n
                        lst.append((tuple(sorted(NAME[e] for e in list(S0) + list(Fr))), d, n))
        print("TEST 3 (coordinate space x T-orbit closure, conormal in Lambda): %d; by dim K %s; positive-dimensional "
              "solution sets %d  [%.0fs]" % (sum(cnt.values()), [cnt.get(d, 0) for d in range(10)], nz, time.time() - t0))
        if "--compare" in a:
            D = json.load(open(a[a.index("--compare") + 1]))
            th = Counter((tuple(sorted(c["support"])), c["dimK"]) for c in D["comps"] if not c["smooth"] and
                         all(s.count("+") + s.count("-") == 1 for s in c["K"] if "*" in s))
            mt = Counter()
            for sup, d, n in lst:
                mt[(sup, d)] += n
            print("  vs 23's binomial (non-linear) components: same multiset of (support, dim): %s (mine %d, theirs %d)" % (
                mt == th, sum(mt.values()), sum(th.values())))
            if mt != th:
                print("   only mine: %s" % list((mt - th).items())[:10])
                print("   only theirs: %s" % list((th - mt).items())[:10])
        return
    subsets = [S for k in range(10) for S in itertools.combinations(EDGES, k)]
    # enumeration check: no S with r_S < d < |S| for d <= 4
    bad = [(S, rank_of(S)[0]) for S in subsets if any(rank_of(S)[0] < d < len(S) for d in range(5))]
    print("supports with a non-toric, non-coordinate possibility in dim <= 4: %d" % len(bad))
    # TEST 1
    coord = [S for S in subsets if test_coordinate(S)]
    bydim = Counter(len(S) for S in coord)
    print("TEST 1 (coordinate subspaces whose conormal lies in Lambda): %d; by dim K %s  [%.0fs]" % (
        len(coord), [bydim.get(d, 0) for d in range(10)], time.time() - t0))
    sys.stdout.flush()
    # TEST 2
    tmax = int(a[a.index("--toric-max-size") + 1]) if "--toric-max-size" in a else 9
    tor = Counter()
    tor_list = []
    nonzero_dim = []
    for S in subsets:
        rS, _ = rank_of(S)
        if rS == len(S) or len(S) > tmax:
            continue
        n, _ = test_toric(S)
        if n is None:
            nonzero_dim.append(S)
            continue
        if n:
            tor[rS] += n
            tor_list.append((S, rS, n))
    print("TEST 2 (toric orbit closures, conormal in Lambda; supports up to size %d): %d; by dim K %s; "
          "positive-dimensional solution sets: %d  [%.0fs]" % (tmax, sum(tor.values()),
                                                              [tor.get(d, 0) for d in range(10)], len(nonzero_dim),
                                                              time.time() - t0))
    for S, rS, n in tor_list:
        print("   toric: support %s (|S| = %d, dim %d): %d orbit(s)" % ([NAME[e] for e in S], len(S), rS, n))
    low = [bydim.get(d, 0) + tor.get(d, 0) for d in range(5)]
    print("ALL components with dim K <= 4 (TEST 1 + TEST 2): %s" % low)
    if "--compare" in a:
        D = json.load(open(a[a.index("--compare") + 1]))
        cs = D["comps"]
        lin = Counter(len(c["support"]) for c in cs if c["smooth"])
        print("23's data: smooth components by dim %s; all by dim %s" % (
            [lin.get(d, 0) for d in range(10)], [sum(1 for c in cs if c["dimK"] == d) for d in range(10)]))
        mine = set(tuple(sorted(NAME[e] for e in S)) for S in coord)
        theirs = set(tuple(sorted(c["support"])) for c in cs if c["smooth"])
        print("  smooth: same supports: %s (mine %d, theirs %d)" % (mine == theirs, len(mine), len(theirs)))
        # toric: compare (support, dim) multisets with 23's non-smooth components of dim = rank of support
        th = Counter((tuple(sorted(c["support"])), c["dimK"]) for c in cs if not c["smooth"] and
                     rank_of([(int(s[1]), int(s[3])) for s in c["support"]])[0] == c["dimK"])
        mt = Counter()
        for S, rS, n in tor_list:
            mt[(tuple(sorted(NAME[e] for e in S)), rS)] += n
        print("  toric (dim K = rank of the generic support): same multiset: %s (mine %d, theirs %d)" % (
            mt == th, sum(mt.values()), sum(th.values())))
        if mt != th:
            print("   only mine: %s" % (mt - th))
            print("   only theirs: %s" % (th - mt))
        print("  23's components with dim K <= 4: %s" % [sum(1 for c in cs if c["dimK"] == d) for d in range(5)])
    print("total %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
