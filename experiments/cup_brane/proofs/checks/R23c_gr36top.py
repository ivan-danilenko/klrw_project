"""
R23c (referee of 23 round 3, section 14.4) -- independent count of the components of Lambda cap T^*U (Gr(3,6), chart at
456) with dim K = 8 (divisors), without any primary decomposition of Lambda.

If Lambda is conic Lagrangian, the components with dim K = 8 are the conormals of the divisors K whose conormal lies in
Lambda, and these divisors are the codimension-one components of the jump locus J = closure of pi(Lambda minus the zero
section) (components with dim K <= 7 project to codimension >= 2).  Restrict A to a random affine 2-plane
A = A0 + s A1 + u A2 (Bertini: a generic plane section of an irreducible hypersurface is an irreducible curve, distinct
divisors give distinct curves), cut B = 0 away by one random affine equation (the conormal fibre over a generic point of a
divisor is a line through 0, met by a generic affine hyperplane), eliminate B, and factor the codimension-one part of the
elimination ideal in GF(q)[s, u]: the number of distinct irreducible factors = number of divisorial components.  Their
degrees are compared with 23's 20 divisors (9 coordinate hyperplanes, 9 Pluecker quadrics, det A, and the extra cubic).

    sage -python R23c_gr36top.py [--q Q] [--seed S]
"""
import sys
import os
import time
import random
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R23c_gr36 as G  # noqa: E402
from sage.all import GF, PolynomialRing, matrix, gcd  # noqa: E402


def main():
    a = sys.argv[1:]
    q = int(a[a.index("--q") + 1]) if "--q" in a else 1000003
    seed = int(a[a.index("--seed") + 1]) if "--seed" in a else 1
    rnd = random.Random(seed)
    F = GF(q)
    bn = ["b%d_%d" % (c, r) for r in range(3) for c in range(3)]
    R = PolynomialRing(F, bn + ["s", "u"], order="degrevlex")
    s, u = R("s"), R("u")
    A = [[F(rnd.randrange(q)) + F(rnd.randrange(q)) * s + F(rnd.randrange(q)) * u for c in range(3)] for r in range(3)]
    B = [[R("b%d_%d" % (c, r)) for r in range(3)] for c in range(3)]
    eqs = [f for f in G.gt_polys(A, B, R) if f != 0]
    eqs.append(sum(F(rnd.randrange(q)) * R(b) for b in bn) - 1)
    t0 = time.time()
    I = R.ideal(eqs)
    E = I.elimination_ideal([R(b) for b in bn])
    print("elimination done [%.0fs]; %d generators" % (time.time() - t0, len(E.gens())))
    S2 = PolynomialRing(F, ["s", "u"])
    gens = [S2(str(g)) for g in E.gens() if g != 0]
    g = gens[0]
    for h in gens[1:]:
        g = gcd(g, h)
    fac = [(f, e) for f, e in g.factor()]
    degs = sorted(f.degree() for f, e in fac)
    print("codimension-one part: gcd of the generators has %d distinct irreducible factors, degrees %s (total %d)" % (
        len(fac), degs, sum(degs)))
    # 23's 20 divisors restricted to the same plane: degrees
    Rs = PolynomialRing(F, ["s", "u"])
    Am = matrix(Rs, 3, 3, [Rs(str(A[r][c])) for r in range(3) for c in range(3)])
    print("expected from 23's list: 9 x degree 1 (a_rc), 9 x degree 2 (2-minors), det (3), extra divisor (3): "
          "%s" % sorted([1] * 9 + [2] * 9 + [3, 3]))
    print("total %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
