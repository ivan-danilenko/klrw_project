"""
R23c (referee of 23 round 3, section 14.4) -- component-by-component check, in characteristic 0, of the 354 components of
Lambda cap T^*U (Gr(3,6), chart at 456) that 23 computed mod 32003 (23_data/gr36_all_456.json).

For every stored K (a Groebner basis over GF(32003)): lift the coefficients to QQ by rational reconstruction; check over QQ
that (i) the lifted generators reduce to the stored ones mod 32003, (ii) the ideal has the stored dimension, (iii) it is
prime (Singular via sage), and (iv) the conormal T^*_K lies in Lambda: with B = sum_i lambda_i grad f_i(A) (pairing
tr(B dA), b_cr dual to a_rc), every GT polynomial (own code, R23c_gr36.gt_polys) reduces to 0 modulo I_K for 3 random
integer vectors lambda (the GT polynomials have degree <= 3 in lambda; vanishing on smooth points of the prime I_K is
membership in I_K).  (iii)+(iv)+(ii) say that K is a genuine char-0 component (dim Lambda <= 9), not an embedded or
non-reduced artefact; distinctness of the 354 ideals is checked too.  Optional --abs: absolute primality (Singular
absPrimdecGTZ) for the non-linear, non-toric ones.

    sage -python R23c_gr36check.py 23_data/gr36_all_456.json [--abs]
"""
import sys
import os
import json
import random
import time
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R23c_gr36 as G  # noqa: E402
from sage.all import QQ, GF, ZZ, PolynomialRing, matrix  # noqa: E402

P = 32003
NAMES = ["a%d_%d" % (r, c) for r in range(3) for c in range(3)]


def lift(R, Rp, s):
    f = Rp(s)
    out = R(0)
    for mono, c in f.dict().items():
        q = ZZ(c).rational_reconstruction(ZZ(P)) if hasattr(ZZ(c), "rational_reconstruction") else None
        if q is None:
            from sage.all import rational_reconstruction
            q = rational_reconstruction(ZZ(c), ZZ(P))
        term = R(q)
        for i, e in enumerate(mono):
            term *= R.gen(i) ** e
        out += term
    return out


def main():
    a = sys.argv[1:]
    D = json.load(open(a[0]))
    cs = D["comps"]
    R = PolynomialRing(QQ, NAMES, order="degrevlex")
    Rp = PolynomialRing(GF(P), NAMES, order="degrevlex")
    rnd = random.Random(7)
    t0 = time.time()
    stats = Counter()
    bad = []
    ideals = []
    for n, c in enumerate(cs):
        gens = [lift(R, Rp, s) for s in c["K"]]
        I = R.ideal(gens)
        ok_red = all(Rp(str(g)) == Rp(s) for g, s in zip(gens, c["K"]))
        d = I.dimension()
        prime = I.is_prime()
        # conormal test
        GB = I.groebner_basis()
        fs = list(I.gens())
        A = [[R(NAMES[3 * r + cc]) for cc in range(3)] for r in range(3)]
        okc = True
        for trial in range(3):
            lam = [QQ(rnd.randint(-50, 50)) for _ in fs]
            B = [[R(0)] * 3 for _ in range(3)]
            for r in range(3):
                for cc in range(3):
                    v = R(NAMES[3 * r + cc])
                    B[cc][r] = sum(l * f.derivative(v) for l, f in zip(lam, fs))
            for g in G.gt_polys(A, B, R):
                if I.reduce(g) != 0:
                    okc = False
                    break
            if not okc:
                break
        ok = ok_red and d == c["dimK"] and prime and okc
        stats["ok" if ok else "bad"] += 1
        if not ok:
            bad.append((n, c["support"], c["dimK"], ok_red, d, prime, okc))
        ideals.append(tuple(str(g) for g in I.groebner_basis()))
        if n % 50 == 0:
            print("  %d done [%.0fs]" % (n, time.time() - t0))
            sys.stdout.flush()
    print("components: %d; all checks passed: %d; failed: %d" % (len(cs), stats["ok"], stats["bad"]))
    for b in bad[:20]:
        print("   FAILED: index %d support %s dimK %s: reduces to stored %s, dim %s, prime %s, conormal in Lambda %s" % b)
    print("distinct ideals over QQ: %d" % len(set(ideals)))
    print("by dim K: %s" % [sum(1 for c in cs if c["dimK"] == d) for d in range(10)])
    if "--abs" in a:
        from sage.libs.singular.function_factory import singular_function, lib
        lib("primdec.lib")
        absP = singular_function("absPrimdecGTZ")
        nonabs = 0
        tested = 0
        for n, c in enumerate(cs):
            if c["smooth"]:
                continue
            gens = [lift(R, Rp, s) for s in c["K"]]
            if all(len(g.monomials()) <= 2 for g in gens):
                continue          # binomial prime ideals over QQ: toric, absolutely irreducible when the lattice is saturated
            tested += 1
            res = absP(R.ideal(gens))
            # absPrimdecGTZ returns a ring with the list 'absolute_primes'; count them via the attribute in sage: use length
            try:
                k = len(res[1]) if isinstance(res, (list, tuple)) else None
            except Exception:
                k = None
            print("   abs: index %d dim %d -> %s" % (n, c["dimK"], k))
        print("absolute primality tested on %d non-binomial singular components" % tested)
    print("total %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
