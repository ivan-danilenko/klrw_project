"""
R41 -- test of the memo added to R41_eng.Eng.pb at 03:05: for the first K blocks of a sample, every 2-path is pulled
back at a few of my points twice, with the memo off (the first version's code path) and on; the two exact point
distributions must be identical.  Also the idempotents G_T of the complement types met, at the same points.

    python3 R41_memotest.py CASE SAMPLEFILE K [--seed S]
"""
import os
import sys
import random
from fractions import Fraction
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R41_eng as E  # noqa: E402


def main():
    a = sys.argv[1:]
    case, sp, K = a[0], a[1], int(a[2])
    seed = int(a[a.index("--seed") + 1]) if "--seed" in a else 4141044
    rng = random.Random(seed)
    samp = E.jload(sp)
    C0 = E.Case(case)                 # memo off
    C1 = E.Case(case)                 # memo on
    C1.eng.cache_max = 20000
    cc = E.colours(C0.st[0])
    VS = E.value_sets(cc, 3, rng)
    st = Counter()
    for (T, V) in [tuple(b) for b in samp["blocks"]][:K]:
        kind = samp["kind"]["%d,%d" % (T, V)]
        Us = sorted(U for U in C0.out[T] if V in C0.out[U])
        xV = C0.st[V]
        zs = [E.point(xV, vs, {c: rng.sample(range(n), n) for c, n in cc.items()}) for vs in VS for _ in range(2)]
        for U in Us:
            P0 = E.prod(C0.Z(T, U), C0.Z(U, V))
            P1 = E.prod(C1.Z(T, U), C1.Z(U, V))
            for z in zs:
                d0 = C0.eng.pb(P0, {z: Fraction(1)})
                d1 = C1.eng.pb(P1, {z: Fraction(1)})
                st["%s: 2-path pull-backs compared" % kind] += 1
                st["%s: identical" % kind] += int(d0 == d1)
                # twice with the memo (the second time from the memo)
                st["%s: identical on a second memo call" % kind] += int(C1.eng.pb(P1, {z: Fraction(1)}) == d0)
        for X in {T, V}:
            if not C0.whole[X]:
                xs = C0.st[X]
                for vs in VS:
                    z = E.point(xs, vs, {c: rng.sample(range(n), n) for c, n in cc.items()})
                    st["G_T pull-backs compared"] += 1
                    st["G_T identical"] += int(C0.eng.pb(C0.G(X), {z: Fraction(1)}) == C1.eng.pb(C1.G(X), {z: Fraction(1)}))
    E.log("memo hits %d, misses %d" % (C1.eng.nhit, C1.eng.nmiss))
    E.log("RESULT memo test (first %d blocks of %s):" % (K, sp))
    for k, v in sorted(st.items()):
        E.log("   %7d  %s" % (v, k))


if __name__ == "__main__":
    main()
