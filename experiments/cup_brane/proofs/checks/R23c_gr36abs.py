"""
R23c (referee of 23 round 3, section 14.4) -- absolute irreducibility of the non-linear, non-binomial components K of the
Gr(3,6) chart at 456 (23_data/gr36_all_456.json), over QQ-bar: Singular absPrimdecGTZ (primdec.lib) through sage's
pexpect interface; the number of absolute minimal primes (sum over the Galois orbits of the number of conjugates; checked: x2+y2 gives 2) must be 1 for every K.  Binomial K (toric) are skipped: they are
orbit closures (R23c_gr36.py TEST 2), hence irreducible over QQ-bar; --all tests them too.

    sage -python R23c_gr36abs.py 23_data/gr36_all_456.json [--all]
"""
import sys
import json
import time
from collections import Counter
from sage.all import singular

P = 32003


def main():
    D = json.load(open(sys.argv[1]))
    singular.lib("primdec.lib")
    names = ",".join("a%d_%d" % (r, c) for r in range(3) for c in range(3))
    t0 = time.time()
    res = Counter()
    tested = 0
    for n, c in enumerate(D["comps"]):
        if c["smooth"]:
            continue
        K = c["K"]
        if "--all" not in sys.argv and all(s.count("+") + s.count("-") <= 1 for s in K):
            continue
        tested += 1
        singular.eval("ring r%d = 0,(%s),dp;" % (n, names))
        # stored coefficients are +-1 (checked in R23c_gr36check.py), so the strings are valid over QQ
        singular.eval("ideal I = %s;" % ",".join(K))
        singular.eval("def S = absPrimdecGTZ(I);")
        singular.eval("setring S;")
        # absolute_primes[i] = [prime over an extension, number of its Galois conjugates]; total = sum of the latter
        k = sum(int(singular.eval("absolute_primes[%d][2];" % (i + 1)))
                for i in range(int(singular.eval("size(absolute_primes);"))))
        res[k] += 1
        if k != 1:
            print("   index %d dim %d: %d absolute primes" % (n, c["dimK"], k))
        singular.eval("kill S; kill r%d;" % n)
    print("singular components tested (%s): %d; number of absolute minimal primes: %s [%.0fs]" % (
        "all" if "--all" in sys.argv else "non-binomial", tested, dict(res), time.time() - t0))


if __name__ == "__main__":
    main()
