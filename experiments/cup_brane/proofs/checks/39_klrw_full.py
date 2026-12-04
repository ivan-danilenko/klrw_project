"""
39 -- the EXACT check of the relations in klrw (ground truth; exact over Q, parameters set to 1 after the product), for
every block (T, V) with T in a range: all 2-path products Z_TU Z_UV of the explicit elements (whole arrows: push-pull;
complement ends: the formula idempotents of 35 Thm 35.2 with the recorded cosets and scalars, Rule SHORT's coset; all
built in klrw one generator at a time, 39_klrw.K), and
  * every relation of 39_data/rel_CASE.json.gz holds exactly in A;
  * rank over Q of the products = #paths - dim R (R is the whole relation space of the explicit 2-paths).
With 39_verify.py's exact membership of every d^2 coefficient vector in R (its check (d2)(i)) this gives d^2 = 0 EXACTLY
at every component (the argument of 36_klrw_full.py's docstring / R36 §1.3): d^2(x)_z = sum_T1 v(T1) Z_T0T1 Z_T1T2 with v
in R(T0, T2), and every relation of R holds in A.  Depends on the correctness of klrw's products.
Negative control (--ctl-flip): the coefficient of the second 2-path of the first relation with >= 2 terms flipped, in
memory: must fail at exactly that row.

    sage -python 39_klrw_full.py CASE --types a:b [--sample-types K --seed S] [--ctl-flip]
"""
import os
import sys
import time
import importlib
from fractions import Fraction
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
X = importlib.import_module("39_lib")
R_ = importlib.import_module("39_rel")
KL = importlib.import_module("39_klrw")
from sage.all import QQ, matrix  # noqa: E402


def main():
    a = sys.argv[1:]
    case = a[0]
    lo, hi = (int(x) for x in a[a.index("--types") + 1].split(":"))
    ctl = "--ctl-flip" in a
    C = X.Case(case, Q=1)
    hi = min(hi, C.n)
    arr = R_.load_arrow_table(case)
    idem = {r["T"]: r for r in X.jload(os.path.join(X.DATA, "idem_%s.json.gz" % case))["rows"]} if C.n > C.nW else {}
    relf = X.jload(os.path.join(X.DATA, "rel_%s.json.gz" % case))
    Kx = KL.K(C, idem)
    X.log("%s klrw full check: types %d..%d%s" % (case, lo, hi, " CONTROL" if ctl else ""))
    st = Counter()
    zc = R_.LRU(4000)
    t0 = time.time()
    flipped = False

    def Z(T, U):
        z = zc.get2((T, U))
        if z is None:
            z = Kx.Z(T, U, arr[(T, U)][0])
            zc.put((T, U), z)
        return z
    tlist = list(range(lo, hi))
    if "--sample-types" in a:
        import random
        K = int(a[a.index("--sample-types") + 1])
        sd = int(a[a.index("--seed") + 1]) if "--seed" in a else 39
        tlist = sorted(random.Random(sd).sample(tlist, min(K, len(tlist))))
        X.log("random sample of %d first types of %d..%d (seed %d): %s" % (len(tlist), lo, hi, sd, tlist))
    for nT_, T in enumerate(tlist):
        mids = defaultdict(list)
        for U in C.out[T]:
            for V in C.out[U]:
                mids[V].append(U)
        for V in sorted(mids):
            Us = sorted(mids[V])
            key = "%d,%d" % (T, V)
            assert relf["mids"][key] == Us
            prods = {U: Kx.at_one(Kx.L.mul(Z(T, U), Z(U, V))) for U in Us}
            st["products"] += len(Us)
            rows = relf["rel"][key]
            for ir, row in enumerate(rows):
                acc = defaultdict(lambda: QQ(0))
                for j, (U, c) in enumerate(row):
                    cc = QQ(Fraction(c))
                    if ctl and not flipped and len(row) >= 2 and j == 1:
                        cc = -cc
                        flipped = True
                        X.log("CONTROL: block %s relation %d: coefficient of the 2-path through %d flipped" % (key, ir, U))
                    for k, v in prods[U].items():
                        acc[k] += cc * v
                st["relation holds exactly (klrw): %s" % (not any(acc.values()))] += 1
            keys = sorted(set(k for p in prods.values() for k in p), key=str)
            ki = {k: i for i, k in enumerate(keys)}
            M = matrix(QQ, len(Us), len(keys), {(i, ki[k]): c for i, U in enumerate(Us) for k, c in prods[U].items()},
                       sparse=True)
            st["rank of the products = #paths - dim R (exact): %s" % (M.rank() == len(Us) - len(rows))] += 1
            st["blocks"] += 1
            kind = "C" if not all(C.whole[x] for x in [T, V] + Us) else "W"
            st["blocks involving a complement type" if kind == "C" else "blocks of whole types"] += 1
        if Kx.L.nprod > 20000:
            Kx.L.pc.clear()
            Kx.L.clear_klrw()
            Kx.L.nprod = 0
        if (nT_ + 1) % 2 == 0 or nT_ + 1 == len(tlist):
            el = time.time() - t0
            X.log("  %d types done, last %d (%.0f s, %.2f s/type, %.3f s/product): %s" % (
                nT_ + 1, T, el, el / (nT_ + 1), el / max(1, st["products"]), dict(st)))
    X.log("RESULT %s klrw full types %d..%d%s:" % (case, lo, hi, " CONTROL" if ctl else ""))
    for k, v in sorted(st.items()):
        X.log("   %9d  %s" % (v, k))


if __name__ == "__main__":
    main()
