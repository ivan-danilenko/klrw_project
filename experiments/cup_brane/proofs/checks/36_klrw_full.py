"""
36 -- EXACT verification (klrw, over Q, parameters set to 1 after each product) of EVERY relation of R(Phi) used by the
complex: for every block (T, V) with 2-paths, all products Phi_TU Phi_UV are computed by klrw and every relation row
sum_U r_U Phi_TU Phi_UV = 0 is checked exactly; also rank_Q(products) = #paths - dim R (so R(Phi) is the whole relation
space).  Verification only (these products are not used to build anything).

Why this gives d^2 = 0 EXACTLY: the Koszul vectors of 36_koszul.py are computed by exact linear algebra over Q so that,
for every source summand x of type T and every target z of type V, the coefficient vector (sum_y c_xy c_yz)_U over the
middle types U lies in R(Phi)(T, V) [it is the defining condition K_h subset R (x) V^{(h-2)}, read at the pair of
levels]; hence d^2(x)_z = sum_U (coeff)_U Phi_TU Phi_UV = 0 as soon as every relation of R(Phi)(T, V) holds in A.
(The coefficient vectors are also re-checked against the relation spaces here: --check-koszul.)

In parts (klrw's memory grows with the number of products): source types T with T % M == k.

    sage -python 36_klrw_full.py CASE --part k M [--check-koszul]
"""
import os
import sys
import time
from fractions import Fraction
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import importlib  # noqa: E402
X = importlib.import_module("36_lib")
KL = importlib.import_module("36_klrw")
log = X.log
from sage.all import QQ, matrix  # noqa: E402


def main():
    case = sys.argv[1]
    k, M = int(sys.argv[sys.argv.index("--part") + 1]), int(sys.argv[sys.argv.index("--part") + 2])
    t0 = time.time()
    ty = X.jload(os.path.join(X.DATA, "types_%s.json.gz" % case))
    cart = X.jload(os.path.join(X.DATA, "cartan_%s.json.gz" % case))
    relf = X.jload(os.path.join(X.DATA, "rel_%s.json.gz" % case))
    mids = {tuple(int(v) for v in kk.split(",")): v for kk, v in relf["mids"].items()}
    rel = {tuple(int(v) for v in kk.split(",")): v for kk, v in relf["rel"].items()}
    Kx = KL.K(case, ty)
    st = Counter()
    bad = []
    nprod = 0
    byT = defaultdict(list)
    for (T, V) in mids:
        if T % M == k:
            byT[T].append(V)
    if "--check-koszul" in sys.argv:
        kz = X.jload(os.path.join(X.DATA, "kosz_%s.json.gz" % case))
        outs = defaultdict(list)
        for (s, t, c, T0, T1) in kz["components"]:
            outs[s].append((t, Fraction(c), T0, T1))
        relsp = {}
        kst = Counter()
        for x, (T, h, r) in enumerate(kz["summands"]):
            if T % M != k:
                continue
            acc = defaultdict(lambda: defaultdict(Fraction))
            for (y, c1, T0, T1) in outs[x]:
                for (z, c2, _, T2) in outs[y]:
                    acc[z][T1] += c1 * c2
            for z, vec in acc.items():
                V = kz["summands"][z][0]
                Us = mids[(T, V)]
                key = (T, V)
                if key not in relsp:
                    rows = rel[key]
                    relsp[key] = (matrix(QQ, len(rows), len(Us), {(i, Us.index(U)): QQ(c) for i, row in enumerate(rows)
                                                                  for U, c in row}), len(rows))
                Rm, nr = relsp[key]
                v = matrix(QQ, 1, len(Us), {(0, Us.index(U)): QQ(c) for U, c in vec.items() if c})
                inside = (Rm.stack(v).rank() == Rm.rank()) if nr else (v == 0)
                kst["d^2 coefficient vector in R(Phi)(T,V)" if inside else "NOT in R(Phi)"] += 1
        log("Koszul coefficient vectors of d^2 (part %d/%d): %s [%.0fs]" % (k, M, dict(kst), time.time() - t0))
    for n, T in enumerate(sorted(byT)):
        for V in sorted(byT[T]):
            Us = mids[(T, V)]
            prods = {}
            for U in Us:
                prods[U] = Kx.at_one(Kx.L.mul(Kx.Phi(T, U), Kx.Phi(U, V)))
                nprod += 1
            rows = rel[(T, V)]
            for row in rows:
                acc = defaultdict(lambda: QQ(0))
                for U, c in row:
                    for kk, v in prods[U].items():
                        acc[kk] += QQ(Fraction(c)) * v
                if any(acc.values()):
                    bad.append((T, V, row))
                    st["relation FAILS"] += 1
                else:
                    st["relation holds (exact)"] += 1
            keys = sorted(set(kk for p in prods.values() for kk in p), key=str)
            ki = {kk: i for i, kk in enumerate(keys)}
            Mx = matrix(QQ, len(Us), len(keys), {(i, ki[kk]): c for i, U in enumerate(Us) for kk, c in prods[U].items()},
                        sparse=True)
            rk = Mx.rank()
            st["rank = #paths - dim R" if rk == len(Us) - len(rows) else "rank MISMATCH"] += 1
        Kx.phi.clear()
        Kx.clear()
        if n % 20 == 19:
            log("   part %d/%d: %d / %d source types; %d products; %s [%.0fs, %.2f GB]" % (
                k, M, n + 1, len(byT), nprod, dict(st), time.time() - t0, X.rss_gb()))
    log("RESULT %s part %d/%d: %d blocks, %d products; %s; failures %s [%.0fs, %.2f GB]" % (
        case, k, M, sum(len(v) for v in byT.values()), nprod, dict(st), bad[:3], time.time() - t0, X.rss_gb()))


if __name__ == "__main__":
    main()
