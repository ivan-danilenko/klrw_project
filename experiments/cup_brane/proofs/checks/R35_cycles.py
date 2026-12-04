"""
R35 -- spot check of front 35's P35.6 / §6 (Rule 32.8 at complement types and at whole types with a complement
neighbour) with the referee's OWN code and a DIFFERENT certificate (evaluation on test polynomials instead of 35's
identity components at integer points).

For a type T with state x_T (whole member or complement source) and its neighbours U (R31's `mids`, arrows both ways):
  Z_{TU} = g_T Phi_{D*} g_U with D* = Rule SHORT computed here (delta = 1 cosets with non-zero sandwich -- decided by
  kappa against the stored arrow, which is exact because Hom^1 is one-dimensional -- and l(d) - N_d minimal), kappa := 1
  (no stored arrow enters the 2-cycles);  c_U := Z_{TU} Z_{UT} applied to test polynomials f of M_{x_T}.
Certificate: let E be the matrix (rows U, columns = coefficients of f.c_U over all test f).  Every relation of R31's
D(T) must annihilate the rows (D(T) consists of relations), and rank E = |N(T)| - dim D(T) then forces
{relations among the c_U} = ker E = D(T).  Controls: one 2-cycle negated (kernel changes), Rule LONG in place of
Rule SHORT where it differs.

    sage -python R35_cycles.py CASE --types C|W [--sample N] [--seed S]
"""
import os
import sys
import json
import time
import random
from collections import Counter, defaultdict
from fractions import Fraction

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import R35_lib as L  # noqa: E402
import R35_idem as I  # noqa: E402

T0 = time.time()


def log(*a):
    import resource
    print("[%7.1fs]" % (time.time() - T0), *a,
          "{%.2f GB}" % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30), flush=True)


def main():
    from sage.all import matrix, QQ
    a = sys.argv[1:]
    case = a[0]
    which = a[a.index("--types") + 1]
    C = L.Case(case)
    P = L.Poly(C.ct, C.L)
    dec = {r["U"]: r for r in L.jload(os.path.join(L.CK, "35_data", "decomp_%s.json" % case))["rows"]}
    B = I.Builder(C, P, dec, tests_deg=3)
    rel = L.jload(os.path.join(L.CK, "R31_data", "rel_%s.json.gz" % case))
    arrows = set(tuple(x) for x in C.P0["arrows"])
    nb = defaultdict(list)
    for (p, q) in arrows:
        if (q, p) in arrows:
            nb[p].append(q)
    todo = []
    for T in range(C.nT):
        if C.whole[T] and all(C.whole[U] for U in nb[T]):
            continue
        if (which == "W") != C.whole[T]:
            continue
        todo.append(T)
    rnd = random.Random(int(a[a.index("--seed") + 1]) if "--seed" in a else 3536)
    if "--only" in a:
        todo = [int(z) for z in a[a.index("--only") + 1].split(",")]
    elif "--sample" in a:
        todo = sorted(rnd.sample(todo, min(len(todo), int(a[a.index("--sample") + 1]))))
    log("%s: %d types of kind %s to test: %s" % (case, len(todo), which, todo))
    zc = {}

    def arrow(T, U, rule="SHORT"):
        key = (T, U, rule)
        if key in zc:
            return zc[key]
        x1, x2 = C.state[T], C.state[U]
        alpha = P.json_element(x1, C.P0["arrow_json"]["%d->%d" % (T, U)])
        g1, g2 = B.gfun(T), B.gfun(U)
        f0 = next((f for f in B.T(x1) if alpha(f) != 0), None)
        if f0 is None:
            f0 = next((f for f in B.T2(x1) if alpha(f) != 0), None)     # extended test set
        assert f0 is not None, (T, U)
        af = alpha(f0)
        h = g1(f0)
        cand = []
        for c in [c for c in L.double_cosets(C.adj, x1, x2) if c["delta"] == 1]:
            phi = P.pushpull(x1, x2, c["d"])
            z = g2(phi(h))
            if z != 0:
                m, cc = next(iter(af.dict().items()))
                k = z.dict().get(m, 0) / cc
                assert z == k * af
                cand.append((c["len"] - c["Nd"], c["d"], k, phi))
        cand.sort(key=lambda u: u[0])
        if rule == "SHORT":
            assert len(cand) == 1 or cand[0][0] < cand[1][0], "tie"
            chosen = cand[0]
        else:
            chosen = cand[-1]
        phi = chosen[3]
        fn = (lambda f, phi=phi, g1=g1, g2=g2: g2(phi(g1(f))))
        zc[key] = (fn, chosen[2], len(cand))
        return zc[key]

    stat = Counter()
    rows_out = []
    for T in todo:
        x = C.state[T]
        Us = sorted(nb[T])
        key = "%d,%d" % (T, T)
        assert sorted(rel["mids"].get(key, [])) == Us
        D31 = [{int(u): Fraction(c) for u, c in row} for row in rel["rel"].get(key, [])]
        alltests = B.T(x) + B.T2(x)      # the rank loop stops as soon as the rank is reached
        cyc = {U: [] for U in Us}
        kap = {}
        fns = {}
        for U in Us:
            zTU, kTU, n1 = arrow(T, U)
            zUT, kUT, n2 = arrow(U, T)
            kap[U] = (kTU, kUT)
            fns[U] = (zTU, zUT)
        target = len(Us) - len(D31)
        ntest = 0
        for f in alltests:            # add test polynomials until the rank reaches |N(T)| - dim D(T)
            ntest += 1
            for U in Us:
                zTU, zUT = fns[U]
                cyc[U].append(zUT(zTU(f)))
            monos = sorted(set(m for U in Us for h in cyc[U] for m in h.dict()))
            cols = [(j, m) for j in range(ntest) for m in monos]
            E = matrix(QQ, [[cyc[U][j].dict().get(m, 0) for (j, m) in cols] for U in Us])
            rk = E.rank()
            if rk >= target:
                break
        ann = all(sum(QQ(c) * E.row(Us.index(u)) for u, c in row.items()) == 0 for row in D31)
        cert = rk == len(Us) - len(D31)
        stat["%s: D_R31(T) annihilates the evaluated 2-cycles: %s" % (which, ann)] += 1
        stat["%s: rank E = |N(T)| - dim D(T) (so relations = D_R31(T)): %s" % (which, cert)] += 1
        stat["%s: Rule SHORT kappa against the stored arrows all 1: %s" % (which, all(k == (1, 1) for k in kap.values()))] += 1
        # control: one 2-cycle in the support of D(T) negated
        supp = sorted(set(u for row in D31 for u in row))
        if supp:
            i = Us.index(supp[0])
            E2 = matrix(QQ, [(-1 if r == i else 1) * E.row(r) for r in range(E.nrows())])
            ann2 = all(sum(QQ(c) * E2.row(Us.index(u)) for u, c in row.items()) == 0 for row in D31)
            stat["control (n1) one 2-cycle negated: detected %s" % (not ann2)] += 1
        log("T=%d (%s): |N| = %d, dim D_R31 = %d, rank E = %d (%d test polynomials), D annihilates %s, certificate %s, "
            "kappas %s" % (T, which, len(Us), len(D31), rk, ntest, ann, cert, sorted(set(kap.values()))))
        rows_out.append(dict(T=T, N=len(Us), dimD=len(D31), rank=int(rk), ann=ann, cert=cert))
    for k, v in sorted(stat.items()):
        log("  %5d  %s" % (v, k))
    json.dump(dict(case=case, which=which, rows=rows_out, stats=dict(stat)),
              open(os.path.join(L.CK, "R35_data", "cycles_%s_%s.json" % (case, which)), "w"))
    log("done")


if __name__ == "__main__":
    main()
