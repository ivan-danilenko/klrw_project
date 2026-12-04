"""
R35 -- do the push-pulls of SEVERAL cosets span?  (35 Thm 35.2(b) and Prop. 35.4(b) claim spanning via Lemma 35.1(d),
whose hypothesis can hold for at most one coset by 37 Lemma 37.6; checked here by computation.)

 (i)  every complement summand V of a source state x (35_data/decomp, read-only): the push-pulls Phi_D = g_x psi_d
      psi_{w} g_{s_V} of all delta = 0 cosets D: x -> s_V, evaluated on test polynomials of M_x (own code, R35_lib);
      rank of the evaluation matrix versus the number of cosets (= dim Hom(P'_x, P'_{s_V})_0, 26 Lemma 26.2 and
      positivity).  Full rank proves linear independence, hence a basis.
 (ii) a random sample of arrows with >= 2 delta = 1 cosets: the same for Phi_D, D: x1 -> x2 with delta = 1
      (dim Hom(P'_{x1}, P'_{x2})_1 = number of delta = 1 cosets, 35 Prop. 35.4(a)).

    sage -python R35_span.py CASE [--arrows N] [--seed S]
"""
import os
import sys
import time
import random
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import R35_lib as L  # noqa: E402

T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


def rank_of(P, fns, tests):
    from sage.all import matrix, QQ
    vals = [[fn(f) for f in tests] for fn in fns]
    monos = sorted(set(m for row in vals for h in row for m in h.dict()))
    M = matrix(QQ, [[row[j].dict().get(m, 0) for j in range(len(tests)) for m in monos] for row in vals])
    return M.rank()


def main():
    a = sys.argv[1:]
    case = a[0]
    C = L.Case(case)
    P = L.Poly(C.ct, C.L)
    dec = L.jload(os.path.join(L.CK, "35_data", "decomp_%s.json" % case))["rows"]
    st = Counter()
    for r in dec:
        x = C.state[r["U"]]
        tests = L.run_symmetric_tests(P, x, nrand=6, deg=4, seed=11)
        for e in r["source_summands"]:
            if C.whole[e["V"]]:
                continue
            s = C.state[e["V"]]
            cos = [c for c in L.double_cosets(C.adj, x, s) if c["delta"] == 0]
            fns = [P.pushpull(x, s, c["d"]) for c in cos]
            rk = rank_of(P, fns, tests)
            if rk < len(cos):
                big = tests + L.run_symmetric_tests(P, x, nrand=12, deg=6, seed=13)
                rk = rank_of(P, fns, big)
                nz = [any(fn(f) != 0 for f in big) for fn in fns]
                log("deficient (default tests): U=%d V=%d cosets (ncc) %s; rank with extended tests %d; non-zero %s" % (
                    r["U"], e["V"], [c["ncc"] for c in cos], rk, nz))
            st["complement summand: %d delta=0 cosets, rank of the push-pulls %d" % (len(cos), rk)] += 1
            st["complement summand: push-pulls independent (span Hom_0): %s" % (rk == len(cos))] += 1
    rnd = random.Random(int(a[a.index("--seed") + 1]) if "--seed" in a else 3538)
    arrows = [tuple(z) for z in C.P0["arrows"] if not (C.whole[z[0]] and C.whole[z[1]])]
    multi = []
    for (T1, T2) in arrows:
        n1 = sum(1 for c in L.double_cosets(C.adj, C.state[T1], C.state[T2]) if c["delta"] == 1)
        if n1 >= 2:
            multi.append((T1, T2))
    N = int(a[a.index("--arrows") + 1]) if "--arrows" in a else 60
    sample = sorted(rnd.sample(multi, min(N, len(multi))))
    log("%s: %d arrows with a complement end have >= 2 delta = 1 cosets; sample %d" % (case, len(multi), len(sample)))
    for (T1, T2) in sample:
        x1, x2 = C.state[T1], C.state[T2]
        cos = [c for c in L.double_cosets(C.adj, x1, x2) if c["delta"] == 1]
        tests = L.run_symmetric_tests(P, x1, nrand=6, deg=4, seed=12)
        fns = [P.pushpull(x1, x2, c["d"]) for c in cos]
        rk = rank_of(P, fns, tests)
        if rk < len(cos):
            big = tests + L.run_symmetric_tests(P, x1, nrand=12, deg=6, seed=14)
            rk = rank_of(P, fns, big)
            nz = [any(fn(f) != 0 for f in big) for fn in fns]
            log("deficient (default tests): arrow %d->%d cosets (ncc) %s; rank with extended tests %d; non-zero %s" % (
                T1, T2, [c["ncc"] for c in cos], rk, nz))
        st["arrow: %d delta=1 cosets, rank %d" % (len(cos), rk)] += 1
        st["arrow: push-pulls independent (basis of Hom^1): %s" % (rk == len(cos))] += 1
    for k, v in sorted(st.items()):
        log("  %5d  %s" % (v, k))
    log("done")


if __name__ == "__main__":
    main()
