#!/usr/bin/env python3
"""
33 -- Theorem 33.5 criterion for a minuscule case (g, omega) and ALL alphabet orders (or a sample), restricted to what
29.A needs: the non-simple roots gamma with 2*gamma <= nu (m >= 2 occurs only for them; m = 1 is BKM Lemma 4.5).
For each order and each such gamma: certified cuspidal character (33_lib), peeling certificate on Pat(gamma) (=> (U_root)
for EVERY m, Lemma 33.7), and the direct count for every m >= 2 with m*gamma <= nu.
    python3 33_minuscule.py TYPE N K [all | sample NS]
"""
import sys, os, time, itertools, random, importlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("33_lib")
Cs = importlib.import_module("33_cases")
Sc = importlib.import_module("33_scope")


def main():
    t, n, k = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    mode = sys.argv[4] if len(sys.argv) > 4 else "all"
    nu = Cs.nu_of(t, n, k, Sc.star(t, n, k))
    C = L.cartan(t, n)
    rel = [r for r in L.positive_roots(C) if sum(r) > 1 and all(2 * r[j] <= nu[j] for j in range(n))]
    pairs = [(r, m) for r in rel for m in range(2, 40) if all(m * r[j] <= nu[j] for j in range(n))]
    if mode == "all":
        orders = list(itertools.permutations(range(1, n + 1)))
    else:
        ns = int(sys.argv[5])
        rng = random.Random(33)
        orders = [tuple(range(1, n + 1)), tuple(range(n, 0, -1))]
        while len(orders) < ns + 2:
            o = list(range(1, n + 1)); rng.shuffle(o)
            if tuple(o) not in orders:
                orders.append(tuple(o))
    T0 = time.time()
    st = dict(orders=0, roots=0, nonhom=0, neither=0, patgt1=0, peel_fail=0, count_bad=0, counts=0, uncert=0,
              kappa_bad=0)
    for idx, o in enumerate(orders):
        S = L.System(t, n, o)
        S.compute_all(rel)
        st["orders"] += 1
        for r in rel:
            l, ch = S.lyn[r], S.cusp[r]
            st["roots"] += 1
            L.serre_check(S, ch)
            if not L.integrality_unit_check(ch):
                st["uncert"] += 1
                print("EXCEPTION uncertified", o, r, flush=True)
            if L.at1(ch[l]) != L.fact_runs(l):
                st["kappa_bad"] += 1
                print("EXCEPTION kappa", o, r, flush=True)
            st["nonhom"] += not all(p == {0: 1} for p in ch.values())
            st["neither"] += not (L.extremal_right(ch, l)[0] or L.extremal_left(ch, l)[0])
            a, pat = L.pattern_vectors(ch, l)
            st["patgt1"] += len(pat) > 1
            if not L.peel_certificate(pat, a)[0]:
                st["peel_fail"] += 1
                print("EXCEPTION peeling", o, r, l, sorted(pat), "vertex:", L.is_vertex_lp(pat, a), flush=True)
        for r, m in pairs:
            v = L.letterwise(S.lyn[r], m)
            st["counts"] += 1
            if L.word_power_count(S.cusp[r], v, m) != L.fact_runs(v):
                st["count_bad"] += 1
                print("EXCEPTION count", o, r, m, flush=True)
        if (idx + 1) % 500 == 0:
            print("progress %d orders, %.1fs, %s" % (idx + 1, time.time() - T0, st), flush=True)
    print("SUMMARY %s%d omega_%d nu=%s mode=%s: relevant roots (2*gamma <= nu, non-simple) %d, (gamma, m>=2) pairs %d; %s; "
          "%.1fs" % (t, n, k, nu, mode, len(rel), len(pairs), st, time.time() - T0), flush=True)


if __name__ == "__main__":
    main()
