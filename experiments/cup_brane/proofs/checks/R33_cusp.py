#!/usr/bin/env python3
"""
R33 -- independent recomputation of cuspidal characters (ungraded, by the null-space method of R33_lib) and comparison
with 33's characters (33_lib.System.compute_cuspidal, imported READ-ONLY, evaluated at q = 1).

For every order in the chosen set and every non-simple root gamma (or only those with 2 gamma <= nu if a minuscule
weight is given):
  * my good Lyndon word vs 33's;            * dim K = 1 (null space), both extremal normalisations agree;
  * kappa(1) = d(l) = 1 (Lemma 33.6);       * my d == 33's ch at q = 1 (every word, every multiplicity);
  * Pat, vertex test (exact), and for m with m*gamma <= nu (or m <= MMAX) the Lemma 33.7 count == (m!)^{ht};
  * for small cases also the brute-force shuffle count (tests the Lemma 33.7 formula itself).
    python3 R33_cusp.py TYPE N ORDERS [--omega K] [--mmax M] [--nocompare] [--roots all|need]
ORDERS: all | natural | sample:NS | a,b,c,...
"""
import sys, os, time, itertools, random, importlib, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
R = importlib.import_module("R33_lib")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("t")
    ap.add_argument("n", type=int)
    ap.add_argument("orders")
    ap.add_argument("--omega", type=int, default=0)
    ap.add_argument("--mmax", type=int, default=2)
    ap.add_argument("--nocompare", action="store_true")
    ap.add_argument("--brute", type=int, default=0, help="brute-force shuffle check for ht(gamma)*m <= this")
    ap.add_argument("--maxht", type=int, default=99)
    ap.add_argument("--maxwords", type=int, default=0, help="skip roots with more words of their content than this")
    a = ap.parse_args()
    t, n = a.t, a.n
    C = R.cartan(t, n)
    roots = R.positive_roots(C, n)
    nu = R.nu_of(t, n, a.omega) if a.omega else None
    if nu:
        rel = [r for r in roots if sum(r) > 1 and R.leq(tuple(2 * x for x in r), nu)]
    else:
        rel = [r for r in roots if 1 < sum(r) <= a.maxht]
    skipped = []
    if a.maxwords:
        from math import factorial
        def nwords(r):
            p = factorial(sum(r))
            for x in r:
                p //= factorial(x)
            return p
        skipped = [r for r in rel if nwords(r) > a.maxwords]
        rel = [r for r in rel if nwords(r) <= a.maxwords]
        print("skipped roots (more than %d words): %s" % (a.maxwords, skipped), flush=True)
    nat, rev = tuple(range(1, n + 1)), tuple(range(n, 0, -1))
    if a.orders == "all":
        orders = list(itertools.permutations(range(1, n + 1)))
    elif a.orders == "natural":
        orders = [nat, rev]
    elif a.orders.startswith("sample:"):
        ns = int(a.orders.split(":")[1])
        rng = random.Random(3333)
        orders = [nat, rev]
        while len(orders) < ns + 2:
            o = list(range(1, n + 1))
            rng.shuffle(o)
            if tuple(o) not in orders:
                orders.append(tuple(o))
    else:
        orders = [tuple(int(x) for x in a.orders.split(","))]
    L33 = None if a.nocompare else importlib.import_module("33_lib")
    st = dict(orders=0, roots=0, lyn_mismatch=0, nullity_bad=0, norm_disagree=0, kappa_bad=0, char_mismatch=0,
              nonhom=0, patgt1=0, notvertex=0, counts=0, count_bad=0, brute=0, brute_bad=0, hyp3311=0)
    ex = []
    T0 = time.time()
    for idx, o in enumerate(orders):
        O = R.Order(o)
        lyn = R.good_lyndon(C, n, roots, O)
        S33 = None
        if L33 is not None:
            S33 = L33.System(t, n, o)
            S33.compute_all(rel)
        st["orders"] += 1
        for r in rel:
            st["roots"] += 1
            l = lyn[r]
            if S33 is not None and S33.lyn[r] != l:
                st["lyn_mismatch"] += 1
                ex.append(("lyndon", o, r, l, S33.lyn[r]))
            d, info = R.cusp_char_q1(C, n, O, r, l)
            if d is None:
                st["nullity_bad"] += 1
                ex.append(("nullity", o, r, info))
                continue
            if not info["normalisations_agree"]:
                st["norm_disagree"] += 1
                ex.append(("normalisation", o, r, info))
            if d[l] != 1:
                st["kappa_bad"] += 1
                ex.append(("kappa", o, r, d[l]))
            if S33 is not None:
                ch = S33.cusp[r]
                d33 = {w: sum(p.values()) for w, p in ch.items()}
                if d33 != d:
                    st["char_mismatch"] += 1
                    ex.append(("char", o, r, len(d), len(d33)))
            nonhom = any(x != 1 for x in d.values()) or any(k > 1 for w in d for _, k in R.runs(w)) or \
                any(w[p] == w[p + 1] for w in d for p in range(len(w) - 1))
            st["nonhom"] += nonhom
            av, xs, pat = R.pattern_vectors(d, l)
            st["patgt1"] += len(pat) > 1
            if max(r) <= 2 and sum(1 for x in r if x == 2) <= 1:
                st["hyp3311"] += 1
            if not R.is_vertex_exact(pat, av):
                st["notvertex"] += 1
                ex.append(("not a vertex", o, r, l, sorted(pat)))
            ms = [m for m in range(2, 40) if nu and R.leq(tuple(m * x for x in r), nu)] if nu else \
                list(range(2, a.mmax + 1))
            for m in ms:
                cnt = R.root_power_count_formula(d, l, m)
                st["counts"] += 1
                if cnt != R.fact_runs(R.letterwise(l, m)):
                    st["count_bad"] += 1
                    ex.append(("count", o, r, m, cnt))
                if sum(r) * m <= a.brute:
                    bf = R.shuffle_count_bruteforce(d, R.letterwise(l, m), m)
                    st["brute"] += 1
                    if bf != cnt:
                        st["brute_bad"] += 1
                        ex.append(("brute != formula", o, r, m, bf, cnt))
        if (idx + 1) % 200 == 0:
            print("progress %d/%d %.0fs %s" % (idx + 1, len(orders), time.time() - T0, st), flush=True)
    for e in ex[:40]:
        print("EXCEPTION", e, flush=True)
    print("SUMMARY %s%d orders=%s omega=%s nu=%s roots/order=%d: %s; %.1fs" % (
        t, n, a.orders, a.omega, nu, len(rel), st, time.time() - T0), flush=True)


if __name__ == "__main__":
    main()
