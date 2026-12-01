#!/usr/bin/env python3
"""
33 -- sweep over alphabet orders.  For every order and every non-simple positive root gamma:
  * the cuspidal character ch L_gamma = b*_{l(gamma)} by Leclerc's algorithm (33_lib.System), CERTIFIED: quantum Serre
    relations (so it lies in f*), coefficients palindromic and > 0, max word = l(gamma), E(u)/[u]! in Z[q,q^-1] for all
    words and = 1 for at least one word (so E = b*_l exactly, see 33_leading_state_proof.md, Lemma 33.9);
  * kappa condition  dim e(l) L_gamma = prod a_k!  (ungraded; a = run vector of l);
  * Pat(gamma) (all parses) and the peeling certificate (=> (U_root)(gamma, m) for EVERY m, Lemma 33.7);
  * independent direct count  dim e(l<m>) L_gamma^{o m} = prod (m a_k)!  for m = 1..MMAX (DP over the letters);
  * statistics: homogeneous? right-/left-extremal? |Pat| > 1?
    python3 33_sweep.py TYPE N MODE [MMAX] [NSAMPLE]
MODE: all | natural (natural and reversed) | sample (natural, reversed and NSAMPLE random orders, seed 33) | 3,1,5,2,4
Exceptions (anything that is not a success) are printed one per line; a SUMMARY line at the end.
"""
import sys, os, time, itertools, importlib, random
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("33_lib")


def analyse(t, n, order, mmax):
    S = L.System(t, n, order)
    S.compute_all()
    st = {"roots": 0, "nonhom": 0, "right": 0, "left": 0, "neither": 0, "patgt1": 0, "uncert": 0, "kappa_bad": 0,
          "peel_fail": 0, "count_bad": 0, "counts": 0, "nrel": 0}
    exc = []
    for r in S.roots:
        if sum(r) == 1:
            continue
        st["roots"] += 1
        l = S.lyn[r]
        ch = S.cusp[r]
        st["nrel"] += L.serre_check(S, ch)
        if not L.integrality_unit_check(ch):
            st["uncert"] += 1
            exc.append(("uncertified normalisation", r, l))
        hom = all(p == {0: 1} for p in ch.values()) and all(a == 1 for w in ch for _, a in L.runs(w))
        st["nonhom"] += (not hom)
        er = L.extremal_right(ch, l)[0]
        el = L.extremal_left(ch, l)[0]
        st["right"] += er
        st["left"] += el
        st["neither"] += (not er and not el)
        if L.at1(ch[l]) != L.fact_runs(l):
            st["kappa_bad"] += 1
            exc.append(("kappa", r, l, S.kappa[r]))
        a, pat = L.pattern_vectors(ch, l)
        st["patgt1"] += (len(pat) > 1)
        ok, _ = L.peel_certificate(pat, a)
        if not ok:
            st["peel_fail"] += 1
            exc.append(("peeling fails", r, l, sorted(pat), "vertex(LP):", L.is_vertex_lp(pat, a)))
        for m in range(1, mmax + 1):
            v = L.letterwise(l, m)
            cnt = L.word_power_count(ch, v, m)
            st["counts"] += 1
            if cnt != L.fact_runs(v):
                st["count_bad"] += 1
                exc.append(("count", r, l, m, cnt, L.fact_runs(v)))
    return st, exc


def main():
    t, n = sys.argv[1], int(sys.argv[2])
    mode = sys.argv[3] if len(sys.argv) > 3 else "all"
    mmax = int(sys.argv[4]) if len(sys.argv) > 4 else 2
    nsample = int(sys.argv[5]) if len(sys.argv) > 5 else 20
    nat, rev = tuple(range(1, n + 1)), tuple(range(n, 0, -1))
    if mode == "all":
        orders = list(itertools.permutations(range(1, n + 1)))
    elif mode == "natural":
        orders = [nat, rev]
    elif mode == "sample":
        rng = random.Random(33)
        orders = [nat, rev]
        while len(orders) < nsample + 2:
            o = list(range(1, n + 1))
            rng.shuffle(o)
            if tuple(o) not in orders:
                orders.append(tuple(o))
    else:
        orders = [tuple(int(x) for x in mode.split(","))]
    T0 = time.time()
    tot = {}
    ords_nonhom = ords_neither = 0
    for o in orders:
        st, exc = analyse(t, n, o, mmax)
        for k, v in st.items():
            tot[k] = tot.get(k, 0) + v
        ords_nonhom += st["nonhom"] > 0
        ords_neither += st["neither"] > 0
        for e in exc:
            print("EXCEPTION order %s: %s" % (o, e), flush=True)
        if o in (nat, rev) or mode not in ("all",):
            print("order %s: %s" % (o, st), flush=True)
    print("SUMMARY %s%d mode=%s mmax=%d: %d orders; orders with a non-homogeneous cuspidal: %d; orders with a root "
          "extremal from neither side: %d; totals %s; %.1fs" % (t, n, mode, mmax, len(orders), ords_nonhom, ords_neither,
                                                                tot, time.time() - T0), flush=True)


if __name__ == "__main__":
    main()
