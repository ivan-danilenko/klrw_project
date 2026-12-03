"""
38 -- combinatorial scan of the delta = 2 self double cosets of whole states (front 38, statement (a)).

For every whole-state class of a case (one state per isomorphism class: the first state of each class in
`26_data/iso_CASE.json.gz`, read-only), enumerate the self double cosets D of the state s (S_s x S_s, run-minimal
representative d, delta(D) = deg psi_d - 2 N_s + 2 N_d; 26 Lemma 26.2) and, for every D with delta(D) = 2, test

  (HM)  the same-colour pairs inverted by d form a matching (no strand lies in two of them);
  (HR)  every connected component of the graph of same-colour pairs inverted by d is a clique (a special case of
        (HC); (HM) is the special case of components of size 2);
  (HC)  every pair of strands in one component is inverted by d, or lies in one source run, or lands in one target
        run;
  (HI)  d is an involution (a product of disjoint transpositions of same-colour positions) -- the hypothesis of
        38 Theorem 38.4;
and records whether d is the product of the reversals of these components (38 Lemma 38.3 says: yes, under (HR)),
whether each component meets each run at most once (not always: fails in D_6 w_6, E_6 w_1, sl_8 w_4), the
component sizes, and the
minimum of delta over D != S_s (> 0 for whole states -- a check of the input).  Pure combinatorics; no KLRW product.
Double-coset enumeration: R32_lib.double_cosets (read-only import; the referee's code, validated in R32).

    python3 38_hm_scan.py CASE [--max N] [--seed S] [--stored]   (--stored: the stored whole states of the part files)
"""
import os
import sys
import time
import gzip
import json
import random
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R32_lib as L  # noqa: E402

W = __import__("26_whole")
T0 = time.time()


def adjacency(case):
    t, n, k, ks = W.CASES[case]
    _, E = W.cartan(t, n)
    adj = set()
    for e in E:
        a, b = tuple(e)
        adj.add((a, b))
        adj.add((b, a))
    return adj


def analyse(adj, s):
    cos = L.double_cosets(adj, s, s)
    n = len(s)
    nontriv = [c for c in cos if any(c["d"][p] != p for p in range(n))]
    mind = min((c["delta"] for c in nontriv), default=None)
    out = []
    for c in cos:
        if c["delta"] != 2:
            continue
        d = c["d"]
        inv = [(p, q) for p in range(n) for q in range(p + 1, n) if s[p] > 0 and s[p] == s[q] and d[p] > d[q]]
        used = Counter(x for pq in inv for x in pq)
        hm = all(v == 1 for v in used.values())
        # connected components of the same-colour inversion graph
        par = {}

        def find(x):
            while par.get(x, x) != x:
                x = par[x]
            return x
        for p, q in inv:
            a, b = find(p), find(q)
            if a != b:
                par[a] = b
        comps = {}
        for x in used:
            comps.setdefault(find(x), []).append(x)
        comps = [sorted(v) for v in comps.values()]
        iset = set(inv)
        clique = all((C[i], C[j]) in iset for C in comps for i in range(len(C)) for j in range(i + 1, len(C)))
        # product of the reversals of the components (as a permutation of positions)
        rev = list(range(n))
        for C in comps:
            for x, y in zip(C, reversed(C)):
                rev[x] = y
        rid = L.run_id(s)
        onerun = all(len(set(rid[x] for x in C)) == len(C) for C in comps)
        # (HC): every pair of strands p < q in one component is inverted by d, or in one source run, or lands in one
        # target run; and d maps every component (as a set of positions) onto itself
        hc = True
        stable = True
        for C in comps:
            if sorted(d[x] for x in C) != C:
                stable = False
            for i in range(len(C)):
                for j in range(i + 1, len(C)):
                    p, q = C[i], C[j]
                    if not ((p, q) in iset or rid[p] == rid[q] or rid[d[p]] == rid[d[q]]):
                        hc = False
        invol = all(d[d[p]] == p for p in range(n))
        out.append(dict(k=len(inv), hm=hm, hr=clique, hc=hc, hi=invol, stable=stable, revprod=(rev == list(d)), onerun=onerun,
                        sizes=tuple(sorted(len(C) for C in comps)),
                        cols=tuple(sorted(s[p] for p, _ in inv))))
    return mind, out


def main():
    case = sys.argv[1]
    mx = int(sys.argv[sys.argv.index("--max") + 1]) if "--max" in sys.argv else None
    seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 38
    adj = adjacency(case)
    if "--stored" in sys.argv:
        # the stored whole states of the part files (the states used by 32, R32, 35; read-only)
        P0, whole = L.load_case(case)
        states = [L.parse_state(x) for x, w in zip(P0["states"], whole) if w]
    else:
        z = json.load(gzip.open(os.path.join(HERE, "26_data", "iso_%s.json.gz" % case), "rt"))
        states = [L.parse_state(cl[0]) for cl in z["classes"]]
    idx = list(range(len(states)))
    if mx and mx < len(idx):
        idx = sorted(random.Random(seed).sample(idx, mx))
    print("# %s: %d whole classes, scanning %d (seed %d)" % (case, len(states), len(idx), seed), flush=True)
    st = Counter()
    bad = []
    for j, i in enumerate(idx):
        s = states[i]
        mind, res = analyse(adj, s)
        st["types"] += 1
        if mind is not None and mind <= 0:
            st["INPUT ERROR: min delta <= 0 (state not whole)"] += 1
        st["delta=2 cosets"] += len(res)
        for r in res:
            st["delta=2 cosets with k=%d same-colour inverted pairs" % r["k"]] += 1
            st["delta=2 cosets with component sizes %s" % (r["sizes"],)] += 1
            st["(HM) matching: %s" % ("holds" if r["hm"] else "fails")] += 1
            st["(HR) every component a clique: %s" % ("holds" if r["hr"] else "FAILS")] += 1
            st["(HC) every pair in a component inverted / same source run / same target run: %s" % (
                "holds" if r["hc"] else "FAILS")] += 1
            st["d maps every component onto itself (Lemma 38.3): %s" % ("yes" if r["stable"] else "NO")] += 1
            st["(HI) d is an involution: %s" % ("holds" if r["hi"] else "FAILS")] += 1
            if not r["hi"] and len(bad) < 60:
                bad.append(("HI", i, L.state_text(s), r))
            if not r["hc"] and len(bad) < 40:
                bad.append(("HC", i, L.state_text(s), r))
            if r["hr"]:
                st["(HR) and d = product of the reversals of the components: %s" % ("yes" if r["revprod"] else "NO")] += 1
            st["every component meets every run at most once: %s" % ("yes" if r["onerun"] else "NO")] += 1
            if not r["hr"] and len(bad) < 20:
                bad.append((i, L.state_text(s), r))
        if (j + 1) % 2000 == 0:
            print("[%7.1fs] %d types done" % (time.time() - T0, j + 1), flush=True)
    print("[%7.1fs] RESULT %s" % (time.time() - T0, case))
    for k, v in sorted(st.items()):
        print("   %s: %d" % (k, v))
    for b in bad:
        print("   (HR) failure:", b)


if __name__ == "__main__":
    main()
