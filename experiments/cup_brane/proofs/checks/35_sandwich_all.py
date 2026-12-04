"""
35 -- after R35/R38 (the fixer's check for §2' of 35_complement_types.md): at every complement summand V of a 26 source
state x of a complement U, ALL delta = 0 sandwiches
    a_D  = Phi_D g_V    (D : x -> s_V, delta(D) = 0),
    b_D' = g_V Phi_D'   (D': s_V -> x, delta(D') = 0)
(Phi = push-pull of 32 §2 with the bubble-sort words, g_V = the formula idempotent of V from the front-35 cache), and
  (1) which of them are zero (is "the first coset gives a non-zero sandwich" informative, or is every sandwich non-zero?);
  (2) Phi_D != 0 itself for every coset (38 Prop. 38.7; a check of the arithmetic);
  (3) for EVERY pair (a_D, b_D') of non-zero sandwiches: b a = lambda g_V with lambda a non-zero constant
      (the pairing lemma of 35 §2', proved there; this is a check of the arithmetic, and a test of the lemma);
  (4) at summands with a single delta = 0 coset: the sandwich is non-zero (proved in 35 §2'; check).
Parameters 1, polynomial representation (R32_lib, through 35_lib; operators restricted to M_x, which determines an
element of g_x A, faithful representation).  Reads the cached formula idempotents <scratchpad>/35_parts/G_CASE_p1.pkl
(written by 35_idem.build_all on 12-02) READ-ONLY; writes nothing but its log (stdout).

    sage -python 35_sandwich_all.py CASE
"""
import os
import sys
import json
import time
import pickle
import importlib
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
X = importlib.import_module("35_lib")
T0 = time.time()


def log(*a):
    import resource
    print("[%7.1fs]" % (time.time() - T0), *a, "{%.2f GB}" % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30),
          flush=True)


def main():
    case = sys.argv[1]
    F = X.Fam(case)
    dec = json.load(open(os.path.join(HERE, "35_data", "decomp_%s.json" % case)))
    rows = {r["U"]: r for r in dec["rows"]}
    L = len(F.state[0])
    O = X.Ops(case, L, keep=False)
    R = O.rep
    path = os.path.join(X.MYPARTS, "G_%s_p1.pkl" % case)
    with open(path, "rb") as fh:
        raw = pickle.load(fh)
    G = {U: {k: R.F(v) for k, v in items} for U, items in raw.items()}
    log("%s: %d cached formula idempotents read from %s (read-only)" % (case, len(G), path))
    stat = Counter()
    nsum = 0
    for U in range(F.nW, F.nT):
        x = F.state[U]
        for e in rows[U]["source_summands"]:
            V = e["V"]
            if F.whole[V]:
                continue
            nsum += 1
            sV = F.state[V]
            GV = G[V]
            cos = X.cosets_upto(O.adj, x, sV, 0)
            cosb = X.cosets_upto(O.adj, sV, x, 0)
            assert all(c["delta"] == 0 for c in cos + cosb), "a coset with delta < 0"
            assert len(cos) == len(cosb)
            n = len(cos)
            A, B = [], []
            for k, c in enumerate(cos):
                ph = O.phi_M(x, sV, c["d"])
                stat["Phi_D != 0 (D: x -> s_V, delta 0): %s" % bool(ph)] += 1
                z = R.sym(R.comp(ph, GV), x)
                A.append((k, X.ncc_of(x, c["d"]), z))
            for k, c in enumerate(cosb):
                ph = O.phi_M(sV, x, c["d"])
                stat["Phi_D' != 0 (D': s_V -> x, delta 0): %s" % bool(ph)] += 1
                z = R.sym(R.comp(GV, ph), sV)
                B.append((k, X.ncc_of(sV, c["d"]), z))
            za = [k for k, _, z in A if not z]
            zb = [k for k, _, z in B if not z]
            stat["n = %d cosets: zero sandwiches a %d of %d, b %d of %d" % (n, len(za), n, len(zb), n)] += 1
            stat["some a non-zero: %s; some b non-zero: %s" % (len(za) < n, len(zb) < n)] += 1
            stat["first coset non-zero: a %s, b %s" % (0 not in za, 0 not in zb)] += 1
            for k, nc, z in A:
                if nc == 0:
                    stat["D_0 is a delta = 0 coset x -> s_V; its sandwich a is non-zero: %s" % bool(z)] += 1
            for k, nc, z in B:
                if nc == 0:
                    stat["D_0 is a delta = 0 coset s_V -> x; its sandwich b is non-zero: %s" % bool(z)] += 1
            if n == 1:
                stat["single coset: a non-zero %s, b non-zero %s" % (bool(A[0][2]), bool(B[0][2]))] += 1
            lams = []
            for ka, _, a in A:
                if not a:
                    continue
                for kb, _, b in B:
                    if not b:
                        continue
                    ba = R.sym(R.comp(b, a), sV)
                    lam = R.ratio_const(ba, GV)
                    ok = lam is not None and lam != 0
                    stat["pair of non-zero sandwiches: b a = lambda g_V, lambda != 0: %s" % ok] += 1
                    if ok:
                        stat["pair lambda = %s" % lam] += 1
                    lams.append(lam)
            log("U=%d V=%d: %d delta=0 cosets; zero a-sandwiches %s, zero b-sandwiches %s (by index; ncc a %s, b %s); "
                "lambdas of all non-zero pairs %s" % (U, V, n, za, zb, [nc for _, nc, _ in A], [nc for _, nc, _ in B],
                                                       sorted(set(str(l) for l in lams))))
    log("complement summands examined: %d" % nsum)
    for k, v in sorted(stat.items()):
        log("  %5d  %s" % (v, k))
    log("done")


if __name__ == "__main__":
    main()
