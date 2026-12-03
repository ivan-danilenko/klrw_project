"""
R37 -- validation of the referee's own coset code (R37_lib.cosets) by brute force over ALL colour-preserving bijections,
and of two facts used by 37:
  (V1) every double coset s_T -> s_V (pairs T != V joined by 2-paths, and arrow pairs): the run-minimal representative d
       lies in its coset, is increasing on the runs of s and its inverse on the runs of v, and is the UNIQUE such
       element of the coset; delta(D) = min_{w in D} deg psi_w + N_s + N_v (26 Lemma 26.2); the cosets agree with
       R32_lib.double_cosets (multiset of (rep, delta)).
  (V2) Lemma 37.6: exactly one double coset s -> v has an inversion-free run-minimal representative, namely the coset
       of the colour-increasing bijection d_0 (at every pair tested).
  (V3) Lemma 37.0 inputs: min delta >= 1 at every whole pair T != V; #(delta = 2) = [q^2]C'_TV (34's cartan, read only
       to compare), #(delta = 1) = 1 at every whole arrow.
  (V4) the stored g_T acts as the identity on M_{s_T} (whole types; sample in the big cases).
Negative control: a deliberately wrong delta (N_d omitted) must disagree with the brute force somewhere.

    sage -python R37_validate.py CASE [--sample K]
"""
import os
import sys
import time
import random
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R37_lib as L  # noqa: E402
RL = L.RL
T0 = time.time()


def main():
    case = sys.argv[1]
    K = int(sys.argv[sys.argv.index("--sample") + 1]) if "--sample" in sys.argv else None
    C = L.Case(case)
    cart = RL.jload(os.path.join(HERE, "34_data", "cartan_%s.json.gz" % case))
    c2 = {tuple(int(x) for x in k.split(",")): v for k, v in cart["c2"].items()}
    P = C.pairs()
    todo = sorted(set(P) | set(C.arrows))
    rnd = random.Random(3707)
    if K and len(todo) > K:
        todo = sorted(rnd.sample(todo, K))
    st = Counter()
    for (T, V) in todo:
        s, v = C.st[T], C.st[V]
        cs = L.cosets(C.adj, s, v)
        by = {c["mat"]: c for c in cs}
        mind = {}
        members = {}
        Ns, Nv = L.Nruns(s), L.Nruns(v)
        for w in L.all_bij(s, v):
            m = L.coset_of(s, v, w)
            dg = L.degw(C.adj, s, w) + Ns + Nv
            mind[m] = min(mind.get(m, 10 ** 9), dg)
            if L.is_increasing_on_runs(s, w):
                winv = [None] * len(w)
                for p, q in enumerate(w):
                    winv[q] = p
                if L.is_increasing_on_runs(v, winv):
                    members.setdefault(m, []).append(tuple(w))
        ok1 = set(mind) == set(by)
        ok2 = all(mind[m] == by[m]["delta"] for m in by)
        ok3 = all(members.get(m) == [tuple(by[m]["d"])] for m in by)
        st["V1 coset set = brute force" if ok1 else "V1 coset set WRONG"] += 1
        st["V1 delta = brute-force min" if ok2 else "V1 delta WRONG"] += 1
        st["V1 rep = unique run-minimal element" if ok3 else "V1 rep WRONG"] += 1
        # control: delta without 2 N_d
        bad = any(mind[m] != by[m]["delta"] - 2 * by[m]["Nd"] for m in by if by[m]["Nd"])
        if any(by[m]["Nd"] for m in by):
            st["V1 control (N_d omitted) detected" if bad else "V1 control NOT detected"] += 1
        r32 = sorted((tuple(c["d"]), c["delta"]) for c in RL.double_cosets(C.adj, s, v))
        own = sorted((tuple(c["d"]), c["delta"]) for c in cs)
        st["V1 = R32_lib.double_cosets" if r32 == own else "V1 != R32_lib"] += 1
        # V2
        free = [c for c in cs if c["ncc"] == 0]
        d0 = [None] * len(s)
        for col in set(s):
            for p, q in zip([p for p, a in enumerate(s) if a == col], [q for q, a in enumerate(v) if a == col]):
                d0[p] = q
        st["V2 exactly one inversion-free coset, = d_0" if (len(free) == 1 and free[0]["d"] == d0) else "V2 FAILS"] += 1
        # V3
        if C.whole[T] and C.whole[V] and T != V:
            st["V3 min delta >= 1 (whole T != V)" if min(c["delta"] for c in cs) >= 1 else "V3 min delta <= 0"] += 1
            if (T, V) in P:
                n2 = sum(1 for c in cs if c["delta"] == 2)
                st["V3 #(delta=2) = [q^2]C'" if n2 == c2.get((T, V), 0) else "V3 #(delta=2) != [q^2]C'"] += 1
            if (T, V) in set(C.arrows):
                n1 = sum(1 for c in cs if c["delta"] == 1)
                st["V3 #(delta=1) = 1 at arrows" if n1 == 1 else "V3 #(delta=1) != 1"] += 1
    print("[%6.1fs] %s: %d pairs / arrows checked" % (time.time() - T0, case, len(todo)))
    for k, v in sorted(st.items()):
        print("   %s: %d" % (k, v))
    # V4
    Ws = [T for T in range(C.n) if C.whole[T]]
    if K and len(Ws) > 60:
        Ws = sorted(rnd.sample(Ws, 60))
    ok = sum(1 for T in Ws if C.check_gT(T))
    print("   V4 stored g_T = identity on M_{s_T}: %d of %d whole types" % (ok, len(Ws)))
    print("[%6.1fs] done" % (time.time() - T0), flush=True)


if __name__ == "__main__":
    main()
