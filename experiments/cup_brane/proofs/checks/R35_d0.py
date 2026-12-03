"""
R35 -- check of R37's pointer (37 Lemma 37.6): for a pair of states, exactly one double coset has an inversion-free
run-minimal representative (the colour-increasing bijection d_0).  Own coset enumeration (R35_lib) on: all pairs
(source state x, summand state) of 35's decompositions, all arrows with a complement end, and 2000 random pairs of states
of the stored families.  Also: at how many of them several cosets of the relevant delta exist (so that 35 Lemma 35.1(d),
the basis clause of Prop. 35.4(b) and (H3) of Thm 35.2(b) cannot apply).

    python3 R35_d0.py CASE
"""
import os
import sys
import random
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import R35_lib as L  # noqa: E402


def d0(s, v):
    L_ = len(s)
    pos = {}
    for q, c in enumerate(v):
        pos.setdefault(c, []).append(q)
    cnt = Counter()
    d = []
    for p, c in enumerate(s):
        d.append(pos[c][cnt[c]])
        cnt[c] += 1
    return tuple(d)


def main():
    case = sys.argv[1]
    C = L.Case(case)
    dec = L.jload(os.path.join(L.CK, "35_data", "decomp_%s.json" % case))["rows"]
    st = Counter()
    pairs = []
    for r in dec:
        x = C.state[r["U"]]
        for e in r["source_summands"]:
            pairs.append(("summand", x, C.state[e["V"]], 0))
    for (T1, T2) in C.P0["arrows"]:
        if not (C.whole[T1] and C.whole[T2]):
            pairs.append(("arrow", C.state[T1], C.state[T2], 1))
    rnd = random.Random(370)
    for _ in range(2000):
        a, b = rnd.randrange(C.nT), rnd.randrange(C.nT)
        pairs.append(("random", C.state[a], C.state[b], None))
    for kind, s, v, dl in pairs:
        cos = L.double_cosets(C.adj, s, v)
        free = [c for c in cos if c["ncc"] == 0]
        st["%s: number of inversion-free cosets = %d" % (kind, len(free))] += 1
        st["%s: the inversion-free coset is d_0: %s" % (kind, all(c["d"] == d0(s, v) for c in free))] += 1
        if dl is not None:
            k = [c for c in cos if c["delta"] == dl]
            st["%s: #cosets with delta = %d is 1: %s; that coset is D_0: %s" % (
                kind, dl, len(k) == 1, len(k) == 1 and k[0]["d"] == d0(s, v))] += 1
    for k, v in sorted(st.items()):
        print("%6d  %s" % (v, k))


if __name__ == "__main__":
    main()
