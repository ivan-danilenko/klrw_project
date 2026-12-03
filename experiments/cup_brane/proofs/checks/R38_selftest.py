"""
R38 -- self-tests of the combinatorial part of R38_lib (pure python, no klrw):
 (1) double cosets by contingency matrices = double cosets by brute force (all bijections, run-minimal element by
     iterated sorting); every coset: d has maximal deg psi in its coset, |D| = |S_s||S_t| / prod m_RR'!;
 (2) LowDelta (tree dynamic programme) = filter of (1) by delta <= bound, for bounds -2, 0, 2, 4;
 (3) Bruhat order (rank criterion) = subword order (all subwords of a reduced word) on S_5;
 (4) bubble_word / right_insert_word are reduced words of the given bijection.
Random states of the given case (seeded); pairs (s, t) both random and s = t.

    python3 R38_selftest.py CASE NSTATES [--seed S]
"""
import os
import sys
import time
import random
import itertools
from math import factorial
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R38_lib as L  # noqa: E402
T0 = time.time()


def rand_state(cs, rnd):
    letters = []
    for c, m in sorted(cs.content.items()):
        letters += [c] * m
    letters += [0, 0]
    rnd.shuffle(letters)
    rp = [p for p, a in enumerate(letters) if a == 0]
    letters[rp[0]], letters[rp[1]] = cs.reds
    return tuple(letters)


def main():
    name, K = sys.argv[1], int(sys.argv[2])
    seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 38
    rnd = random.Random(seed)
    cs = L.case(name)
    st = Counter()
    for it in range(K):
        s = rand_state(cs, rnd)
        t = s if it % 2 == 0 else rand_state(cs, rnd)
        cos = L.double_cosets(cs.adj, s, t)
        ds = {c["d"]: c for c in cos}
        brute = {}
        for w in L.bijections(s, t):
            d = L.run_minimal_of(s, t, w)
            brute.setdefault(d, []).append(w)
        st["pairs"] += 1
        st["cosets"] += len(cos)
        st["coset sets equal (contingency vs brute force): %s" % ("yes" if set(ds) == set(brute) else "NO")] += 1
        Ss = 1
        for (_, _, ln) in L.runs(s):
            Ss *= factorial(ln)
        St = 1
        for (_, _, ln) in L.runs(t):
            St *= factorial(ln)
        for d, ws in brute.items():
            mx = max(L.degpsi(cs.adj, s, w) for w in ws)
            ok1 = (mx == L.degpsi(cs.adj, s, d)) and (min(L.length(w) for w in ws) == L.length(d))
            # |D| from the contingency counts
            rid_s, rid_t = L.runid(s), L.runid(t)
            m = Counter((rid_s[p], rid_t[d[p]]) for p in range(len(s)) if s[p] > 0)
            Sd = 1
            for v in m.values():
                Sd *= factorial(v)
            ok2 = (len(ws) == Ss * St // Sd)
            st["d of maximal degree and minimal length in its coset: %s" % ("yes" if ok1 else "NO")] += 1
            st["|D| = |S_s||S_t|/|S_d|: %s" % ("yes" if ok2 else "NO")] += 1
        LD = L.LowDelta(cs, s, t)
        for b in (-2, 0, 2, 4):
            got = set()
            for a in LD.enumerate(b):
                d = LD.d_of(a)
                got.add(d)
                if LD.delta_of(a) != ds[d]["delta"]:
                    st["LowDelta delta differs"] += 1
            want = set(d for d, c in ds.items() if c["delta"] <= b)
            st["LowDelta(bound %d) = filter: %s" % (b, "yes" if got == want else "NO")] += 1
        for d in list(ds)[:5]:
            for wf in (L.bubble_word, L.right_insert_word):
                wd = wf(d)
                ok = (L.word_perm(len(d), wd) == tuple(d)) and len(wd) == L.length(d)
                st["reduced words: %s" % ("yes" if ok else "NO")] += 1
    # Bruhat on S_5
    n = 5
    perms = list(itertools.permutations(range(n)))
    sub = {}
    for w in perms:
        wd = L.bubble_word(w)
        below = set()
        for mask in range(1 << len(wd)):
            below.add(L.word_perm(n, [wd[i] for i in range(len(wd)) if mask >> i & 1]))
        sub[w] = below
    bad = sum(1 for u in perms for w in perms if L.bruhat_leq(u, w) != (u in sub[w]))
    st["Bruhat (rank criterion) vs subword order on S_5, disagreements"] += bad
    st["Bruhat pairs tested"] += len(perms) ** 2
    print("[%7.1fs] RESULT %s" % (time.time() - T0, name))
    for k, v in sorted(st.items()):
        print("   %s: %d" % (k, v))


if __name__ == "__main__":
    main()
