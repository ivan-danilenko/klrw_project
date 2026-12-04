"""
R38 -- independent counterexample search for (F5) "[q^1]C'_{TU} <= 1" at pairs of WHOLE states (38 §3), with the
referee's own coset code (R38_lib.LowDelta).  For whole s, t (T != U): [q^1]C'_{TU} = #{double cosets s -> t with
delta = 1} once no coset has delta <= 0 (26 Lemma 26.2; 32 Lemma 32.1 after R32).  A counterexample is a pair of whole
states with min delta >= 1 and two or more cosets of delta = 1.

Pairs searched, from sampled whole classes s (first state of each class of 26_data/iso_CASE.json.gz):
  (1) t = s with ONE letter moved to any other place (as 38's search);
  (2) t = s with TWO letters exchanged at any distance (not covered by 38's search);
  (3) t = s with two letters moved (random sample of size --two per s).
t must be whole (own test).  Control line: the arrows found (exactly one delta = 1 coset, min delta >= 1).

    python3 R38_f5.py CASE NSAMPLE [--two K] [--seed S]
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
import R38_lib as L  # noqa: E402
T0 = time.time()


def is_whole(cs, s, cache):
    if s not in cache:
        LD = L.LowDelta(cs, s, s)
        cache[s] = all(L.is_identity_coset(s, LD.d_of(a)) for a in LD.enumerate(0))
    return cache[s]


def fix_reds(cs, y):
    rp = [p for p, b in enumerate(y) if b < 0]
    y = list(y)
    y[rp[0]], y[rp[1]] = cs.reds
    return tuple(y)


def main():
    name, K = sys.argv[1], int(sys.argv[2])
    two = int(sys.argv[sys.argv.index("--two") + 1]) if "--two" in sys.argv else 0
    seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 3838
    rnd = random.Random(seed)
    cs = L.case(name)
    z = json.load(gzip.open(os.path.join(HERE, "26_data", "iso_%s.json.gz" % name), "rt"))
    cl = z["classes"]
    idx = sorted(rnd.sample(range(len(cl)), min(K, len(cl))))
    print("# %s: %d whole classes, %d sampled, two-letter moves %d per state, seed %d" % (
        name, len(cl), len(idx), two, seed), flush=True)
    st = Counter()
    cache = {}
    bad = []
    for jj, i in enumerate(idx):
        s = L.parse(cl[i][0])
        n = len(s)
        cand = {}
        for a in range(n):
            for b in range(n):
                if a == b:
                    continue
                y = list(s)
                x = y.pop(a)
                y.insert(b, x)
                cand[fix_reds(cs, y)] = "move one"
        for a in range(n):
            for b in range(a + 1, n):
                if s[a] == s[b]:
                    continue
                y = list(s)
                y[a], y[b] = y[b], y[a]
                y = fix_reds(cs, y)
                cand.setdefault(y, "exchange two")
        for _ in range(two):
            y = list(s)
            for _ in range(2):
                a, b = rnd.randrange(n), rnd.randrange(n)
                x = y.pop(a)
                y.insert(b, x)
            y = fix_reds(cs, y)
            cand.setdefault(y, "move two")
        for t, kind in cand.items():
            if t == s:
                continue
            st["candidate pairs (%s)" % kind] += 1
            if not is_whole(cs, t, cache):
                continue
            st["pairs with t whole (%s)" % kind] += 1
            LD = L.LowDelta(cs, s, t)
            sol = LD.enumerate(1)
            ds = [LD.delta_of(a) for a in sol]
            if any(x < 0 for x in ds):
                st["pairs of whole states with min delta < 0 (would contradict positivity, 26 Prop. 26.3)"] += 1
                continue
            if any(x == 0 for x in ds):
                st["pairs with min delta = 0 (isomorphic types)"] += 1
                continue
            m1 = sum(1 for x in ds if x == 1)
            if m1 == 1:
                st["arrows found (control): exactly one delta=1 coset (%s)" % kind] += 1
            elif m1 >= 2:
                st["COUNTEREXAMPLES: >= 2 delta=1 cosets, both ends whole, min delta >= 1"] += 1
                if len(bad) < 20:
                    bad.append((L.text(s), L.text(t), m1))
        if (jj + 1) % 100 == 0:
            print("[%7.1fs] %d states" % (time.time() - T0, jj + 1), flush=True)
    print("[%7.1fs] RESULT %s" % (time.time() - T0, name))
    for k, v in sorted(st.items()):
        print("   %s: %d" % (k, v))
    for b in bad:
        print("   COUNTEREXAMPLE:", b)


if __name__ == "__main__":
    main()
