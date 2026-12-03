"""
38 -- counterexample search for (F5) "[q^1]C'_{TU} <= 1" (front 38, statement (c)), pure combinatorics.

For whole states s (one per whole class, `26_data/iso_CASE.json.gz`, read-only; a random sample) and every state t obtained
from s by moving ONE black strand to another position (reds keep their order), count the double cosets D: s -> t with
delta(D) = 1 (R32_lib.double_cosets; 26 Lemma 26.2).  If the count is >= 2, test whether t is whole (every non-trivial
self double coset of t has delta > 0, 26 Prop. 26.2 / Lemma 26.4) and whether min delta(s -> t) >= 1 (s, t not
isomorphic, 26 Prop. 26.3).  A pair with t whole, min delta >= 1 and >= 2 cosets of delta 1 is a counterexample to (F5)
for whole types: [q^1]C'_{TU} = #{delta = 1} (32 Lemma 32.1, with positivity).
Limitation: only single-strand moves are searched (a move of several strands at once is not generated).

    python3 38_f5_search.py CASE --max N [--seed S]
"""
import os
import sys
import time
import gzip
import json
import random
import importlib
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R32_lib as L  # noqa: E402
H = importlib.import_module("38_hm_scan")
T0 = time.time()


def is_whole(adj, t):
    n = len(t)
    return all(c["delta"] > 0 for c in L.double_cosets(adj, t, t) if any(c["d"][p] != p for p in range(n)))


def main():
    case = sys.argv[1]
    mx = int(sys.argv[sys.argv.index("--max") + 1])
    seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 38
    adj = H.adjacency(case)
    z = json.load(gzip.open(os.path.join(HERE, "26_data", "iso_%s.json.gz" % case), "rt"))
    states = [L.parse_state(c[0]) for c in z["classes"]]
    idx = sorted(random.Random(seed).sample(range(len(states)), min(mx, len(states))))
    print("# %s: %d whole classes, %d sampled (seed %d)" % (case, len(states), len(idx), seed), flush=True)
    st = Counter()
    found = []
    for j, i in enumerate(idx):
        s = states[i]
        seen = set()
        for p in range(len(s)):
            if s[p] < 0:
                continue
            for q in range(len(s)):
                if q == p:
                    continue
                lst = list(s)
                a = lst.pop(p)
                lst.insert(q, a)
                t = tuple(lst)
                if t in seen or t == s:
                    continue
                seen.add(t)
                cos = L.double_cosets(adj, s, t)
                k1 = sum(1 for c in cos if c["delta"] == 1)
                st["pairs (s, t)"] += 1
                if k1 >= 1:
                    st["pairs with >= 1 coset of delta 1"] += 1
                if k1 == 1 and min(c["delta"] for c in cos) >= 1 and is_whole(adj, t):
                    st["arrows found (control): t whole, min delta >= 1, exactly one coset of delta 1"] += 1
                if k1 >= 2:
                    st["pairs with >= 2 cosets of delta 1"] += 1
                    if min(c["delta"] for c in cos) >= 1 and is_whole(adj, t):
                        st["COUNTEREXAMPLE: t whole, min delta >= 1, #delta=1 >= 2"] += 1
                        if len(found) < 20:
                            found.append((L.state_text(s), L.state_text(t), k1))
                    else:
                        st["   ... of which t not whole or min delta <= 0"] += 1
        if (j + 1) % 50 == 0:
            print("[%7.1fs] %d states done; %s" % (time.time() - T0, j + 1, dict(st)), flush=True)
    print("[%7.1fs] RESULT %s" % (time.time() - T0, case))
    for k, v in sorted(st.items()):
        print("   %s: %d" % (k, v))
    for f in found:
        print("   counterexample:", f)


if __name__ == "__main__":
    main()
