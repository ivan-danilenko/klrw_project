"""
R38 -- 38 Prop. 38.8 (independence of the reduced word of d for the push-pull of an arrow between whole types, given
[q^1]C' = 1) at arrows WITH same-colour inversions, and the necessity of its hypothesis.

Arrows: pairs of whole states (s, t) (s from 26_data/iso_CASE.json.gz, t = s with one letter moved, t whole) with
min delta >= 1 and exactly one delta = 1 coset D.  For D with ncc(d) > 0: the operators on M_s (all classes, two random
points, random parameters mod p) of Phi_D built with the bubble-sort word and with the right-insertion word of d are
compared.  Contrast: at pairs (s, t) with TWO delta = 1 cosets (t not whole; Prop. 38.8's hypothesis fails), the same
comparison is recorded (no claim is made there).  For every pair (s, t0) with t0 a listed whole state, all
listed states of the class of s and all listed states t of the class of t0 are used (alternative states carry the inversion arrows, as in 32).

    python3 R38_words.py CASE NSAMPLE [--seed S]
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
from R38_f5 import is_whole, fix_reds  # noqa: E402
T0 = time.time()


def main():
    name, K = sys.argv[1], int(sys.argv[2])
    seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 3838
    rnd = random.Random(seed)
    cs = L.case(name)
    z = json.load(gzip.open(os.path.join(HERE, "26_data", "iso_%s.json.gz" % name), "rt"))
    cl = z["classes"]
    st = Counter()
    cache = {}
    cls_of = {}
    for j, c in enumerate(cl):
        for x in c:
            cls_of[L.parse(x)] = j
    for i in sorted(rnd.sample(range(len(cl)), min(K, len(cl)))):
        s = L.parse(cl[i][0])
        n = len(s)
        for a in range(n):
            for b in range(n):
                if a == b:
                    continue
                y = list(s)
                x = y.pop(a)
                y.insert(b, x)
                t0 = fix_reds(cs, y)
                if t0 == s:
                    continue
                # all listed states of the class of t0 (if t0 is a listed whole state), else t0 alone
                alts = [L.parse(x) for x in cl[cls_of[t0]]] if t0 in cls_of else [t0]
                for s2 in [L.parse(x) for x in cl[i]]:
                    for t in alts:
                        if s2 != t:
                            check(cs, s2, t, rnd, st, cache)
    print("[%7.1fs] RESULT %s" % (time.time() - T0, name))
    for k, v in sorted(st.items()):
        print("   %s: %d" % (k, v))


def check(cs, s, t, rnd, st, cache):
    n = len(s)
    cos = L.double_cosets(cs.adj, s, t)
    if min(D["delta"] for D in cos) < 1:
        return
    one = [D for D in cos if D["delta"] == 1]
    if not one:
        return
    tw = is_whole(cs, t, cache)
    kind = "arrow (t whole, one delta=1 coset)" if (tw and len(one) == 1) else \
        ("t whole, >= 2 delta=1 cosets" if tw else "t not whole")
    for D in one:
        d = D["d"]
        if not L.ncc(s, d):
            continue
        w1, w2 = L.bubble_word(d), L.right_insert_word(d)
        if w1 == w2:
            continue
        par = L.ParamsMod(cs, rnd)
        Ps = [L.rand_point_mod(n, rnd) for _ in range(2)]
        ops = []
        for w in (w1, w2):
            sc, gens = L.pushpull_mod(s, t, d, par, word_d=w)
            ops.append(L.classes_mod(s, L.op_mod(s, gens, Ps, par, sc)))
        st["%s: Phi independent of the reduced word (ncc > 0): %s" % (
            kind, "yes" if ops[0] == ops[1] else "NO")] += 1


if __name__ == "__main__":
    main()
