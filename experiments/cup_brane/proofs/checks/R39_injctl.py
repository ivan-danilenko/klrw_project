"""
R39 -- negative control of the injectivity check (3) of R39_static.py (which is imported, not modified): on 40 blocks
(T, h >= 1) with at least 2 rows, chosen with my seed, the generator map is corrupted in two ways -- (a) the row of the
second summand replaced by a copy of the first, (b) the row of the second summand replaced by 3 * (row 1) - 2 * (row
of the last summand) -- and rank_modp must then report a rank < #rows (detected).  The uncorrupted blocks must have full
rank.

    python3 R39_injctl.py SEED
"""
import os
import sys
import random
import importlib
from fractions import Fraction
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
S = importlib.import_module("R39_static")
PR = S.PR


def main():
    seed = int(sys.argv[1])
    kz = S.jload(os.path.join(S.D39, "kosz_A6_w3.json.gz"))
    summ = [tuple(s) for s in kz["summands"]]
    outc = defaultdict(dict)
    for (s, t, c, Ta, Tb) in kz["components"]:
        cf = Fraction(c)
        outc[s][t] = (cf.numerator * pow(cf.denominator, PR - 2, PR)) % PR
    byTh = defaultdict(list)
    for i, (T, h, r) in enumerate(summ):
        byTh[(T, h)].append(i)
    cand = sorted(k for k, v in byTh.items() if k[1] >= 1 and len(v) >= 3)
    rnd = random.Random(seed)
    pick = rnd.sample(cand, 40)
    st = Counter()
    for (T, h) in pick:
        xs = byTh[(T, h)]
        rows = [dict(outc[x]) for x in xs]
        st["uncorrupted block of full row rank: %s" % (S.rank_modp(rows, None) == len(rows))] += 1
        ra = [dict(r) for r in rows]
        ra[1] = dict(ra[0])
        st["(a) row 2 := row 1: rank drop detected: %s" % (S.rank_modp(ra, None) < len(rows))] += 1
        rb = [dict(r) for r in rows]
        new = defaultdict(int)
        for c, v in rows[0].items():
            new[c] = (new[c] + 3 * v) % PR
        for c, v in rows[-1].items():
            new[c] = (new[c] - 2 * v) % PR
        rb[1] = {c: v for c, v in new.items() if v}
        st["(b) row 2 := 3 row 1 - 2 row last: rank drop detected: %s" % (S.rank_modp(rb, None) < len(rows))] += 1
    S.log("RESULT R39_injctl seed %d, %d blocks (T, h) with >= 3 rows:" % (seed, len(pick)))
    for k, v in sorted(st.items()):
        S.log("   %5d  %s" % (v, k))


if __name__ == "__main__":
    main()
