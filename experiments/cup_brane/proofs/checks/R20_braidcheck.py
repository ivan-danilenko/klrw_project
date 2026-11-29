"""R20 -- check of the referee's own basis-braid enumerator (cocode words) against klrw's braids_by_states."""
import os, sys, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import R20_lib as R
from cupbrane import make_algebra, NodeInFramedQuiver as NQ
from sage.all import QQ
for ct, kL, kR, word in [(["A", 3], 2, 2, [2, 1, 3, 2]), (["D", 4], 1, 1, [1, 2, 3, 4, 2, 1]), (["A", 4], 2, 3, [2, 1, 3, 2, 4, 3])]:
    K = make_algebra(ct, [(kL, word), (kR, [])], base=QQ)
    blacks = [NQ(c) for c in word]
    reds = [NQ(kL, framing=True), NQ(kR, framing=True)]
    st = R.all_states(K, blacks, reds)
    rng = random.Random(5)
    n = 0
    for _ in range(60):
        s, t = rng.choice(st), rng.choice(st)
        a = sorted(str(b) for b in K.KLRWBraid.braids_by_states(s, t))
        b = sorted(str(x) for x in R.own_braids(K, s, t))
        assert a == b, (s, t)
        n += 1
    R.log(ct, word, "own enumerator = braids_by_states on", n, "random state pairs")
R.log("DONE")
