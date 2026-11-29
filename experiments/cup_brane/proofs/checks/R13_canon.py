"""
R13 referee: 13 Def. 2.3 says "for a tree Q the canonical drawing is the transport term (a reduced word of the same
permutation as 11's LS_j beta_F)".  Test as ELEMENTS: for every tree pure pair configuration Q at every vertex I of
the last step, compare Z_j * (canonical time-ordered drawing with W_j after the arc's left event) with the
transport-type diagram Z_j LS_j W_j beta (leftmost bubble sort) of sigma_Q.  Also reports the word lengths
(not done: only the elements are compared).

    sage -python R13_canon.py TYPE RANK RED WORD
"""
import sys, os, importlib, time
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RR = importlib.import_module("R13_rec")
L6 = importlib.import_module("06_lib")


def main(argv):
    ct = [argv[0], int(argv[1])]; red = int(argv[2]); word = tuple(int(c) for c in argv[3])
    R = RR.Rec(ct, red, word)
    m = R.m
    st = Counter()
    bad = []
    t0 = time.time()
    for I in L6.subsets(m):
        if m not in I:
            continue
        for j, Q in R.pure_configs(m, I):
            L = R.links(Q)
            if len(L) != len(Q) - 1 or len(Q) < 2:
                continue
            st["tree configurations"] += 1
            sigma = {x: x for x in range(1, m + 1)}
            for a, b in Q:
                sigma[a], sigma[b] = b, a
            acts, fin = R.drawing_actions(I, Q, m, sorted(Q, key=lambda q: -q[1]), sorted(Q, key=lambda q: q[1]))
            el, lab = R.eval_actions(I, m, j, acts)
            J, tr = R.transport_drawing(m, I, sigma)
            if (el - tr).is_zero():
                st["equal as elements"] += 1
            else:
                st["DIFFERENT"] += 1
                bad.append((sorted(I), Q))
    print("%s%d red %d %s: %s  [%.0fs]" % (ct[0], ct[1], red, argv[3], dict(st), time.time() - t0), flush=True)
    for b in bad[:10]:
        print("   different:", b, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
