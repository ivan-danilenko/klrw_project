"""
F13: cross-check AFTER the from-the-text test -- F13_rec.Rec (implemented from 13's revised text, every step by
division) against 13's own code 13_lib.Rec (v6 defaults), component by component on the whole cube.  This is the only
F13 script that imports 13_lib; F13_rec.py itself does not.

    sage -python F13_vs13.py TYPE RANK RED WORD
"""
import sys, os, importlib, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
F = importlib.import_module("F13_rec")
L6 = importlib.import_module("06_lib")
R13L = importlib.import_module("13_lib")


def main(argv):
    ct = [argv[0], int(argv[1])]; red = int(argv[2]); word = tuple(int(ch) for ch in argv[3])
    t0 = time.time()
    F.OPT["checkT"] = 0
    R = F.Rec(ct, red, word, shortcut=False)
    A = R13L.Rec(ct, red, word)
    m = R.m
    nc = nd = 0
    bad = []
    for I in L6.subsets(m):
        mine, theirs = R.D(m, I), A.D(m, I)
        for K in set(mine) | set(theirs):
            nc += 1
            if not (mine.get(K, R.zero) - theirs.get(K, R.zero)).is_zero():
                nd += 1; bad.append((sorted(I), sorted(K)))
    print("RESULT F13 vs 13_lib %s%d red %d %s: %d components, %d differ %s; non-divisible F13 %s, 13_lib %s  [%.0fs]" % (
        ct[0], ct[1], red, argv[3], nc, nd, bad[:6], {k: len(v) for k, v in R.nondiv.items() if v} or 0,
        {k: len(v) for k, v in A.nondiv.items() if v} or 0, time.time() - t0), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
