"""
F16 (fixer of 16 after R16) -- scope of 16's generator (16 section 3.6), purely combinatorial: for every adjacent step of a
minuscule cup brane (12's default chains, via 14_words.step_words), the two stack words (left J.p with red kL, right
K'.p with red kR), and for each:
  N      = number of earlier slots of the colour of the last slot;
  freeL  = whether the arc (a, m) of the last slot has a free linker (14 Def. 3.2: a linker with no earlier slot of its colour), if N = 1;
  N2pre  = whether some slot n of the prefix w' has N_n >= 2 (two earlier twins) -- 16_dotrec raises there.
Prints the steps with N_X, N_Y <= 1 that are excluded (N2pre on a side, or no free linker on a side with N = 1).

    python3 F16_scope.py TYPE RANK NODE
"""
import os, sys, importlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
WD = importlib.import_module("14_words")


def adj_fn(t, rank):
    from degree_model import edges as dynkin_edges
    E = dynkin_edges([t, rank])
    return lambda c, d: frozenset((c, d)) in E


def analyse(word, adj):
    m = len(word)
    c = word[-1]
    same = [i for i in range(1, m) if word[i - 1] == c]
    N = len(same)
    free = None
    if N == 1:
        a = same[0]
        lk = [y for y in range(a + 1, m) if adj(word[y - 1], c)]
        free = any(not any(word[s - 1] == word[y - 1] for s in range(1, y)) for y in lk)
    n2 = [n for n in range(1, m) if sum(1 for i in range(1, n) if word[i - 1] == word[n - 1]) >= 2]
    return N, free, n2


if __name__ == "__main__":
    t, rank, node = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    adj = adj_fn(t, rank)
    P, steps = WD.step_words(t, rank, node)
    nstep = len(steps)
    cov = exc = big = 0
    for r in steps:
        res = {}
        for side, wd in (("X", r["lword"]), ("Y", r["rword"])):
            res[side] = analyse([int(ch) for ch in wd], adj)
        if max(res["X"][0], res["Y"][0]) >= 2:
            big += 1
            continue
        why = []
        for side in ("X", "Y"):
            N, free, n2 = res[side]
            if N == 1 and not free:
                why.append("%s: no free linker" % side)
            if n2:
                why.append("%s: prefix slots with two earlier twins %s" % (side, n2))
        if why:
            exc += 1
            print("step %d (left %s, right %s): EXCLUDED: %s" % (r["step"], r["lword"], r["rword"], "; ".join(why)))
        else:
            cov += 1
    print("SUMMARY %s%d w%d: %d steps; N_X or N_Y >= 2: %d; N_X, N_Y <= 1: covered %d, excluded %d" % (
        t, rank, node, nstep, big, cov, exc))
