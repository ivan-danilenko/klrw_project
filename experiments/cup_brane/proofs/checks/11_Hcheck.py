"""
Conjecture H versus H+ (06 §7.2, Def. 8.1) on a list of words: is each one-step map Gamma^(k) a chain map
C^(k-1) -> C^(k)?  (06_check_step_formula.check, for both formulas.)

    sage -python 11_Hcheck.py --file LIST            (lines TYPE RANK RED WORD)
    sage -python 11_Hcheck.py TYPE RANK RED WORD [RED WORD ...]
"""
import sys, os, importlib, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L6 = importlib.import_module("06_lib")
from cyclefree import find_cycle   # noqa


def steps(S):
    res = []
    for k in range(1, S.m + 1):
        cache = {}
        def G(I, k=k, cache=cache):
            if I not in cache:
                cache[I] = L6.step_formula_row(S, I, k)
            return cache[I]
        res.append(not L6.is_chain_map(S, L6.d_mixed(S, k - 1), G, L6.d_mixed(S, k)))
    return "".join("Y" if r else "N" for r in res)


def run(ct, red, word):
    t0 = time.time()
    S = L6.Setup(ct, red, word)
    cyc = find_cycle(S.stack, max_pairs=4) is not None
    L6.SHARED = False; a = steps(S)
    L6.SHARED = True; b = steps(S)
    L6.SHARED = False
    flag = "" if a == b else ("   <-- H fails, H+ holds" if "N" not in b else "   <-- differ")
    print("{}{} red {} word {}: cyclic {}, H {}, H+ {}{}  [{:.0f}s]".format(ct[0], ct[1], red, "".join(map(str, word)), cyc, a, b, flag, time.time() - t0), flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    cases = []
    if args[0] == "--file":
        for line in open(args[1]):
            if line.strip() and not line.startswith("#"):
                t, n, r, w = line.split()
                cases.append(([t, int(n)], int(r), tuple(int(c) for c in w)))
    else:
        ct = [args[0], int(args[1])]
        for r, w in zip(args[2::2], args[3::2]):
            cases.append((ct, int(r), tuple(int(c) for c in w)))
    for ct, r, w in cases:
        run(ct, r, w)
