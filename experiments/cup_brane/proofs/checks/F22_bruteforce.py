"""
F22 (fixer of R22) -- independent cross-check of the recursion of F22_h3.py on long stack words: the WHOLE one-stack cube
C(w) at sampled state classes, by brute force (20_lib: e(s)C(w) as a complex of free modules over the dots at s, every
degree, Singular syz/std over Q, parameters 1), compared with the recursion's prediction (exact in degrees >= 1
everywhere; dim H_0 = 1 exactly on the classes of Supp H_0 recorded in F22_data/h3_<tag>_one.json).

    sage -python F22_bruteforce.py TAG RED WORD [--classes N] [--seed S] [--timeout T]
e.g. sage -python F22_bruteforce.py A5_w2 2 21324354 --classes 3
"""
import os
import sys
import json
import time
import random
import importlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("20_lib")
H3 = importlib.import_module("F22_h3")
log = L.log


def tokens(s, red):
    return tuple("W" if x.is_framing() else int(x.node) for x in s)


def main():
    tag, red, word = sys.argv[1], int(sys.argv[2]), tuple(int(c) for c in sys.argv[3])
    args = sys.argv[4:]
    opt = lambda n, d: args[args.index(n) + 1] if n in args else d
    ncl, seed, timeout = int(opt("--classes", "3")), int(opt("--seed", "1")), int(opt("--timeout", "3600"))
    h3 = json.load(open(os.path.join(HERE, "F22_data", "h3_%s_one.json" % tag)))
    rec = h3["words"]["%d:%s" % (red, "".join(map(str, word)))]
    supp = set(tuple(x) for x in rec["supp"])
    ct = h3.get("cartan")
    raw_ct = {"A5": ["A", 5], "D5": ["D", 5], "A4": ["A", 4], "D4": ["D", 4], "A3": ["A", 3]}[tag[:2]]
    C = L.OneStack(raw_ct, red, word)
    reps, nall = L.state_classes(C)
    sup_reps = [s for s in reps if any(t in supp for t in [tokens(s, red)] +
                                       [tuple("W" if x.startswith("W") else int(x[1:]) for x in
                                              m.strip("()").replace(" ", "").split(","))
                                        for m in L.state_classes.members[str(s)]])]
    others = [s for s in reps if s not in sup_reps]
    test = sup_reps + random.Random(seed).sample(others, min(ncl, len(others)))
    log("== C(%s), red %d: %d states, %d classes; recursion: Supp H_0 = %d states in %d classes; testing %d classes "
        "(all support classes + %d random others)" % ("".join(map(str, word)), red, nall, len(reps), len(supp),
                                                       len(sup_reps), len(test), len(test) - len(sup_reps)))
    agree = True
    for s in test:
        t0 = time.time()
        E = L.EComplex(C, s)
        res = L.run_singular(L.singular_script(E, "one"), timeout=timeout)
        exact = set(res["exact"]) == set(range(1, E.top + 1)) and all(res["exact"].values())
        pred = 1 if s in sup_reps else 0
        ok = exact and res["vdim"] == pred and "singular_error" not in res
        agree &= ok
        log("   %-45s ranks %s: exact in degrees >= 1 %s, dim H_0 %s (recursion: %d) -> %s [%.0fs]" % (
            s, sum(E.ranks().values()), exact, res["vdim"], pred, "AGREES" if ok else "DISAGREES", time.time() - t0))
    log("== brute force vs recursion on C(%s): %s" % ("".join(map(str, word)), "AGREE at every tested class" if agree
                                                       else "DISAGREEMENT"))


if __name__ == "__main__":
    main()
