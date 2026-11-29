"""
F16 (fixer of 16 after R16) -- does the recursion of (A1)/(A2) in 16_rules.OneTwin ever produce the same child along two
different orders of attachment (which would make "recursively" ambiguous: list of sequences vs. set of pair sets)?
Also counts, per word, how many (A1)- and (A2)-children occur, and at how many attachment levels.

    python3 F16_a2order.py [testset|new|FILE]
"""
import os, sys, time, importlib
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RU = importlib.import_module("16_rules")
BR = importlib.import_module("R16_batch_ruled")   # only for the word lists (TESTSET, newwords_list.txt)
T = importlib.import_module("16_lib")
log = T.log

if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "testset"
    tot_dup = 0
    for ct, red, word in BR.words(name):
        t0 = time.time()
        W = RU.OneTwin(ct, red, word)
        ndup = 0
        nA1 = nA2 = 0
        maxlev = 0
        for I in W.O.CL():
            seen = Counter()
            for (nm, J, sig, f, E, moved) in W.terms(I):
                parts = nm.split("+")
                base, att = parts[0], parts[1:]
                if att:
                    nA1 += 1 if len(att) == 1 else 0
                    nA2 += 1 if len(att) >= 2 else 0
                    maxlev = max(maxlev, len(att))
                    key = (base, att[0], frozenset(att[1:]))
                    seen[key] += 1
            ndup += sum(1 for v in seen.values() if v > 1)
        tot_dup += ndup
        log("%-11s %s%d red %d: A1-children %d, A2-children %d, max attachments %d, children reached along two orders: %d [%.1fs]"
            % ("".join(map(str, word)), ct[0], ct[1], red, nA1, nA2, maxlev, ndup, time.time() - t0))
    log("TOTAL children reached along two orders: %d" % tot_dup)
