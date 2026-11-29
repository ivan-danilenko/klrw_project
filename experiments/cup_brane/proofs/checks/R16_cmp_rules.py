"""
R16 -- term-by-term comparison of my text implementation of Rule D (R16_ruled.MyRuleD) with the author's
16_rules.OneTwin.Hdiv, at every source of C_L.

    sage -python R16_cmp_rules.py LISTNAME [deg=1] [a2only=1]
"""
import os, sys, time, importlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RD = importlib.import_module("R16_ruled")
BR = importlib.import_module("R16_batch_ruled")
RU = importlib.import_module("16_rules")
log = RD.log

if __name__ == "__main__":
    o = RD.parse_opts(sys.argv[2:])
    tot = 0
    for ct, red, word in BR.words(sys.argv[1]):
        wd = "".join(map(str, word))
        t0 = time.time()
        W = RD.MyRuleD(ct, red, word, degfilter=o.get("deg", "0") == "1", a2only=o.get("a2only", "0") == "1")
        A = RU.OneTwin(ct, red, word)
        ndiff = 0
        for I in W.O.CL():
            mine = W.H(I)
            theirs = A.Hdiv(I)
            # elements live in two different Setup objects (same algebra parameters); compare via coordinates
            cm = {(tuple(sorted(J)), k): v for J, el in mine.items() for k, v in RD.L6.coords(el).items()}
            ct2 = {(tuple(sorted(J)), k): v for J, el in theirs.items() for k, v in RD.L6.coords(el).items()}
            norm = lambda d: {(k[0], str(k[1][0]), str(k[1][1]), tuple(k[1][2]), tuple(k[1][3])): v for k, v in d.items()}
            if norm(cm) != norm(ct2):
                ndiff += 1
        tot += ndiff
        log("%-11s %s%d red %d: sources where my Rule D != 16_rules.OneTwin: %d of %d [%.1fs]" % (
            wd, ct[0], ct[1], red, ndiff, len(W.O.CL()), time.time() - t0))
    log("TOTAL differing sources: %d (opts %s)" % (tot, o))
