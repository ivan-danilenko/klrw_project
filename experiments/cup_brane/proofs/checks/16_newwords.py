"""
16 -- Rule D and Rule X' on one-twin stack words of cases OUTSIDE the test set (no stored data): D_6 omega_1, sl_7 omega_3,
E_6 omega_1 (if any one-twin word with a free linker), every left and right stack word of every step (12_lib default
chains) with N = 1, up to MAXLEN letters.  Equations checked by direct composition on the 06_lib cube.

    python3 16_newwords.py TYPE RANK NODE [MAXLEN]
"""
import os, sys, time, importlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
WD = importlib.import_module("14_words")
RU = importlib.import_module("16_rules")
SG = importlib.import_module("16_sigma1")
T = importlib.import_module("16_lib")
log = T.log

if __name__ == "__main__":
    t, rank, node = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    maxlen = int(sys.argv[4]) if len(sys.argv) > 4 else 9
    P, steps = WD.step_words(t, rank, node)
    test = set(RU.testset_words("Y", 1)) | set(RU.testset_words("X", 1))
    seen, res = set(), []
    for r in steps:
        for wd, red in ((r["rword"], r["kR"]), (r["lword"], r["kL"])):
            word = [int(ch) for ch in wd]
            if (wd, red) in seen or len(word) > maxlen:
                continue
            seen.add((wd, red))
            if sum(1 for c in word[:-1] if c == word[-1]) != 1:
                continue
            t0 = time.time()
            try:
                W = RU.OneTwin([t, rank], red, word)
            except AssertionError as e:
                log("  %s red %d: not covered (%s)" % (wd, red, str(e)[:40]))
                continue
            by = len(W.check_hdiv())
            X = SG.OneTwinXsigma([t, rank], red, word)
            bx = len(X.check_hdiv())
            new = (wd, red) not in test
            log("  %-11s red %d %s: Rule D fails at %d of %d, Rule X' fails at %d of %d [%.1fs]" % (
                wd, red, "(new)" if new else "(in test set)", by, len(W.O.CL()), bx, len(W.O.CR()), time.time() - t0))
            res.append((wd, new, by, bx))
    nn = [x for x in res if x[1]]
    log("SUMMARY %s%d w%d: %d one-twin words (%d new); Rule D exact %d, Rule X' exact %d (new: %d, %d)" % (
        t, rank, node, len(res), len(nn), sum(1 for x in res if x[2] == 0), sum(1 for x in res if x[3] == 0),
        sum(1 for x in nn if x[2] == 0), sum(1 for x in nn if x[3] == 0)))
