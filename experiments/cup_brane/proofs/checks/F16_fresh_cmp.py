"""
F16 (fixer of 16 after R16) -- compares the reimplementation of Rule D from the text (F16_ruled.FreshRuleD, written by a
separate reader from 16 section 3.1 only) with the author's 16_rules.OneTwin.Hdiv, term by term at every source of C_L,
and checks the defining equation  R F + [d_L, H_div] = Q  for the reimplementation (R = 14's division edge with the
innermost free linker, as in 16_rules; Q = Def. 1.2), by direct composition on the 06_lib cube.

    python3 F16_fresh_cmp.py testset|FILE
"""
import os, sys, time, importlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
T = importlib.import_module("16_lib")
RU = importlib.import_module("16_rules")
BR = importlib.import_module("R16_batch_ruled")     # only the word lists
FR = importlib.import_module("F16_ruled")
log = T.log


def run(name):
    tot_diff = tot_bad = 0
    nw = 0
    for ct, red, word in BR.words(name):
        t0 = time.time()
        A = RU.OneTwin(ct, red, word)
        W = FR.FreshRuleD(ct, red, word)
        O = A.O
        ndiff = 0
        bad = 0
        for I in O.CL():
            mine = W.H(I)
            theirs = A.Hdiv(I)
            keys = set(mine) | set(theirs)
            if any(not (mine.get(J, O.zero) - theirs.get(J, O.zero)).is_zero() for J in keys):
                ndiff += 1
            Hf = lambda K: W.H(K)
            lhs = T.addrows(T.compose(A.R, O.F, I, O.zero), T.compose(O.dL, Hf, I, O.zero), T.compose(Hf, O.dL, I, O.zero))
            if T.addrows(lhs, {I: A.Q(I) * O.eI(I)}, coeffs=[1, -1]):
                bad += 1
        nw += 1
        tot_diff += ndiff
        tot_bad += bad
        log("%-11s %s%d red %d: sources where F16 (text) != 16_rules: %d of %d; R F + [d_L, H] = Q fails at %d [%.1fs]" % (
            "".join(map(str, word)), ct[0], ct[1], red, ndiff, len(O.CL()), bad, time.time() - t0))
    log("SUMMARY %s: %d words; differing sources %d; failing sources %d" % (name, nw, tot_diff, tot_bad))


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "testset")
