"""
01_local4231.py   (sage -python proofs/checks/01_local4231.py)

Lemma B.8 of 01_foundations.md: all reduced words of the permutation 4231 on the states
(c,cp,c,c), (c,c,cp,c) [and red versions] give one element; on (c,cp,cp,c) they do not.
"""
import sys, itertools
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from alg import Alg
def reduced_words(perm):
    # perm: tuple, perm[p] = target position of strand at p (0-based)
    out = []
    def rec(cur, w):
        desc = [p for p in range(len(cur)-1) if cur[p] > cur[p+1]]
        if not desc:
            out.append(tuple(w)); return
        for p in desc:
            c = list(cur); c[p], c[p+1] = c[p+1], c[p]
            rec(c, w + [p+1])
    rec(list(perm), [])
    return sorted(set(out))
for seq in ("1 2 1 1", "1 1 2 1", "1 2 2 1", "1 W1 1 1", "1 1 W1 1"):
    A = Alg(["A", 2], seq)
    ws = reduced_words((3, 1, 2, 0))
    els = {w: A.word(seq, w) for w in ws}
    vals = set(str(v) for v in els.values())
    print(seq, "reduced words of 4231:", len(ws), "distinct elements:", len(vals))
    if len(vals) > 1:
        base = els[ws[0]]
        for w in ws: print("   ", w, els[w] - base)
