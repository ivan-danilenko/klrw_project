"""F13: per-source counts of the non-divisible components in the D_6 tops runs of F13_blocked.py (with/without (B)).
    sage -python F13_d6_counts.py"""
import sys, os, importlib
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
FB = importlib.import_module("F13_blocked")
for r in ("none", "B"):
    R = FB.main(["tops", "D", "6", "6", "643215432643546", "11,12,13,14,15", "rule=%s" % r])
    for k, v in sorted(R.nondiv.items()):
        print("COUNTS rule %s step %d: %s" % (r, k, dict(Counter(I for I, K in v))), flush=True)
