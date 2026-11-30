"""R23 (referee) -- number of (component, fixed point) incidences and of those with local IH total a > 1.
    sage -python R23_incid.py CASE ZF_JSON"""
import sys, os, importlib
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
RL = importlib.import_module("R23_local")
t, n, N, fl, env_w, comps, lp = RL.build(sys.argv[1], sys.argv[2])
inc = sum(len(c["a"]) for c in comps)
big = Counter(v for c in comps for v in c["a"].values() if v > 1)
print("%s: %d components, %d (component, fixed point) incidences, with a > 1: %d %s" % (
    sys.argv[1], len(comps), inc, sum(big.values()), dict(big)))
