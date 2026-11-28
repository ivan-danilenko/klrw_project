"""
12: H_0 non-triviality test (12 section 0) for the sigma-symmetric generator at every step of a case
(chains as in 12_scale).   python3 12_h0.py A 3 2
"""
import sys, os, random, importlib
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
L = importlib.import_module("12_lib")
U12 = importlib.import_module("12_unique")
SG = importlib.import_module("12_sigma")
SC = importlib.import_module("12_scale")
t, rank, node = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
P = L.Poset.minuscule(t, rank, node)
ctx = L.Ctx(P)
rng = random.Random(0)
summ = Counter()
for i, (J, p) in enumerate(P.adjacent_steps()):
    step, how = SC.choose_chains(ctx, J, p, rng)
    sg = SG.SigmaGen(step, rng)
    r = U12.h0_test(step, sg.G)
    mult = sum(1 for q in P.elems if P.colour[q] == P.colour[p])
    summ[(mult > 1, r)] += 1
    L.log("step %d p=%s mult %d: H_0 non-trivial: %s" % (i, p, mult, r))
L.log("SUMMARY (repeated colour?, non-trivial) -> steps:", dict(summ))
