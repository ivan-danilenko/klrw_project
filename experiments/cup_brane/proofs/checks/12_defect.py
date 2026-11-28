"""12 section 4: defect of the sigma-generator at one step (smallest failing sources, move patterns).
    python3 12_defect.py D 5 5 3      (type, rank, node, index of the step in Poset.adjacent_steps())
"""
import sys, os, importlib, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
L = importlib.import_module("12_lib"); SG = importlib.import_module("12_sigma"); SC = importlib.import_module("12_scale")
from collections import Counter
t, r, n, k = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
P = L.Poset.minuscule(t, r, n); ctx = L.Ctx(P)
J, p = P.adjacent_steps()[k]
step, how = SC.choose_chains(ctx, J, p, random.Random(0))
print("chains", step.chains, how)
sg = SG.SigmaGen(step)
n, fails = L.check_all(step, sg.G)
print("failures", len(fails))
fails.sort(key=lambda f: (len(f[0]), L.fmt_st(step.S, f[0])))
pat = Counter()
for U, bad in fails:
    for w, x in bad.items():
        for mv, cf in L.show_element(step, U, w, x):
            pat[mv] += 1
print("defect move patterns:", pat.most_common(12))
for U, bad in fails[:3]:
    print("source", L.fmt_st(step.S, U))
    for w, x in bad.items():
        for mv, cf in L.show_element(step, U, w, x):
            print("    [%s]  %s" % (mv, cf))
