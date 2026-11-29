"""
14: is 12's G_BC (components b' -> c of the sigma-generator) an anti-chain map on its own?  Prints, for sampled sources
U of S_{J'} with p in B_L, the components of d_{J'}G + G d_J landing in vertices of S_J with p at C, and whether 12's
G has components a -> c at all.

    python3 14_check12_bc.py TYPE RANK NODE STEP [NSAMPLE]
"""
import os, sys, importlib, random
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("12_lib")
SG = importlib.import_module("12_sigma")

t, rank, node, stepno = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
ns = int(sys.argv[5]) if len(sys.argv) > 5 else 24
P = L.Poset.minuscule(t, rank, node)
ctx = L.Ctx(P)
J, p = P.adjacent_steps()[stepno]
step = L.StepData(ctx, J, p)
sg = SG.SigmaGen(step, random.Random(1))
rng = random.Random(5)
srcsBL = [U for U in step.S.vertices() if p in U]
srcsA = [U for U in step.S.vertices() if p not in U]
ac = sum(1 for U in rng.sample(srcsA, min(ns, len(srcsA))) for U2 in sg.G(U) if p in U2)
bad = 0
for U in rng.sample(srcsBL, min(ns, len(srcsBL))):
    dfc = L.anti_chain_defect(step, sg.G, U)
    bc = {w: x for w, x in dfc.items() if p in w}
    if bc:
        bad += 1
        if bad <= 2:
            w, x = next(iter(bc.items()))
            print("  b'->c defect at", L.fmt_st(step.S, U), "->", L.fmt_st(step.T, w), L.show_element(step, U, w, x)[:3])
print("%s%d w%d step %d: 12's G has %d a->c components at %d sampled A-sources; b'->c part of the defect non-zero at %d of %d sampled B_L-sources"
      % (t, rank, node, stepno, ac, min(ns, len(srcsA)), bad, min(ns, len(srcsBL))))
