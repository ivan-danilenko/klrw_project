"""
12 section 7: the one adjacent data component where the generator differs from N (sl_5 omega_2,
S_9 -> S_8, the data's chains: type-II interlacing): smallest failing sources of D^2 = 0 and the
term types of N missing from the generator.     python3 12_typeII_fail.py
"""
import os, sys, importlib
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
L = importlib.import_module("12_lib"); DA = importlib.import_module("12_data")
SG = importlib.import_module("12_sigma"); CP = importlib.import_module("12_compare")
for ci, ctx, k, j, p, step, M, n in DA.load_case("A4_w2"):
    if (k, j) != (9, 8):
        continue
    print("chains", step.chains)
    G = SG.SigmaGen(step).G
    nchk, fails = L.check_all(step, G)
    fails.sort(key=lambda f: (len(f[0]), L.fmt_st(step.S, f[0])))
    print("D^2 = 0 fails at %d of %d sources; smallest:" % (len(fails), nchk))
    for U, bad in fails[:2]:
        print("  source", L.fmt_st(step.S, U), "-", len(bad), "defect components")
    res, oA, oB = CP.compare(step, G, lambda U: M.get(U, {}), tree=False)
    print("vs N:", {a: b for a, b in res.items() if a != "ratios"})
    print("only in N:", dict(CP.term_names(step, oB, lambda U: M.get(U, {}))))
    print("only in generator:", dict(CP.term_names(step, oA, G)))
