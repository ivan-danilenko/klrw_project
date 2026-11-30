"""
R23 (referee) -- from the author's 23_dualall JSON: symmetry of the Koszul block totals, and the graded diagonal blocks
e_T K e_T of the types whose component K is smooth (referee's R23_local classification) versus H^*(K) = IP(K; t^2).
    sage -python R23_diag.py CASE ZF_JSON DUALALL_JSON
"""
import sys, os, json, importlib
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
RL = importlib.import_module("R23_local"); RM = importlib.import_module("R23_match")
case, zfp, dup = sys.argv[1:4]
t, n, N, fl, env_w, comps, local_poly = RL.build(case, zfp)
types = RM.klrw_types(case, env_w)
ko = json.load(open(dup))["koszul"]
tot = lambda a, b: sum(ko.get(str(a), {}).get(str(b), {}).values())
asym = sum(1 for a in types for b in types if tot(a, b) != tot(b, a))
byfix = {}
for i, c in enumerate(comps):
    byfix.setdefault(c["fixed"], []).append(i)
ext_of = lambda c: tuple(sorted((N - c["dim"] + 2 * i, m) for i, m in enumerate(c["ip"]) if m))
ok = bad = 0
for T, ty in types.items():
    cand = [i for i in byfix.get(ty["E_all"], []) if ext_of(comps[i]) == tuple(sorted(ty["ext"].items()))]
    c = comps[cand[0]]
    smooth = all(v == 1 for v in c["a"].values())
    if not smooth:
        continue
    diag = {int(h): m for h, m in ko[str(T)][str(T)].items() if m}
    want = {2 * i: m for i, m in enumerate(c["ip"]) if m}
    if diag == want:
        ok += 1
    else:
        bad += 1
        print("   diagonal mismatch type %s: Koszul %s, H^*(K) %s" % (T, diag, want))
print("%s: Koszul block totals non-symmetric pairs: %d; smooth types with graded diagonal block = H^*(K): %d (mismatch %d)" % (
    case, asym, ok, bad))
