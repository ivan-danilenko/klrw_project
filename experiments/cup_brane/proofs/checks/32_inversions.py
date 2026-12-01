"""
32 -- arrows of whole types whose move d has same-colour inversions (P32.3, P32.3'): for each, the first whole state s' of
the class of U (26_data/iso_CASE.json.gz) with an inversion-free move from s_T; the constant kappa = Id(stored 2-cycle) /
LR(s_T, s'); counts by (kappa, ncc, run lengths of s_T, of s_U).

    sage -python 32_inversions.py CASE
"""
import sys, json, gzip, importlib, os, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.dirname(os.path.abspath(__file__)))
R31 = importlib.import_module("31_rel"); W = importlib.import_module("26_whole"); LOC = importlib.import_module("32_loc")
LR = importlib.import_module("32_locrule")
from collections import Counter
case = sys.argv[1]
C = W.Case(case)
P0, prods = R31.load_parts(case)
st = P0["states"]; PN = P0["PN"]
L23 = importlib.import_module("23_laur")
terms = json.load(open("26_data/terms_%s.json" % case)); nW = sum(1 for t in terms["types"] if t["member"])
L23.init([C.t, C.n], st[terms["cover_type"]].replace("V", "")); DN = list(L23.DN)
S = lambda X: C.parse(st[X].replace("V", ""))
Lc = LOC.Loc(C, len(S(0)), PN, keep_params=False)
iso = json.load(gzip.open("26_data/iso_%s.json.gz" % case, "rt"))
cls_of = {}
for i, cl in enumerate(iso["classes"]):
    for m in cl: cls_of[W.lexnf(C, C.parse(m))] = i
out = Counter()
for (a, b) in sorted(tuple(x) for x in P0["arrows"]):
    if a >= nW or b >= nW: continue
    sT, sU = S(a), S(b)
    p, info = LR.prediction(Lc, C, sT, sU)
    if not info.get("same_colour_inversions"): continue
    idc = Lc.on_symmetric(Lc.elem_from_prod(sT, prods[(a, b, a)], DN, PN), sT).get(Lc.ident, Lc.F(0))
    for m in iso["classes"][cls_of[W.lexnf(C, sU)]]:
        p2, i2 = LR.prediction(Lc, C, sT, C.parse(m))
        if p2 is None or i2["same_colour_inversions"]: continue
        if not p2 or not idc: break
        r = idc / p2
        k = str(r) if r.numerator().is_constant() and r.denominator().is_constant() else "nc"
        ncc = info["same_colour_inversions"]
        # runs of T and U
        rT = W.runlens(sT); rU = W.runlens(sU)
        out[(k, ncc, rT, rU)] += 1
        if k == "1" and out[(k, ncc, rT, rU)] <= 2: print(a, b, st[a], "|", st[b], "| alt", m)
        break
for k, v in sorted(out.items(), key=str): print(k, v)
