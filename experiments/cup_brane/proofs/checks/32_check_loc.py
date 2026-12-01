"""
32 -- validation of the localized polynomial representation 32_loc.py against klrw's products (stored 2-path products of
26_koszul4 / 31_prod): for random 2-paths T -> U -> V, operator(stored product) = operator(alpha_TU) then operator(alpha_UV).
Negative control: 2 x (composite) against the product must be detected.

    sage -python 32_check_loc.py CASE PARAMS(0|1) NSAMPLE
"""
import sys, json, importlib, random, time
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
R31 = importlib.import_module("31_rel"); W = importlib.import_module("26_whole"); LOC = importlib.import_module("32_loc")
case = sys.argv[1]; keep = sys.argv[2] == "1"
C = W.Case(case)
P0, prods = R31.load_parts(case)
st = P0["states"]; PN = P0["PN"]
L23 = importlib.import_module("23_laur")
terms = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "26_data", "terms_%s.json" % case)))
L23.init([C.t, C.n], st[terms["cover_type"]].replace("V", ""))
DN = list(L23.DN)
s0 = C.parse(st[0].replace("V", ""))
Lc = LOC.Loc(C, len(s0), PN, keep_params=keep)
S = lambda T: C.parse(st[T].replace("V", ""))
keys = sorted(prods)
random.seed(1)
sample = random.sample(keys, min(int(sys.argv[3]), len(keys)))
bad = 0; t0 = time.time()
for (T, U, V) in sample:
    a = Lc.elem_from_json(S(T), P0["arrow_json"]["%d->%d" % (T, U)])
    b = Lc.elem_from_json(S(U), P0["arrow_json"]["%d->%d" % (U, V)])
    ab = Lc.compose(a, b)
    p = Lc.elem_from_prod(S(T), prods[(T, U, V)], DN, PN)
    if Lc.add(ab, p, -1):
        bad += 1
# negative control: wrong order of composition on 2-paths with distinct ends
neg = 0; nn = 0
for (T, U, V) in sample[:50]:
    a = Lc.elem_from_json(S(T), P0["arrow_json"]["%d->%d" % (T, U)])
    b = Lc.elem_from_json(S(U), P0["arrow_json"]["%d->%d" % (U, V)])
    p = Lc.elem_from_prod(S(T), prods[(T, U, V)], DN, PN)
    if not p: continue
    nn += 1
    if Lc.add(Lc.scale(Lc.compose(a, b), 2), p, -1): neg += 1
print(case, "params kept" if keep else "params 1", "products checked", len(sample), "mismatches", bad, "; control (2x product) detected", neg, "of", nn, "%.1fs" % (time.time() - t0))
