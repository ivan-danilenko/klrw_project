import sys, glob, json, importlib
sys.path.insert(0, "/Users/marco/Documents/-research/klrw_project/experiments/cup_brane/proofs/checks")
L = importlib.import_module("17_lib"); T = importlib.import_module("16_lib"); L6 = importlib.import_module("06_lib")
REF = importlib.import_module("17_rule_e_fit"); RF = importlib.import_module("17_rule_e_formula")
from collections import Counter
raw = json.load(open(sys.argv[1])); rl = raw["roles"]
E = RF.RuleE(raw["ct"], raw["red"], [int(c) for c in raw["word"]], z=rl["z"])
st = E.st
R = T.map_from_json(st.O, raw["R"])
diff = Counter()
for I in st.CL():
    d = T.addrows(E.R(I), R.get(I, {}), coeffs=[1, -1])
    for K, el in d.items():
        for sigma, wd, cf in L6.terms_of(st.S, I, K, el):
            sh = REF.shape_name(E.rl, I, sigma, K)
            states = " ".join("%s%s" % (k, "u" if E.rl[k] in I else "d") for k in ("a1","z1","z0","y","a","z") if E.rl.get(k))
            diff[(sh, states, str(cf.factor()))] += 1
print("roles formula", E.rl, "stored", rl)
for k, v in sorted(diff.items()):
    print(v, k)
