import sys, glob, json, importlib
sys.path.insert(0, "/Users/marco/Documents/-research/klrw_project/experiments/cup_brane/proofs/checks")
L = importlib.import_module("17_lib"); T = importlib.import_module("16_lib"); L6 = importlib.import_module("06_lib")
REF = importlib.import_module("17_rule_e_fit")
from collections import defaultdict
raw = json.load(open(sys.argv[1])); rl = raw["roles"]
st = L.Stack(raw["ct"], raw["red"], [int(c) for c in raw["word"]])
R = T.map_from_json(st.O, raw["R"])
roles = [k for k in ("a1","z1","z0","y","a","z") if rl.get(k)]
others = [s for s in range(1, st.m) if s not in [rl[k] for k in roles]]
seen = defaultdict(set)
for I, row in R.items():
    for K, el in row.items():
        for sigma, wd, cf in L6.terms_of(st.S, I, K, el):
            sh = REF.shape_name(rl, I, sigma, K)
            seen[sh].add(" ".join("%s%s" % (k, "u" if rl[k] in I else "d") for k in roles) + " | " + "".join("u" if s in I else "d" for s in others))
print(raw["word"], rl, "others", others)
for sh in sorted(seen):
    cl = sorted(set(x.split(" | ")[0] for x in seen[sh]))
    print(" ", sh, len(seen[sh]), cl)
