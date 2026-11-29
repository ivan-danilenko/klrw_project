import sys, glob, json, importlib
sys.path.insert(0, "/Users/marco/Documents/-research/klrw_project/experiments/cup_brane/proofs/checks")
L = importlib.import_module("17_lib"); T = importlib.import_module("16_lib"); L6 = importlib.import_module("06_lib")
REF = importlib.import_module("17_rule_e_fit")
from collections import defaultdict
cond = defaultdict(lambda: None); cnt = defaultdict(int); tot = defaultdict(int)
for path in sorted(glob.glob(sys.argv[1])):
    raw = json.load(open(path)); rl = raw["roles"]
    st = L.Stack(raw["ct"], raw["red"], [int(c) for c in raw["word"]])
    R = T.map_from_json(st.O, raw["R"])
    roles = [k for k in ("a1","z1","z0","y","a","z") if rl.get(k)]
    seen = defaultdict(set)
    for I, row in R.items():
        for K, el in row.items():
            for sigma, wd, cf in L6.terms_of(st.S, I, K, el):
                sh = REF.shape_name(rl, I, sigma, K)
                seen[sh].add(tuple((k, rl[k] in I) for k in roles))
    for sh, S_ in seen.items():
        # constant role states
        const = {k: v for k, v in list(S_)[0] if all(dict(s)[k] == v for s in S_)}
        cond[sh] = const if cond[sh] is None else {k: v for k, v in cond[sh].items() if const.get(k) == v}
        cnt[sh] += len(S_); tot[sh] += 1
for sh in sorted(cond):
    print("%-7s in %d words: constant role states %s; %d role-state classes in total" % (sh, tot[sh], {k: ("in I" if v else "not in I") for k, v in cond[sh].items()}, cnt[sh]))
