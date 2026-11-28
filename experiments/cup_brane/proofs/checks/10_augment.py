"""
10 -- add the self-describing fields (elements, cartan, red, less, chains, ideals) to step-local
records written before they existed.   sage -python 10_augment.py FILE.json ...
"""
import sys, os, json, importlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("10_lib")
cases = {}
for path in sys.argv[1:]:
    r = json.load(open(path))
    if "less" in r:
        continue
    name = r["case"].replace("_tree", "")
    if name not in cases:
        cases[name] = L.Case(name)
    C = cases[name]
    k = r["step"]
    r.update(elements=[(p, C.colour[p]) for p in C.elems], cartan=list(C.cartan),
             red=[int(C.lf.node), int(C.rf.node)], less=sorted([list(x) for x in C.less]),
             chains={str(j): [C.info[j][0], C.info[j][1]] for j in [k] + C.covers(k)},
             ideals={str(j): sorted(C.ideal[j]) for j in [k] + C.covers(k)})
    r.setdefault("ideal_source", sorted(C.ideal[k]))
    json.dump(r, open(path, "w"), indent=1)
    print("augmented", os.path.basename(path))
