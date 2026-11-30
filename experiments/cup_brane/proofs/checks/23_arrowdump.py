"""
23 -- dump the arrows (dim B_1(T, T') in normalised degree 1, 21_top.run unchanged) together with, for every type, its
envelope set (-> fixed points) and its Ext polynomial, so that 23_arrowcmp.py can compare arrows pair by pair with the
sheaf model.

    sage -python 23_arrowdump.py 15_data/brane_D4_w1.json OUT.json [--seed S] [--p P]
"""
import os
import sys
import json
import ast
import importlib
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
TOP = importlib.import_module("21_top")
FX = importlib.import_module("23_fixed")


def main():
    path, out = sys.argv[1], sys.argv[2]
    seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 11
    p = int(sys.argv[sys.argv.index("--p") + 1]) if "--p" in sys.argv else 2147483629
    R = TOP.run(path, seed=seed, p=p)
    br = json.load(open(path))
    ct = ast.literal_eval(br["cartan"]) if isinstance(br["cartan"], str) else br["cartan"]
    elements = dict(ast.literal_eval(br["elements"]) if isinstance(br["elements"], str) else br["elements"])
    ideals = ast.literal_eval(br["ideals"]) if isinstance(br["ideals"], str) else br["ideals"]
    kL = int(br["kL"])
    wt = {int(k): FX.wlabel(FX.weight_of_ideal(ct, kL, [elements[q] for q in J]), ct) for k, J in ideals.items()}
    env = defaultdict(set)
    for v in R["verts"]:
        for (_, T, a) in R["summ"][v]:
            env[T].add(v[0])
    ext = defaultdict(dict)
    for (T, a), c in R["result"].items():
        for h, m in c.items():
            ext[T][h] = ext[T].get(h, 0) + m
    types = {}
    for T in env:
        if not ext.get(T):
            continue
        h0 = min(ext[T])
        co = [0] * ((max(ext[T]) - h0) // 2 + 1)
        for h, m in ext[T].items():
            co[(h - h0) // 2] += m
        types[T] = {"fixed": sorted(wt[k] for k in env[T]), "ext": [h0, co]}
    arrows = [[T1, T2, int(d)] for (T1, T2), d in R["B1"].items() if d and T1 in types and T2 in types]
    json.dump({"types": {str(k): v for k, v in types.items()}, "arrows": arrows}, open(out, "w"), indent=0)
    print("types %d, arrows %d (total dim %d)" % (len(types), len(arrows), sum(a[2] for a in arrows)))


if __name__ == "__main__":
    main()
