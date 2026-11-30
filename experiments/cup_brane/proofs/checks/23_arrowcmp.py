"""
23 -- pair-by-pair comparison of the computed arrows (23_arrowdump.py output) with the sheaf model's Ext^1 between IC
sheaves (codimension-one inclusions + KL mu-pairs, see 23_arrows.py).

    python3 23_arrowcmp.py A N DUMP.json        (sl_N omega_2)
    python3 23_arrowcmp.py D N DUMP.json        (D_N omega_1)
Pure Python.
"""
import os
import sys
import json
import itertools
import importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fn))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


AR = load("arrows", "23_arrows.py")


def model_and_pairs(kind, n):
    if kind == "A":
        mod = AR.R2.model(n)
        fx = [tuple(AR.M2.fixed_of(t)) for t in mod]
        key = {(tuple(t["loops"]), tuple(sorted(tuple(b) for b in t["blocks"]))): i for i, t in enumerate(mod)}
        pairs = set()
        F = [frozenset(f) for f in fx]
        for i, j in itertools.permutations(range(len(mod)), 2):
            if F[j] < F[i] and mod[j]["dimK"] == mod[i]["dimK"] - 1:
                pairs.add(frozenset((i, j)))
        mu = set()
        for i, t in enumerate(mod):
            if len(t["blocks"]) < 3:
                continue
            for b in t["blocks"]:
                if len(b) == 2:
                    j = key[(tuple(sorted(set(t["loops"]) | set(b))), tuple(sorted(tuple(c) for c in t["blocks"] if c != b)))]
                    mu.add(frozenset((i, j)))
        ext = [(t["codim"], tuple(t["ip"])) for t in mod]
        desc = [("L%s B%s" % ([x + 1 for x in t["loops"]], [[x + 1 for x in b] for b in t["blocks"]])) for t in mod]
    else:
        mod = AR.MD.model(n)
        fx = [tuple(t["fixed"]) for t in mod]
        key = {(tuple(t["F"]), tuple(t["H"]), tuple(sorted(t["blocks"]))): i for i, t in enumerate(mod)}
        F = [frozenset(f) for f in fx]
        pairs = set()
        for i, j in itertools.permutations(range(len(mod)), 2):
            if F[j] <= F[i] and mod[j]["dimK"] == mod[i]["dimK"] - 1 and AR.contained(mod[j], mod[i]):
                pairs.add(frozenset((i, j)))
        mu = set()
        for i, t in enumerate(mod):
            for b in t["blocks"]:
                k = (tuple(sorted(set(t["F"]) | set(b))), tuple(t["H"]), tuple(sorted(c for c in t["blocks"] if c != b)))
                if k in key:
                    mu.add(frozenset((i, key[k])))
        ext = [(t["codim"], tuple(t["ip"])) for t in mod]
        desc = [("F%s H%s B%s" % (t["F"], t["H"], [list(b) for b in t["blocks"]])) for t in mod]
    return mod, fx, ext, pairs, mu, desc


def main():
    kind, n, dump = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    mod, fx, ext, pairs, mu, desc = model_and_pairs(kind, n)
    D = json.load(open(dump))
    idx = {(fx[i], ext[i]): i for i in range(len(mod))}
    assert len(idx) == len(mod), "model components not separated by (fixed set, Ext)"
    tmap = {}
    for T, v in D["types"].items():
        k = (tuple(v["fixed"]), (v["ext"][0], tuple(v["ext"][1])))
        if k not in idx:
            print("type %s not in the model: %s" % (T, k))
            continue
        tmap[int(T)] = idx[k]
    print("types mapped to model components: %d of %d (distinct: %d)" % (len(tmap), len(D["types"]), len(set(tmap.values()))))
    comp = {}
    for T1, T2, d in D["arrows"]:
        comp[(tmap[T1], tmap[T2])] = d
    sym = all(comp.get((j, i)) == d for (i, j), d in comp.items())
    print("computed arrows %d (total dim %d), symmetric under T <-> T': %s" % (len(comp), sum(comp.values()), sym))
    cpairs = set(frozenset(k) for k in comp)
    pred = pairs | mu
    print("predicted pairs: inclusions %d + mu %d = %d; computed pairs %d" % (len(pairs), len(mu), len(pred), len(cpairs)))
    print("  computed and predicted: %d" % len(cpairs & pred))
    for s in sorted(cpairs - pred, key=lambda s: sorted(s)):
        i, j = sorted(s)
        print("  computed, NOT predicted: [%s] (dim %d, %s)  <->  [%s] (dim %d, %s)" % (
            desc[i], mod[i]["dimK"], " ".join(fx[i]), desc[j], mod[j]["dimK"], " ".join(fx[j])))
    for s in sorted(pred - cpairs, key=lambda s: sorted(s)):
        i, j = sorted(s)
        print("  predicted, NOT computed: [%s] (dim %d)  <->  [%s] (dim %d)" % (desc[i], mod[i]["dimK"], desc[j], mod[j]["dimK"]))


if __name__ == "__main__":
    main()
