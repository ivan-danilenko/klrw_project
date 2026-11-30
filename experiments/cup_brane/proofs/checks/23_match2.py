"""
23 -- type-by-type comparison of the rank-2 model (23_rank2.py) with the computed types of sl_n omega_2, through
fixed-point sets (23_fixed.py), and with the GT-nilfibre components (23_gt.py JSON).

    python3 23_match2.py N FIXED_JSON [GT_JSON]

For every computed type: the model component with the same fixed-point set (bases of the matroid (L, pi)), and whether
its predicted Ext polynomial t^codim IP(K) equals the computed one.  Lists the model components no type matches.
Pure Python.
"""
import sys
import json
import itertools
import importlib.util
import os

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("rank2", os.path.join(HERE, "23_rank2.py"))
R2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R2)


def fixed_of(t):
    blk = {}
    for j, b in enumerate(t["blocks"]):
        for i in b:
            blk[i] = j
    return tuple(sorted("%d%d" % (a + 1, b + 1) for a, b in itertools.combinations(sorted(blk), 2) if blk[a] != blk[b]))


def main():
    n = int(sys.argv[1])
    data = json.load(open(sys.argv[2]))
    M = R2.model(n)
    byfix = {}
    for t in M:
        f = fixed_of(t)
        assert f not in byfix, "fixed-point set does not determine the model component"
        byfix[f] = t
    if len(sys.argv) > 3:
        gt = json.load(open(sys.argv[3]))
        gtfix = set(tuple(sorted("".join(str(int(i) + 1) for i in ast_t) for ast_t in g["fixed"])) for g in gt)
        print("GT components %d, model components %d, equal fixed-point families: %s" % (
            len(gt), len(M), gtfix == set(byfix)))
    used = set()
    bad = 0
    for d in data:
        f = tuple(d["fixed"])
        t = byfix.get(f)
        if t is None:
            print("  NO MODEL COMPONENT for type %s fixed %s ext %s" % (d["rep"], f, d["ext"]))
            bad += 1
            continue
        if f in used:
            print("  two types with the same fixed-point set %s" % (f,))
            bad += 1
        used.add(f)
        if [t["codim"], t["ip"]] != d["ext"]:
            print("  EXT MISMATCH type %s: model %s, data %s" % (d["rep"], [t["codim"], t["ip"]], d["ext"]))
            bad += 1
    print("n=%d: %d computed types, all matched to distinct model components with equal Ext polynomial: %s" % (
        n, len(data), bad == 0))
    miss = [t for f, t in byfix.items() if f not in used]
    print("model components with no computed type: %d" % len(miss))
    for t in miss:
        print("   loops %s blocks %s dimK %d codim %d IP %s fixed %s" % (
            [i + 1 for i in t["loops"]], [[i + 1 for i in b] for b in t["blocks"]], t["dimK"], t["codim"], t["ip"],
            " ".join(fixed_of(t))))


if __name__ == "__main__":
    main()
