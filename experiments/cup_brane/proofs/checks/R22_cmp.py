"""
R22 -- compare two 22 brane files term by term (plain JSON, no klrw):

    python3 R22_cmp.py A.json.gz B.json.gz

Reports: identical projectives (k, U, h, state, eq)?  identical envelope entries?  identical module maps / rescalings?
gluing entries: identical / differing, by pair (k, m) and order.
"""
import sys
import json
import gzip
from collections import Counter


def read(p):
    with gzip.open(p, "rt") as fh:
        return json.load(fh)


def canon_terms(ts):
    return sorted((tuple(w), tuple(sorted(m.items())), c) for w, m, c in ts)


def main(a, b):
    A, B = read(a), read(b)
    keyp = lambda p: (p["k"], tuple(p["U"]), p["h"], tuple(p["state"]), tuple(sorted(p["eq"].items())))
    pa, pb = [keyp(p) for p in A["projectives"]], [keyp(p) for p in B["projectives"]]
    print("projectives: %d vs %d, identical (same order): %s" % (len(pa), len(pb), pa == pb))
    ida = {i: (p["k"], tuple(p["U"])) for i, p in enumerate(A["projectives"])}
    idb = {i: (p["k"], tuple(p["U"])) for i, p in enumerate(B["projectives"])}
    EA = {(ida[s], ida[t]): canon_terms(ts) for s, t, ts in A["differential"]}
    EB = {(idb[s], idb[t]): canon_terms(ts) for s, t, ts in B["differential"]}
    lev = {int(k): v for k, v in A["levels"].items()}
    env_a = {k: v for k, v in EA.items() if k[0][0] == k[1][0]}
    env_b = {k: v for k, v in EB.items() if k[0][0] == k[1][0]}
    print("envelope entries: %d vs %d, identical: %s" % (len(env_a), len(env_b), env_a == env_b))
    print("module maps identical: %s; rescalings identical: %s" % (A["module_maps"] == B["module_maps"],
                                                                  A["rescaling"] == B["rescaling"]))
    if A["module_maps"] != B["module_maps"]:
        for k in sorted(set(A["module_maps"]) | set(B["module_maps"])):
            if A["module_maps"].get(k) != B["module_maps"].get(k):
                print("   module map %s: %s | %s" % (k, A["module_maps"].get(k), B["module_maps"].get(k)))
    if A["rescaling"] != B["rescaling"]:
        for k in sorted(set(A["rescaling"]) | set(B["rescaling"]), key=int):
            if A["rescaling"].get(k) != B["rescaling"].get(k):
                print("   rescaling S_%s: %s | %s" % (k, A["rescaling"].get(k), B["rescaling"].get(k)))
    glu = set(k for k in EA if k[0][0] != k[1][0]) | set(k for k in EB if k[0][0] != k[1][0])
    same, diff = Counter(), Counter()
    for key in glu:
        km = (key[0][0], key[1][0])
        if EA.get(key) == EB.get(key):
            same[km] += 1
        else:
            diff[km] += 1
    nd = sum(diff.values())
    print("gluing entries: %d in all; identical %d, differing %d" % (len(glu), sum(same.values()), nd))
    if nd:
        byo = Counter()
        for km, v in diff.items():
            byo[lev[km[0]] - lev[km[1]]] += v
        print("   differing entries by order: %s; pairs with a difference: %d of %d" % (
            dict(sorted(byo.items())), len(diff), len(set(diff) | set(same))))
    print("IDENTICAL" if pa == pb and EA == EB and A["module_maps"] == B["module_maps"] else "NOT IDENTICAL")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
