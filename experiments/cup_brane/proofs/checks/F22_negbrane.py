"""
F22 (fixer of R22) -- negative controls at the level of brane FILES ("a brane with one gluing component removed must
fail"): writes corrupted copies of a 22 brane file to F22_data/neg/ (plain JSON, no klrw):

  drop1 : every entry of one first-order gluing component g_km (J_k = J_m + {p}) removed
  drop2 : every entry of one second-order gluing component removed (the one with the most terms)

Expected: the loader's D^2 check (22_load.py --check all) FAILS on both; the module complex (F22_modcx.py) fails on
drop1 at some class (the generator G_km(0 -> 0) is gone) and does NOT see drop2 (the module complex only involves the
first-order generators: Lemma 3.1 presupposes D^2 = 0, which is checked separately).

    python3 F22_negbrane.py 22_data/brane_A3_w2_r2.json.gz
"""
import os
import sys
import json
import gzip
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))


def main(path):
    raw = json.load(gzip.open(path, "rt"))
    proj = raw["projectives"]
    level = {int(k): v for k, v in raw["levels"].items()}
    comp = Counter()
    for s, t, terms in raw["differential"]:
        k, m = proj[s]["k"], proj[t]["k"]
        if k != m:
            comp[(k, m)] += len(terms)
    first = sorted(km for km in comp if level[km[0]] - level[km[1]] == 1)
    second = sorted((km for km in comp if level[km[0]] - level[km[1]] == 2), key=lambda km: (-comp[km], km))
    os.makedirs(os.path.join(HERE, "F22_data", "neg"), exist_ok=True)
    out = []
    for kind, km in (("drop1", first[len(first) // 2]), ("drop2", second[0])):
        r2 = dict(raw)
        r2["differential"] = [e for e in raw["differential"] if (proj[e[0]]["k"], proj[e[1]]["k"]) != km]
        r2["tag"] = "neg_%s_%s_%d_%d" % (raw["tag"], kind, km[0], km[1])
        r2["negative_control"] = "component S_%d -> S_%d (order %d, %d terms) removed" % (
            km[0], km[1], level[km[0]] - level[km[1]], comp[km])
        p = os.path.join(HERE, "F22_data", "neg", "brane_%s.json.gz" % r2["tag"])
        with gzip.open(p, "wt") as fh:
            json.dump(r2, fh, separators=(",", ":"))
        print("%s: %s -> %s" % (kind, r2["negative_control"], os.path.relpath(p, HERE)))
        out.append(p)
    return out


if __name__ == "__main__":
    main(sys.argv[1])
