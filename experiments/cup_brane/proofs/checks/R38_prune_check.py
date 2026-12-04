"""
R38 -- validation of R38_lib.id_component_mod (identity-class coefficient with pruning) against the unpruned operator
(op_mod + classes_mod) for Psi_D (delta = 2 self cosets, with and without the left idempotent) at random whole types.

    python3 R38_prune_check.py CASE NTYPES [--seed S]
"""
import os
import sys
import gzip
import json
import random
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R38_lib as L  # noqa: E402


def main():
    name, K = sys.argv[1], int(sys.argv[2])
    seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 3838
    rnd = random.Random(seed)
    cs = L.case(name)
    cl = json.load(gzip.open(os.path.join(HERE, "26_data", "iso_%s.json.gz" % name), "rt"))["classes"]
    st = Counter()
    for i in rnd.sample(range(len(cl)), min(K, len(cl))):
        s = L.parse(cl[i][0])
        n = len(s)
        par = L.ParamsMod(cs, rnd)
        Ps = [L.rand_point_mod(n, rnd) for _ in range(2)]
        for D in L.double_cosets(cs.adj, s, s):
            if D["delta"] != 2:
                continue
            for lg in (False, True):
                sc, gens = L.pushpull_mod(s, s, D["d"], par, left_g=lg)
                a = L.classes_mod(s, L.op_mod(s, gens, Ps, par, sc)).get(tuple(range(n)), [0, 0])
                b = L.id_component_mod(s, gens, Ps, par, sc)
                st["pruned Id = unpruned Id (left idempotent %s): %s" % (lg, "yes" if a == b else "NO")] += 1
            st["non-zero Id"] += any(b)
    print("RESULT %s" % name)
    for k, v in sorted(st.items()):
        print("   %s: %d" % (k, v))


if __name__ == "__main__":
    main()
