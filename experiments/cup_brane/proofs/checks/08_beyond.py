"""
08 -- summary of the N_T^mon data beyond the first cyclic step (proofs/08_cyclic_normal_form.md, §11).  Pure Python.

    python3 08_beyond.py LISTFILE [...]          (lines TYPE RANK RED WORD; files 08_data/<T><n>_W<red>_<word>_mon_dotted_R3.json)

For w = w'.c (last slot m): kernel dimension of N_T^mon (and the number of pure pair-4-cycles), the
number of terms beyond the tree formula, how many of them lie in C_R -> C_L (they involve the last slot:
the connecting map F of the cone, the object of the recursion), how many fix slot m (inherited from the
prefix: they must equal N_T^mon(w') with an extra strand), and the cyclic configurations through the last
slot (08_dataset.configs_at) by type.
"""
import os
import sys
import json
import itertools
import importlib
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
C8 = importlib.import_module("08_comb")
DS = importlib.import_module("08_dataset")
CV = importlib.import_module("08_coverage")


def summary(t, r, red, w):
    path = os.path.join(HERE, "08_data", "%s%s_W%s_%s_mon_dotted_R3.json" % (t, r, red, w))
    if not os.path.exists(path):
        return None
    data = json.load(open(path))
    W = C8.WordData(data["cartan_type"], data["red"], data["word"])
    m = W.m
    recs, _, _ = DS.records(path)
    inF = sum(1 for x in recs if m in x["src"] and m not in x["tgt"])
    inh = sum(1 for x in recs if x["sigma"][m - 1] == m and ((m in x["src"]) == (m in x["tgt"])))
    types = Counter()
    for k in range(1, m + 1):
        for c in itertools.combinations(range(1, m + 1), k):
            I = frozenset(c)
            if m not in I:
                continue
            for j, F, info in DS.configs_at(W, I):
                if j == m or any(m in p for p in F):
                    types[info["type"]] += 1
    prefix_cyc = C8.WordData(data["cartan_type"], data["red"], data["word"][:-1]).is_cyclic()
    return dict(word=w, red=int(red), type="%s%s" % (t, r), kernel=data.get("kernel_dim", 0),
                pair4cycles=len(CV.pure_pair_cycles(W)), extra=len(recs), in_F=inF, inherited=inh,
                prefix_cyclic=prefix_cyc, configs_through_m=dict(types))


if __name__ == "__main__":
    rows = []
    for lf in sys.argv[1:]:
        for line in open(lf):
            if not line.strip():
                continue
            t, r, red, w = line.split()[:4]
            s = summary(t, r, red, w)
            if s:
                rows.append(s)
                print("%-4s red %d %-10s prefix cyclic %-5s kernel %d (pair-4-cycles %d)  extra %4d  in F %4d  inherited %4d  configs through m %s" % (
                    s["type"], s["red"], s["word"], s["prefix_cyclic"], s["kernel"], s["pair4cycles"], s["extra"], s["in_F"],
                    s["inherited"], s["configs_through_m"]), flush=True)
    json.dump(rows, open(os.path.join(HERE, "08_data", "beyond_summary.json"), "w"), indent=0)
