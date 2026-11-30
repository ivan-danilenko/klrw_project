"""
R23d -- the representative-state rule of 23 section 16.1 ("dim K_T black strands between the two red strands"): does it
hold for every summand of 21_data/minres_A3_w2.json, or only for the representatives chosen by 23_closedA3.py?
    python3 R23d_repstates.py
"""
import json, os
from collections import Counter, defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
C = json.load(open(os.path.join(HERE, "23_data", "closed_A3_w2.json")))
M = json.load(open(os.path.join(HERE, "21_data", "minres_A3_w2.json")))
DIM = {"X": 4, "D": 3, "Q": 2, "A": 2, "B": 2, "C": 1, "p": 0}
comp_of = {v["type21"]: n for n, v in C["types"].items()}
res = Counter()
bytype = defaultdict(set)
for s in M["summands"]:
    n = comp_of[s["type"]]
    toks = s["state"].split()
    reds = [i for i, t in enumerate(toks) if t.startswith("W")]
    k = reds[1] - reds[0] - 1
    ok = (k == DIM[n[0]])
    kind = "e_s" if (len(s["idempotent"]) == 1 and not s["idempotent"][0]["word"]) else "Serre"
    res[(ok, kind)] += 1
    bytype[n].add((s["state"], k, s["h"], kind))
print("21 minres summands: (rule holds, idempotent kind): %s" % dict(res))
bad = {n: sorted(v) for n, v in bytype.items() if any(k != DIM[n[0]] for (_, k, _, _) in v)}
print("types with a summand violating the rule: %d" % len(bad))
for n, v in sorted(bad.items())[:12]:
    print("  ", n, "dim", DIM[n[0]], v)
nstates = Counter(len(set(x[0] for x in v)) for v in bytype.values())
print("distinct states per type in 21's minres: %s" % dict(nstates))
