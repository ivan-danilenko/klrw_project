#!/usr/bin/env python3
"""
29 -- leading states (variant V2) for several alphabet orders on I; keeps those with G_ss free of negative degrees.
    python3 29_leadvar.py CASE --norders K --seed S --out PATH [--all]
Output: json {"left": [{"state": ..., "order": ..., "label": ...}]} (the format 29_complete.py --extra reads).
Orders: the natural one, its reverse, then K-2 random orders (seeded).
"""
import os, sys, json, random, importlib
from collections import Counter
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
W = importlib.import_module("26_whole"); L = importlib.import_module("29_lib"); KM = importlib.import_module("26_kern")
FM = importlib.import_module("29_fam"); log = FM.log

a = sys.argv[1:]
name = a[0]
K = int(a[a.index("--norders") + 1]); seed = int(a[a.index("--seed") + 1]); out = a[a.index("--out") + 1]
case = W.Case(name); R = L.Root(case); KN = KM.Kernel(case, threads=4)
n = R.n
orders = [tuple(range(1, n + 1)), tuple(range(n, 0, -1))]
rnd = random.Random(seed)
while len(orders) < K:
    o = list(range(1, n + 1)); rnd.shuffle(o); o = tuple(o)
    if o not in orders:
        orders.append(o)
labs = R.labels()
seen = {}
for o in orders:
    st = [R.lead_state(l, "V2", o) for l in labs]
    new = [(s, l) for s, l in zip(st, labs) if s not in seen]
    if not new:
        log("order %s: nothing new" % (o,)); continue
    ss = [s for s, _ in new]
    enc = KN.encode(ss); ar = np.arange(len(ss))
    low, cnt = KN.counts(enc, (ar, ar), 0, eoff=-24)
    k = 0
    for (s, l), lo in zip(new, low):
        if lo == 0:
            seen[s] = (o, l); k += 1
        else:
            seen[s] = None
    log("order %s: %d new states, %d with G_ss free of negative degrees; total kept %d" % (
        o, len(new), k, sum(1 for v in seen.values() if v)))
rows = [dict(state=case.fmt(s), order=list(v[0]), label=[R.fmt_g(v[1][0]), R.fmt_g(v[1][1]),
             [R.fmt_g(R.roots[r]) for r in v[1][3]]]) for s, v in seen.items() if v]
json.dump(dict(case=name, orders=[list(o) for o in orders], left=rows), open(out, "w"))
log("written %s: %d states" % (out, len(rows)))
