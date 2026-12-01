#!/usr/bin/env python3
"""
29 -- the labels (gamma, gamma', pi) of the types beyond the first n0 of a family (the D_6 omega_6 types missed by 26's
completion), read from a 29_tri2.py output (label -> type), with statistics: blocks, |gamma|, |gamma'|, number of parts of
pi, maximal root multiplicity and height in pi, and whether the leading state of the label has G_ss with negative degrees.

    python3 29_labels160.py CASE TRI2_OUTPUT N0 [--out PATH]
"""
import os, sys, gzip, json
from collections import Counter

d = json.load(gzip.open(sys.argv[2], "rt"))
n0 = int(sys.argv[3])
labs, rows = d["labels"], d["rows"]
sel = [(l, r) for l, r in zip(labs, rows) if r["type"] is not None and r["type"] >= n0]
allk = Counter(r["K"] for r in rows)
print("labels whose type has index >= %d: %d (of %d labels)" % (n0, len(sel), len(rows)))
ht = lambda x: sum(int(c) for c in x)
st = {k: Counter() for k in ["gamma", "gamma'", "|gamma|,|gamma'|", "parts", "maxmult", "maxheight", "K", "beta=0"]}
for (g1, g2, pi), r in sel:
    st["gamma"][g1] += 1
    st["gamma'"][g2] += 1
    st["|gamma|,|gamma'|"][(ht(g1), ht(g2))] += 1
    st["parts"][len(pi)] += 1
    st["maxmult"][max(Counter(pi).values()) if pi else 0] += 1
    st["maxheight"][max((ht(x) for x in pi), default=0)] += 1
    st["K"][r["K"]] += 1
    st["beta=0"][not pi] += 1
for k, v in st.items():
    print("%-16s %s" % (k, sorted(v.items(), key=lambda kv: -kv[1])[:14]))
print("all labels by K (lowest exponent of G_ss = -2K):", sorted(allk.items()))
if "--out" in sys.argv:
    json.dump([dict(label=l, type=r["type"], K=r["K"], state=r["state"]) for l, r in sel],
              open(sys.argv[sys.argv.index("--out") + 1], "w"), indent=0)
