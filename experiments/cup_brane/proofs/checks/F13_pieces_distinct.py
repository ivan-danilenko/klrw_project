"""
F13 (fixer of 13 after R13): how many of the 89 stored 08 pieces run in 13 §4.3 are distinct?

Two piece files are the same piece if they have the same Cartan type and red colour, the same vertex set, and the
word of one is a prefix of the word of the other (then every vertex avoids the extra slots, which are spectators
outside every vertex, and the recursion computes the same components).  Pure python, reads the json files only.

    python3 F13_pieces_distinct.py
"""
import json, os, re
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "08_data", "pieces08")
FAMS = ("A7w4_16", "D6w6_14", "D6w6_15", "E6w1_15", "E6w1_16", "E7w7_16", "E7w7_17")
# the 14 failures of summary_v6.txt (13 §4.3)
FAIL = {"D6w6_14__4-7-10-12-13-14", "D6w6_14__7-9-10-12-13-14", "D6w6_15__4-7-10-12-13-14", "D6w6_15__4-7-12-13-14-15",
        "E6w1_15__1-7-11-12-14-15", "E6w1_15__4-7-11-12-14-15", "E6w1_15__7-11-12-14-15", "E6w1_16__4-7-11-12-14-15",
        "E6w1_16__7-11-12-14-15-16", "E6w1_16__7-11-12-14-15", "E7w7_16__10-11-12-14-15-16", "E7w7_16__10-11-12-15-16",
        "E7w7_16__5-10-11-12-15-16", "E7w7_17__10-11-12-15-16"}
INCOMPLETE = {"E6w1_16__7-8-11-13-14-15"}
files = sorted(f for f in os.listdir(D) if f.endswith(".json") and f.split("__")[0] in FAMS)
groups = defaultdict(list)
for f in files:
    d = json.load(open(os.path.join(D, f)))
    verts = frozenset(frozenset(v) for v in d["vertices"])
    used = max((max(v) for v in verts if v), default=0)
    key = (tuple(d["cartan_type"]), d["red"], tuple(d["word"][:used]), verts)
    groups[key].append(f[:-5])
print("piece files: %d; distinct pieces: %d" % (len(files), len(groups)))
dups = [g for g in groups.values() if len(g) > 1]
print("pieces occurring under two names: %d" % len(dups))
for g in dups:
    print("   " + " = ".join(g) + ("   [FAIL]" if g[0] in FAIL else ""))
fails = {k for k, g in groups.items() if any(x in FAIL for x in g)}
inc = {k for k, g in groups.items() if any(x in INCOMPLETE for x in g)}
print("failing files: %d; distinct failing pieces: %d" % (len(FAIL), len(fails)))
print("distinct pieces without a failure: %d (the incomplete run %s is the same piece as a passing one: %s)"
      % (len(groups) - len(fails), sorted(INCOMPLETE)[0], all(len(groups[k]) > 1 for k in inc)))
for k, g in groups.items():
    if k in fails:
        print("   fail: %s" % " = ".join(g))
