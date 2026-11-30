"""
R23 (referee) -- exact comparison of the referee's components (R23_zerofibre.py) with the author's (23_gt.py / 23_gtD.py):
equality of the reduced Groebner bases of the homogeneous ideals of the closures K (same ring, same order; the author's
type-A Pluecker names are 0-based, translated to the referee's 1-based names).  Pure Python.
    python3 R23_sameideals.py A|D REFEREE_JSON AUTHOR_JSON
"""
import sys
import re
import json
typ, me, au = sys.argv[1], json.load(open(sys.argv[2])), json.load(open(sys.argv[3]))
mine = set(tuple(sorted(c["ideal"])) for c in me)
if typ == "A":
    ren = lambda s: re.sub(r"p(\d)(\d)", lambda m: "p%d%d" % (int(m.group(1)) + 1, int(m.group(2)) + 1), s)
    theirs = set(tuple(sorted(ren(f) for f in c["plucker"])) for c in au)
else:
    theirs = set(tuple(sorted(c["ideal"])) for c in au)
print("%s: referee %d, author %d components; identical ideals: %d; sets equal: %s" % (
    sys.argv[2], len(mine), len(theirs), len(mine & theirs), mine == theirs))
