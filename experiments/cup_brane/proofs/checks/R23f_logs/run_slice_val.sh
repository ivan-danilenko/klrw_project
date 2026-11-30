#!/bin/bash
# validation of R23f_cells.py --slice against the runs without slice (same cells), one job
cd "$(dirname "$0")/.."
for S in 12 13 14 23 24 34; do sage -python R23f_cells.py 2 4 $S --slice --json R23f_data/slice_2_4_$S.json | grep RESULT; done
for S in 35 45; do sage -python R23f_cells.py 2 5 $S --slice --json R23f_data/slice_2_5_$S.json | grep RESULT; done
for S in 145 246 256; do sage -python R23f_cells.py 3 6 $S --slice --json R23f_data/slice_3_6_$S.json | grep RESULT; done
python3 - <<'PY'
import json, glob, os
from collections import Counter
ok = 0; tot = 0
for f in sorted(glob.glob("R23f_data/slice_*.json")):
    a = json.load(open(f)); b = json.load(open(f.replace("slice_", "cells_")))
    ka = Counter((tuple(sorted(c["fixed"])), c["dimK"]) for c in a["comps"])
    kb = Counter((tuple(sorted(c["fixed"])), c["dimK"]) for c in b["comps"])
    tot += 1; ok += (ka == kb)
    print(f, "keys equal to the run without slice:", ka == kb, sum(ka.values()))
print("slice validation: %d of %d cells identical" % (ok, tot))
PY
