"""
F22 (fixer of R22) -- the shape check of 22_load.check_shape (after R22, G2) on brane files WITHOUT building klrw
elements (plain JSON): h = |J_k| + |U|, 2^N distinct vertices per envelope, every entry from S_k to S_m with J_m a
subset of J_k, plus: every entry lowers h by one.  This is the hypothesis "shape" of Lemma 3.1 (22_pipeline.md).

    sage -python F22_shape.py FILE.json.gz [FILE ...]
"""
import os
import sys
import json
import gzip
import importlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
LD = importlib.import_module("22_load")

if __name__ == "__main__":
    allok = True
    for path in sys.argv[1:]:
        raw = json.load(gzip.open(path, "rt"))
        proj = raw["projectives"]
        E = {(s, t): None for s, t, _ in raw["differential"]}
        bad = LD.check_shape(dict(raw=raw, proj=proj, E=E))
        bad += ["entry %d -> %d does not lower h by one" % (s, t) for (s, t) in E if proj[t]["h"] != proj[s]["h"] - 1]
        allok &= not bad
        print("%-40s %d projectives, %d entries: shape %s" % (os.path.basename(path), len(proj), len(E),
                                                             "PASS" if not bad else "FAIL %s" % bad[:3]), flush=True)
    print("ALL PASS" if allok else "SOME FAIL")
