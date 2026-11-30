"""
22 -- chunked run of the loader's D^2 check (22_load.py, check (4)) for brane files too large for one process:
the sources are split into n slices (source i goes to slice i mod n, so every slice mixes all envelopes and all |U|),
one slice per process; klrw's caches (product_on_basis, the dot action, braid_degree) are cleared every 20 sources.

    sage -python 22_load_chunks.py 22_data/brane_A5_w3.json.gz --slice I/N [--done FILE]

Appends one JSON line {"slice": "I/N", "sources": n, "bad": [...], "seconds": s, "sha256": file hash} to FILE
(default 22_data/loadcheck_<name>.jsonl).  A slice already recorded for the same file hash is skipped.
Uses only 22_load.load and 22_load.dsq_at (the loader, not the builder 22_brane.py).
"""
import os
import sys
import json
import time
import hashlib
import importlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
LD = importlib.import_module("22_load")


def main():
    path = sys.argv[1]
    a = sys.argv[2:]
    i, n = [int(x) for x in a[a.index("--slice") + 1].split("/")]
    name = os.path.basename(path).replace(".json.gz", "")
    done = a[a.index("--done") + 1] if "--done" in a else os.path.join(HERE, "22_data", "loadcheck_%s.jsonl" % name)
    with open(path, "rb") as fh:
        sha = hashlib.sha256(fh.read()).hexdigest()
    if os.path.exists(done):
        for line in open(done):
            r = json.loads(line)
            if r["slice"] == "%d/%d" % (i, n) and r["sha256"] == sha:
                print("slice %d/%d already recorded: %d sources, %d bad" % (i, n, r["sources"], len(r["bad"])), flush=True)
                return
    t0 = time.time()
    L = LD.load(path)
    K = L["K"]
    srcs = [p["id"] for p in L["proj"] if p["id"] % n == i]
    print("%s: slice %d/%d, %d of %d sources [load %.0fs]" % (name, i, n, len(srcs), len(L["proj"]), time.time() - t0), flush=True)
    bad = []
    tl = time.time()
    for j, s in enumerate(srcs):
        if j % 20 == 0:
            for c in ("product_on_basis", "braid_degree"):
                try:
                    getattr(K, c).clear_cache()
                except AttributeError:
                    pass
            try:
                K.right_base_action._act_on_bases_.clear_cache()
            except AttributeError:
                pass
        if LD.dsq_at(L, s):
            bad.append(s)
        if time.time() - tl > 600:
            tl = time.time()
            print("   %d of %d sources done, %d bad [%.0fs]" % (j + 1, len(srcs), len(bad), time.time() - t0), flush=True)
    with open(done, "a") as fh:
        fh.write(json.dumps(dict(slice="%d/%d" % (i, n), sources=len(srcs), bad=bad, seconds=round(time.time() - t0), sha256=sha)) + "\n")
    print("slice %d/%d: D^2 = 0 from the file alone: %s at %d sources [%.0fs]" % (
        i, n, "PASS" if not bad else "FAIL at %d" % len(bad), len(srcs), time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
