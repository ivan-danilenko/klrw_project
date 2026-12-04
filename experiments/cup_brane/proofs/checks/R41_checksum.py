"""
R41 -- totals of my certificate runs (R41_check.py outputs in R41_data/): sums the per-part counters, lists failures and
skipped blocks, and checks that the parts together cover the sample exactly once.

    python3 R41_checksum.py SAMPLEFILE OUT1.json.gz OUT2.json.gz ...
"""
import os
import sys
import json
import gzip
from collections import Counter


def main():
    samp = json.load(gzip.open(sys.argv[1], "rt"))
    allb = [tuple(b) for b in samp["blocks"]]
    st = Counter()
    seen = Counter()
    fails, skipped = [], []
    stages = Counter()
    for p in sys.argv[2:]:
        d = json.load(gzip.open(p, "rt"))
        part, k = d["part"], d["k"]
        mine = allb[part::k]
        got = [(r[0], r[1]) for r in d["recs"]] + [(s[0], s[1]) for s in d.get("skipped", [])]
        print("%s: part %d of %d: %d blocks in the part, %d records, %d skipped, %d failures" % (
            os.path.basename(p), part, k, len(mine), len(d["recs"]), len(d.get("skipped", [])), len(d["fails"])))
        assert sorted(got) == sorted(mine), "records do not match the part"
        for b in mine:
            seen[b] += 1
        st.update(d["stat"])
        fails += d["fails"]
        skipped += d.get("skipped", [])
        for r in d["recs"]:
            stages[(r[2], r[7])] += 1
    print("sample blocks %d; covered exactly once: %s; missing %d" % (
        len(allb), all(seen[b] == 1 for b in allb) and len(seen) == len(set(allb)), sum(1 for b in allb if seen[b] == 0)))
    for kk in sorted(st):
        print("   %8d  %s" % (st[kk], kk))
    print("stages reached (kind, stage): %s" % dict(stages))
    print("failures: %d %s" % (len(fails), fails[:20]))
    print("skipped: %d %s" % (len(skipped), skipped))


if __name__ == "__main__":
    main()
