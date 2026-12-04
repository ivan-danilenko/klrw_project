"""
39 -- merge the per-range outputs of 39_rel.py (scratch PARTS/<case>_rel[_tag]/<lo>_<hi>.json.gz) into one relation file
39_data/rel_<case>.json.gz in the format of 36's relation files ({"mids": {"T,V": [U...]}, "rel": {"T,V": [[[U, c], ...],
...]}}, Phi normalisation), check that every block of the case is present exactly once, and sum the statistics.

    python3 39_merge.py CASE [--tag NAME] [--out NAME]
"""
import os
import sys
import json
import gzip
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
SCRATCH = "/private/tmp/claude-501/-Users-marco-Documents--research-klrw-project/74b900cf-f14a-404c-8ada-376dc11468cc/scratchpad"


def main():
    case = sys.argv[1]
    tag = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else ""
    outn = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else "rel_%s" % case
    d = os.path.join(SCRATCH, "39_parts", "%s_rel%s" % (case, ("_" + tag) if tag else ""))
    files = sorted(os.listdir(d), key=lambda f: int(f.split("_")[0]))
    stat = Counter()
    mids, rel, kinds = {}, {}, {}
    extra = defaultdict(dict)
    covered = []
    for f in files:
        x = json.load(gzip.open(os.path.join(d, f), "rt"))
        covered.append((x["lo"], x["hi"]))
        for k, v in x["stat"].items():
            stat[k] += v
        for key, rec in x["res"].items():
            assert key not in mids, ("block twice", key)
            Us = rec["m"]
            mids[key] = Us
            rel[key] = [[[U, c] for U, c in zip(Us, row) if c != "0"] for row in rec["r"]]
            kinds[key] = rec["k"]
            for fld in ("HI", "idsame", "cert", "rank", "b", "bfull"):
                if fld in rec:
                    extra[fld][key] = rec[fld]
    covered.sort()
    gaps = [(a, b) for (a, b), (c, _) in zip(covered, covered[1:]) if b != c]
    tl = json.load(open(os.path.join(HERE, "26_data", "terms_%s.json" % case)))
    n = len(tl["types"])
    print("files %d, type ranges %s ... %s, gaps %s, covers 0..%d of %d" % (len(files), covered[0], covered[-1], gaps,
                                                                           covered[-1][1], n))
    print("blocks %d (by kind %s)" % (len(mids), dict(Counter(kinds.values()))))
    for k, v in sorted(stat.items()):
        if "coordinate value" in k:
            continue
        print("   %9d  %s" % (v, k))
    vals = Counter()
    for k, v in stat.items():
        if "coordinate value" in k:
            vals[k] += v
    print("coordinate values: %s" % dict(vals))
    out = dict(case=case, source="39_rel.py (local pipeline, Phi normalisation)", mids=mids, rel=rel, kinds=kinds,
               extra=extra, stat=dict(stat))
    p = os.path.join(HERE, "39_data", outn + ".json.gz")
    with gzip.open(p, "wt") as fh:
        json.dump(out, fh)
    print("wrote", p, "(%.1f MB)" % (os.path.getsize(p) / 1e6))


if __name__ == "__main__":
    main()
