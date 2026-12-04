"""
R41 -- a sample file holding only the named blocks of a sample file (to rerun, with a larger time budget, the blocks
that R41_check.py recorded as SKIPPED), with the same 'kind' table entries and seed.  Every named block must be in the
source sample.

    python3 R41_pick.py IN OUT T1,V1 T2,V2 ...
"""
import sys
import json
import gzip


def main():
    src, dst = sys.argv[1], sys.argv[2]
    want = [tuple(int(t) for t in s.split(",")) for s in sys.argv[3:]]
    d = json.load(gzip.open(src, "rt"))
    have = [tuple(b) for b in d["blocks"]]
    for w in want:
        assert w in have, "block %s not in %s" % (w, src)
    bl = [list(b) for b in have if b in set(want)]
    keys = set("%d,%d" % (b[0], b[1]) for b in bl)
    out = dict(d)
    out["blocks"] = bl
    out["kind"] = {kk: v for kk, v in d["kind"].items() if kk in keys}
    out["picked_from"] = [src, [list(w) for w in want]]
    with gzip.open(dst, "wt") as f:
        json.dump(out, f)
    print("wrote %s: %d blocks %s (picked from %s)" % (dst, len(bl), bl, src))


if __name__ == "__main__":
    main()
