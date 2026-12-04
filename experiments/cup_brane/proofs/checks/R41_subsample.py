"""
R41 -- a sub-sample of a sample file (for the equivalence test of the memo in R41_eng.Eng.pb, and for splitting parts):
blocks[part::k][:count] (count = all if omitted), with the same 'kind' table and seed.

    python3 R41_subsample.py IN OUT part k [count]
"""
import sys
import json
import gzip


def main():
    src, dst, part, k = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    cnt = int(sys.argv[5]) if len(sys.argv) > 5 else None
    d = json.load(gzip.open(src, "rt"))
    bl = d["blocks"][part::k]
    if cnt is not None:
        bl = bl[:cnt]
    keys = set("%d,%d" % (b[0], b[1]) for b in bl)
    out = dict(d)
    out["blocks"] = bl
    out["kind"] = {kk: v for kk, v in d["kind"].items() if kk in keys}
    out["subsample_of"] = [src, part, k, cnt]
    with gzip.open(dst, "wt") as f:
        json.dump(out, f)
    print("wrote %s: %d blocks (part %d of %d of %s, first %s)" % (dst, len(bl), part, k, src, cnt))


if __name__ == "__main__":
    main()
