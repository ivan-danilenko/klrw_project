"""
R41 -- a stratified random sample of relation blocks of a case, chosen with MY seed (independent of 39's and 41's
choices).  Kinds: W (T != V whole, all middles whole), Wc (T != V whole, some middle a complement), D (T = V whole),
CT (T complement, V whole), CV (T whole, V complement), CC (T != V both complements), Cdiag (T = V complement).
Per kind: half uniformly, half among the 10 % largest blocks (by the number of middles).

    python3 R41_sample.py CASE SEED OUTFILE W=500 Wc=300 ...
"""
import os
import sys
import json
import gzip
import random
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R41_eng as E  # noqa: E402


def main():
    case, seed, outp = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    want = {kv.split("=")[0]: int(kv.split("=")[1]) for kv in sys.argv[4:]}
    tl = E.jload(os.path.join(HERE, "26_data", "terms_%s.json" % case))
    whole = [bool(t["member"]) for t in tl["types"]]
    rel = E.jload(os.path.join(HERE, "39_data", "rel_%s.json.gz" % case))
    by = defaultdict(list)
    for key, mids in rel["mids"].items():
        T, V = map(int, key.split(","))
        if T == V:
            kind = "D" if whole[T] else "Cdiag"
        elif whole[T] and whole[V]:
            kind = "W" if all(whole[int(u)] for u in mids) else "Wc"
        elif not whole[T] and whole[V]:
            kind = "CT"
        elif whole[T] and not whole[V]:
            kind = "CV"
        else:
            kind = "CC"
        by[kind].append((len(mids), T, V))
    rng = random.Random(seed)
    blocks = []
    kinds = {}
    for kind in sorted(by):
        L = sorted(by[kind])
        m = want.get(kind, 0)
        big = L[int(0.9 * len(L)):]
        ch = set()
        for x in rng.sample(L, min(len(L), m - m // 2)):
            ch.add(x)
        rest = [x for x in big if x not in ch]
        for x in rng.sample(rest, min(len(rest), m // 2)):
            ch.add(x)
        for (n, T, V) in sorted(ch, key=lambda x: (x[1], x[2])):
            blocks.append((T, V))
            kinds["%d,%d" % (T, V)] = kind
        print("%-6s %8d blocks in the file, %4d sampled (largest n in the file %d)" % (kind, len(L), len(ch), L[-1][0]))
    rng.shuffle(blocks)
    with gzip.open(outp, "wt") as f:
        json.dump(dict(case=case, seed=seed, want=want, blocks=blocks, kind=kinds), f)
    print("wrote", outp, len(blocks), "blocks")


if __name__ == "__main__":
    main()
