"""
41 -- totals of the decisive run: reads the job file, checks that every chunk's log ends with "# watchdog: exit 0" and
carries the prediction file's SHA-256, reads every chunk's output (41_parts/<case>_cert/<lo>_<hi>.json.gz), and checks
  * every first type 0..n-1 is covered exactly once, the blocks are exactly the keys of the stored relation file (no
    block missing, none twice), all chunks used the same relation file (SHA-256) and the same points;
  * per block: (a) rank >= b, (b) exact vanishing, (c) dim R~ = n - b; no rank bound > b.
Prints totals by kind and by stage; lists every block not certified; writes 41_data/cert_<case>_summary.json.

    python3 41_aggregate.py JOBFILE PREDFILE
"""
import os
import re
import sys
import json
import importlib
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("41_lib")


def main():
    jobfile, predfile = sys.argv[1], sys.argv[2]
    pred_sha = L.sha(predfile)
    chunks = []
    for line in open(jobfile):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, mem, to, cmd = line.split("|", 3)
        m = re.search(r"41_cert\.py (\S+) --types (\d+):(\d+)", cmd)
        chunks.append((name, m.group(1), int(m.group(2)), int(m.group(3))))
    case = chunks[0][1]
    st = Counter()
    tot = Counter()
    seen = set()
    types = Counter()
    fails = []
    shas = set()
    pts = set()
    logs_ok = 0
    for (name, c, lo, hi) in chunks:
        assert c == case
        lg = open(os.path.join(L.LOGS, name)).read()
        ok = lg.rstrip().splitlines()[-1].startswith("# watchdog: exit 0 ") and ("SHA-256 %s" % pred_sha) in lg
        logs_ok += int(ok)
        if not ok:
            st["chunk logs NOT ending with exit 0 or without the prediction SHA"] += 1
            print("BAD LOG", name)
        d = L.jload(os.path.join(L.PARTS, "%s_cert" % case, "%d_%d.json.gz" % (lo, hi)))
        assert (d["lo"], d["hi"]) == (lo, hi)
        shas.add(d["rel_sha"])
        pts.add(json.dumps([d["V1"], d["VD"]], sort_keys=True))
        for k, v in d["stat"].items():
            tot[k] += v
        for t in range(lo, hi):
            types[t] += 1
        for r in d["recs"]:
            T, V, kind, n, b, rk, nrel, ca, cb, cc = r
            key = (T, V)
            if key in seen:
                st["blocks seen twice"] += 1
            seen.add(key)
            st["blocks"] += 1
            st["blocks of kind %s" % kind] += 1
            ok = ca and cb and cc
            st["CERTIFIED R~ = R: %s" % bool(ok)] += 1
            st["(a) %s" % bool(ca)] += 1
            st["(b) %s" % bool(cb)] += 1
            st["(c) %s" % bool(cc)] += 1
            st["rank bound > b (IMPOSSIBLE)"] += int(rk > b)
            st["2-paths"] += n
            st["relation rows"] += nrel
            if not ok or rk > b:
                fails.append(r)
    rel = L.jload(os.path.join(L.DATA39, "rel_%s.json.gz" % case))
    keys = set(tuple(int(x) for x in k.split(",")) for k in rel["mids"])
    C = L.CaseData(case)
    st["types covered exactly once: %s" % (sorted(types) == list(range(C.n)) and set(types.values()) == {1})] += 1
    st["blocks = keys of the stored relation file: %s" % (seen == keys)] += 1
    st["stored blocks missing"] += len(keys - seen)
    st["blocks not in the stored file"] += len(seen - keys)
    st["one relation file (SHA-256) in all chunks: %s" % (len(shas) == 1)] += 1
    st["the same points in all chunks: %s" % (len(pts) == 1)] += 1
    st["chunk logs ending with exit 0 and carrying the prediction SHA"] += logs_ok
    st["chunks"] += len(chunks)
    L.log("RESULT %s decisive run (%d chunks; prediction file SHA-256 %s; relation file SHA-256 %s):" % (
        case, len(chunks), pred_sha, sorted(shas)))
    for k, v in sorted(st.items()):
        L.log("   %9d  %s" % (v, k))
    L.log("totals of the chunks' statistics (by kind and stage):")
    for k, v in sorted(tot.items()):
        L.log("   %9d  %s" % (v, k))
    L.log("blocks NOT certified or with rank bound > b: %d" % len(fails))
    for f in fails[:500]:
        L.log("   %s" % (f,))
    L.jdump(dict(case=case, pred_sha=pred_sha, rel_sha=sorted(shas), summary=dict(st), totals=dict(tot), fails=fails),
            os.path.join(L.DATA, "cert_%s_summary.json" % case))


if __name__ == "__main__":
    main()
