"""
R41 -- independent recount of 41's decisive run (own code; nothing from 39_/41_ imported).  Reads 41's job file, every
chunk log (41_logs/) and every chunk output (41_parts/A6_w3_cert/<lo>_<hi>.json.gz, per-block records), and checks:
  * the chunks' first-type ranges partition 0..n-1; every log ends "# watchdog: exit 0", carries the SHA-256 of the
    prediction file, the SHA-256 of the current relation file, and "NOT CERTIFIED: 0 blocks";
  * the per-block records cover the keys of 39_data/rel_CASE.json.gz exactly once, each record inside its chunk's range;
  * per record: n = #stored middles, nrel = #stored rows, b = 39's c2 = R39's independent c2 (R39_data/c2_CASE.json.gz),
    kind consistent with the whole/complement flags of 26_data/terms_CASE.json, (a), (b), (c) all true, rank bound = b
    (never > b), nrel = n - b;
  * totals by kind; sum (n - b) against sum of c2; every pair with c2 > 0 is a block.

    python3 R41_agg.py CASE JOBFILE PREDFILE
"""
import os
import re
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R41_eng as E  # noqa: E402


def main():
    case, jobf, predf = sys.argv[1:4]
    psha = E.sha(predf)
    relp = os.path.join(HERE, "39_data", "rel_%s.json.gz" % case)
    rsha = E.sha(relp)
    E.log("prediction file %s SHA-256 %s; relation file SHA-256 %s" % (predf, psha, rsha))
    chunks = []
    for line in open(jobf):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, mem, to, cmd = line.split("|", 3)
        m = re.search(r"41_cert\.py (\S+) --types (\d+):(\d+)", cmd)
        assert m and m.group(1) == case
        chunks.append((name, int(m.group(2)), int(m.group(3)), cmd))
    tl = E.jload(os.path.join(HERE, "26_data", "terms_%s.json" % case))
    whole = [bool(t["member"]) for t in tl["types"]]
    ntypes = len(whole)
    rel = E.jload(relp)
    keys = {tuple(map(int, k.split(","))): k for k in rel["mids"]}
    c2 = {tuple(map(int, k.split(","))): int(v) for k, v in E.jload(os.path.join(HERE, "39_data", "cartan_%s.json.gz" % case))["c2"].items()}
    r39 = {tuple(map(int, k.split(","))): int(v) for k, v in E.jload(os.path.join(HERE, "R39_data", "c2_%s.json.gz" % case)).items()}
    st = Counter()
    cover = Counter()
    seen = Counter()
    starts = []
    for (name, lo, hi, cmd) in chunks:
        for t in range(lo, min(hi, ntypes)):
            cover[t] += 1
        lg = open(os.path.join(HERE, "41_logs", name)).read()
        lines = lg.rstrip().splitlines()
        head = lines[0]
        m = re.search(r"start (\S+ \S+)", head)
        starts.append((m.group(1), name))
        st["chunk logs whose header command = the job file's"] += int(cmd in head)
        st["chunk logs ending '# watchdog: exit 0'"] += int(lines[-1].startswith("# watchdog: exit 0"))
        st["chunk logs with the prediction SHA-256"] += int(("SHA-256 %s" % psha) in lg)
        st["chunk logs with the current relation file SHA-256"] += int(("SHA-256 %s" % rsha) in lg)
        st["chunk logs with 'NOT CERTIFIED: 0 blocks'"] += int("NOT CERTIFIED: 0 blocks" in lg)
        d = E.jload(os.path.join(E.SCRATCH, "41_parts", "%s_cert" % case, "%d_%d.json.gz" % (lo, hi)))
        st["chunk outputs with the right range"] += int((d["lo"], d["hi"]) == (lo, min(hi, ntypes)) or (d["lo"], d["hi"]) == (lo, hi))
        st["chunk outputs with the current relation SHA-256"] += int(d["rel_sha"] == rsha)
        st["chunk outputs with fails = []"] += int(d["fails"] == [])
        nb = 0
        for r in d["recs"]:
            T, V, kind, n, b, rk, nrel, ca, cb, cc = r
            nb += 1
            seen[(T, V)] += 1
            st["records"] += 1
            st["records inside the chunk's range"] += int(lo <= T < hi)
            key = keys.get((T, V))
            if key is None:
                st["records NOT a key of the relation file"] += 1
                continue
            kind_true = ("D" if whole[T] else "Cdiag") if T == V else ("W" if whole[T] and whole[V] else "C")
            ok = (n == len(rel["mids"][key]) and nrel == len(rel["rel"].get(key, [])) and b == c2.get((T, V), 0)
                  and b == r39.get((T, V), 0) and kind == kind_true and ca == cb == cc == 1 and rk == b and nrel == n - b)
            st["records fully consistent"] += int(ok)
            st["kind %s" % kind] += 1
            st["kind %s: 2-paths" % kind] += n
            st["kind %s: relation rows" % kind] += nrel
            st["kind %s: b = 0" % kind] += int(b == 0)
            st["sum (n - b)"] += n - b
            st["rank bound > b"] += int(rk > b)
            if not ok and st["printed"] < 20:
                st["printed"] += 1
                E.log("  INCONSISTENT record %s (true kind %s, #mids %d, #rows %d, c2 %s, R39 %s)" % (
                    r, kind_true, len(rel["mids"][key]), len(rel["rel"].get(key, [])), c2.get((T, V)), r39.get((T, V))))
        st["sum of 'blocks' over the chunk logs' RESULT lines"] += sum(int(x) for x in re.findall(r"\]\s+(\d+)\s+\w+: blocks \{", lg))
    # my own recomputation of the blocks from 39's arrow list: every pair (T, V) joined by a 2-path T -> U -> V is a key,
    # with exactly these middles (so no d^2 component can fall outside the certified blocks)
    cart = E.jload(os.path.join(HERE, "39_data", "cartan_%s.json.gz" % case))
    out = {}
    for a in cart["arrows"]:
        out.setdefault(int(a[0]), set()).add(int(a[1]))
    mids2 = {}
    for T, Us in out.items():
        for U in Us:
            for V in out.get(U, ()):
                mids2.setdefault((T, V), []).append(U)
    st["pairs joined by a 2-path (my recomputation from the arrow list)"] = len(mids2)
    st["2-paths (my recomputation)"] = sum(len(v) for v in mids2.values())
    st["pairs joined by a 2-path = relation-file keys"] = int(set(mids2) == set(keys))
    st["middles of every key = my recomputed middles"] = int(all(sorted(mids2.get(k, [])) == sorted(int(u) for u in rel["mids"][s])
                                                                for k, s in keys.items()))
    # the number type of the stored relation coefficients (exactness of the reading: no float)
    ty = Counter(type(c).__name__ for rows in rel["rel"].values() for row in rows for (_, c) in row)
    E.log("types of the stored relation coefficients: %s" % dict(ty))
    st["relation coefficients stored as float"] = ty.get("float", 0)
    st["first types covered exactly once"] = int(sorted(cover) == list(range(ntypes)) and set(cover.values()) == {1})
    st["blocks seen twice or more"] = sum(1 for v in seen.values() if v > 1)
    st["relation-file keys missing from the records"] = len(set(keys) - set(seen))
    st["relation-file keys"] = len(keys)
    st["c2 entries (non-zero)"] = len(c2)
    st["c2 entries that are not blocks"] = len(set(k for k, v in c2.items() if v) - set(keys))
    st["sum of c2"] = sum(c2.values())
    st["39's c2 = R39's c2 (all keys)"] = int(c2 == r39)
    starts.sort()
    E.log("first chunk started %s (%s), last chunk started %s (%s)" % (starts[0][0], starts[0][1], starts[-1][0], starts[-1][1]))
    E.log("RESULT recount of 41's decisive run (%d chunks):" % len(chunks))
    for k, v in sorted(st.items()):
        E.log("   %9d  %s" % (v, k))


if __name__ == "__main__":
    main()
