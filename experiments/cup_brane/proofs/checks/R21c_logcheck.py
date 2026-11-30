#!/usr/bin/env python3
"""
R21c -- consistency checks of the author's stored round-6 data (21_data/r6_missing_*.json), plain python3.

    python3 R21c_logcheck.py

For every case: one row per footprint (type); (1) all probe rows of one footprint have the same survivors after
normalising a by the smallest m of the row (a type invariant); (2) sum over types of the stored per-vertex ranks,
sum of squares (the trace-certificate left side), number of vertices covered; (3) minimal model by h, palindromic,
Euler characteristic; (4) the type that carries h = 0 (cover) and its Ext polynomial; (5) how many types have all
survivors in one homological degree (the single-offset test is vacuous for them), and the offsets a - h; (6) for
the two triple-colour stacks: per-vertex data compared.
"""
import json
from collections import Counter, defaultdict

CASES = {
    "D5_w1": "21_data/r6_missing_D5_w1_s23.json",
    "A5_w2": "21_data/r6_missing_A5_w2_s23.json",
    "D5_w5": "21_data/r6_missing_D5_w5_532143253.json",
    "A5_w3": "21_data/r6_missing_A5_w3_321432543_s23.json",
}


def analyse(name, path):
    d = json.load(open(path))
    rows = d["rows"]
    byfp = defaultdict(list)
    for r in rows:
        byfp[r["footprint"]].append(r)
    incons = 0
    reps = {}
    for fp, rs in byfp.items():
        norms = set()
        for r in rs:
            if not r["spans"]:
                continue
            m0 = min(m for (_, m, _, _) in r["spans"])
            # a = Delta(v) + m: normalise by m0
            norms.add(tuple((h, a - m0, mm) for (h, a, mm) in r["surviving"]))
            # spans normalised
        if len(norms) > 1:
            incons += 1
        reps[fp] = rs[0]
    # spans consistency within a footprint (ranks per (v, m - m0))
    sp_incons = 0
    for fp, rs in byfp.items():
        ss = set()
        for r in rs:
            m0 = min(m for (_, m, _, _) in r["spans"])
            ss.add(tuple(sorted((vi, m - m0, rk) for (vi, m, rk, _) in r["spans"])))
        if len(ss) > 1:
            sp_incons += 1
    per_v = defaultdict(int)
    per_v2 = defaultdict(int)
    for fp, r in reps.items():
        for (vi, m, rk, S) in r["spans"]:
            per_v[vi] += rk
            per_v2[vi] += rk * rk
    byh = Counter()
    for r in reps.values():
        for (h, a, mm) in r["surviving"]:
            byh[h] += mm
    hs = sorted(byh)
    seq = [byh[h] for h in range(hs[0], hs[-1] + 1)]
    euler = sum((-1) ** h * byh[h] for h in byh)
    nonlin = sum(1 for r in reps.values() if not r["linear"])
    # recompute linearity from survivors
    nonlin2 = sum(1 for r in reps.values() if len(set(a - h for (h, a, mm) in r["surviving"])) > 1)
    single = sum(1 for r in reps.values() if r["surviving"] and len(set(h for (h, a, mm) in r["surviving"])) == 1)
    single_sum = sum(1 for r in reps.values() if r["surviving"] and sum(mm for (_, _, mm) in r["surviving"]) == 1)
    zero = sum(1 for r in reps.values() if not r["surviving"])
    offs = Counter()
    for r in reps.values():
        o = set(a - h for (h, a, mm) in r["surviving"])
        if len(o) == 1:
            offs[o.pop()] += 1
    cover = [r for r in reps.values() if any(h == hs[0] for (h, a, mm) in r["surviving"])]
    tot_b = sum(r["summands_in_brane"] for r in reps.values())
    tot_m = sum(mm for r in reps.values() for (_, _, mm) in r["surviving"])
    blocks = sum(1 for r in reps.values() if r.get("block"))
    print("== %s (%s, label %s): %d rows, %d types (%d from blocks); footprint groups with different normalised "
          "survivors %d, with different normalised spans %d" % (name, path, d["label"], len(rows), len(reps), blocks,
                                                                incons, sp_incons))
    print("   brane summands %d (sum of per-vertex ranks %d over %d vertices), minimal %d; sum m^2 over all vertices %d" % (
        tot_b, sum(per_v.values()), len(per_v), tot_m, sum(per_v2.values())))
    print("   minimal model by h from %d: %s; palindromic %s; Euler characteristic %d" % (hs[0], seq, seq == seq[::-1], euler))
    print("   non-linear types: stored flag %d, recomputed from survivors %d; types with survivors in ONE h: %d "
          "(of which a single summand: %d); types with no survivor: %d" % (nonlin, nonlin2, single, single_sum, zero))
    print("   offsets a - h of the linear types: %s" % dict(sorted(offs.items())))
    for r in cover:
        h0 = min(h for (h, a, mm) in r["surviving"])
        print("   cover type (probe %s): Ext = %s" % (r["probe"], [(h - h0, mm) for (h, a, mm) in r["surviving"]]))
    return dict(reps=reps, per_v=per_v, per_v2=per_v2, seq=seq, rows=rows)


def main():
    out = {}
    for name, path in CASES.items():
        out[name] = analyse(name, path)
    # triple-colour stacks
    a, b = out["D5_w5"], out["A5_w3"]
    print("== triple-colour stacks D5_w5 vs A5_w3")
    print("   per-vertex summand counts: multisets equal %s; per-vertex sum m^2 multisets equal %s" % (
        sorted(a["per_v"].values()) == sorted(b["per_v"].values()),
        sorted(a["per_v2"].values()) == sorted(b["per_v2"].values())))
    same_index = sum(1 for v in a["per_v"] if a["per_v"][v] == b["per_v"].get(v))
    print("   per-vertex counts equal at the same vertex index: %d of %d" % (same_index, len(a["per_v"])))
    pa = sorted(r["probe"] for r in a["rows"])
    pb = sorted(r["probe"] for r in b["rows"])
    print("   probe states overlap: %d (D5 rows %d, A5 rows %d); footprints overlap: %d" % (
        len(set(pa) & set(pb)), len(pa), len(pb), len(set(a["reps"]) & set(b["reps"]))))
    ea = Counter(tuple((h - min(x[0] for x in r["surviving"]), mm) for (h, _, mm) in r["surviving"])
                 for r in a["reps"].values() if r["surviving"])
    eb = Counter(tuple((h - min(x[0] for x in r["surviving"]), mm) for (h, _, mm) in r["surviving"])
                 for r in b["reps"].values() if r["surviving"])
    print("   distinct Ext shapes (up to t^z): D5 %d, A5 %d; equal multisets %s" % (len(ea), len(eb), ea == eb))
    # brane summands per type (multiset), and multiplicity profiles
    ma = Counter(r["summands_in_brane"] for r in a["reps"].values())
    mb = Counter(r["summands_in_brane"] for r in b["reps"].values())
    print("   multiset of brane summands per type equal: %s" % (ma == mb))
    sa = Counter(sum(mm for (_, _, mm) in r["surviving"]) for r in a["reps"].values())
    sb = Counter(sum(mm for (_, _, mm) in r["surviving"]) for r in b["reps"].values())
    print("   multiset of minimal summands per type equal: %s;  D5 %s;  A5 %s" % (sa == sb, dict(sorted(sa.items())),
                                                                              dict(sorted(sb.items()))))
    # per-vertex profile keyed by h
    return out


if __name__ == "__main__":
    main()
