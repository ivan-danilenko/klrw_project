"""
R42 -- compare a production-configuration run of 42_rel.py (my smoke test: `--Q 4 --QD 8`, the pilot's c2 and
idempotent files, output in R42_data) with 42's repaired pilot (pilot0-2, then pilotD, pilotS override), block by block:
the same block set for the first types run, the same middles, exactly equal row spaces over Q (my RREF, R42_stage1.ech),
every certificate / guard of the smoke run, the same arrow cosets wherever both runs chose one, the same idempotent
coefficients.  No 42_* import.

    python3 R42_smokecmp.py SMOKE_OUTPUT
"""
import os
import sys
import gzip
import json
import importlib
from fractions import Fraction
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
S1 = importlib.import_module("R42_stage1")


def main():
    sm = S1.jload(sys.argv[1])
    res, arr, idem = {}, {}, {}
    for f in ("rel_D6_w6_pilot0", "rel_D6_w6_pilot1", "rel_D6_w6_pilot2", "rel_D6_w6_pilotD", "rel_D6_w6_pilotS"):
        d = S1.jload(os.path.join(HERE, "42_data", f + ".json.gz"))
        res.update(d["res"])
        arr.update(d["meta"]["arrows"])
        idem.update(d["meta"]["idem"])
    st = Counter()
    firsts = set(int(t) for t in sm["meta"]["types"])
    want = set(k for k in res if int(k.split(",")[0]) in firsts)
    st["pilot blocks of these first types"] = len(want)
    st["smoke blocks"] = len(sm["res"])
    st["pilot blocks MISSING in the smoke run"] = len(want - set(sm["res"]))
    st["smoke blocks NOT in the pilot"] = len(set(sm["res"]) - want)
    for key in sorted(want & set(sm["res"])):
        a, b = sm["res"][key], res[key]
        if a["m"] != b["m"] or a["k"] != b["k"]:
            st["kind or middles DIFFER"] += 1
            continue
        k = len(a["m"])
        kind = a["k"] if not (a["k"] == "C" and key.split(",")[0] == key.split(",")[1]) else "S"
        ea = S1.ech([[Fraction(x) for x in r] for r in a["r"]], k)
        eb = S1.ech([[Fraction(x) for x in r] for r in b["r"]], k)
        st["kind %s: row spaces equal over Q: %s" % (kind, ea == eb)] += 1
        if kind in ("C", "S"):
            st["kind %s: smoke certificate holds: %s" % (kind, a.get("cert") is True)] += 1
        if kind == "D":
            st["kind D: smoke idsame and #rows = k - bfull: %s" % (a.get("idsame") is True and
                                                                   len(a["r"]) == k - a["bfull"])] += 1
    for kk, d in sm["meta"]["arrows"].items():
        if kk in arr:
            st["arrow cosets equal where both runs chose one: %s" % (arr[kk] == d)] += 1
    for T, g in sm["meta"]["idem"].items():
        if T in idem:
            st["idempotent gamma equal: %s" % (idem[T]["gamma"] == g["gamma"] and idem[T]["ds"] == g["ds"])] += 1
    # time: smoke run (one process, 100 types, production flags) against the pilot's repaired time per type
    tt, blk, rep = {}, {}, {}
    for f in ("rel_D6_w6_pilot0", "rel_D6_w6_pilot1", "rel_D6_w6_pilot2"):
        d = S1.jload(os.path.join(HERE, "42_data", f + ".json.gz"))
        tt.update({int(T): t for T, t in d["meta"]["time_per_type"].items()})
        blk.update(d["res"])
    for f in ("rel_D6_w6_pilotD", "rel_D6_w6_pilotS"):
        rep.update(S1.jload(os.path.join(HERE, "42_data", f + ".json.gz"))["res"])
    adj = Counter()
    for key, r in rep.items():
        adj[int(key.split(",")[0])] += r["t"] - blk[key]["t"]
    ts = {int(T): t for T, t in sm["meta"]["time_per_type"].items()}
    common = sorted(set(ts) & set(tt))
    a_ = sum(ts[T] for T in common)
    b_ = sum(tt[T] + adj[T] for T in common)
    print("time over %d common first types: smoke %.0f s, pilot repaired %.0f s, ratio %.2f" % (len(common), a_, b_,
                                                                                                 a_ / b_ if b_ else 0))
    flagged = {k: v for k, v in sm["meta"]["stat"].items() if any(x in k for x in ("False", "FAIL", "NOT ", "not "))}
    st["smoke run statistics with a failure word: %d" % len(flagged)] += 1
    print("RESULT smoke run vs repaired pilot:")
    for k_, v in sorted(st.items()):
        print("   %8d  %s" % (v, k_))
    for k_, v in sorted(flagged.items()):
        print("   FLAGGED %8d  %s" % (v, k_))


if __name__ == "__main__":
    main()
