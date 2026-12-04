"""
R42 -- choose, with my own seed, the samples for the exact klrw checks (R42_klrw.py): complement idempotents of D_6 w6
built by 42 (pilot sets a, b) and relation blocks of 42's repaired pilot (pilot0-2, then pilotD, pilotS override, as 42
§4.3 prescribes).  Reads 42's DATA files only (no 42_* import).  Writes R42_data/klrw_sample.json.

    python3 R42_sample.py SEED [--big]      (--big: the second, larger sample -> R42_data/klrw_sample_SEED.json;
                                              no n0 cap, k <= 30, more blocks per stratum; first-sample blocks excluded)
"""
import os
import sys
import gzip
import json
import random
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
D42 = os.path.join(HERE, "42_data")


def jload(p):
    op = gzip.open if p.endswith(".gz") else open
    with op(p, "rt") as f:
        return json.load(f)


def main():
    seed = int(sys.argv[1])
    big = "--big" in sys.argv
    rnd = random.Random(seed)
    first = json.load(open(os.path.join(HERE, "R42_data", "klrw_sample.json"))) if big else None
    ty = jload(os.path.join(HERE, "29_data", "types_D6_w6.json.gz"))
    nW = len(ty["whole"])
    states = list(ty["whole"]) + [e["source"] for e in ty["new"]] + [e["source"] for e in ty["new_laurent"]]
    dec = jload(os.path.join(D42, "decomp_D6_w6.json.gz"))["rows"]
    mult2 = set(int(T) for T, r in dec.items() if r["cls"].startswith("degree 0, a mult"))
    # idempotents built by 42 (pilot sets)
    idem = {}
    for f in ("idem_D6_w6_pilotset_a.json.gz", "idem_D6_w6_pilotset_b.json.gz"):
        for r in jload(os.path.join(D42, f))["rows"]:
            if r.get("gamma"):
                idem[int(r["T"])] = dict(gamma=r["gamma"], ds=r["ds"], n0=r["n0"])
    # 42's own klrw idempotent sample (excluded)
    excl = {22952, 32324, 23198, 27572, 31692, 22817, 26804, 32897, 23535, 26516}
    if big:
        excl |= set(first["idem_types"])
    n0cap = 70 if big else 30
    m2 = sorted(T for T in idem if T in mult2 and T not in excl and idem[T]["n0"] <= n0cap)
    m1 = sorted(T for T in idem if T not in mult2 and T not in excl and (2 if big else 3) <= idem[T]["n0"] <= (70 if big else 12))
    m1c = [T for T in m1 if any(int(W) >= nW for W in dec[str(T)]["dec"])]     # with a complement summand
    m1w = [T for T in m1 if T not in m1c]
    if big:
        m2big = [T for T in m2 if idem[T]["n0"] >= 40]
        pick_idem = rnd.sample(sorted(set(m2) - set(m2big)), 8) + rnd.sample(m2big, 4) + rnd.sample(m1c, 6) + \
            rnd.sample(m1w, 6)
    else:
        pick_idem = rnd.sample(m2, 4) + rnd.sample(m1c, 2) + rnd.sample(m1w, 2)
    # relation blocks of the repaired pilot
    res, arr, gam = {}, {}, {}
    for f in ("rel_D6_w6_pilot0", "rel_D6_w6_pilot1", "rel_D6_w6_pilot2", "rel_D6_w6_pilotD", "rel_D6_w6_pilotS"):
        d = jload(os.path.join(D42, f + ".json.gz"))
        arr.update(d["meta"]["arrows"])
        gam.update(d["meta"]["idem"])
        res.update(d["res"])
    c2 = {}
    for k, v in jload(os.path.join(D42, "cartan_D6_w6_pilot.json.gz"))["c2"].items():
        c2[k] = v
    done42 = {"6059,5897", "11284,10864", "10061,9883", "27612,28904", "27147,5943", "27048,16932", "132,132",
              "11650,11650", "21900,21900", "29359,29359", "5512,21645", "10512,7808", "10061,16165", "31238,25440",
              "24227,1167", "23815,15067", "14439,14439"}

    def comps(key, r):
        T, V = (int(x) for x in key.split(","))
        return [W for W in [T, V] + r["m"] if W >= nW]

    strata = defaultdict(list)
    for key, r in res.items():
        if key in done42 or (big and key in first["blocks"]):
            continue
        T, V = (int(x) for x in key.split(","))
        k, nr = len(r["m"]), len(r["r"])
        if r.get("cert") is False or r.get("idsame") is False:
            continue
        cs = comps(key, r)
        if any(gam[str(W)]["n0"] > n0cap for W in cs):
            continue
        m2b = any(W in mult2 for W in cs)
        if r["k"] == "W":
            st = "Wc" if any(U >= nW for U in r["m"]) else "W"
        elif r["k"] == "D":
            st = "D"
        elif T == V:
            st = "S"
        elif T >= nW and V < nW:
            st = "CT"
        elif T < nW and V >= nW:
            st = "CV"
        else:
            st = "CC"
        if st in ("D", "S"):
            strata[st].append((k, key))
            continue
        if k > (30 if big else 8):
            continue
        strata[(st, m2b, 0 < nr < k)].append(key)
    pick = []
    want = {("W", False, True): 3, ("W", False, False): 1, ("Wc", False, True): 2, ("Wc", True, True): 1,
            ("CT", False, True): 2, ("CT", True, True): 1, ("CV", False, True): 2, ("CV", True, True): 1,
            ("CC", False, True): 1, ("CC", True, True): 1}
    if big:
        want = {s_: 4 * n + 4 for s_, n in want.items()}
        want.update({("W", True, True): 0, ("CT", False, False): 4, ("CV", False, False): 4, ("CC", False, False): 4,
                     ("Wc", False, False): 4})
    for s_, n in want.items():
        pick += rnd.sample(sorted(strata[s_]), min(n, len(strata[s_])))
    if big:
        pick_D = [key for _, key in rnd.sample(sorted(strata["D"]), 10)]
        pick_S = [key for _, key in rnd.sample(sorted(strata["S"]), 6)]
    else:
        dsm = sorted(strata["D"])[:12]
        pick_D = [key for _, key in rnd.sample(dsm, 2)]
        ssm = sorted(strata["S"])[:6]
        pick_S = [key for _, key in rnd.sample(ssm, 1)]
    blocks = {}
    for key in pick + pick_D + pick_S:
        r = res[key]
        T, V = (int(x) for x in key.split(","))
        need_ar = ["%d,%d" % (T, U) for U in r["m"]] + ["%d,%d" % (U, V) for U in r["m"]]
        blocks[key] = dict(kind=r["k"], m=r["m"], r=r["r"], c2=c2.get(key, 0), arrows={a: arr[a] for a in need_ar},
                           comps=sorted(set(comps(key, r))))
    gneed = set(W for b in blocks.values() for W in b["comps"]) | set(pick_idem)
    out = dict(seed=seed, nW=nW, states={str(W): states[W] for W in sorted(set(
        [int(x) for b in blocks for x in b.split(",")] + [U for b in blocks.values() for U in b["m"]] + pick_idem))},
        idem_types=pick_idem,
        idem={str(W): (gam.get(str(W)) or idem[W]) for W in sorted(gneed)},
        dec={str(T): dec[str(T)] for T in pick_idem},
        blocks=blocks, groups=dict(main=pick, D=pick_D, S=pick_S))
    # states of the summands of the sampled idempotent types (for the class test)
    for T in pick_idem:
        for W in dec[str(T)]["dec"]:
            out["states"][W] = states[int(W)]
    json.dump(out, open(os.path.join(HERE, "R42_data", "klrw_sample%s.json" % ("_%d" % seed if big else "")), "w"))
    print("seed", seed)
    print("idempotent types:", [(T, idem[T]["n0"], "mult2" if T in mult2 else "free") for T in pick_idem])
    print("strata sizes:", {str(k): len(v) for k, v in strata.items()})
    for key in pick + pick_D + pick_S:
        b = blocks[key]
        print("block", key, b["kind"], "k =", len(b["m"]), "#rel =", len(b["r"]), "c2 =", b["c2"], "complements",
              [(W, out["idem"][str(W)]["n0"], W in mult2) for W in b["comps"]])


if __name__ == "__main__":
    main()
