"""
23, round 2 -- Euler-characteristic test of prediction P1 (23 section 9.2) on every envelope of a cup whose types are known
from probe rows with spans (21_probe.py --cert/--missing output), without any new KLRW computation.

    python3 23_enveuler.py ROWS.json BRANE22.json.gz A|D N [--rows-key rows]

For a type T (one probe row per footprint), the spans give m_T(v, m) = multiplicity of P_T<h(v) + m> in the vertex
projective P_v (Delta_q(v) = h(v) for these branes; checked by 21_probe.py's loader).  For the envelope S_k and the position
a, chi_k(T, a) = sum_{v in S_k, h(v) + m = a} (-1)^{h(v)} m_T(v, m) is an invariant of the complex S_k (Euler characteristic
of the (T, a)-block of its top complex).  P1 predicts the minimal model of S_k; if it is linear (offset s_T, P1's own claim),
chi_k(T, a) = (-1)^h mult(T, h) with h = a - s_T.  Compared for every (T, k, a).  Necessary for P1, not sufficient (a
cancelling pair inside an envelope is invisible to chi).  Pure Python.
"""
import sys
import os
import json
import gzip
import importlib.util
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fn))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


HY = _load("hyp", "23_hyp.py")
FX = _load("fixed", "23_fixed.py")


def main():
    rowsp, branep, kind, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    key = sys.argv[sys.argv.index("--rows-key") + 1] if "--rows-key" in sys.argv else "rows"
    rows = json.load(open(rowsp))[key]
    raw = json.load((gzip.open if branep.endswith(".gz") else open)(branep, "rt"))
    ct = raw["cartan"]
    ct = [ct[0], int(ct[1])] if not isinstance(ct, str) else eval(ct)
    elements = {a: int(c) for a, c in raw["elements"]}
    kL = int(raw["kL"])
    wt = {int(k): FX.wlabel(FX.weight_of_ideal(ct, kL, [elements[p] for p in J]), ct) for k, J in raw["ideals"].items()}
    lev = {int(k): len(J) for k, J in raw["ideals"].items()}
    proj = raw["projectives"]
    kof = {i: int(p["k"]) for i, p in enumerate(proj)}
    hof = {i: int(p["h"]) for i, p in enumerate(proj)}
    comps, N = HY.gr_A(n) if kind == "A" else HY.gr_D(n)
    bykey = defaultdict(list)
    for ci, c in enumerate(comps):
        bykey[(tuple(sorted(c["per"])), c["codim"], tuple(c["ip"]))].append(ci)
    byfp = {}
    for r in rows:
        if isinstance(r.get("surviving"), str):
            r = {kk: (eval(v) if kk in ("surviving", "spans") else v) for kk, v in r.items()}
        if r["footprint"] in byfp or not r["surviving"]:
            continue
        byfp[r["footprint"]] = r
    print("%s: %d types (distinct footprints with surviving summands)" % (os.path.basename(rowsp), len(byfp)))
    good = bad = 0
    unmatched = 0
    used = Counter()
    mism = []
    nonlin = 0
    env_tot = Counter()
    for fp, r in byfp.items():
        surv = r["surviving"]
        offs = set(a - h for (h, a, m) in surv)
        if len(offs) != 1:
            nonlin += 1
            continue
        sT = offs.pop()
        cup = Counter()
        for (h, a, m) in surv:
            cup[h] += m
        h0 = min(cup)
        co = [0] * ((max(cup) - h0) // 2 + 1)
        for h, m in cup.items():
            co[(h - h0) // 2] += m
        ks = set(kof[vi] for (vi, m, rk, S) in r["spans"] if rk > 0)
        kk = (tuple(sorted(wt[k] for k in ks)), h0, tuple(co))
        cand = bykey.get(kk, [])
        if not cand:
            unmatched += 1
            print("  unmatched type %s key %s" % (r["probe"], kk))
            continue
        chi = defaultdict(Counter)       # k -> a -> chi
        for (vi, m, rk, S) in r["spans"]:
            if rk:
                chi[kof[vi]][hof[vi] + m] += (-1) ** hof[vi] * rk

        def compare(ci):
            res = []
            for k in wt:
                pred = Counter()
                if wt[k] in comps[ci]["per"]:
                    Jp, eta = comps[ci]["per"][wt[k]]
                    for e, c in eta.items():
                        h = N - Jp + e + lev[k]          # homological degree in the brane = |J| + envelope degree
                        pred[h + sT] += (-1) ** h * c
                got = Counter({a: v for a, v in chi[k].items() if v})
                pred = Counter({a: v for a, v in pred.items() if v})
                res.append((k, got, pred))
            return res
        if len(cand) > 1:
            # several model components with the same fixed set and cup Ext (e.g. the joins J(Q_12, Q_345), J(Q_123, Q_45)
            # of D_5): keep those whose envelope-by-envelope prediction fits; report the resolution of the ambiguity
            fit = [ci for ci in cand if all(g == q for (_, g, q) in compare(ci))]
            print("  ambiguous type %s (candidates %s): envelope data fit %s" % (
                r["probe"], [comps[ci]["desc"] for ci in cand], [comps[ci]["desc"] for ci in fit]))
            if len(fit) != 1:
                unmatched += 1
                continue
            cand = fit
        ci = cand[0]
        used[ci] += 1
        for (k, got, pred) in compare(ci):
            if got == pred:
                good += 1
            else:
                bad += 1
                if len(mism) < 10:
                    mism.append((r["probe"], comps[ci]["desc"], wt[k], dict(got), dict(pred)))
            env_tot[k] += sum(abs(v) for v in got.values())
    dup = sum(1 for c in used.values() if c > 1)
    print("matched %d types to distinct model components (duplicates %d, unmatched %d, non-linear rows %d)" % (
        len(used), dup, unmatched, nonlin))
    print("P1 Euler test per (type, envelope): %d agree, %d disagree" % (good, bad))
    for m in mism:
        print("   MISMATCH", m)
    print("sum_{T,a} |chi_k(T,a)| per envelope: %s; total %d" % (
        {wt[k]: env_tot[k] for k in sorted(env_tot)}, sum(env_tot.values())))


if __name__ == "__main__":
    main()
