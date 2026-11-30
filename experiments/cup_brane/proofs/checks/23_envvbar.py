"""
23, round 3 -- rank-level test of P1 (23 section 9.2) for the types that only the generalised V-bar probes of 21 section 11.4
see (the 22 new D_5 omega_1 types and the 4 new sl_6 omega_2 types of 21 section 11.5).  Repair of R23b E1.

    sage -python 23_envvbar.py BRANE22 A|D N --rows 21_data/r6_missing_<case>.json --p P --seed S [--workers W]

For every state s of a 'new_rows' entry: Ebar(s) is decomposed again (21_rankcert.ebar_blocks, certified: sum of class
sizes squared = rank of the trace form), the generalised probe of every class is run with 21_rankcert.vprobe_run COPIED
WITH ONE CHANGE (the top-complex blocks are formed per envelope S_k, i.e. keyed by (k, a), and only components internal to
S_k enter -- exactly the change 23_envprobe.py makes to 21_probe.Probe.run), and the classes whose footprint is one of the
target footprints are compared with t^{N-|J_k|} eta_{K_T, p_k} (23_hyp.py) envelope by envelope, with linearity a - h = s_T.
Strict matching (R23b E2): the number of model candidates (fixed set, cup Ext) that fit all envelopes is reported, and the
assignment of types to components is checked to be injective.  Consistency: the per-envelope vertex multiplicities summed
over the envelopes equal the stored brane multiplicities of the row ('summands_in_brane'), and the footprint is recomputed.
"""
import os
import sys
import json
import gzip
import time
import random
import inspect
import importlib
import importlib.util
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
PRB = importlib.import_module("21_probe")
RC = importlib.import_module("21_rankcert")
FX = importlib.import_module("23_fixed")
spec = importlib.util.spec_from_file_location("hyp", os.path.join(HERE, "23_hyp.py"))
HY = importlib.util.module_from_spec(spec)
spec.loader.exec_module(HY)

# --- vprobe_run with blocks per envelope (the only change; asserted to apply exactly once each) ---
_src = inspect.getsource(RC.vprobe_run)
_old1 = "        blocks[pb.dq[v] + m][pb.h[v]].append((v, m))"
_new1 = "        blocks[(KOF[v], pb.dq[v] + m)][pb.h[v]].append((v, m))"
_old2 = "            res[(hh, a)] = (n0, mult)"
_new2 = "            res[(a[0], hh, a[1])] = (n0, mult)"
assert _src.count(_old1) == 1 and _src.count(_old2) == 1, "21_rankcert.vprobe_run has changed; adapt the patch"
_src = _src.replace(_old1, _new1).replace(_old2, _new2).replace("def vprobe_run(", "def vprobe_env(")
_ns = dict(vars(RC))
_ns["KOF"] = None
exec(compile(_src, "vprobe_env", "exec"), _ns)
vprobe_env = _ns["vprobe_env"]


def main():
    a = sys.argv[1:]
    path, kind, n = a[0], a[1], int(a[2])
    rowsp = a[a.index("--rows") + 1]
    t0 = time.time()
    pb, label = PRB.main_brane22(path, a)
    raw = json.load((gzip.open if path.endswith(".gz") else open)(path, "rt"))
    ct = raw["cartan"]
    ct = [ct[0], int(ct[1])]
    elements = {x: int(c) for x, c in raw["elements"]}
    wt = {int(k): FX.wlabel(FX.weight_of_ideal(ct, int(raw["kL"]), [elements[q] for q in J]), ct)
          for k, J in raw["ideals"].items()}
    lev = {int(k): len(J) for k, J in raw["ideals"].items()}
    kof = {v: int(raw["projectives"][v]["k"]) for v in pb.verts}
    _ns["KOF"] = kof
    comps, N = HY.gr_A(n) if kind == "A" else HY.gr_D(n)
    bykey = defaultdict(list)
    for ci, c in enumerate(comps):
        bykey[(tuple(sorted(c["per"])), c["codim"], tuple(c["ip"]))].append(ci)
    d = json.load(open(rowsp))
    targets = {r["footprint"]: r for r in d["new_rows"] if r.get("block")}
    bystate = defaultdict(list)
    for r in targets.values():
        bystate[r["probe"]].append(r["footprint"])
    VB = RC.Vbar(pb.P)
    for v in pb.verts:
        for pos in VB.groups(pb.st[v]):
            VB.table(len(pos))
    s0 = pb.st[pb.verts[0]]
    N0 = max(sum(mm) for L in VB.artin(s0).values() for mm in L)
    PRB.log("23_envvbar %s: %d target types (new_rows of %s) at %d states; N0 = %d; setup %.0fs" % (
        label, len(targets), os.path.basename(rowsp), len(bystate), N0, time.time() - t0))
    rnd = random.Random(17)
    done = {}
    for st, fps in bystate.items():
        t = tuple(x if x.startswith("W") else int(x) for x in st.split())
        B = RC.ebar_blocks(pb, VB, t, rnd)
        PRB.log("  state %s: classes %s, decomposition complete %s; targets here %d" % (
            st, [(cc["size"], cc["k"], cc["degs"]) for cc in B["classes"]], B["ok"], len(fps)))
        for cc in B["classes"]:
            res, fp, spans = vprobe_env(pb, VB, t, cc["U"], cc["Cf"], N0)
            if fp in targets and fp not in done:
                done[fp] = res
    good = bad = nonlin = 0
    assign = {}
    nuniq = 0
    tot = 0
    for fp, r in targets.items():
        if fp not in done:
            PRB.log("   target %s (state %s) NOT re-found" % (fp, r["probe"]))
            bad += 1
            continue
        res = done[fp]
        nb = sum(n0 for (n0, m) in res.values())
        surv = [tuple(x) for x in r["surviving"]]
        sT = surv[0][1] - surv[0][0]
        cup = Counter()
        for (h, ap, m) in surv:
            cup[h] += m
        h0 = min(cup)
        co = [0] * ((max(cup) - h0) // 2 + 1)
        for h, m in cup.items():
            co[(h - h0) // 2] += m
        ks = set(k for (k, h, ap), (n0, m) in res.items() if n0)
        got = defaultdict(Counter)
        lin = True
        # the same type can occur at several shifts in P_s (classes with equal footprint); the class found first may be a
        # shifted copy, so linearity = ONE offset a - h among the envelope survivors (its value may differ from the
        # stored row's offset by the shift; reported)
        offs = set()
        for (k, h, ap), (n0, m) in res.items():
            if m:
                offs.add(ap - h)
                got[k][h - lev[k]] += m
                tot += m
        lin = len(offs) <= 1
        if lin and offs and offs != {sT}:
            PRB.log("     note: this class is a shifted copy of the stored one (offset %s instead of %d)" % (sorted(offs), sT))
        # fixed set = envelopes whose MINIMAL model contains T (P1: the components through p_k)
        kmin = set(k for k in got if sum(got[k].values()))
        if kmin != ks:
            PRB.log("     note: envelopes with vertex summands %s != envelopes with minimal summands %s" % (
                sorted(wt[k] for k in ks), sorted(wt[k] for k in kmin)))
        key = (tuple(sorted(wt[k] for k in ks)), h0, tuple(co))
        cand = bykey.get(key, [])

        def ok(ci):
            for k in wt:
                pred = Counter()
                if wt[k] in comps[ci]["per"]:
                    Jp, eta = comps[ci]["per"][wt[k]]
                    pred = HY.lmul(HY.mono(N - Jp), eta)
                if Counter({e: v for e, v in got[k].items() if v}) != Counter(pred):
                    return False
            return True
        fit = [ci for ci in cand if ok(ci)]
        if not lin:
            nonlin += 1
        if len(fit) == 1:
            nuniq += 1
            assign[fp] = fit[0]
        if fit:
            good += 1
        else:
            bad += 1
        PRB.log("   type %s (state %s): brane summands %d (stored %d), envelopes with vertex summands %d, minimal model in "
                "%d envelopes, linear %s, model candidates %d, fitting P1 in every envelope %d %s" % (
                    fp, r["probe"], nb, r["summands_in_brane"], len(ks), len(kmin), lin, len(cand), len(fit),
                    [comps[ci]["desc"] for ci in fit][:2]))
        if nb != r["summands_in_brane"]:
            PRB.log("     WARNING: per-envelope vertex multiplicities do not add up to the stored brane multiplicities")
    inj = len(set(assign.values())) == len(assign)
    PRB.log("RESULT %s: %d V-bar types; P1 at rank level in all envelopes holds for %d, fails for %d; non-linear inside an "
            "envelope %d; unique fitting candidate %d; assignment injective %s; envelope minimal summands %d  [%.0fs]" % (
                label, len(targets), good, bad, nonlin, nuniq, inj, tot, time.time() - t0))


if __name__ == "__main__":
    main()
