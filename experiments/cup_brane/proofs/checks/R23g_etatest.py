"""
R23g -- does 23's recursion (Lemma 23.1, 23_etarec.eta, current version) reproduce round 6's hyperbolic stalks at the
2778 singular (component, point) pairs of Gr(3,6)?  (23's own `--test-gr36` stops at the first pair the recursion refuses;
this wrapper catches refusals and reports agreement per singularity kind.)  Also: does the recursion's IP for the 1624
components of Q^10 (23_data/ip_Dq_6.json) equal my Lemma 4.2 IP component by component (matched by (cell, fixed set, dim),
multisets where keys coincide)?

    sage -python R23g_etatest.py
"""
import os
import sys
import json
import time
import importlib.util
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))


def _imp(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fn))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def gr36():
    ER = _imp("er", "23_etarec.py")
    G = json.load(open(os.path.join(HERE, "23_data", "gr36_components.json")))["comps"]
    L = json.load(open(os.path.join(HERE, "23_data", "gr36_singfactors.json")))["pairs"]
    E = json.load(open(os.path.join(HERE, "23_data", "gr36_eta.json")))
    lam6 = [5 ** (i + 1) for i in range(6)]

    def wt(var, p):
        j, a_ = var[1:].split("_")
        j, a_ = int(j), int(a_)
        pp = sorted(int(x) - 1 for x in p)
        w = [0] * 6
        w[j] += 1
        w[pp[a_]] -= 1
        return tuple(w)
    res = defaultdict(Counter)
    t0 = time.time()
    for q, r in enumerate(L):
        ci, p = r["comp"], r["point"]
        coords = r["free"] + [v for f in r["factors"] for v in f["vars"]]
        gens = [g for f in r["factors"] for g in f["gens"]]
        kind = tuple((len(f["vars"]), int(f.get("dim", -1))) for f in r["factors"])
        W = {v: wt(v, p) for v in coords}
        ref = E["comps"][str(ci)]["eta"][p]
        ref = Counter({int(k): v for k, v in (ref if isinstance(ref, list) else ref.items())})
        try:
            e = ER.eta(coords, gens, W, lam6)
            res[kind]["whole cone: agree" if e == ref else "whole cone: DIFFER"] += 1
        except Exception as ex:
            res[kind]["whole cone: refused " + type(ex).__name__] += 1
        # as 23_ipcomp applies it: free directions by the smooth formula, the recursion on each singular factor only
        try:
            e = ER.smooth_eta_w([W[v] for v in r["free"]], lam6)
            for f in r["factors"]:
                e = ER._tmul(e, ER.eta(f["vars"], f["gens"], W, lam6))
            res[kind]["factor-wise: agree" if e == ref else "factor-wise: DIFFER"] += 1
        except Exception as ex:
            res[kind]["factor-wise: refused " + type(ex).__name__] += 1
    print("Gr(3,6) singular pairs (%d), recursion of 23_etarec.eta vs round 6, by factor (vars, dim): [%.0fs]" % (
        len(L), time.time() - t0))
    tot = Counter()
    for k, v in sorted(res.items()):
        print("   %s: %s" % (k, dict(v)))
        tot.update(v)
    print("   total: %s" % dict(tot))


def q10():
    sys.argv = ["x"]
    Q = _imp("rq", "R23g_quadric.py")
    M = Q.model(6)
    mine = defaultdict(Counter)
    for m in M:
        m["pmax"] = Q.weight_order_min(m["fps"], 6)
        ip = Q.IP_lemma42(m["blocks"], m["d"])
        mine[("%+d" % m["pmax"], tuple(sorted("%+d" % x for x in m["fps"])), m["d"])][tuple(ip)] += 1
    d = json.load(open(os.path.join(HERE, "23_data", "ip_Dq_6.json")))
    theirs = defaultdict(Counter)
    for o in d["comps"]:
        fx = o["fixed"] if isinstance(o["fixed"], list) else json.loads(o["fixed"].replace("'", '"'))
        IP = o["IP"] if isinstance(o["IP"], list) else json.loads(o["IP"])
        theirs[(o["cell"], tuple(sorted(fx)), int(o["dimK"]))][tuple(IP)] += 1
    same = sum(1 for k in set(mine) | set(theirs) if mine[k] == theirs[k])
    print("Q^10: keys %d (mine) / %d (23); keys with equal IP multisets: %d of %d" % (
        len(mine), len(theirs), same, len(set(mine) | set(theirs))))


if __name__ == "__main__":
    q10()
    gr36()
