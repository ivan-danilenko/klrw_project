#!/usr/bin/env python3
"""
23, round 6 -- the map between front 26's 1120 classes of the sl_6 omega_3 block (whole states + 117 non-monomial classes,
26_data/terms_A5_w3.json) and front 21's types (21_data/r8_types_A5_w3.json), by the full vertex footprint.
This is front 26's 26_compare_r8.py (read on 2026-11-30 03:25, copied unchanged except: the module docstring, and at the end the
map U -> tid is written to 23_data/map26_A5_w3.json).  Front 26's modules 26_whole / 26_terms are imported read-only.

    python3 23_map26.py
"""
import sys
import os
import json
import gzip
import time
import importlib
from collections import defaultdict, Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
W = importlib.import_module("26_whole")
TM = importlib.import_module("26_terms")
T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


def main():
    name = "A5_w3"
    case = W.Case(name)
    terms = json.load(open(os.path.join(HERE, "26_data", "terms_%s.json" % name)))
    combos = [{case.parse(s): int(co) for s, co in t["combination"]} for t in terms["types"]]
    myext = [tuple(t["ext"]) for t in terms["types"]]
    nT = len(combos)
    states = sorted(set(s for cb in combos for s in cb))
    sidx = {s: i for i, s in enumerate(states)}
    Cm = np.zeros((len(states), nT), dtype=np.float64)
    for U, cb in enumerate(combos):
        for s, co in cb.items():
            Cm[sidx[s], U] += co
    PR = TM.Pairing(case)
    D = 22
    e0, G = PR.series(states, states, D)
    assert e0 >= 0
    Cp = np.zeros((nT, nT, D + 1), dtype=np.int64)
    for dd in range(e0, D + 1):
        Cp[:, :, dd] = np.rint(Cm.T @ G[:, :, dd - e0].astype(np.float64) @ Cm).astype(np.int64)
    assert (Cp[:, :, 0] == np.eye(nT, dtype=np.int64)).all()
    log("Cartan matrix of the 1120 classes rebuilt (up to q^%d)" % D)
    # front 21 data
    r8 = json.load(open(os.path.join(HERE, "21_data", "r8_types_A5_w3.json")))
    raw = json.load(gzip.open(os.path.join(HERE, "22_data", "brane_A5_w3.json.gz"), "rt"))
    vst = [tuple(-int(x[1:]) if str(x)[0] == "W" else int(str(x).lstrip("V")) for x in pr["state"])
           for pr in raw["projectives"]]
    log("front 21: %d types; %d vertices, %d distinct vertex states" % (len(r8["rows"]), len(vst), len(set(vst))))
    # their footprints: per type, {lexnf(state): Counter(centred shift -> rank)} (one vertex per state class suffices)
    theirs = []
    for row in r8["rows"]:
        k = row["selfdual_shift"]
        fp = defaultdict(Counter)
        seen = {}
        for (v, m, rk) in row["spans"]:
            s = vst[v]
            key = W.lexnf(case, s)
            if key in seen and seen[key] != v:
                continue
            seen[key] = v
            fp[key][m - k] += rk
        theirs.append({kk: dict(c) for kk, c in fp.items()})
    # my decomposition at one state per commutation class of the vertex states
    classes = {}
    for s in vst:
        classes.setdefault(W.lexnf(case, s), s)
    reps = list(classes.items())
    log("decomposing %d commutation classes of vertex states" % len(reps))
    mine = [defaultdict(dict) for _ in range(nT)]
    bad_level = 0
    chunk = 200
    for c0 in range(0, len(reps), chunk):
        part = reps[c0:c0 + chunk]
        sts = [s for (_, s) in part]
        em, H = PR.series(states, sts, D)
        # h_U(s) = sum_i Cm[i, U] G_{i s}
        Hb = np.tensordot(Cm, H.astype(np.float64), axes=(0, 0))
        Hb = np.rint(Hb).astype(np.int64)
        for j, (key, s) in enumerate(part):
            h = Hb[:, j, :].copy()                 # exponents em .. D
            K = max(0, -em)
            coef = np.zeros((nT, K + 1), dtype=np.int64)
            for k in range(K, -1, -1):
                idx = -k - em
                if idx < 0 or idx >= h.shape[1]:
                    continue
                ck = h[:, idx].copy()
                if not ck.any():
                    continue
                coef[:, k] = ck
                # subtract ck (q^k + q^-k) C'   (k = 0: once)
                upd = np.zeros_like(h)
                nz = np.nonzero(ck)[0]
                V = np.tensordot(Cp[:, nz, :], ck[nz], axes=(1, 0))      # (nT, D+1)
                for sh in ([k, -k] if k else [0]):
                    for dd in range(D + 1):
                        e = dd + sh
                        if em <= e <= D:
                            upd[:, e - em] += V[:, dd]
                h -= upd
            # residual: all h in degrees <= 0 must vanish now
            if (h[:, :max(0, -em) + 1] != 0).any():
                bad_level += 1
            F = {0: 1}
            for (_, kk) in W.runs(s):
                if kk > 1:
                    F = poly_mul(F, qfact(kk))
            for U in np.nonzero(coef.any(axis=1))[0]:
                cpoly = {}
                for k in range(K + 1):
                    if coef[U, k]:
                        cpoly[k] = cpoly.get(k, 0) + int(coef[U, k])
                        if k:
                            cpoly[-k] = cpoly.get(-k, 0) + int(coef[U, k])
                full = poly_mul(cpoly, F)
                mine[U][key] = {e: c for e, c in full.items() if c}
        log("   %d / %d classes" % (min(len(reps), c0 + chunk), len(reps)))
    log("level algorithm: residual non-zero in degrees <= 0 at %d classes (must be 0)" % bad_level)
    # match
    def fpkey(fp):
        return tuple(sorted((k, tuple(sorted(v.items()))) for k, v in fp.items()))
    mk = Counter(fpkey(f) for f in mine)
    tk = Counter(fpkey(f) for f in theirs)
    mymap = {fpkey(f): U for U, f in enumerate(mine)}
    _tmap = {}
    for _ti, _f in enumerate(theirs):
        _k = fpkey(_f)
        if _k in mymap:
            _tmap[mymap[_k]] = r8["rows"][_ti]["tid"]
    json.dump({"U_to_tid": {str(u): t for u, t in _tmap.items()}, "members": [t["member"] for t in terms["types"]],
               "combinations": [t["combination"] for t in terms["types"]]},
              open(os.path.join(HERE, "23_data", "map26_A5_w3.json"), "w"))
    log("wrote 23_data/map26_A5_w3.json: %d classes mapped" % len(_tmap))
    matched = 0
    ext_eq = 0
    for T, f in enumerate(theirs):
        key = fpkey(f)
        if key in mymap:
            matched += 1
            U = mymap[key]
            row = r8["rows"][T]
            h0, lst = row["ext"]
            e = [0] * len(myext[U])
            for dh, mu in lst:
                e[h0 + dh] += mu
            if tuple(e) == myext[U]:
                ext_eq += 1
    log("distinct footprints: mine %d, front 21 %d" % (len(mk), len(tk)))
    log("RESULT: front-21 types matched to a 26 class by the full vertex footprint: %d / %d; of these with equal Ext "
        "polynomial: %d" % (matched, len(theirs), ext_eq))
    nonmono = sum(1 for T, f in enumerate(theirs) if fpkey(f) in mymap and mymap[fpkey(f)] >= 1003)
    log("matched front-21 types that are non-monomial classes in 26: %d (expected 117)" % nonmono)


def poly_mul(a, b):
    out = defaultdict(int)
    for i, x in a.items():
        for j, y in b.items():
            out[i + j] += x * y
    return dict(out)


def qfact(n):
    p = {0: 1}
    for k in range(1, n + 1):
        p = poly_mul(p, {2 * i - (k - 1): 1 for i in range(k)})
    return p


if __name__ == "__main__":
    main()
