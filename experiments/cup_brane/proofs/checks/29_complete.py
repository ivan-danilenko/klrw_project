#!/usr/bin/env python3
"""
29 -- completion of a family of types by LEADING STATES (29_lib.lead_state, variant V2) instead of 26's <= 2-defect
candidates.  Same certificate as Algorithm 26.9 (Lemma 26.8: positivity + (S)): a candidate s with G_ss free of negative
degrees has m_s = sum_T c_T b_T with c_T in N, [q^0]G_ss = sum c_T^2; d(s) = [q^0]G_ss - sum_{T known} c_T^2; if d(s) = 1
the residual r = m_s - sum_{T known} c_T b_T is the class of a new type.  Pairings of the new class with the remaining
candidates: [q^0]<m_s, m_t> - sum_T c_T [q^0]<b_T, m_t> (all [q^0], exact).

    python3 29_complete.py CASE --family PATH [--variant V2] [--threads 4] [--out PATH] [--maxcand N]

Candidates: the leading states of all labels with lowest(G_ss) = 0 and d(s) != 0 after the family; processed in label order
(29_lib.Root.order_key), the loop restarts from the first candidate with d = 1 after every new class.
Output (--out): canonfast format {case, nwhole, whole, new: [{source, combination}]} = the input family + the new classes,
plus "lead_new": the labels of the new classes' source states, and "left": candidates with d != 0 at the end.
"""
import os
import sys
import gzip
import json
import time
import importlib
from collections import Counter

import numpy as np
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
W = importlib.import_module("26_whole")
L = importlib.import_module("29_lib")
FM = importlib.import_module("29_fam")
log = FM.log


def main():
    a = sys.argv[1:]
    name = a[0]
    fpath = a[a.index("--family") + 1]
    variant = a[a.index("--variant") + 1] if "--variant" in a else "V2"
    threads = int(a[a.index("--threads") + 1]) if "--threads" in a else 4
    out = a[a.index("--out") + 1] if "--out" in a else None
    case = W.Case(name)
    R = L.Root(case)
    fam, kind = FM.load_canonfast(case, fpath)
    raw = json.load(gzip.open(fpath, "rt")) if fpath.endswith(".gz") else json.load(open(fpath))
    nK0 = len(fam)
    F = FM.Family(case, fam, threads=threads)
    pred = W.PREDICTED_TYPES[name]
    log("%s: family %d classes (%d states); simples %d; deficit %d" % (name, nK0, len(F.states), pred, pred - nK0))
    labs = sorted(R.labels(), key=R.order_key)
    lead = [R.lead_state(l, variant) for l in labs]
    KN = F.KN
    enc = KN.encode(lead)
    ar = np.arange(len(lead))
    low, S = KN.series(lead, enc, (ar, ar), 0, eoff=-24)
    q0 = S[:, 24].astype(np.int64)
    nn = [j for j in range(len(lead)) if low[j] == 0]
    log("leading states: %d; with G_ss free of negative degrees: %d; lowest exponents %s" % (
        len(lead), len(nn), dict(sorted(Counter(low.tolist()).items()))))
    cand = [lead[j] for j in nn]
    jof = {i: nn[i] for i in range(len(cand))}
    if "--extra" in a:                     # extra candidate states (json list of state strings, or a --left file)
        ex = json.load(open(a[a.index("--extra") + 1]))
        ex = [(r["state"] if "state" in r else r["source"]) if isinstance(r, dict) else r for r in (ex["left"] if isinstance(ex, dict) else ex)]
        ex = [case.parse(x) for x in ex]
        encX = KN.encode(ex)
        arx = np.arange(len(ex))
        lowx, Sx = KN.series(ex, encX, (arx, arx), 0, eoff=-24)
        keepx = [k for k in range(len(ex)) if lowx[k] == 0 and ex[k] not in set(cand)]
        log("extra candidates: %d given, %d with G_ss free of negative degrees and new" % (len(ex), len(keepx)))
        for k in keepx:
            jof[len(cand)] = None
            cand.append(ex[k])
        q0 = np.concatenate([q0[nn], Sx[keepx, 24].astype(np.int64)])
    else:
        q0 = q0[nn]
    G, npairs = F.q0(cand)
    log("q0 pairings with the family: %d exact pair tests" % npairs)
    G = G.tolil()
    d = q0 - np.array([sum(v * v for v in G.data[i]) for i in range(len(cand))], dtype=np.int64)
    assert (d >= 0).all(), "negative d: inconsistent"
    act = [i for i in range(len(cand)) if d[i] > 0]
    log("candidates with d > 0 after the family: %d; by d %s" % (len(act), dict(sorted(Counter(d[act].tolist()).items()))))
    # q0 between active candidates (for the pairings of new classes)
    sub = [cand[i] for i in act]
    encA = KN.encode(sub)
    I, J = np.meshgrid(np.arange(len(sub)), np.arange(len(sub)), indexing="ij")
    lowA, cA = KN.counts(encA, (I.ravel(), J.ravel()), 0, eoff=0)
    assert (lowA >= 0).all()
    GA = cA[:, 0].reshape(len(sub), len(sub))
    pos = {i: k for k, i in enumerate(act)}
    # rows of G restricted to the active candidates, as dicts class -> c
    rows = {i: dict(zip(G.rows[i], G.data[i])) for i in act}
    newcls = []                     # (candidate index, dict class -> coefficient subtracted)
    extra_pair = {}                 # (new class id) -> vector of [q^0]<b_U, m_t> over active candidates (by position)
    dd = {i: int(d[i]) for i in act}
    while True:
        ones = [i for i in act if dd[i] == 1]
        if not ones:
            break
        i = ones[0]
        cT = {T: v for T, v in rows[i].items() if v}
        comb = {cand[i]: {0: 1}}
        for T, v in cT.items():
            for s_, xp in F.classes[T].items():
                for e, x in xp.items():
                    comb.setdefault(s_, {})
                    comb[s_][e] = comb[s_].get(e, 0) - v * x
        comb = {k: {e: x for e, x in p.items() if x} for k, p in comb.items()}
        comb = {k: p for k, p in comb.items() if p}
        # pairings of the new class with all active candidates: [q^0]<m_s, m_t> - sum_T c_T [q^0]<b_T, m_t>
        pv = {}
        for t in act:
            val = int(GA[pos[i], pos[t]])
            rt = rows[t]
            for T, v in cT.items():
                val -= v * rt.get(T, 0)
            if val:
                pv[t] = val
        U = F.add_class(comb)
        assert pv.get(i) == 1, "self pairing of the new class is not 1: %s" % pv.get(i)
        for t, val in pv.items():
            rows[t][U] = val
            dd[t] -= val * val
            assert dd[t] >= 0, "negative d after a new class: inconsistent"
        newcls.append((i, U, comb))
        if len(newcls) % 20 == 0:
            log("   %d new classes" % len(newcls))
    left = {i: dd[i] for i in act if dd[i]}
    tot = len(F.classes)
    log("RESULT %s: family %d + new %d = %d; simples %d: %s; candidates with d != 0 left: %d %s" % (
        name, nK0, len(newcls), tot, pred, "EQUAL" if tot == pred else "DIFFERENT", len(left),
        dict(Counter(left.values()))))
    if out:
        integ = lambda comb: all(set(p) == {0} for p in comb.values())
        res = dict(case=name, nwhole=raw["nwhole"], whole=raw["whole"],
                   new=raw["new"] + [dict(source=case.fmt(cand[i]),
                                          combination=[[case.fmt(k), int(p[0])] for k, p in comb.items()])
                                     for (i, U, comb) in newcls if integ(comb)],
                   new_laurent=raw.get("new_laurent", []) + [
                       dict(source=case.fmt(cand[i]), combination=[[case.fmt(k), {str(e): int(x) for e, x in p.items()}]
                                                                   for k, p in comb.items()])
                       for (i, U, comb) in newcls if not integ(comb)],
                   lead_new=[dict(source=case.fmt(cand[i]), label=None if jof[i] is None else [
                                      R.fmt_g(labs[jof[i]][0]), R.fmt_g(labs[jof[i]][1]),
                                      [R.fmt_g(R.roots[r]) for r in labs[jof[i]][3]]],
                                  d_after_family=int(d[i]), n_family_summands=len(rows[i]) - 0)
                             for (i, U, comb) in newcls],
                   left=[dict(source=case.fmt(cand[i]), d=int(v)) for i, v in left.items()])
        with gzip.open(out, "wt") as fh:
            json.dump(res, fh)
        log("written", out)


if __name__ == "__main__":
    main()
