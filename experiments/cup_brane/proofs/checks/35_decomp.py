"""
35 -- step 1 (combinatorics only, no KLRW product): for every stored complement type U of a case,
  * the source state s of 26 (the state the stored idempotent g_U is cut from) and the leading state l of 29 (Def. 29.2),
  * the decomposition [P'_x] = sum_V c_V(q) b_V at x = s and x = l (exact, c = C'^{-1}<b, m_x>, complete family),
  * for every other summand V that is WHOLE: the double cosets x -> s_V with delta <= 0 (26 Lemma 26.2), their number
    against [q^0]G, and same-colour inversions of the run-minimal representatives.
Leading states are read from 29_data/tri_CASE_V2.json.gz (canonfast indexing) and mapped to the koszul indexing by
[q^0]<b^K_i, b^F_j> = delta (both families are the canonical basis, 30 Thm 30.1).

    python3 35_decomp.py CASE            (writes 35_data/decomp_CASE.json)
"""
import os
import sys
import json
import gzip
import time
import importlib
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
X = importlib.import_module("35_lib")
RL = X.RL
T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


def canonfast_map(F):
    """koszul index of every canonfast type (by [q^0] pairing)"""
    d = json.load(gzip.open(os.path.join(HERE, "26_data", "canonfast_%s.json.gz" % F.case), "rt"))
    fam = [{F.C.parse(s): 1} for s in d["whole"]] + [{F.C.parse(s): int(c) for s, c in e["combination"]} for e in d["new"]]
    statesF = sorted(set(s for cb in fam for s in cb))
    statesK = sorted(set(s for cb in F.combos for s in cb))
    e0, G = F.PR.series(statesK, statesF, 0)
    G0 = G[:, :, -e0] if e0 <= 0 else np.zeros((len(statesK), len(statesF)), dtype=np.int64)
    iK = {s: i for i, s in enumerate(statesK)}
    iF = {s: i for i, s in enumerate(statesF)}
    CK = np.zeros((len(statesK), F.nT), dtype=np.int64)
    for U, cb in enumerate(F.combos):
        for s, co in cb.items():
            CK[iK[s], U] += co
    CF = np.zeros((len(statesF), len(fam)), dtype=np.int64)
    for U, cb in enumerate(fam):
        for s, co in cb.items():
            CF[iF[s], U] += co
    P = CK.T @ G0 @ CF
    assert P.shape == (F.nT, F.nT)
    assert (np.abs(P).sum(axis=0) == 1).all() and (np.abs(P).sum(axis=1) == 1).all(), "not a permutation"
    assert (P >= 0).all()
    return {int(j): int(i) for i, j in zip(*np.nonzero(P))}


def main():
    case = sys.argv[1]
    F = X.Fam(case, load_parts=False)
    log("%s: %d types, %d whole, %d complements" % (case, F.nT, F.nW, F.nT - F.nW))
    mp = canonfast_map(F)
    log("canonfast -> koszul map: a permutation [%.0fs]" % (time.time() - T0))
    tri = json.load(gzip.open(os.path.join(HERE, "29_data", "tri_%s_V2.json.gz" % case), "rt"))
    lead = {}
    for r in tri["rows"]:
        lead[mp[int(r["type"])]] = F.C.parse(r["state"])
    assert len(lead) == F.nT
    comps = list(range(F.nW, F.nT))
    src = [F.state[U] for U in comps]
    lds = [lead[U] for U in comps]
    emin_s, dec_s = F.decompose(src, emax=4)
    emin_l, dec_l = F.decompose(lds, emax=6)
    log("decompositions: source emin %d, leading emin %d [%.0fs]" % (emin_s, emin_l, time.time() - T0))
    adj = RL.edges(RL.CT[case])
    rows = []
    stat = Counter()
    for k, U in enumerate(comps):
        row = dict(U=U, source=X.fmt(src[k]), lead=X.fmt(lds[k]), same=(src[k] == lds[k]))
        for tag, x, dec in (("source", src[k], dec_s[k]), ("lead", lds[k], dec_l[k])):
            assert dec.get(U) == {0: 1}, (tag, U, dec.get(U))
            others = []
            for V, cc in sorted(dec.items()):
                if V == U:
                    continue
                ent = dict(V=V, whole=F.whole[V], mult={str(e): c for e, c in sorted(cc.items())})
                if F.whole[V]:
                    cos = X.cosets_upto(adj, x, F.state[V], 0)
                    ent["cosets_le0"] = [dict(delta=c["delta"], ncc=X.ncc_of(x, c["d"])) for c in cos]
                    ent["q0"] = cc.get(0, 0)
                others.append(ent)
                stat["%s: summand %s, mult %s" % (tag, "whole" if F.whole[V] else "COMPLEMENT",
                                                  "+".join("%dq^%d" % (c, e) for e, c in sorted(cc.items())))] += 1
                if F.whole[V]:
                    n0 = sum(1 for c in ent["cosets_le0"] if c["delta"] == 0)
                    nneg = sum(1 for c in ent["cosets_le0"] if c["delta"] < 0)
                    ninv = sum(1 for c in ent["cosets_le0"] if c["ncc"] > 0)
                    stat["%s: whole summand: #delta=0 cosets == [q^0]c: %s; delta<0 cosets: %s; with inversion: %s" % (
                        tag, n0 == cc.get(0, 0), nneg > 0, ninv > 0)] += 1
            row[tag + "_summands"] = others
            stat["%s: number of other summands %d" % (tag, len(others))] += 1
        stat["source == lead: %s" % row["same"]] += 1
        rows.append(row)
    for k, v in sorted(stat.items()):
        log("  %5d  %s" % (v, k))
    out = os.path.join(HERE, "35_data", "decomp_%s.json" % case)
    json.dump(dict(case=case, rows=rows, stats=dict(stat)), open(out, "w"), indent=0)
    log("written %s [%.0fs]" % (out, time.time() - T0))


if __name__ == "__main__":
    main()
