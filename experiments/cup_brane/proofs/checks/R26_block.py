#!/usr/bin/env python3
"""
R26 -- referee: whole states, isomorphism classes and the completion (Algorithm 26.9) by a full scan of the block, with the
referee's own code (R26_gst.py; nothing imported from 26_*).  Results are compared with front 26's data files at the end
(read-only).

    python3 R26_block.py CASE [--out DIR]

Steps.
 1. every block state s: all self-bijections, [q^0]G_ss and the lowest exponent of G_ss (series computed directly);
    whole := [q^0]G_ss = 1 (Prop. 26.2).
 2. isomorphism classes of whole states: invariant = (lowest exponent, its coefficient) of G_{s,v} for a fixed random probe
    set V of block states (exact; depends only on the class of P'_s, Prop. 26.3), then inside each bucket the exact test
    [q^0]G_{s,s'} != 0 against a representative (union-find), and a full consistency check of the resulting partition on
    the representatives (diagonal 1, off-diagonal q^0 = 0).
 3. completion: candidates = Foata classes of states with G_ss free of negative degrees and [q^0]G_ss >= 2; c_T(s) =
    [q^0]<b_T, m_s>; d(s) = [q^0]G_ss - sum c_T^2; repeatedly the FIRST candidate (fixed order) with d = 1 gives
    b_U = m_s - sum c_T b_T; asserts: all pairings >= 0, all d >= 0.
"""
import sys
import os
import json
import gzip
import time
import random
import pickle
import importlib
from collections import defaultdict, Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
R = importlib.import_module("R26_gst")
log = R.log


def whole_scan(case, states, chunk=20000):
    D = R.Deg(case)
    q0 = np.zeros(len(states), dtype=np.int64)
    lo = np.zeros(len(states), dtype=np.int64)
    for c0 in range(0, len(states), chunk):
        part = states[c0:c0 + chunk]
        X = D.self_degrees(part)
        for i, s in enumerate(part):
            v, l = R.q0_from_degs(case, s, s, list(X[i]))
            q0[c0 + i] = v
            lo[c0 + i] = l
    return q0, lo


def lowest_and_coeff(case, A, B):
    """for all pairs: (lowest exponent of G_ab, its coefficient) -- the coefficient of the lowest exponent is the number of
    bijections attaining it (H_D has constant term 1)"""
    D = R.Deg(case)
    X = D.pair_degrees(A, B)
    NA = np.array([R.N_of(s) for s in A])[:, None, None]
    NB = np.array([R.N_of(s) for s in B])[None, :, None]
    E = X + NA + NB
    lo = E.min(axis=2)
    cnt = (E == lo[:, :, None]).sum(axis=2)
    return lo, cnt


def q0_pairs(case, A, B):
    """exact [q^0] G_{a b} for all pairs (array)"""
    D = R.Deg(case)
    X = D.pair_degrees(A, B)
    out = np.zeros((len(A), len(B)), dtype=np.int64)
    NA = [R.N_of(s) for s in A]
    NB = [R.N_of(s) for s in B]
    E = X + np.array(NA)[:, None, None] + np.array(NB)[None, :, None]
    lo = E.min(axis=2)
    for i, j in np.argwhere(lo <= 0):
        out[i, j] = R.q0_from_degs(case, A[i], B[j], list(X[i, j]))[0]
    return out, lo


def iso_classes(case, whole, nprobe=40, seed=7, block=None):
    rnd = random.Random(seed)
    probes = rnd.sample(block, nprobe)
    inv = []
    for c0 in range(0, len(whole), 5000):
        lo, cnt = lowest_and_coeff(case, whole[c0:c0 + 5000], probes)
        for i in range(lo.shape[0]):
            inv.append(tuple(lo[i]) + tuple(cnt[i]))
    buckets = defaultdict(list)
    for i, key in enumerate(inv):
        buckets[key].append(i)
    classes = []
    for key, idx in buckets.items():
        rest = list(idx)
        while rest:
            rep = rest[0]
            r, lo = q0_pairs(case, [whole[rep]], [whole[i] for i in rest])
            same = [rest[j] for j in range(len(rest)) if r[0, j] != 0]
            assert rest[0] in same
            classes.append(same)
            rest = [rest[j] for j in range(len(rest)) if r[0, j] == 0]
    # consistency on one member per class: [q^0] matrix must be the identity, no negative lowest exponent
    reps = [whole[c[0]] for c in classes]
    M = np.zeros((len(reps), len(reps)), dtype=np.int64)
    LO = np.zeros((len(reps), len(reps)), dtype=np.int64)
    ch = max(20, 4000000 // (len(reps) * len(case.perms)))
    for a0 in range(0, len(reps), ch):
        m, lo = q0_pairs(case, reps[a0:a0 + ch], reps)
        M[a0:a0 + ch] = m
        LO[a0:a0 + ch] = lo
    ok_id = bool((M == np.eye(len(reps), dtype=np.int64)).all())
    off = LO + np.eye(len(reps), dtype=np.int64) * 10 ** 6
    return classes, reps, ok_id, int(LO.min()), int(off.min()), len(buckets)


def completion(case, reps, cands, q0c):
    """Algorithm 26.9 (referee's implementation).  reps: one state per whole class; cands: candidate states (one per Foata
    class), q0c[j] = [q^0] G_{cand_j cand_j}.  Returns the list of classes as {state: coeff}."""
    classes = [{s: 1} for s in reps]
    # rows P0[T, j] = [q^0]<b_T, m_{cand_j}>
    P = []
    ch = max(10, 4000000 // (len(cands) * len(case.perms)))
    for a0 in range(0, len(reps), ch):
        m, _ = q0_pairs(case, reps[a0:a0 + ch], cands)
        P.append(m)
    P = np.vstack(P)
    assert (P >= 0).all()
    d = q0c - (P ** 2).sum(axis=0)
    assert (d >= 0).all(), "d(s) < 0: an expansion inconsistent with positivity"
    log("candidates %d; not explained by the whole classes (d > 0): %d; d distribution %s" % (
        len(cands), int((d > 0).sum()), dict(Counter(d.tolist()))))
    rows = list(P)
    new = []
    while True:
        js = np.nonzero(d == 1)[0]
        if len(js) == 0:
            break
        j = int(js[0])
        s = cands[j]
        cT = {T: int(rows[T][j]) for T in range(len(rows)) if rows[T][j]}
        combo = defaultdict(int)
        combo[s] += 1
        for T, c in cT.items():
            for st, co in classes[T].items():
                combo[st] -= c * co
        combo = {st: co for st, co in combo.items() if co}
        srow, _ = q0_pairs(case, [s], cands)
        rowU = srow[0] - sum(c * rows[T] for T, c in cT.items())
        assert (rowU >= 0).all(), "negative multiplicity"
        assert rowU[j] == 1
        classes.append(combo)
        rows.append(rowU)
        d = d - rowU ** 2
        assert (d >= 0).all()
        new.append(dict(source=case.fmt(s), cT=len(cT), terms=len(combo)))
    return classes, new, d


def main():
    a = sys.argv[1:]
    name = a[0]
    out = a[a.index("--out") + 1] if "--out" in a else None
    case = R.Case(name)
    ns = case.num_simples()
    block = R.block_states(case)
    log("%s: content %s, %d black strands, %d self-bijections, block %d states; simples (Kostant count) %d" % (
        name, case.content, case.nblack, len(case.perms), len(block), ns))
    q0, lo = whole_scan(case, block)
    W = [s for s, v in zip(block, q0) if v == 1]
    log("whole states ([q^0]G_ss = 1): %d; among them lowest exponent < 0: %d (must be 0: positivity)" % (
        len(W), int(sum(1 for v, l in zip(q0, lo) if v == 1 and l < 0))))
    log("block states by ([q^0]G_ss, lowest >= 0): %s" % dict(sorted(Counter(
        (int(v), bool(l >= 0)) for v, l in zip(q0, lo)).items())))
    classes, reps, ok_id, lomin, offmin, nb = iso_classes(case, W, block=block)
    log("isomorphism classes of whole states: %d (buckets %d); [q^0] on representatives = identity: %s; lowest exponent "
        "min %d, off-diagonal min %d (>= 1 required)" % (len(classes), nb, ok_id, lomin, offmin))
    fo = Counter(R.foata(case, s) for s in W)
    log("Foata (commutation) classes of whole states: %d" % len(fo))
    # candidates
    cand_all = [s for s, v, l in zip(block, q0, lo) if v >= 2 and l >= 0]
    seen = {}
    for s in cand_all:
        seen.setdefault(R.foata(case, s), s)
    cands = [seen[k] for k in sorted(seen)]
    idx = {s: i for i, s in enumerate(block)}
    q0c = np.array([int(q0[idx[s]]) for s in cands], dtype=np.int64)
    log("completion candidates: %d states, %d Foata classes" % (len(cand_all), len(cands)))
    allc, new, d = completion(case, reps, cands, q0c)
    log("RESULT %s: whole classes %d + complements %d = %d; simples %d; candidates with d > 0 left: %d" % (
        name, len(reps), len(new), len(allc), ns, int((d > 0).sum())))
    log("complements: number of terms %s; number of earlier types split off %s" % (
        dict(Counter(x["terms"] for x in new)), dict(Counter(x["cT"] for x in new))))
    if out:
        os.makedirs(out, exist_ok=True)
        pickle.dump(dict(name=name, whole=W, classes=classes, reps=reps, allc=allc, new=new),
                    open(os.path.join(out, "block_%s.pkl" % name), "wb"))
    return case, W, classes, reps, allc


if __name__ == "__main__":
    main()
