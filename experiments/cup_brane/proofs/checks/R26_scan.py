#!/usr/bin/env python3
"""
R26 -- referee: streaming full-block scan (numpy; no list of all block states in memory) for the larger scannable blocks
(D5_w5: 5.0 M states, D6_w1: 15.0 M), then isomorphism classes of whole states and the completion (Algorithm 26.9) with
the functions of R26_block.py.  Also: the lexicographic normal form of every whole state is whole (Remark (iii)'s
conclusion), counted.

    python3 R26_scan.py CASE [--out DIR] [--nocomplete]
"""
import sys
import os
import time
import pickle
import itertools
import importlib
from collections import defaultdict, Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
R = importlib.import_module("R26_gst")
B = importlib.import_module("R26_block")
log = R.log


def multiset_words(mult):
    cols = sorted(mult)
    n = sum(mult.values())
    out = []
    cur = [0] * n
    left = dict(mult)

    def rec(i):
        if i == n:
            out.append(list(cur))
            return
        for c in cols:
            if left[c]:
                left[c] -= 1
                cur[i] = c
                rec(i + 1)
                left[c] += 1
    rec(0)
    return np.array(out, dtype=np.int64)


def scan(case, chunk=30000, keep_cands=True):
    words = multiset_words(case.mult)
    nb = case.nblack
    L = nb + 2
    perms = case.perms
    lab_of = {}
    whole, cands = [], []
    stats = Counter()
    nstates = 0
    for r1 in range(L):
        for r2 in range(r1 + 1, L):
            bcols = [p for p in range(L) if p not in (r1, r2)]
            for c0 in range(0, len(words), chunk):
                Wc = words[c0:c0 + chunk]
                ns = len(Wc)
                st = np.zeros((ns, L), dtype=np.int64)
                st[:, bcols] = Wc
                st[:, r1] = case.reds[0]
                st[:, r2] = case.reds[1]
                nstates += ns
                # label positions
                pos = np.zeros((ns, case.L), dtype=np.int64)
                for c in sorted(case.mult):
                    m = (st == c)
                    order = np.cumsum(m, axis=1) - 1
                    for i in range(case.mult[c]):
                        rows, cols = np.nonzero(m & (order == i))
                        pos[rows, case.lid[(c, i)]] = cols
                pos[:, case.lid[(-1, 0)]] = r1
                pos[:, case.lid[(-1, 1)]] = r2
                O = (pos[:, :, None] < pos[:, None, :])
                F = (case.cd[None] * O).astype(np.int64)
                Oi = O.astype(np.int64)
                E = np.zeros((ns, len(perms)), dtype=np.int64)
                for k, p in enumerate(perms):
                    E[:, k] = case.C0 - np.einsum("sxy,sxy->s", F, Oi[:, p][:, :, p])
                # runs
                start = np.ones((ns, L), dtype=bool)
                start[:, 1:] = (st[:, 1:] != st[:, :-1]) | (st[:, 1:] < 0)
                rid = np.cumsum(start, axis=1)
                # run lengths: count per run id
                lens = np.zeros((ns, L + 1), dtype=np.int64)
                np.add.at(lens, (np.repeat(np.arange(ns), L), rid.reshape(-1)), 1)
                N = (lens * (lens - 1) // 2).sum(axis=1)
                pk = np.stack([(lens == k).sum(axis=1) for k in (2, 3, 4, 5)], axis=1)
                Es = E + 2 * N[:, None]
                hl = hloc_vec(case, st)
                lo = Es.min(axis=1)
                q0 = np.zeros(ns, dtype=np.int64)
                need = np.nonzero(lo <= 0)[0]
                if len(need):
                    keys = [tuple(int(x) for x in pk[i]) for i in need]
                    grp = defaultdict(list)
                    for i, kk in zip(need, keys):
                        grp[kk].append(i)
                    for kk, idx in grp.items():
                        idx = np.array(idx)
                        pat = tuple(sorted(sum([[k] * kk[j] for j, k in enumerate((2, 3, 4, 5))], [])))
                        Kmax = int(-lo[idx].min() // 2)
                        S = np.array(R.S_series(nb, pat, pat, Kmax), dtype=np.int64)
                        e = Es[idx]
                        ok = (e <= 0) & (e % 2 == 0)
                        k_ = np.where(ok, -e // 2, 0)
                        q0[idx] = (ok * S[k_]).sum(axis=1)
                for i in np.nonzero(q0 == 1)[0]:
                    whole.append(tuple(int(x) for x in st[i]))
                if keep_cands:
                    for i in np.nonzero((q0 >= 2) & (lo >= 0))[0]:
                        cands.append((tuple(int(x) for x in st[i]), int(q0[i])))
                stats["cand_states"] += int(((q0 >= 2) & (lo >= 0)).sum())
                stats["hloc_true_not_whole"] += int((hl & (q0 != 1)).sum())
                stats["hloc_false_whole"] += int((~hl & (q0 == 1)).sum())
                stats["neg_and_q0_1"] += int(((q0 == 1) & (lo < 0)).sum())
    return nstates, whole, cands, stats


def hloc_vec(case, st):
    """H_loc for every row of the state array: consecutive runs c^(a) u c^(b) need wt_c(u) >= a + b"""
    ns, L = st.shape
    ok = np.ones(ns, dtype=bool)
    for c, m in case.mult.items():
        if m < 2:
            continue
        isc = (st == c)
        # d(c, x) per position
        dc = np.zeros((ns, L), dtype=np.int64)
        for x in set(int(v) for v in np.unique(st)):
            if x == c:
                continue
            dc[st == x] = case.d(c, x)
        pref = np.concatenate([np.zeros((ns, 1), dtype=np.int64), np.cumsum(dc, axis=1)], axis=1)
        order = np.cumsum(isc, axis=1) - 1
        P = np.zeros((ns, m), dtype=np.int64)
        for i in range(m):
            rows, cols = np.nonzero(isc & (order == i))
            P[rows, i] = cols
        adj = P[:, 1:] == P[:, :-1] + 1               # (ns, m-1): occurrence i and i+1 in one run
        # run length of each occurrence
        rl = np.ones((ns, m), dtype=np.int64)
        for i in range(m):
            # extend left
            k = i
            cnt = np.ones(ns, dtype=np.int64)
            alive = np.ones(ns, dtype=bool)
            for j in range(i - 1, -1, -1):
                alive &= adj[:, j]
                cnt += alive
            alive = np.ones(ns, dtype=bool)
            for j in range(i, m - 1):
                alive &= adj[:, j]
                cnt += alive
            rl[:, i] = cnt
        for i in range(m - 1):
            gap = ~adj[:, i]
            wt = pref[np.arange(ns), P[:, i + 1]] - pref[np.arange(ns), P[:, i] + 1]
            ok &= ~(gap & (wt < rl[:, i] + rl[:, i + 1]))
    return ok


def lexnf(case, s):
    rest = list(s)
    out = []
    while rest:
        best = None
        for i, x in enumerate(rest):
            if all(case.commute(y, x) for y in rest[:i]):
                if best is None or x < rest[best]:
                    best = i
        out.append(rest.pop(best))
    return tuple(out)


def main():
    a = sys.argv[1:]
    name = a[0]
    out = a[a.index("--out") + 1] if "--out" in a else None
    case = R.Case(name)
    ns = case.num_simples()
    log("%s: content %s, %d black strands, %d self-bijections; simples (Kostant) %d" % (
        name, case.content, case.nblack, len(case.perms), ns))
    nst, whole, cands, stats = scan(case, keep_cands="--nocomplete" not in a)
    log("block %d states; whole %d (with a negative exponent: %d); candidate states (q0 >= 2, no negative exponent) %d" % (
        nst, len(whole), stats["neg_and_q0_1"], stats["cand_states"]))
    log("H_loc (vectorised, all states): H_loc but not whole %d; whole but not H_loc %d" % (
        stats["hloc_true_not_whole"], stats["hloc_false_whole"]))
    wset = set(whole)
    fo = Counter(R.foata(case, s) for s in whole)
    lexbad = sum(1 for s in whole if lexnf(case, s) not in wset)
    log("Foata classes of whole states: %d; whole states whose lexicographic normal form is not whole: %d" % (
        len(fo), lexbad))
    # one whole state per commutation (Foata) class: commutation-equivalent whole states give isomorphic P' without shift
    # (degree-0 invertible crossings; same runs by the corrected Remark (iii)), so this loses nothing
    fo_rep = {}
    for s in whole:
        fo_rep.setdefault(R.foata(case, s), s)
    wreps = [fo_rep[k] for k in sorted(fo_rep)]
    del whole, wset
    classes, reps, ok_id, lomin, offmin, nbk = B.iso_classes(case, wreps, block=wreps + [c for c, _ in cands[:2000]])
    log("RESULT %s: isomorphism classes of whole states %d (buckets %d); identity on reps: %s; off-diagonal lowest >= 1: %s" % (
        name, len(classes), nbk, ok_id, offmin >= 1))
    if "--nocomplete" in a:
        if out:
            pickle.dump(dict(name=name, whole=[], classes=[], reps=reps, allc=[{s: 1} for s in reps], new=[]),
                        open(os.path.join(out, "block_%s.pkl" % name), "wb"))
        return
    seen = {}
    for s, v in cands:
        seen.setdefault(R.foata(case, s), (s, v))
    keys = sorted(seen)
    cs = [seen[k][0] for k in keys]
    q0c = np.array([seen[k][1] for k in keys], dtype=np.int64)
    log("completion candidates: %d states, %d Foata classes" % (len(cands), len(cs)))
    allc, new, d = B.completion(case, reps, cs, q0c)
    log("RESULT %s: whole classes %d + complements %d = %d; simples %d; candidates with d > 0 left: %d" % (
        name, len(reps), len(new), len(allc), ns, int((d > 0).sum())))
    if out:
        pickle.dump(dict(name=name, whole=wreps, classes=classes, reps=reps, allc=allc, new=new),
                    open(os.path.join(out, "block_%s.pkl" % name), "wb"))


if __name__ == "__main__":
    main()
