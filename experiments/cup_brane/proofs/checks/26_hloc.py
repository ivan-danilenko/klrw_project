#!/usr/bin/env python3
"""
26 -- Theorem 26.5 (local criterion H_loc) against the exact criterion of Lemma 26.4 / Prop. 26.2 (pure python3 + numpy).

    python3 26_hloc.py block CASE          all states of the block: (whole?, H_loc?) counts (must be only (T,T), (F,F))
    python3 26_hloc.py sample CASE N       N random normal forms from 26_data/dfs_CASE.txt.gz (all satisfy H_loc by
                                           construction): exact wholeness test over all self-bijections
    python3 26_hloc.py near CASE N         N random states violating H_loc (random words): must be non-whole (part (a), a check
                                           of the proof's arithmetic)
"""
import sys
import os
import gzip
import random
import importlib
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
W = importlib.import_module("26_whole")
IC = importlib.import_module("26_isocount")


def hloc(case, s):
    R = W.runs(s)
    for i, (c, a) in enumerate(R):
        if c < 0:
            continue
        wt = 0
        for j in range(i + 1, len(R)):
            x, k = R[j]
            if x == c:
                if wt < a + k:
                    return False
                break
            wt += k * case.d(c, x)
    return True


def exact_whole(case, Lb, P, s):
    """[q^0] G_ss = 1  <=>  deg psi_w + 2 N_s > 0 for every self-bijection w outside the run group (Lemma 26.4)"""
    ps = IC.positions(Lb, [s])[0].astype(np.int64)
    T = ps[P]
    a, b = np.triu_indices(Lb.L, 1)
    inv = (np.sign(ps[b] - ps[a])[None, :] != np.sign(T[:, b] - T[:, a]))
    deg = inv.astype(np.int64) @ Lb.cd[a, b].astype(np.int64)
    # run id of each label
    rid = []
    r = 0
    prev = None
    for p_, x in enumerate(s):
        if p_ == 0 or x != prev or x < 0:
            r += 1
        rid.append(r)
        prev = x
    rid = np.array(rid)
    lr = rid[ps]
    inruns = (lr[P] == lr[None, :]).all(axis=1)
    N = W.Nruns(s)
    return bool(((deg + 2 * N > 0) | inruns).all())


def main():
    a = sys.argv[1:]
    mode, name = a[0], a[1]
    case = W.Case(name)
    if mode == "block":
        whole, ns, st = W.whole_in_block(case)
        Wset = set(whole)
        cnt = Counter()
        ex = {}
        for s in case.block_states():
            key = (s in Wset, hloc(case, s))
            cnt[key] += 1
            ex.setdefault(key, s)
        print("%s: %d states; (whole, H_loc): %s; examples %s" % (name, ns, dict(cnt),
                                                                  {str(k): case.fmt(v) for k, v in ex.items()}))
        return
    N = int(a[2])
    Lb = W.Labels(case)
    P = np.array(Lb.perms)
    rnd = random.Random(7)
    if mode == "sample":
        nfs = [x for x in gzip.open(os.path.join(HERE, "26_data", "dfs_%s.txt.gz" % name), "rt").read().split("\n") if x]
        smp = rnd.sample(nfs, min(N, len(nfs)))
        res = Counter(exact_whole(case, Lb, P, case.parse(x)) for x in smp)
        print("%s: %d of %d H_loc normal forms sampled (seed 7), %d bijections each: exactly whole %d, NOT whole %d" % (
            name, len(smp), len(nfs), len(P), res[True], res[False]))
    elif mode == "near":
        blacks = [c for c, m in case.ncol.items() for _ in range(m)]
        res = Counter()
        tried = 0
        while sum(res.values()) < N:
            w = blacks[:]
            rnd.shuffle(w)
            pos = sorted(rnd.sample(range(len(w) + 2), 2))
            s = W.state_tuple(case, w, pos[0], pos[1])
            tried += 1
            if hloc(case, s):
                continue
            res[exact_whole(case, Lb, P, s)] += 1
        print("%s: %d random states violating H_loc: exactly whole %d (must be 0), not whole %d" % (
            name, N, res[True], res[False]))


if __name__ == "__main__":
    main()
