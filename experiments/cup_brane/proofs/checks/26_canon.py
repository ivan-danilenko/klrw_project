#!/usr/bin/env python3
"""
26 -- completing the basis of indecomposable projectives beyond whole states (pure python3 + numpy; no KLRW product).

Setting (26 section 1.7).  K_0 of graded projectives of the block, with the form <x, y> = dim_q Hom, the classes
b_T = [P'_T] (balanced = self-dual normalisation) form an almost orthonormal bar-invariant basis:
<b_T, b_U> in delta_TU + q Z_{>=0}[[q]] (positivity, Webster; 24 Thm 24.2) and the multiplicity polynomials of P'_T in
A g_s are palindromic ((S): simples self-dual up to shift).  For a state s put m_s = [A g_s] (literal runs, balanced) and
G_ss = <m_s, m_s> (26_whole.py, combinatorial).

Lemma 26.8.  If G_ss has no term of negative degree, every summand of A g_s sits in degree 0: m_s = sum_T c_T b_T with
c_T in N, and [q^0] G_ss = sum_T c_T^2.  For a set K of already known classes b_T, c_T = [q^0] <b_T, m_s> (T in K), and
    d(s) := [q^0] G_ss - sum_{T in K} ([q^0] <b_T, m_s>)^2 = sum_{U not in K} c_U^2.
If d(s) = 1, then r := m_s - sum_{T in K} c_T b_T = b_U for ONE new type U (multiplicity 1), and <b_U, .> is computable.

Algorithm: K = the whole-state classes (26_whole.py); candidates = commutation-class representatives of the states with
lo(G_ss) = 0; repeat: find a candidate with d(s) = 1, add r to K (as an integral combination of state classes); until no
candidate has d(s) >= 1.  Output: every type of K as a combination of state classes (26_data/canon_CASE.json).

    python3 26_canon.py CASE [--drop N --seed S]     (--drop: validation -- remove N random whole classes from K first and
                                                    check that exactly these are rediscovered)
"""
import sys
import os
import json
import time
import random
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


def lo_zero_candidates(case, chunk=50000):
    """commutation-class representatives of block states s with G_ss free of negative degrees (lo = 0) and
    [q^0] G_ss >= 2 (non-whole); vectorised (as 26_whole.whole_in_block): with e_w = deg psi_w + 2 N_s over all
    self-bijections w (identity included), lo = min e_w, and if lo = 0 then [q^0] G_ss = #{w : e_w = 0} (Lemma 26.1:
    only exponent-0 terms meet the constant term 1 of the series)"""
    Lb = W.Labels(case)
    words = W.multiset_words(case.ncol)
    nb = case.nblack
    out = {}
    nst = Counter()
    for r1 in range(nb + 2):
        for r2 in range(r1 + 1, nb + 2):
            for c0 in range(0, len(words), chunk):
                Wc = words[c0:c0 + chunk]
                ns = len(Wc)
                pos = Lb.pos_of_words(Wc, r1, r2)
                D = Lb.self_degrees(pos)
                st = np.zeros((ns, nb + 2), dtype=np.int16)
                bcols = [p for p in range(nb + 2) if p not in (r1, r2)]
                st[:, bcols] = Wc
                st[:, r1] = case.reds[0]
                st[:, r2] = case.reds[1]
                start = np.ones((ns, nb + 2), dtype=bool)
                start[:, 1:] = (st[:, 1:] != st[:, :-1]) | (st[:, 1:] < 0)
                rid = np.cumsum(start, axis=1)
                same = (rid[:, :, None] == rid[:, None, :]) & (st[:, :, None] > 0)
                N = (same.sum(axis=(1, 2)) - (st > 0).sum(axis=1)) // 2
                e = D + 2 * N[:, None]
                lo = e.min(axis=1)
                q0 = (e == 0).sum(axis=1)
                sel = lo == 0
                for v in q0[sel]:
                    nst[int(v)] += 1
                for i in np.nonzero(sel & (q0 >= 2))[0]:
                    s = tuple(int(x) for x in st[i])
                    k = W.lexnf(case, s)
                    if k not in out:
                        out[k] = (s, int(q0[i]))
    return list(out.values()), nst


def main():
    a = sys.argv[1:]
    name = a[0]
    case = W.Case(name)
    drop = int(a[a.index("--drop") + 1]) if "--drop" in a else 0
    seed = int(a[a.index("--seed") + 1]) if "--seed" in a else 1
    d = json.load(open(os.path.join(HERE, "26_data", "whole_%s.json" % name)))
    reps = [case.parse(c["member"]) for c in d["classes"]]
    log("%s: %d whole-state classes; predicted number of simples %s" % (name, len(reps), W.PREDICTED_TYPES.get(name)))
    dropped = []
    if drop:
        rnd = random.Random(seed)
        dropped = rnd.sample(range(len(reps)), drop)
        log("VALIDATION MODE: dropping %d whole classes (seed %d)" % (drop, seed))
    known = [i for i in range(len(reps)) if i not in set(dropped)]
    cands, nst = lo_zero_candidates(case)
    log("block states with lo(G_ss) = 0 by [q^0] G_ss: %s; candidates (commutation classes, q0 >= 2): %d" % (
        dict(sorted(nst.items())), len(cands)))
    PR = TM.Pairing(case)
    cst = [c[0] for c in cands]
    q0s = np.array([c[1] for c in cands])
    # [q^0] <b_T, m_s> for whole known T and all candidates
    kst = [reps[i] for i in known]
    H = np.zeros((len(kst), len(cst)), dtype=np.int64)
    for c0 in range(0, len(cst), 1500):
        emin, arr = PR.series(kst, cst[c0:c0 + 1500], 0)
        assert emin >= 0 or arr[:, :, :(-emin)].sum() == 0, "negative degree in <b_T, m_s> for a lo = 0 candidate"
        if emin <= 0:
            H[:, c0:c0 + 1500] = arr[:, :, -emin]
    log("pairings [q^0]<b_T, m_s>: %d known x %d candidates" % H.shape)
    # candidates already explained by the known classes (d(s) = 0) never produce a new class: drop them
    d0 = q0s - (H ** 2).sum(axis=0)
    act = np.nonzero(d0 > 0)[0]
    cst = [cst[j] for j in act]
    q0s = q0s[act]
    H = H[:, act]
    log("candidates with d(s) > 0 (not explained by the whole classes): %d" % len(cst))
    # basis elements: list of dicts {state: coefficient (int)}; first the whole ones
    basis = [{reps[i]: 1} for i in known]
    Hrows = [H[j] for j in range(len(known))]
    newb = []
    # state x candidate [q^0] pairings for the sources of new elements (computed on demand)
    while True:
        Hm = np.array(Hrows)
        dvec = q0s - (Hm ** 2).sum(axis=0)
        assert (dvec >= 0).all(), "d(s) < 0: inconsistent (positivity / palindromicity violated?)"
        one = np.nonzero(dvec == 1)[0]
        if len(one) == 0:
            break
        j = int(one[0])
        s = cst[j]
        c = Hm[:, j]
        # new element r = m_s - sum_T c_T b_T  (as a combination of states)
        comb = Counter({s: 1})
        for T in np.nonzero(c)[0]:
            for st, co in basis[T].items():
                comb[st] -= int(c[T]) * co
        comb = {st: co for st, co in comb.items() if co}
        basis.append(comb)
        newb.append((s, len(basis) - 1))
        # its [q^0] pairings with all candidates: <r, m_t> = <m_s, m_t> - sum_T c_T <b_T, m_t>
        e1, a1 = PR.series([s], cst, 0)
        row = a1[0, :, -e1] if e1 <= 0 else np.zeros(len(cst), dtype=np.int64)
        row = row - (c[:, None] * Hm).sum(axis=0)
        Hrows.append(row)
        if len(newb) % 10 == 0:
            log("   %d new classes so far" % len(newb))
    ntot = len(basis)
    log("RESULT %s: whole classes used %d, new (non-monomial) classes found %d, total %d; predicted %s: %s" % (
        name, len(known), len(newb), ntot, W.PREDICTED_TYPES.get(name),
        "EQUAL" if ntot == W.PREDICTED_TYPES.get(name) else "DIFFERENT"))
    left = int(((q0s - (np.array(Hrows) ** 2).sum(axis=0)) > 0).sum())
    log("candidates with d(s) > 0 left: %d" % left)
    if drop:
        # each dropped class must be found exactly once: <b_new, b_dropped> has q^0 = 1
        good = 0
        for jn, (s, bi) in enumerate(newb):
            comb = basis[bi]
            col = np.zeros(len(dropped), dtype=np.int64)
            for st, co in comb.items():
                e3, a3 = PR.series([reps[i] for i in dropped], [st], 0)
                col += co * (a3[:, 0, -e3] if e3 <= 0 else 0)
            if (col == 1).sum() == 1 and set(np.unique(col)) <= {0, 1}:
                good += 1
        log("VALIDATION: dropped %d, rediscovered %d new classes, each equal to exactly one dropped class: %d" % (
            len(dropped), len(newb), good))
    out = dict(case=name, nwhole=len(known), new=[dict(source=case.fmt(s), combination=[[case.fmt(st), co] for st, co in
                                                                                         basis[bi].items()])
                                                  for (s, bi) in newb])
    if not drop:
        json.dump(out, open(os.path.join(HERE, "26_data", "canon_%s.json" % name), "w"))
    return basis, newb


if __name__ == "__main__":
    main()
