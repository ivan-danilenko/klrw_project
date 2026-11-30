#!/usr/bin/env python3
"""
26 round 3 (fixer for R26) -- exact checks of the repaired statements E1 and E4 (pure python3 + numpy, uses 26_whole).

  E1 / Lemma 26.5':  for every whole state s of the block, s0 = lexnf(s) is whole and has the same runs as s
                     (the i-th occurrence of each colour lies in a run of the same index and length), and
                     G_{s0 s0} = G_{s s}, [q^0]G_{s s0} = 1; R26's counterexample to the old Remark (iii).
  E4 / Lemma 26.4:   the parity of deg psi_w is constant over the bijections s -> t (random pairs), and
                     [q^0]G_st != 0  iff  m = min_w(deg psi_w + N_s + N_t) <= 0 and m even (random pairs);
                     R26's example (D_4 w1, m = -1, [q^0]G_st = 0).

    python3 26_r3checks.py [--pairs 300] [--seed 1]
"""
import sys
import os
import time
import random
import importlib
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
W = importlib.import_module("26_whole")
T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


def run_signature(s):
    """for each colour c: the list of run lengths of c in order (runs = maximal blocks of equal adjacent black letters)"""
    sig = {}
    for (x, k) in W.runs(s):
        if x > 0:
            sig.setdefault(x, []).append(k)
    return {c: tuple(v) for c, v in sig.items()}


def check_E1(name):
    C = W.Case(name)
    states = list(C.block_states())
    fl = W.whole_flags(C, states)
    whole = [s for s, (q0, lo) in zip(states, fl) if q0 == 1]
    bad_whole = bad_runs = bad_iso = 0
    nf = {}
    for s in whole:
        s0 = W.lexnf(C, s)
        if run_signature(s0) != run_signature(s):
            bad_runs += 1
        nf.setdefault(s0, []).append(s)
    nfs = list(nf)
    fl0 = W.whole_flags(C, nfs)
    bad_whole = sum(1 for (q0, lo) in fl0 if q0 != 1)
    # isomorphism s ~ lexnf(s) (Prop. 26.3), on a sample of 400 whole states (brute force over bijections)
    rnd = random.Random(7)
    for s in rnd.sample(whole, min(400, len(whole))):
        if W.g0(C, s, W.lexnf(C, s))[0] != 1:
            bad_iso += 1
    # commutation classes of the block that contain a whole state but also a non-whole word: count via lexnf of all states
    allnf = Counter()
    wset = set(whole)
    mixed = Counter()
    for s in states:
        s0 = W.lexnf(C, s)
        if s0 in nf:
            mixed[s0] |= 1 if s in wset else 2
    nmixed = sum(1 for v in mixed.values() if v == 3)
    log("E1 %s: block %d states, %d whole, %d lex normal forms of whole states; lexnf whole: %d bad; same runs: %d bad; "
        "[q^0]G_{s,lexnf(s)} = 1 on 400 sampled: %d bad; classes with a whole and a non-whole word: %d" % (
            name, len(states), len(whole), len(nfs), bad_whole, bad_runs, bad_iso, nmixed))
    return bad_whole + bad_runs + bad_iso


def check_E4(name, npairs, seed):
    C = W.Case(name)
    rnd = random.Random(seed)
    blacks = [c for c, m in C.ncol.items() for _ in range(m)]
    L = C.nblack + 2

    def rand_state():
        b = blacks[:]
        rnd.shuffle(b)
        rp = sorted(rnd.sample(range(L), 2))
        s, i = [], 0
        for p in range(L):
            if p == rp[0]:
                s.append(C.reds[0])
            elif p == rp[1]:
                s.append(C.reds[1])
            else:
                s.append(b[i])
                i += 1
        return tuple(s)
    par_bad = crit_bad = odd_neg = 0
    for _ in range(npairs):
        s, t = rand_state(), rand_state()
        shift = W.Nruns(s) + W.Nruns(t)
        degs = [W.deg_of(C, s, w) + shift for w in W.bijections(C, s, t)]
        if len(set(d % 2 for d in degs)) != 1:
            par_bad += 1
        m = min(degs)
        q0, lo = W.g0(C, s, t)
        assert lo == m
        pred = (m <= 0 and m % 2 == 0)
        if (q0 != 0) != pred:
            crit_bad += 1
        if m < 0 and m % 2:
            odd_neg += 1
    log("E4 %s: %d random pairs: parity of deg psi_w not constant: %d; criterion '[q^0]G_st != 0 iff m <= 0 and m even' "
        "violated: %d; pairs with odd negative m (where the old clause fails): %d" % (name, npairs, par_bad, crit_bad, odd_neg))
    return par_bad + crit_bad


def main():
    a = sys.argv[1:]
    npairs = int(a[a.index("--pairs") + 1]) if "--pairs" in a else 300
    seed = int(a[a.index("--seed") + 1]) if "--seed" in a else 1
    C = W.Case("D4_w1")
    s, t = C.parse("W1 W1 1 1 3 2 2 4"), C.parse("W1 W1 1 3 1 2 2 4")
    log("E1 counterexample (R26): %s: [q^0]G_ss = %d; %s: [q^0]G_tt = %d; same commutation class: %s" % (
        C.fmt(s), W.g0(C, s)[0], C.fmt(t), W.g0(C, t)[0], W.lexnf(C, s) == W.lexnf(C, t)))
    s, t = C.parse("3 W1 4 2 2 W1 1 1"), C.parse("3 4 2 W1 2 1 W1 1")
    q0, lo = W.g0(C, s, t)
    log("E4 example (R26): s = %s, t = %s: m = %d, [q^0]G_st = %d" % (C.fmt(s), C.fmt(t), lo, q0))
    bad = 0
    for name in ("D4_w1", "A5_w2", "D5_w1"):
        bad += check_E1(name)
    for name in ("D4_w1", "A5_w3", "D5_w5"):
        bad += check_E4(name, npairs, seed)
    log("RESULT: %s" % ("all checks pass" if bad == 0 else "%d FAILURES" % bad))


if __name__ == "__main__":
    main()
