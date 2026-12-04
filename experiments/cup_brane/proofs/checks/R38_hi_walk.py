"""
R38 -- search for a counterexample to hypothesis (HI) of 38 Theorem 38.4 in cases beyond the twelve scanned by 38:
a whole state s with a self double coset D, delta(D) = 2, whose run-minimal representative is NOT an involution.

Method: a random walk on whole states (own coset code R38_lib.LowDelta; wholeness = no non-identity self double coset
with delta <= 0, 26 Lemma 26.4 / Prop. 26.2).  A move exchanges two adjacent different letters (two reds keep their
order); it is accepted iff the new state is whole.  At every accepted new state all delta = 2 self cosets are
enumerated and tested for (HI) and for (HCyc) of 38 Remark 38.4''.  Start: the first whole state found among a few
sorted arrangements, else random states (`--tries`).  Pure combinatorics.

    python3 R38_hi_walk.py CASE STEPS [--seed S] [--restart R]   (restart the walk from a fresh start every R steps)
    python3 R38_hi_walk.py CASE STEPS --anneal [--temp T] [--seed S]
        annealing variant: the walk also visits non-whole states, with energy E(s) = number of non-identity self
        double cosets with delta <= 0 (capped at 40); moves: an adjacent exchange or one letter moved to a random place
        (reds keep their order); Metropolis acceptance exp(-dE/T).  Every whole state met is analysed as above.
        --from-sorted: start from the first whole state among the sorted arrangements (else a random state).
"""
import os
import sys
import time
import random
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R38_lib as L  # noqa: E402
from R38_hi_scan import analyse_d  # noqa: E402
T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


def whole_and_delta2(cs, s):
    LD = L.LowDelta(cs, s, s)
    sol = LD.enumerate(2)
    out = []
    for a in sol:
        d = LD.d_of(a)
        if L.is_identity_coset(s, d):
            continue
        dl = LD.delta_of(a)
        if dl <= 0:
            return False, None
        out.append(d)
    return True, out


def starts(cs, rnd):
    letters = []
    for c, m in sorted(cs.content.items()):
        letters += [c] * m
    k, ks = cs.reds
    cands = [tuple(letters + [k, ks]), tuple([k] + letters + [ks]), tuple([k, ks] + letters),
             tuple(letters[::-1] + [k, ks]), tuple([k] + letters[::-1] + [ks])]
    for _ in range(4000):
        x = list(letters) + [0, 0]
        rnd.shuffle(x)
        rp = [p for p, a in enumerate(x) if a == 0]
        x[rp[0]], x[rp[1]] = k, ks
        cands.append(tuple(x))
    return cands


def energy(cs, s, cap=40):
    LD = L.LowDelta(cs, s, s)
    sol = LD.enumerate(0, limit=cap + 1)
    return sum(1 for a in sol if not L.is_identity_coset(s, LD.d_of(a)))


def anneal(cs, name, steps, rnd, temp):
    import math
    st = Counter()
    seen = set()
    bad = []
    letters = []
    for c, m in sorted(cs.content.items()):
        letters += [c] * m
    x = list(letters) + [0, 0]
    rnd.shuffle(x)
    rp = [p for p, a in enumerate(x) if a == 0]
    x[rp[0]], x[rp[1]] = cs.reds
    s = tuple(x)
    if "--from-sorted" in sys.argv:
        for y in starts(cs, rnd)[:5]:
            if whole_and_delta2(cs, y)[0]:
                s = y
                break
    E = energy(cs, s)
    log("start %s, energy %d" % (L.text(s), E))
    for it in range(steps):
        y = list(s)
        if rnd.random() < 0.7:
            j = rnd.randrange(len(y) - 1)
            if y[j] == y[j + 1] or (y[j] < 0 and y[j + 1] < 0):
                continue
            y[j], y[j + 1] = y[j + 1], y[j]
        else:
            i = rnd.randrange(len(y))
            a = y.pop(i)
            y.insert(rnd.randrange(len(y) + 1), a)
            rp = [p for p, b in enumerate(y) if b < 0]
            y[rp[0]], y[rp[1]] = cs.reds
        y = tuple(y)
        if y == s:
            continue
        E2 = energy(cs, y)
        st["moves proposed"] += 1
        if E2 <= E or rnd.random() < math.exp(-(E2 - E) / temp):
            s, E = y, E2
            st["moves accepted"] += 1
        if E == 0 and s not in seen:
            seen.add(s)
            ok, d2 = whole_and_delta2(cs, s)
            assert ok
            st["distinct whole states visited"] += 1
            st["delta=2 cosets"] += len(d2)
            st["states with a run of length >= 2"] += any(ln > 1 for (_, _, ln) in L.runs(s))
            for d in d2:
                inv, hcyc, ctype, k = analyse_d(s, d)
                st["(HI) d an involution: %s" % ("yes" if inv else "NO")] += 1
                st["(HCyc): %s" % ("yes" if hcyc else "NO")] += 1
                st["delta=2 cosets with ncc = %d" % k] += 1
                st["delta=2 cosets with cycle type %s" % (ctype,)] += 1
                if not inv and len(bad) < 30:
                    bad.append((L.text(s), d, ctype))
                    log("NON-INVOLUTION", L.text(s), d, ctype)
            if len(seen) % 500 == 0:
                log("%d whole states, %d delta=2 cosets, step %d" % (len(seen), st["delta=2 cosets"], it))
    log("RESULT %s (anneal, T = %s)" % (name, temp))
    for k, v in sorted(st.items()):
        if v:
            print("   %s: %d" % (k, v))
    for b in bad:
        print("   NON-INVOLUTION:", b)


def main():
    name, steps = sys.argv[1], int(sys.argv[2])
    if "--anneal" in sys.argv:
        seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 3838
        temp = float(sys.argv[sys.argv.index("--temp") + 1]) if "--temp" in sys.argv else 1.0
        cs = L.case(name)
        log("# %s content %s reds %s, %d annealing steps, T %s, seed %d" % (name, cs.content, cs.reds, steps, temp,
                                                                            seed))
        return anneal(cs, name, steps, random.Random(seed), temp)
    seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 3838
    restart = int(sys.argv[sys.argv.index("--restart") + 1]) if "--restart" in sys.argv else 0
    rnd = random.Random(seed)
    cs = L.case(name)
    log("# %s content %s reds %s, %d steps, seed %d" % (name, cs.content, cs.reds, steps, seed))
    st = Counter()
    seen = set()
    bad = []
    pool = starts(cs, rnd)
    wholestarts = []
    for x in pool[:5]:
        ok, _ = whole_and_delta2(cs, x)
        st["sorted start candidates whole"] += ok
        if ok:
            wholestarts.append(x)
    if not wholestarts:
        for x in pool[5:]:
            ok, _ = whole_and_delta2(cs, x)
            st["random start candidates tried"] += 1
            if ok:
                wholestarts.append(x)
                break
    if not wholestarts:
        log("no whole start found")
        return
    log("start states: %s" % [L.text(x) for x in wholestarts])
    s = wholestarts[0]

    def visit(s):
        ok, d2 = whole_and_delta2(cs, s)
        assert ok
        seen.add(s)
        st["distinct whole states visited"] += 1
        st["delta=2 cosets"] += len(d2)
        nrun = sum(1 for (_, _, ln) in L.runs(s) if ln > 1)
        st["states with a run of length >= 2"] += (nrun > 0)
        for d in d2:
            inv, hcyc, ctype, k = analyse_d(s, d)
            st["(HI) d an involution: %s" % ("yes" if inv else "NO")] += 1
            st["(HCyc): %s" % ("yes" if hcyc else "NO")] += 1
            st["max same-colour inversions in a delta=2 coset >= %d" % min(k, 8)] += 0
            st["delta=2 cosets with ncc = %d" % k] += 1
            if not inv and len(bad) < 30:
                bad.append((L.text(s), d, ctype))
                log("NON-INVOLUTION", L.text(s), d, ctype)

    visit(s)
    for it in range(steps):
        if restart and it and it % restart == 0:
            s = rnd.choice(wholestarts)
        j = rnd.randrange(len(s) - 1)
        if s[j] == s[j + 1] or (s[j] < 0 and s[j + 1] < 0):
            continue
        x = list(s)
        x[j], x[j + 1] = x[j + 1], x[j]
        x = tuple(x)
        st["moves proposed"] += 1
        if x in seen:
            s = x
            st["moves to a visited state"] += 1
            continue
        ok, _ = whole_and_delta2(cs, x)
        if not ok:
            st["moves rejected (not whole)"] += 1
            continue
        s = x
        visit(s)
        if len(seen) % 2000 == 0:
            log("%d whole states, %d delta=2 cosets" % (len(seen), st["delta=2 cosets"]))
    log("RESULT %s" % name)
    for k, v in sorted(st.items()):
        if v:
            print("   %s: %d" % (k, v))
    for b in bad:
        print("   NON-INVOLUTION:", b)


if __name__ == "__main__":
    main()
