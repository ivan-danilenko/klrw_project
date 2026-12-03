"""
R38 -- independent re-scan of hypothesis (HI) of 38 Theorem 38.4 with the referee's own coset code (R38_lib.LowDelta,
a tree dynamic programme over the Dynkin diagram, cross-checked against brute force in R38_selftest.py).

For whole states s (from 26_data/iso_CASE.json.gz, read-only; `--which first` = the first state of each class, as 38
used; `--which last` = the last listed state of each class, a different representative where the class has several):
  * input check: no non-identity self double coset with delta <= 0 (s whole);
  * every self double coset with delta = 2: is its run-minimal representative d an involution (HI)?  does (HCyc) of 38
    Remark 38.4'' hold (every pair of strands in one cycle of d is inverted by d, or in one source run, or in one
    target run)?  number of same-colour inversions; cycle type.
Pure combinatorics.

    python3 R38_hi_scan.py CASE [--which first|last] [--max N] [--seed S]
"""
import os
import sys
import time
import gzip
import json
import random
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R38_lib as L  # noqa: E402
T0 = time.time()


def cycles(d):
    seen, out = set(), []
    for p in range(len(d)):
        if p in seen or d[p] == p:
            continue
        c = [p]
        seen.add(p)
        q = d[p]
        while q != p:
            c.append(q)
            seen.add(q)
            q = d[q]
        out.append(sorted(c))
    return out


def analyse_d(s, d):
    rid = L.runid(s)
    inv = all(d[d[p]] == p for p in range(len(d)))
    cyc = cycles(d)
    hcyc = True
    for C in cyc:
        for i in range(len(C)):
            for j in range(i + 1, len(C)):
                p, q = C[i], C[j]
                if not (d[p] > d[q] or rid[p] == rid[q] or rid[d[p]] == rid[d[q]]):
                    hcyc = False
    return inv, hcyc, tuple(sorted(len(C) for C in cyc)), L.ncc(s, d)


def main():
    name = sys.argv[1]
    which = sys.argv[sys.argv.index("--which") + 1] if "--which" in sys.argv else "first"
    mx = int(sys.argv[sys.argv.index("--max") + 1]) if "--max" in sys.argv else None
    seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 3838
    cs = L.case(name)
    z = json.load(gzip.open(os.path.join(HERE, "26_data", "iso_%s.json.gz" % name), "rt"))
    cl = z["classes"]
    idx = list(range(len(cl)))
    if mx and mx < len(idx):
        idx = sorted(random.Random(seed).sample(idx, mx))
    print("# %s: %d whole classes, scanning %d (which=%s, seed %d)" % (name, len(cl), len(idx), which, seed),
          flush=True)
    st = Counter()
    bad = []
    for j, i in enumerate(idx):
        s = L.parse(cl[i][0] if which == "first" else cl[i][-1])
        if which == "last" and len(cl[i]) > 1:
            st["classes with a second listed state (used)"] += 1
        LD = L.LowDelta(cs, s, s)
        sol = LD.enumerate(2)
        st["states"] += 1
        whole = True
        for a in sol:
            dl = LD.delta_of(a)
            d = LD.d_of(a)
            if L.is_identity_coset(s, d):
                continue
            if dl <= 0:
                whole = False
                continue
            assert dl == 2, dl
            inv, hcyc, ctype, k = analyse_d(s, d)
            st["delta=2 cosets"] += 1
            st["(HI) d an involution: %s" % ("yes" if inv else "NO")] += 1
            st["(HCyc): %s" % ("yes" if hcyc else "NO")] += 1
            st["cycle type %s" % (ctype,)] += 1
            st["same-colour inversions ncc = %d" % k] += 1
            if not inv and len(bad) < 50:
                bad.append((L.text(s), d))
        st["input: whole (no non-identity coset with delta <= 0): %s" % ("yes" if whole else "NO")] += 1
        if (j + 1) % 5000 == 0:
            print("[%7.1fs] %d states" % (time.time() - T0, j + 1), flush=True)
    print("[%7.1fs] RESULT %s which=%s" % (time.time() - T0, name, which))
    for k, v in sorted(st.items()):
        print("   %s: %d" % (k, v))
    for b in bad:
        print("   NON-INVOLUTION:", b)


if __name__ == "__main__":
    main()
