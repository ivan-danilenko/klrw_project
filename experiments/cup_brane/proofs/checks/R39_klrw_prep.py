"""
R39 -- choose the blocks for the exact klrw check (R39_klrw.py) with MY seed, avoiding every first type that occurs in
any of 39's klrw logs (complete or killed), and precompute for each chosen block (T0, T2):
  * the middles and 39's relation rows (rel_A6_w3), the block kind;
  * EVERY d^2 coefficient vector of the complex at that block: v(U) = sum_{y of type U} c_xy c_yz for all sources x of
    type T0 (level >= 2) and targets z of type T2, the distinct non-zero ones (so that the klrw job can test d^2 = 0
    DIRECTLY at those components, independently of 39's relation rows).
Strata: W (whole T != V, whole middles only), Wc (whole ends, a complement middle), D (T = V whole), CT (T a complement,
T != V), CV (T whole, V a complement), CD (T = V a complement).
Plain python; output R39_data/klrw_sample_<seed>.json.gz.

    python3 R39_klrw_prep.py SEED nW nWc nD nCT nCV nCD
"""
import os
import re
import sys
import json
import gzip
import random
from fractions import Fraction
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))


def jload(p):
    op = gzip.open if p.endswith(".gz") else open
    with op(p, "rt") as f:
        return json.load(f)


def main():
    seed = int(sys.argv[1])
    want = dict(zip(["W", "Wc", "D", "CT", "CV", "CD"], [int(x) for x in sys.argv[2:8]]))
    L = os.path.join(HERE, "39_logs")
    used = set()
    nlog = 0
    for f in os.listdir(L):
        if f.startswith("klrw") and f.endswith(".log"):
            txt = open(os.path.join(L, f)).read()
            for m in re.finditer(r"random sample of \d+ first types of \d+\.\.\d+ \(seed \d+\): \[([0-9, ]*)\]", txt):
                used.update(int(x) for x in m.group(1).split(","))
                nlog += 1
            for m in re.finditer(r"klrw full check: types (\d+)\.\.(\d+)", txt):
                a, b = int(m.group(1)), int(m.group(2))
                if b - a <= 200 and "random sample" not in txt:
                    used.update(range(a, b))
    print("first types in 39's klrw logs (%d sample lists, control ranges included): %d" % (nlog, len(used)))
    tl = jload(os.path.join(HERE, "26_data", "terms_A6_w3.json"))
    whole = [bool(t["member"]) for t in tl["types"]]
    relf = jload(os.path.join(HERE, "39_data", "rel_A6_w3.json.gz"))
    keys = list(relf["mids"])
    strata = defaultdict(list)
    for key in keys:
        T, V = (int(x) for x in key.split(","))
        if T in used:
            continue
        Us = relf["mids"][key]
        if whole[T] and whole[V]:
            if T == V:
                st = "D"
            elif all(whole[U] for U in Us):
                st = "W"
            else:
                st = "Wc"
        elif T == V:
            st = "CD"
        elif not whole[T]:
            st = "CT"
        else:
            st = "CV"
        strata[st].append(key)
    print("available blocks per stratum (first type not in 39's sample): %s" % {k: len(v) for k, v in strata.items()})
    # optional (added 00:30 on 2026-12-04, after the run that wrote klrw_sample_3939; default behaviour unchanged):
    # --exclude FILE ... drops the blocks of earlier samples of mine
    if "--exclude" in sys.argv:
        ex = set()
        for p in sys.argv[sys.argv.index("--exclude") + 1:]:
            ex.update(b["key"] for b in jload(p)["blocks"])
        for st in strata:
            strata[st] = [k for k in strata[st] if k not in ex]
        print("blocks of earlier samples excluded: %d; available now: %s" % (len(ex), {k: len(v) for k, v in
                                                                              strata.items()}))
    rnd = random.Random(seed)
    chosen = []
    for st in ["W", "Wc", "D", "CT", "CV", "CD"]:
        lst = sorted(strata[st])
        pick = rnd.sample(lst, min(want[st], len(lst)))
        chosen += [(k, st) for k in pick]
    rnd.shuffle(chosen)
    # d^2 vectors
    kz = jload(os.path.join(HERE, "39_data", "kosz_A6_w3.json.gz"))
    summ = [tuple(s) for s in kz["summands"]]
    outc = defaultdict(list)
    for (s, t, c, Ta, Tb) in kz["components"]:
        outc[s].append((t, Fraction(c)))
    bytype = defaultdict(list)
    for i, (T, h, r) in enumerate(summ):
        if h >= 2:
            bytype[T].append(i)
    out = []
    nvec = Counter()
    for key, st in chosen:
        T, V = (int(x) for x in key.split(","))
        Us = relf["mids"][key]
        vecs = set()
        ncomp = 0
        for x in bytype[T]:
            acc = defaultdict(lambda: defaultdict(Fraction))
            for (y, c1) in outc[x]:
                for (z, c2) in outc[y]:
                    if summ[z][0] == V:
                        acc[z][summ[y][0]] += c1 * c2
            for z, v in acc.items():
                v = tuple((U, str(c)) for U, c in sorted(v.items()) if c != 0)
                ncomp += 1
                if v:
                    vecs.add(v)
        nvec[st] += len(vecs)
        out.append(dict(key=key, stratum=st, kind=relf["kinds"][key], mids=Us, rel=relf["rel"][key],
                        d2=[list(v) for v in sorted(vecs)], ncomp=ncomp))
    print("chosen blocks: %s; distinct non-zero d^2 vectors per stratum: %s; total 2-paths %d" % (
        Counter(st for _, st in chosen), dict(nvec), sum(len(o["mids"]) for o in out)))
    p = os.path.join(HERE, "R39_data", "klrw_sample_%d.json.gz" % seed)
    with gzip.open(p, "wt") as f:
        json.dump(dict(seed=seed, excluded_first_types=sorted(used), blocks=out), f)
    print("wrote", p)


if __name__ == "__main__":
    main()
