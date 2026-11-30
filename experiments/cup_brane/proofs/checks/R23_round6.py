"""
R23 (referee) -- compare probe/round-6 type lists of 21 (sl_6 omega_2, D_5 omega_1) with the model of 23, type by type.

    python3 R23_round6.py A|D BRANE22.json.gz ROWS.json [--zf ZF_JSON] [--old ROWS_OLD.json] [--also ROWS2.json ...]

Types = distinct footprints of the probe rows (first row with surviving summands), as in 21 / 23_fixed.from_cert;
E(T) = envelopes k of the projectives with non-zero span rank; Ext from 'surviving' [h, a, m].
Model = R23_compare.modelA / modelD (re-implemented from the text) with IP by 23's Lemma 3.3 / 4.2 (verified by the referee
on every component of Gr(2,4), Gr(2,5), Q^6 against KL / BB / small resolutions, R23_local.py).
--old: a second row file (e.g. the round-4/5 rows); reports which model types are new relative to it.
Pure Python.
"""
import sys
import os
import json
import gzip
import ast
import importlib
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RC = importlib.import_module("R23_compare")


def lit(x):
    return ast.literal_eval(x) if isinstance(x, str) else x


def lemma33(sizes):
    import itertools

    def pmul(a, b):
        r = [0] * (len(a) + len(b) - 1)
        for i, x in enumerate(a):
            for j, y in enumerate(b):
                r[i + j] += x * y
        return r

    def padd(a, b, sg):
        n = max(len(a), len(b))
        r = [(a[i] if i < len(a) else 0) + sg * (b[i] if i < len(b) else 0) for i in range(n)]
        while len(r) > 1 and r[-1] == 0:
            r.pop()
        return r

    def gr2(m):
        num = pmul([1] * m, [1] * (m - 1))
        out = []
        for i in range(len(num) - 1):
            out.append(num[i])
            num[i + 1] -= num[i]
        return out
    m = len(sizes)
    tot = gr2(m)
    for b in sizes:
        tot = pmul(tot, [1] * b)
    big = [i for i, b in enumerate(sizes) if b >= 3]
    for r in range(1, len(big) + 1):
        for J in itertools.combinations(big, r):
            if m - r < 2:
                continue
            term = lemma33([b for i, b in enumerate(sizes) if i not in J])
            for i in J:
                term = pmul(term, [0, 0] + [1] * (sizes[i] - 2))
            tot = padd(tot, term, -1)
    return tot


def lemma42(d, blocks):
    l = [1]
    for B in blocks:
        f = [0] * len(B)
        f[0] += 1
        f[len(B) - 1] += 1
        r = [0] * (len(l) + len(f) - 1)
        for i, x in enumerate(l):
            for j, y in enumerate(f):
                r[i + j] += x * y
        l = r
    out = [0] * (d + 1)
    for k, c in enumerate(l):
        for j in range(k, d - k + 1):
            out[j] += c
    return out


def env_weights(raw):
    t, n = lit(raw["cartan"])[0], int(lit(raw["cartan"])[1])
    kL = int(raw["kL"])
    col = {p: int(c) for p, c in raw["elements"]}
    out = {}
    for k, J in raw["ideals"].items():
        if t == "A":
            w = [1 if i < kL else 0 for i in range(n + 1)]
            for p in J:
                w[col[p] - 1] -= 1
                w[col[p]] += 1
            out[int(k)] = "".join(str(i + 1) for i in range(n + 1) if w[i] == 1)
        else:
            w = [1] + [0] * (n - 1)
            for p in J:
                c = col[p]
                if c < n:
                    w[c - 1] -= 1
                    w[c] += 1
                else:
                    w[n - 2] -= 1
                    w[n - 1] -= 1
            i = next(i for i in range(n) if w[i])
            out[int(k)] = "%+d" % (w[i] * (i + 1))
    return t, n, out


def types_from_rows(rows, kof, envw):
    by = {}
    for r in rows:
        fp = r["footprint"]
        surv = lit(r["surviving"])
        if fp in by or not surv:
            continue
        spans = lit(r["spans"])
        E = tuple(sorted(set(envw[kof[vi]] for (vi, m, rk, S) in spans if rk > 0)))
        ext = Counter()
        for h, a, m in surv:
            ext[h] += m
        lin = lit(r["linear"])
        by[fp] = {"probe": r["probe"], "E": E, "ext": tuple(sorted(ext.items())), "linear": lin}
    return by


def main():
    a = sys.argv[1:]
    typ, bpath, rpath = a[0], a[1], a[2]
    raw = json.load((gzip.open if bpath.endswith(".gz") else open)(bpath, "rt"))
    t, n, envw = env_weights(raw)
    kof = {i: int(p["k"]) for i, p in enumerate(raw["projectives"])}
    assert all(int(p.get("id", i)) == i for i, p in enumerate(raw["projectives"]))
    files = [rpath] + [a[i + 1] for i, x in enumerate(a) if x == "--also"]
    rows = []
    for f in files:
        rows += json.load(open(f))["rows"]
    by = types_from_rows(rows, kof, envw)
    if typ == "A":
        M = RC.modelA(n + 1)
        N = 2 * (n + 1 - 2)
        for m in M:
            m["ip"] = lemma33([len(B) for B in m["pi"]])
    else:
        M = RC.modelD(n)
        N = 2 * n - 2
        for m in M:
            m["ip"] = lemma42(m["dim"], m["pi"])
    for m in M:
        m["ext"] = tuple(sorted((N - m["dim"] + 2 * i, c) for i, c in enumerate(m["ip"]) if c))
    mkey = Counter((m["fixed"], m["ext"]) for m in M)
    amb = {k: v for k, v in mkey.items() if v > 1}
    print("model types NOT separated by (fixed set, Ext): %d keys %s" % (len(amb), [
        (" ".join(k[0]), k[1], v, [m["pi"] for m in M if (m["fixed"], m["ext"]) == k]) for k, v in amb.items()]))
    dkey = Counter((d["E"], d["ext"]) for d in by.values())
    print("%s: %d probe types (footprints) from %s; %d non-linear" % (
        os.path.basename(bpath), len(by), [os.path.basename(f) for f in files],
        sum(1 for d in by.values() if not d["linear"])))
    print("model: %d types, %d summands" % (len(M), sum(sum(m["ip"]) for m in M)))
    print("data types with (E, Ext) a model type: %d of %d; two data types on one model type: %d" % (
        sum((dkey & mkey).values()), len(by), sum(v - 1 for v in dkey.values() if v > 1)))
    out = dkey - mkey
    print("data types NOT in the model: %d" % sum(out.values()))
    for k in list(out)[:10]:
        print("   ", k)
    miss = mkey - dkey
    print("model types not in the data: %d" % sum(miss.values()))
    for k in sorted(miss, key=lambda k: (k[1], k[0]))[:30]:
        print("    E %s Ext %s" % (" ".join(k[0]), k[1]))
    print("data total summands: %d" % sum(sum(c for h, c in d["ext"]) for d in by.values()))
    if "--old" in a:
        old = types_from_rows(json.load(open(a[a.index("--old") + 1]))["rows"], kof, envw)
        ok = Counter((d["E"], d["ext"]) for d in old.values())
        new = dkey - ok
        print("types new relative to %s: %d; of them model types: %d" % (
            os.path.basename(a[a.index("--old") + 1]), sum(new.values()), sum((new & mkey).values())))
        for k in sorted(new, key=lambda k: (k[1], k[0])):
            print("    new: E %s Ext %s  model: %s" % (" ".join(k[0]), k[1], k in mkey))
    if "--zf" in a:
        zf = json.load(open(a[a.index("--zf") + 1]))
        if typ == "A":
            fz = Counter((tuple(sorted("".join(str(int(i) + 1) for i in T) if not isinstance(T, str) else T
                                       for T in g["fixed"])), g["dimK"]) for g in zf)
        else:
            fz = Counter((tuple(sorted(("%+d" % int(l)) if not isinstance(l, str) else l for l in g["fixed"])), g["dimK"])
                         for g in zf)
        mz = Counter((m["fixed"], m["dim"]) for m in M)
        print("zero fibre %s: %d components; (fixed, dim) multiset = model: %s" % (
            os.path.basename(a[a.index("--zf") + 1]), len(zf), fz == mz))


if __name__ == "__main__":
    main()
