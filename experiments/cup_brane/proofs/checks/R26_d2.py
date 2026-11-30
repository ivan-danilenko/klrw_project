#!/usr/bin/env python3
"""
R26 -- referee: d^2 = 0 of front 26's stored complexes (26_data/kosz26*_CASE.json) on a sample of sources, with the
referee's own product loop (klrw read-only through alg.py; nothing from 26_* or 23_laur).  The Laurent parameters of the
stored elements are EVALUATED at a point (all 1, or random non-zero rationals): for a complex stored over the Laurent ring,
d^2 = 0 at a random point is a Schwartz-Zippel-type test of the identity; for a complex stored at parameters 1 only the
point 1 is meaningful.  Also: summand counts by h and by type, the idempotency g^2 = g of the stored idempotents of the
sampled summands, and a negative control (one component doubled).

    sage -python R26_d2.py FILE CASE [--sample N] [--seed S] [--point one|random] [--hmin H]
"""
import sys
import os
import json
import gzip
import time
import random
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from alg import Alg  # noqa: E402
from sage.all import QQ  # noqa: E402

T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


CT = {"A3_w2": ["A", 3], "D4_w1": ["D", 4], "A4_w2": ["A", 4], "D5_w1": ["D", 5], "A5_w2": ["A", 5], "A5_w3": ["A", 5]}


class Ev:
    def __init__(self, ct, state, point, seed):
        self.A = Alg(ct, state.replace("V", ""), base=QQ)
        self.K = self.A.K
        self.D = self.A.D
        self.names = [str(g) for g in self.D.gens()]
        self.gen = dict(zip(self.names, self.D.gens()))
        rnd = random.Random(seed)
        self.val = {}
        for nm in self.names:
            if not nm.startswith("x_"):
                self.val[nm] = QQ(1) if point == "one" else QQ(rnd.choice([2, 3, 5, -2, -3, 7])) / rnd.choice([1, 2, 3, 5])
        self.isdot = [nm.startswith("x_") for nm in self.names]
        self.cache = {}

    def element(self, terms):
        key = json.dumps(terms, sort_keys=True)
        if key in self.cache:
            return self.cache[key]
        z = None
        for t in terms:
            b = self.K.KLRWBraid._element_constructor_(self.A.state(t["right_state"].replace("V", "")), tuple(t["word"]))
            c = QQ(t["coeff"])
            for nm, e in t["laurent"].items():
                c *= self.val[nm] ** int(e)
            m = self.D.one()
            for nm, e in t["dots"].items():
                m *= self.gen[nm] ** int(e)
            el = self.K.term(b, c * m)
            z = el if z is None else z + el
        self.cache[key] = z
        return z

    def ev(self, z):
        out = defaultdict(lambda: QQ(0))
        for b, poly in z:
            for exp, c in poly.dict().items():
                v = QQ(c)
                dexp = []
                for nm, e, isd in zip(self.names, exp, self.isdot):
                    if isd:
                        dexp.append(e)
                    elif e:
                        v *= self.val[nm] ** e
                out[(str(b), tuple(dexp))] += v
        return {k: v for k, v in out.items() if v}


def main():
    a = sys.argv[1:]
    path, case = a[0], a[1]
    nsample = int(a[a.index("--sample") + 1]) if "--sample" in a else 50
    seed = int(a[a.index("--seed") + 1]) if "--seed" in a else 5
    point = a[a.index("--point") + 1] if "--point" in a else "one"
    hmin = int(a[a.index("--hmin") + 1]) if "--hmin" in a else 2
    op = gzip.open if path.endswith(".gz") else open
    d = json.load(op(path, "rt"))
    S = {s["id"]: s for s in d["summands"]}
    comps = defaultdict(list)
    for c in d["differential"]:
        comps[c["src"]].append(c)
    byh = Counter(s["h"] for s in d["summands"])
    H = max(byh)
    log("%s: %d summands, by h %s (total %d); %d components; source %s" % (
        case, len(S), [byh[h] for h in range(H + 1)], len(S), len(d["differential"]), d.get("source")))
    # per-type Ext polynomials from the summands (multiset)
    ext = defaultdict(Counter)
    for s in d["summands"]:
        ext[s["type"]][s["h"]] += 1
    log("types %d; distinct Ext polynomials %d" % (len(ext), len(set(tuple(sorted(c.items())) for c in ext.values()))))
    E = Ev(CT[case], S[0]["state"], point, seed)
    log("evaluation point: %s" % ("parameters 1" if point == "one" else E.val))
    rnd = random.Random(seed)
    srcs = [i for i in S if S[i]["h"] >= hmin and comps.get(i)]
    rnd.shuffle(srcs)
    srcs = srcs[:nsample]
    nz = 0
    npaths = 0
    nprod = 0
    badg = 0
    for k, sa in enumerate(srcs):
        g = E.element(S[sa]["idempotent"])
        if E.ev(g * g) != E.ev(g):
            badg += 1
        acc = defaultdict(lambda: defaultdict(lambda: QQ(0)))
        for c1 in comps[sa]:
            x1 = E.element(c1["element"])
            for c2 in comps.get(c1["tgt"], []):
                x2 = E.element(c2["element"])
                for key, v in E.ev(x1 * x2).items():
                    acc[c2["tgt"]][key] += v
                npaths += 1
                nprod += 1
        bad = [t for t, dd in acc.items() if any(v != 0 for v in dd.values())]
        if bad:
            nz += 1
            if nz <= 3:
                log("   d^2 != 0 at source %d (h %d) -> targets %s" % (sa, S[sa]["h"], bad[:5]))
        if (k + 1) % 10 == 0:
            log("   %d / %d sources, %d 2-paths, d^2 != 0 at %d sources" % (k + 1, len(srcs), npaths, nz))
    log("RESULT %s: sampled sources %d (h >= %d), 2-paths %d: d^2 != 0 at %d sources; stored idempotents of the sampled "
        "sources with g^2 != g: %d" % (case, len(srcs), hmin, npaths, nz, badg))
    # negative control: double the first component of the first source that has a 2-path
    for sa in srcs:
        for c1 in comps[sa]:
            if comps.get(c1["tgt"]):
                acc = defaultdict(lambda: defaultdict(lambda: QQ(0)))
                for cc in comps[sa]:
                    x1 = E.element(cc["element"])
                    if cc is c1:
                        x1 = 2 * x1
                    for c2 in comps.get(cc["tgt"], []):
                        for key, v in E.ev(x1 * E.element(c2["element"])).items():
                            acc[c2["tgt"]][key] += v
                bad = [t for t, dd in acc.items() if any(v != 0 for v in dd.values())]
                log("CONTROL (component %d -> %d doubled): d^2 != 0 at %d targets" % (sa, c1["tgt"], len(bad)))
                return
    return


if __name__ == "__main__":
    main()
