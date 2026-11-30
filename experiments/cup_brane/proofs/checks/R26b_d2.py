#!/usr/bin/env python3
"""
R26b (referee of 26 §§7-12) -- d^2 = 0 of a stored complex EXACTLY over Q[params^{+-1}] on a random sample of sources,
with the referee's own product loop: klrw products of basis terms (klrw read-only, through alg.py), the stored Laurent
monomials carried as exponent vectors.  Nothing imported from 26_* / 23_*.

Also, on the sampled sources:
 * g^2 = g for the stored idempotent of every sampled source summand (exact, Laurent);
 * for a sub-sample of components a -> b: g_a * comp = comp = comp * g_b (the component lies in g_a A g_b) and every term
   has q-degree 1 + o_a - o_b with o = N(state) (the balanced offset; for a complement N of its source state);
 * negative control: one component doubled.

    sage -python R26b_d2.py FILE CT_TYPE CT_RANK [--sample N] [--extra-complements M] [--seed S] [--nsandwich K]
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


class Lau:
    """elements of A over Q[params^{+-1}]: {(braid, dot-exponents): {param-exponents: QQ}}"""

    def __init__(self, ct, word):
        self.A = Alg(ct, word.replace("V", ""), base=QQ)
        self.K = self.A.K
        self.D = self.A.D
        self.names = [str(g) for g in self.D.gens()]
        self.gen = dict(zip(self.names, self.D.gens()))
        self.PI = [i for i, nm in enumerate(self.names) if not nm.startswith("x_")]
        self.DI = [i for i, nm in enumerate(self.names) if nm.startswith("x_")]
        self.PN = [self.names[i] for i in self.PI]
        self.DN = [self.names[i] for i in self.DI]
        self.pc = {}
        self.nprod = 0
        self.statecache = {}

    def st(self, text):
        if text not in self.statecache:
            self.statecache[text] = self.A.state(text.replace("V", ""))
        return self.statecache[text]

    def parse(self, terms):
        out = defaultdict(lambda: defaultdict(lambda: QQ(0)))
        for t in terms:
            b = self.K.KLRWBraid._element_constructor_(self.st(t["right_state"]), tuple(t["word"]))
            de = tuple(int(t["dots"].get(nm, 0)) for nm in self.DN)
            pe = tuple(int(t["laurent"].get(nm, 0)) for nm in self.PN)
            out[(b, de)][pe] += QQ(t["coeff"])
        return self.clean(out)

    @staticmethod
    def clean(x):
        return {k: {p: c for p, c in v.items() if c} for k, v in x.items() if any(c for c in v.values())}

    def dmono(self, de):
        m = self.D.one()
        for nm, e in zip(self.DN, de):
            if e:
                m *= self.gen[nm] ** e
        return m

    def bprod(self, k1, k2):
        key = (k1, k2)
        r = self.pc.get(key)
        if r is None:
            (b1, d1), (b2, d2) = k1, k2
            if b1.right_state() != b2.left_state():
                r = []
            else:
                z = self.K.term(b1, self.dmono(d1)) * self.K.term(b2, self.dmono(d2))
                self.nprod += 1
                r = []
                for b, poly in z:
                    for exp, c in poly.dict().items():
                        r.append(((b, tuple(exp[i] for i in self.DI)), tuple(exp[i] for i in self.PI), QQ(c)))
                if self.nprod % 400 == 0:
                    self.clear_klrw()
            if len(self.pc) > 200000:
                self.pc.clear()
            self.pc[key] = r
        return r

    def clear_klrw(self):
        K = self.K
        for f in (lambda: K.product_on_basis.clear_cache(), lambda: K.right_base_action._act_on_bases_.clear_cache()):
            try:
                f()
            except Exception:
                pass

    def mul(self, x, y):
        out = defaultdict(lambda: defaultdict(lambda: QQ(0)))
        for k1, P1 in x.items():
            for k2, P2 in y.items():
                for k, pe, c in self.bprod(k1, k2):
                    for p1, c1 in P1.items():
                        for p2, c2 in P2.items():
                            out[k][tuple(a + b + e for a, b, e in zip(pe, p1, p2))] += c * c1 * c2
        return self.clean(out)

    def add_into(self, acc, x, s=1):
        for k, P in x.items():
            for p, c in P.items():
                acc[k][p] += s * c

    def qdeg(self, x):
        """set of q-degrees of the terms (braid degree + 2 * dots)"""
        out = set()
        for (b, de) in x:
            bd = self.K.braid_degree(b)
            bd = int(bd) if isinstance(bd, int) else int(bd.ordinary_grading())
            out.add(bd + 2 * sum(de))
        return out


def nruns(state):
    toks = state.split()
    n, run = 0, 1
    for i in range(1, len(toks) + 1):
        if i < len(toks) and toks[i] == toks[i - 1] and not toks[i].startswith("W"):
            run += 1
        else:
            n += run * (run - 1) // 2
            run = 1
    return n


def main():
    a = sys.argv[1:]
    path, ct = a[0], [a[1], int(a[2])]
    nsample = int(a[a.index("--sample") + 1]) if "--sample" in a else 300
    ncomp = int(a[a.index("--extra-complements") + 1]) if "--extra-complements" in a else 0
    seed = int(a[a.index("--seed") + 1]) if "--seed" in a else 7
    nsand = int(a[a.index("--nsandwich") + 1]) if "--nsandwich" in a else 200
    nwhole = int(a[a.index("--nwhole") + 1]) if "--nwhole" in a else None
    op = gzip.open if path.endswith(".gz") else open
    d = json.load(op(path, "rt"))
    S = {s["id"]: s for s in d["summands"]}
    comps = defaultdict(list)
    for c in d["differential"]:
        comps[c["src"]].append(c)
    log("%s: %d summands, %d components" % (d.get("case"), len(S), len(d["differential"])))
    E = Lau(ct, S[0]["state"])
    rnd = random.Random(seed)
    cand = [i for i in S if S[i]["h"] >= 2 and any(comps.get(c["tgt"]) for c in comps.get(i, []))]
    rnd.shuffle(cand)
    srcs = cand[:nsample]
    if ncomp and nwhole is not None:
        extra = [i for i in cand[nsample:] if S[i]["type"] >= nwhole]
        srcs += extra[:ncomp]
    log("sources: %d (%d uniform from %d with h >= 2, + %d of complement type); by h %s" % (
        len(srcs), min(nsample, len(cand)), len(cand), len(srcs) - min(nsample, len(cand)),
        sorted(Counter(S[i]["h"] for i in srcs).items())))
    elc = {}

    def el(c):
        k = id(c)
        if k not in elc:
            elc[k] = E.parse(c["element"])
        return elc[k]
    gc = {}

    def g_of(i):
        T = S[i]["type"]
        if T not in gc:
            gc[T] = E.parse(S[i]["idempotent"])
        return gc[T]
    nz = npaths = badg = 0
    for k, sa in enumerate(srcs):
        g = g_of(sa)
        if E.mul(g, g) != g:
            badg += 1
        acc = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: QQ(0))))
        for c1 in comps[sa]:
            x1 = el(c1)
            for c2 in comps.get(c1["tgt"], []):
                E.add_into(acc[c2["tgt"]], E.mul(x1, el(c2)))
                npaths += 1
        bad = [t for t, z in acc.items() if any(c for P in z.values() for c in P.values())]
        if bad:
            nz += 1
            if nz <= 3:
                log("   d^2 != 0 at source %d (type %d, h %d) -> targets %s" % (sa, S[sa]["type"], S[sa]["h"], bad[:5]))
        if (k + 1) % 25 == 0:
            log("   %d / %d sources, %d 2-paths, %d klrw basis products, d^2 != 0 at %d sources" % (
                k + 1, len(srcs), npaths, E.nprod, nz))
        if len(elc) > 50000:
            elc.clear()
    log("RESULT d2: sources %d, 2-paths %d, klrw basis products %d: d^2 != 0 (over Q[params^{+-1}]) at %d sources; "
        "stored idempotents of the sampled sources with g^2 != g: %d (types checked %d)" % (
            len(srcs), npaths, E.nprod, nz, badg, len(gc)))
    # ---------------------------------------------------------------- components in g_a A g_b, degree 1 + o_a - o_b
    pool = [c for sa in srcs for c in comps[sa]]
    rnd.shuffle(pool)
    sand = Counter()
    for c in pool[:nsand]:
        x = el(c)
        ga, gb = g_of(c["src"]), g_of(c["tgt"])
        if E.mul(ga, x) != x:
            sand["g_a comp != comp"] += 1
        if E.mul(x, gb) != x:
            sand["comp g_b != comp"] += 1
        want = 1 + nruns(S[c["src"]]["state"]) - nruns(S[c["tgt"]]["state"])
        if E.qdeg(x) != {want}:
            sand["degree"] += 1
        sand["checked"] += 1
    log("RESULT sandwich/degree on %d components: %s" % (sand["checked"], dict(sand)))
    # ---------------------------------------------------------------- negative control
    for sa in srcs:
        for c1 in comps[sa]:
            if comps.get(c1["tgt"]):
                acc = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: QQ(0))))
                for cc in comps[sa]:
                    s_ = 2 if cc is c1 else 1
                    for c2 in comps.get(cc["tgt"], []):
                        E.add_into(acc[c2["tgt"]], E.mul(el(cc), el(c2)), s_)
                bad = [t for t, z in acc.items() if any(c for P in z.values() for c in P.values())]
                log("CONTROL (component %d -> %d doubled): d^2 != 0 at %d targets" % (sa, c1["tgt"], len(bad)))
                return


if __name__ == "__main__":
    main()
