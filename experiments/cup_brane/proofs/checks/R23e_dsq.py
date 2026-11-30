"""
R23e (referee of 23, round 5) -- d^2 = 0 over Q[params^{+-1}] for the stored explicit complexes 23_data/kosz_CASE.json,
with my own parser and klrw's own arithmetic (parameters = polynomial variables of klrw's base ring; a Laurent identity
sum_i m_i Y_i = 0 is tested as sum_i (M m_i) Y_i == 0 in klrw after multiplying with ONE clearing monomial M).

    sage -python R23e_dsq.py CASE [--sources all|random:N] [--seed S]

Checks:
  (a) every summand idempotent g_a is an idempotent (g_a g_a = g_a over the Laurent ring);
  (b) every component x: a -> b satisfies g_a x = x = x g_b and h(b) = h(a) - 1 (on the checked sources);
  (c) d^2 = 0: for every checked source a and every target c with a length-2 path a -> b -> c, sum_b x_ab x_bc = 0;
  (d) negative control: one component (the first checked one with a non-trivial d^2 path) multiplied by 2 -> d^2 != 0.
"""
import os
import sys
import json
import time
import random
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from alg import Alg  # noqa: E402
from sage.all import QQ  # noqa: E402

T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


CT = {"A3_w2": ["A", 3], "D4_w1": ["D", 4], "A4_w2": ["A", 4]}


def main():
    a = sys.argv[1:]
    case = a[0]
    mode = a[a.index("--sources") + 1] if "--sources" in a else "all"
    seed = int(a[a.index("--seed") + 1]) if "--seed" in a else 1
    d = json.load(open(os.path.join(HERE, "23_data", "kosz_%s.json" % case)))
    S = {s["id"]: s for s in d["summands"]}
    A = Alg(CT[case], S[0]["state"].replace("V", ""), base=QQ)
    K, D = A.K, A.D
    GN = [str(x) for x in D.gens()]
    GEN = dict(zip(GN, D.gens()))
    PN = [n for n in GN if not n.startswith("x_")]
    NP = len(PN)

    def parse(terms):
        """-> list of (Laurent exponent tuple, klrw element without parameters)"""
        out = defaultdict(lambda: None)
        for t in terms:
            b = K.KLRWBraid._element_constructor_(A.state(t["right_state"].replace("V", "")), tuple(t["word"]))
            mono = D.one()
            for nm, e in t["dots"].items():
                mono *= GEN[nm] ** int(e)
            e = tuple(int(t["laurent"].get(nm, 0)) for nm in PN)
            z = K.term(b, QQ(t["coeff"]) * mono)
            out[e] = z if out[e] is None else out[e] + z
        return [(e, z) for e, z in out.items() if z != 0]

    def is_zero(pairs):
        if not pairs:
            return True
        mn = [min(e[i] for e, _ in pairs) for i in range(NP)]
        tot = None
        for e, Y in pairs:
            M = D.one()
            for i in range(NP):
                if e[i] - mn[i]:
                    M *= GEN[PN[i]] ** (e[i] - mn[i])
            z = M * Y
            tot = z if tot is None else tot + z
        return tot == 0

    def mul(x, y):
        out = []
        for e1, X in x:
            for e2, Y in y:
                z = X * Y
                if z != 0:
                    out.append((tuple(p + q for p, q in zip(e1, e2)), z))
        return out
    g = {i: parse(s["idempotent"]) for i, s in S.items()}
    h = {i: s["h"] for i, s in S.items()}
    comp = defaultdict(dict)
    for c in d["differential"]:
        comp[c["src"]][c["tgt"]] = parse(c["element"])
    ncomp = sum(len(v) for v in comp.values())
    log("%s: %d summands, %d components" % (case, len(S), ncomp))
    # (a)
    bad_a = sum(1 for i, x in g.items() if not is_zero(mul(x, x) + [(e, -X) for e, X in x]))
    log("(a) g g = g over the Laurent ring: failures %d of %d" % (bad_a, len(g)))
    srcs = sorted(comp)
    if mode.startswith("random:"):
        rnd = random.Random(seed)
        srcs = sorted(rnd.sample(srcs, min(int(mode.split(":")[1]), len(srcs))))
    # (b)
    bad_b = 0
    nb = 0
    for s in srcs:
        for t, x in comp[s].items():
            nb += 1
            neg = [(e, -X) for e, X in x]
            if not is_zero(mul(g[s], x) + neg) or not is_zero(mul(x, g[t]) + neg) or h[t] != h[s] - 1:
                bad_b += 1
    log("(b) components in g_a A g_b with h(b) = h(a) - 1: failures %d of %d (sources checked: %d)" % (bad_b, nb, len(srcs)))
    # (c)
    nchk = npath = nbad = 0
    t1 = time.time()
    ctrl = None
    for j, s in enumerate(srcs):
        acc = defaultdict(list)
        for b, x in comp[s].items():
            for c, y in comp.get(b, {}).items():
                acc[c].extend(mul(x, y))
                npath += 1
                if ctrl is None:
                    ctrl = (s, b, c)
        for c, pairs in acc.items():
            nchk += 1
            if not is_zero(pairs):
                nbad += 1
        if j % 50 == 0:
            log("   %d / %d sources, %d paths [%.0fs]" % (j, len(srcs), npath, time.time() - t1))
    log("(c) d^2 = 0 over Q[params^{+-1}]: %d sources, %d (source, target) pairs, %d paths; non-zero at %d" % (
        len(srcs), nchk, npath, nbad))
    # (d) negative control
    if ctrl:
        s, b, c = ctrl
        x2 = [(e, 2 * X) for e, X in comp[s][b]]
        acc = []
        for bb, x in comp[s].items():
            for cc, y in comp.get(bb, {}).items():
                if cc == c:
                    acc.extend(mul(x2 if bb == b else x, y))
        log("(d) negative control (component %d -> %d doubled): d^2 at (%d, %d) zero: %s (expected False)" % (
            s, b, s, c, is_zero(acc)))
    log("done")


if __name__ == "__main__":
    main()
