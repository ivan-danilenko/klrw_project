"""
12 section 4: the sigma-symmetric generator at scale, by direct composition, with a chain choice that
avoids interlacing of type II (12 section 3.5) where possible.

    python3 12_scale.py D 5 1 [--sample N] [--steps K,..] [--seed S] [--tries T] [--default-chains]

For every adjacent step (J, p): chains = default (12_lib.StepData) if they are type-II free, else the first
type-II-free pair (left word of S_J = a linear extension of J, right word of S_{J'} = a reverse linear
extension of K') among T random ones; then SigmaGen, direct composition at all / N sampled sources.
Output: one line per step (configuration summary, chains, result, smallest failing component).
"""
import sys
import os
import time
import random
import importlib
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
L = importlib.import_module("12_lib")
FG = importlib.import_module("12_full")
SG = importlib.import_module("12_sigma")
log = L.log


def stack_pairs(P, word):
    """pairs (a inner, b outer, linkers by depth) of a stack word (innermost first)"""
    depth = {q: i + 1 for i, q in enumerate(word)}
    out = []
    for i, a in enumerate(word):
        for j in range(i + 1, len(word)):
            b = word[j]
            if P.colour[b] != P.colour[a] or not P.comparable(a, b):
                continue
            lo, hi = (a, b) if P.lt(a, b) else (b, a)
            if any(P.colour[w] == P.colour[a] and P.lt(lo, w) and P.lt(w, hi) for w in P.elems):
                continue
            zs = sorted([w for w in word if P.lt(lo, w) and P.lt(w, hi) and P.adj(w, a)], key=lambda w: depth[w])
            out.append(dict(a=a, b=b, z=zs))
            break
    return out


def interlacings(P, word):
    """list of (type, pi1, pi2) for interlaced pairs of a stack: a(pi1) is a linker of pi2 and b(pi2) a linker of pi1"""
    prs = stack_pairs(P, word)
    out = []
    for p1 in prs:
        for p2 in prs:
            if p1 is p2 or len(p1["z"]) != 2 or len(p2["z"]) != 2:
                continue
            if p1["a"] in p2["z"] and p2["b"] in p1["z"]:
                ra = "in" if p2["z"][0] == p1["a"] else "out"
                rb = "in" if p1["z"][0] == p2["b"] else "out"
                typ = "I" if (ra, rb) == ("in", "out") else "II" if (ra, rb) == ("out", "in") else "mixed(%s,%s)" % (ra, rb)
                out.append((typ, (p1["a"], p1["b"]), (p2["a"], p2["b"])))
    return out


def config(step):
    P = step.P
    T = step.T
    return dict(L=interlacings(P, step.S.left), R=interlacings(P, T.right))


def bad_types(cfg):
    return [x for side in ("L", "R") for x in cfg[side] if x[0] != "I"]


def random_linext(P, S, rng):
    S = set(S)
    out = []
    while S:
        mins = [q for q in S if not any(P.lt(z, q) for z in S if z != q)]
        q = rng.choice(sorted(mins))
        out.append(q)
        S.remove(q)
    return out


def choose_chains(ctx, J, p, rng, tries=200, default_only=False):
    P = ctx.P
    st = L.StepData(ctx, J, p)
    if default_only or not bad_types(config(st)):
        return st, "default"
    Kp = frozenset(P.elems) - frozenset(J) - {p}
    for t in range(tries):
        lJ = random_linext(P, J, rng)
        rK = list(reversed(random_linext(P, Kp, rng)))
        ch = dict(src=(lJ + [p], rK), tgt=(lJ, rK + [p]))
        st2 = L.StepData(ctx, J, p, chains=ch)
        if not bad_types(config(st2)):
            return st2, "chosen(%d)" % t
    return st, "default (no type-II-free chain in %d tries)" % tries


def run_case(t, rank, node, samples=None, which=None, seed=0, tries=200, default_only=False):
    P = L.Poset.minuscule(t, rank, node)
    log("case %s%d omega_%d: %s kL %d kR %d" % (t, rank, node, " ".join("%s:c%d" % (q, P.colour[q]) for q in P.elems), P.kL, P.kR))
    ctx = L.Ctx(P)
    rng = random.Random(seed)
    summ = Counter()
    for i, (J, p) in enumerate(P.adjacent_steps()):
        if which is not None and i not in which:
            continue
        t0 = time.time()
        step, how = choose_chains(ctx, J, p, rng, tries, default_only)
        cfg = config(step)
        mult = Counter(P.colour[q] for q in P.elems)[P.colour[p]]
        sides = [s for s, S_ in (("L", step.J), ("R", step.Kp)) if any(P.colour[q] == P.colour[p] for q in S_)]
        try:
            sg = SG.SigmaGen(step, rng)
            srcs = list(step.S.vertices())
            if samples and samples < len(srcs):
                srcs = rng.sample(srcs, samples)
            n, fails = L.check_all(step, sg.G, srcs)
            err = None
        except Exception as e:                      # noqa
            n, fails, err = 0, [], repr(e)[:200]
        res = dict(step=i, p=p, colour=P.colour[p], mult=mult, partner_sides=sides,
                   J=sorted(J, key=lambda q: int(q[1:])), chains=how,
                   interlacing=[x[0] for x in cfg["L"] + cfg["R"]],
                   checked=n, failures=len(fails), seconds=round(time.time() - t0, 1))
        if err:
            res["error"] = err
        if fails:
            U, bad = min(fails, key=lambda f: len(f[0]))
            res["smallest_failing_source"] = L.fmt_st(step.S, U)
            comps = []
            for w, x in sorted(bad.items(), key=lambda kv: len(kv[0]))[:2]:
                comps.append((L.fmt_st(step.T, w), [(m, str(c)[:80]) for m, c in L.show_element(step, U, w, x)][:3]))
            res["components"] = comps
        status = "ERROR" if err else ("pass" if not fails else "FAIL")
        summ[status] += 1
        log("step %d: %s %s" % (i, status, res))
    log("SUMMARY %s%d w%d: %s" % (t, rank, node, dict(summ)))
    return summ


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    opts = sys.argv[1:]
    t, rank, node = args[0], int(args[1]), int(args[2])
    samples = int(opts[opts.index("--sample") + 1]) if "--sample" in opts else None
    seed = int(opts[opts.index("--seed") + 1]) if "--seed" in opts else 0
    tries = int(opts[opts.index("--tries") + 1]) if "--tries" in opts else 200
    which = [int(x) for x in opts[opts.index("--steps") + 1].split(",")] if "--steps" in opts else None
    run_case(t, rank, node, samples, which, seed, tries, "--default-chains" in opts)
