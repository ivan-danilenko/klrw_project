"""
R09 referee: independent test of 12 Rule 2.1 / Theorem 2.3 by direct composition.

The map is implemented from the TEXT of 12 Rule 2.1 (chains, telescoping coefficients, least polynomial
normalisation, exterior signs (-1)^{|U|} o in-place replacement read in the slot order of S_J), not from
12_unique.py.  Envelopes (tree formula, klrw basis braids) come from 12_lib (allowed by the brief).
The test: for every (or a sample of) source vertex U of S_{J'}:
        sum_u d_{J'}(U,u) G(u)  +  sum_w G(U,w) d_J(w)  ==  0          (first-then products)
plus homogeneity of G (my own vertex degrees) and negative controls.

    python3 R09_rule21.py TYPE RANK NODE [--mode thm|unique|repeated|all] [--sample N] [--seed S]
                                         [--steps i,j,..] [--chains default|random] [--negctrl]

mode thm      : steps of Theorem 2.3 (c(p) once in P, J and K' multiplicity-free)
mode unique   : every step with c(p) once (boundary: blocks with repeated colours)
mode repeated : steps with c(p) repeated, Rule 2.1 applied literally (boundary; expected to fail)
"""
import sys
import os
import random
import importlib
import time
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
L = importlib.import_module("12_lib")


def log(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------ monomials as exponent dicts
def mono_mul(*ms):
    out = Counter()
    for m in ms:
        for k, v in m.items():
            out[k] += v
    return Counter({k: v for k, v in out.items() if v != 0})


def mono_inv(m):
    return Counter({k: -v for k, v in m.items()})


def mono_str(m):
    return "*".join("%s^%d" % (k, v) if v != 1 else k for k, v in sorted(m.items())) or "1"


def tvar(P, a, b):
    """t(a -> b) as exponent dict; b in ('WL','WR') gives u_{c(a)}"""
    if b in ("WL", "WR"):
        return Counter({"u_%d" % P.colour[a]: 1})
    return Counter({"t_%d_%d" % (P.colour[a], P.colour[b]): 1})


# ------------------------------------------------------------------ the rule, from the text
def chain(P, p, S, down):
    """y_0 = an element of S below (above) p of adjacent colour; y_{i+1} = an element of S below (above) y_i of
    colour adjacent to c(y_i).  Returns (chain, unique)."""
    ys, cur, unique = [], p, True
    while True:
        if down:
            cand = [z for z in S if P.lt(z, cur) and P.adj(z, cur)]
        else:
            cand = [z for z in S if P.lt(cur, z) and P.adj(z, cur)]
        if not cand:
            return ys, unique
        if len(cand) > 1:
            unique = False
            # the closest one (maximal below / minimal above) -- an arbitrary but definite choice
            cand = [z for z in cand if not any((P.lt(z, w) if down else P.lt(w, z)) for w in cand if w != z)]
            cand.sort(key=lambda z: P.index[z])
        cur = cand[0]
        ys.append(cur)


def rule(P, J, Kp, p):
    c = P.colour[p]
    NX = sum(1 for z in J if P.colour[z] == c)
    NY = sum(1 for z in Kp if P.colour[z] == c)
    eX = Counter({"r_%d" % c: 2 * NX}) if NX else Counter()
    eY = Counter({"r_%d" % c: 2 * NY}) if NY else Counter()
    for z in J:
        if P.adj(z, p):
            eX = mono_mul(eX, tvar(P, p, z))
    for z in Kp:
        if P.adj(z, p):
            eY = mono_mul(eY, tvar(P, p, z))
    if c == P.kL:
        eX = mono_mul(eX, Counter({"u_%d" % c: 1}))
    if c == P.kR:
        eY = mono_mul(eY, Counter({"u_%d" % c: 1}))
    g = Counter({k: min(eX.get(k, 0), eY.get(k, 0)) for k in set(eX) | set(eY)})
    lam0 = mono_mul(eY, mono_inv(g))
    mu0 = mono_mul(eX, mono_inv(g))
    chX, okX = chain(P, p, J, True)
    chY, okY = chain(P, p, Kp, False)

    def coeffs(base, ch, W):
        out = []
        ys = ch + [W]
        cur = mono_mul(base, tvar(P, ch[0], p), mono_inv(tvar(P, ch[0], ys[1]))) if ch else None
        for i in range(len(ch)):
            if i > 0:
                cur = mono_mul(cur, tvar(P, ch[i], ch[i - 1]), mono_inv(tvar(P, ch[i], ys[i + 1])))
            out.append(cur)
        return out
    cX0 = coeffs(lam0, chX, "WL")
    cY0 = coeffs(mu0, chY, "WR")
    # least monomial m making all c_i, c'_i polynomial
    m = Counter()
    for cc in cX0 + cY0:
        for k, v in cc.items():
            if v < 0:
                m[k] = max(m[k], -v)
    lam, mu = mono_mul(lam0, m), mono_mul(mu0, m)
    cX = [mono_mul(x, m) for x in cX0]
    cY = [mono_mul(x, m) for x in cY0]
    return dict(chX=chX, chY=chY, unique=okX and okY, lam=lam, mu=mu, cX=cX, cY=cY, eX=eX, eY=eY)


def perm_sign(seq):
    """sign of the permutation sorting the list of distinct integers seq"""
    seq = list(seq)
    s = 1
    for i in range(len(seq)):
        for j in range(i + 1, len(seq)):
            if seq[i] > seq[j]:
                s = -s
    return s


def ext_sign(S, T, U, replace=None):
    """(-1)^{|U|} * sign of: write U in the slot order of S, replace generators in place, sort into slot order of T"""
    seq = sorted(U, key=lambda q: S.slot_of[q])
    rep = replace or {}
    seq = [rep.get(q, q) for q in seq]
    assert len(set(seq)) == len(seq)
    return (-1) ** len(U) * perm_sign([T.slot_of[q] for q in seq])


def make_G(step, R, perturb=None):
    S, T, p, ctx = step.S, step.T, step.p, step.ctx
    cache = {}

    def coef(m, sign):
        x = ctx.D.one()
        for k, v in m.items():
            x *= ctx.D(k) ** v
        return sign * x

    def G(U):
        if U in cache:
            return cache[U]
        out = defaultdict(lambda: ctx.zero)
        terms = []
        if p not in U:                                   # p in A: (i)
            terms.append(("i", U, None, coef(R["lam"], 1)))
        else:                                            # p in BL: (ii) and (iii)
            terms.append(("ii", U, None, coef(R["mu"], 1)))
            for i, (y, cc) in enumerate(zip(R["chX"], R["cX"])):
                if y not in U:                           # y in A
                    terms.append((y, (U - {p}) | {y}, {p: y}, coef(cc, (-1) ** i)))
            for i, (y, cc) in enumerate(zip(R["chY"], R["cY"])):
                if y not in U:                           # y in BR
                    terms.append((y, (U - {p}) | {y}, {p: y}, coef(cc, -(-1) ** i)))
        for name, U2, rep, cf in terms:
            s = ext_sign(S, T, U, rep)
            if perturb is not None:
                if perturb[0] == "sign" and perturb[1] == name and perturb[2] == U:
                    s = -s
                if perturb[0] == "drop" and perturb[1] == name:
                    continue
            out[U2] += L.element(S, U, T, U2, s * cf)
        cache[U] = {w: x for w, x in out.items() if not x.is_zero()}
        return cache[U]
    return G


def defect(step, G, U):
    S, T, ctx = step.S, step.T, step.ctx
    acc = defaultdict(lambda: ctx.zero)
    for u, a in S.d(U).items():
        for w, b in G(u).items():
            acc[w] += a * b
    for w, a in G(U).items():
        for z, b in T.d(w).items():
            acc[z] += a * b
    return {w: x for w, x in acc.items() if not x.is_zero()}


class VDeg:
    def __init__(self, env):
        self.env = env
        self.c = {frozenset(): env.ctx.KLRW.grading_group.zero()}

    def __call__(self, U):
        U = frozenset(U)
        if U not in self.c:
            q = max(U, key=lambda z: self.env.slot_of[z])
            self.c[U] = self(U - {q}) - self.env.d(U)[U - {q}].degree(check_if_homogeneous=True)
        return self.c[U]


def classify(P, J, p):
    Jp = frozenset(J) | {p}
    Kp = frozenset(P.elems) - Jp
    mult = sum(1 for q in P.elems if P.colour[q] == P.colour[p])
    mfJ = len(set(P.colour[q] for q in J)) == len(J)
    mfK = len(set(P.colour[q] for q in Kp)) == len(Kp)
    return mult, mfJ, mfK, Kp


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    opts = sys.argv[1:]
    t, rank, node = args[0], int(args[1]), int(args[2])
    mode = opts[opts.index("--mode") + 1] if "--mode" in opts else "thm"
    sample = int(opts[opts.index("--sample") + 1]) if "--sample" in opts else None
    seed = int(opts[opts.index("--seed") + 1]) if "--seed" in opts else 7
    which = [int(x) for x in opts[opts.index("--steps") + 1].split(",")] if "--steps" in opts else None
    chains = opts[opts.index("--chains") + 1] if "--chains" in opts else "default"
    negctrl = "--negctrl" in opts
    rng = random.Random(seed)
    P = L.Poset.minuscule(t, rank, node)
    ctx = L.Ctx(P)
    log("case %s%d omega_%d (%d elements; kL %d kR %d): %s" % (t, rank, node, len(P.elems), P.kL, P.kR,
        " ".join("%s:%d" % (q, P.colour[q]) for q in P.elems)))
    log("mode %s, sample %s, seed %d, chains %s" % (mode, sample, seed, chains))
    summ = Counter()
    steps = P.adjacent_steps()
    for n, (J, p) in enumerate(steps):
        if which is not None and n not in which:
            continue
        mult, mfJ, mfK, Kp = classify(P, J, p)
        sel = {"thm": mult == 1 and mfJ and mfK, "unique": mult == 1, "repeated": mult > 1, "all": True}[mode]
        if not sel:
            continue
        t0 = time.time()
        if chains == "random":
            import importlib as _il
            SC = _il.import_module("12_scale")
            lJ = SC.random_linext(P, J, rng)
            rK = list(reversed(SC.random_linext(P, Kp, rng)))
            step = L.StepData(ctx, J, p, chains=dict(src=(lJ + [p], rK), tgt=(lJ, rK + [p])))
        else:
            step = L.StepData(ctx, J, p)
        R = rule(P, frozenset(J), Kp, p)
        G = make_G(step, R)
        srcs = list(step.S.vertices())
        if sample and sample < len(srcs):
            srcs = rng.sample(srcs, sample)
        nfail = 0
        first = None
        for U in srcs:
            dft = defect(step, G, U)
            if dft:
                nfail += 1
                if first is None or len(U) < len(first[0]):
                    first = (U, dft)
        # homogeneity on a few sources
        vS, vT = VDeg(step.S), VDeg(step.T)
        offs = set()
        for U in srcs[:12]:
            for U2, x in G(U).items():
                for b, cf in x:
                    el = ctx.KLRW.term(b, cf)
                    offs.add(el.degree(check_if_homogeneous=True) - (vT(U2) - vS(U)))
        res = "pass" if nfail == 0 else "FAIL"
        summ[res] += 1
        line = ("step %d: %s  J=%s p=%s c=%d mult=%d mfJ=%s mfK=%s  chains X %s Y %s unique=%s  lam=%s mu=%s cX=%s cY=%s  "
                "sources %d failures %d  homogeneous %s  [%.1fs]") % (
            n, res, ",".join(sorted(J, key=lambda q: int(q[1:]))) or "-", p, P.colour[p], mult, mfJ, mfK,
            R["chX"], R["chY"], R["unique"], mono_str(R["lam"]), mono_str(R["mu"]),
            [mono_str(x) for x in R["cX"]], [mono_str(x) for x in R["cY"]], len(srcs), nfail, len(offs) == 1, time.time() - t0)
        log(line)
        if first is not None:
            U, dft = first
            log("    smallest failing source: %s; %d defect components, e.g. %s" % (
                L.fmt_st(step.S, U), len(dft),
                [(L.fmt_st(step.T, w), [(m, str(cf)[:60]) for m, cf in L.show_element(step, U, w, x)][:2]) for w, x in list(dft.items())[:1]]))
        if negctrl and nfail == 0:
            nc = {}
            tgt = next((U for U in srcs if p in U and any(y not in U for y in R["chX"] + R["chY"])), None)
            if tgt is not None:
                y = next(y for y in R["chX"] + R["chY"] if y not in tgt)
                Gs = make_G(step, R, perturb=("sign", y, tgt))
                touched = [tgt] + [u for u in step.S.vertices() if tgt in step.S.d(u)]
                nc["flip one (iii) sign"] = any(defect(step, Gs, U) for U in touched)
            if R["chX"] + R["chY"]:
                y = (R["chX"] + R["chY"])[-1]
                Gd = make_G(step, R, perturb=("drop", y))
                nc["drop last chain element"] = any(defect(step, Gd, U) for U in [V for V in srcs if p in V][:64])
            log("    negative controls detected: %s" % nc)
    log("SUMMARY %s%d w%d mode %s: %s" % (t, rank, node, mode, dict(summ)))


if __name__ == "__main__":
    main()
