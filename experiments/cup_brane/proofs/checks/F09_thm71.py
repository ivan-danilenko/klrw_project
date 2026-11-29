"""
F09 (fixer of 09 after the referee report R09_12): exact check of the CORRECTED statement of
09 Theorem 7.1(a)-(d), and of 09 Corollary 11.2 written in 09's matrix language (vertex twists).

Envelopes: tree formula, two punctures, global numbering, klrw basis braids (12_lib: Poset, Ctx,
StepData, Env.d, element, dot -- the envelope builder only).  The vertex twists, the pieces of the map,
the polynomials P_X, P_Y, the chains, the coefficients and every test below are written here, from
the text of the corrected 09 section 7 (not from 12_unique.py or R09_*.py).

Notation (09 section 1): U = set of elements with eps = 1 (BL in the left stack, C in the right stack);
a = vertices of S_{J'} with p not in U, b' = those with p in U; b'' = vertices of S_J with p not in U,
c = those with p in U.  U_X = U & J, U_Y = U & K'.

For every adjacent step whose moving colour c(p) occurs once in P, at every (or every sampled) vertex:
 (a)  the components of d_{J'} from b' into a are only U -> U-p, equal to (-1)^{|U_Y|} m^X_p; the components
      of d_J from c into b'' are only U -> U-p, equal to +m^Y_p (m = bare elementary move);
 (b1) sigma rho^X : a -> b'' (sigma = (-1)^{|U|}) is an anti-chain map (blocks a -> b'' of d f + f d);
 (b2) sigma' rho^Y : b' -> c with sigma' = (-1)^{|U| + |U_Y|} = -(-1)^{|U_X|} is an anti-chain map;
      control: 09's original sigma rho^Y (counted separately; expected to fail iff K' is non-empty);
 (c)  m^X_p rho^X = P_X e and rho^Y m^Y_p = P_Y e, P_X = t(p->y_-) x_p + t(y_- -> p) x_{y_-}
      (resp. u_kL x_p if p is the minimum), P_Y likewise (resp. u_kR x_p if p is the maximum),
      dots at the source;
 (d1) with lam = mu = 1: F^X (sigma rho^X) = (-1)^{|U_X|} P_X e and (sigma' rho^Y) F^Y = -(-1)^{|U_X|} P_Y e,
      so F^X G_AB + G_BC F^Y = (-1)^{|U_X|} (P_X - P_Y) e; control: with 09's sign the second composite is
      -(-1)^{|U_X| + |U_Y|} P_Y e (relative sign depends on |U_Y|);
 (d2) the twisted identity M(U) = (-1)^{|U_X|} e : b' -> b'' commutes with d (d_{b'} M = M d_{b''});
      control: the untwisted identity (expected to fail iff some X-move exists, i.e. J non-empty);
 (d3) full map: G = lam sigma rho^X + mu sigma' rho^Y + G_BB, G_BB = the chain homotopies of 09 Rule 11.1
      with the signs of 12 Rule 2.1 written as explicit vertex twists:
          (iii y_i),  y_i in the X-chain:  (-1)^i c_i  * (-1)^{|U|} * (-1)^{#{z in U_X outer to y_i}},
          (iii y'_i), y'_i in the Y-chain: -(-1)^i c'_i * (-1)^{|U|} * (-1)^{#{z in U_Y inner to y'_i}};
      tests: (i) d G_BB + G_BB d = -(-1)^{|U_X|} (lam P_X - mu P_Y) e on b' -> b'' (reported separately:
      diagonal part / off-diagonal part), (ii) d_{J'} G + G d_J = 0 on all blocks.
      Negative control: flip the sign of one (iii) term at one source.

    python3 F09_thm71.py A 3 2 [--sample N] [--seed S] [--chains default|random] [--steps i,j]
"""
import sys
import os
import random
import importlib
import time
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("12_lib")


def log(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------ monomials (exponent dicts)
def mmul(*ms):
    out = Counter()
    for m in ms:
        for k, v in m.items():
            out[k] += v
    return Counter({k: v for k, v in out.items() if v})


def minv(m):
    return Counter({k: -v for k, v in m.items()})


def mstr(m):
    return "*".join(k if v == 1 else "%s^%d" % (k, v) for k, v in sorted(m.items())) or "1"


def tmono(P, a, b):
    if b in ("WL", "WR"):
        return Counter({"u_%d" % P.colour[a]: 1})
    return Counter({"t_%d_%d" % (P.colour[a], P.colour[b]): 1})


def chain_of(P, p, S, down):
    out, cur = [], p
    while True:
        cand = [z for z in S if (P.lt(z, cur) if down else P.lt(cur, z)) and P.adj(z, cur)]
        if not cand:
            return out
        assert len(cand) == 1, ("chain not unique", p, cur, cand)
        cur = cand[0]
        out.append(cur)


def rule_data(P, J, Kp, p):
    """Rule 11.1 / 12 Rule 2.1: chains, lam, mu, c_i, c'_i (monomials)."""
    c = P.colour[p]
    NX = sum(1 for z in J if P.colour[z] == c)
    NY = sum(1 for z in Kp if P.colour[z] == c)
    assert NX == 0 and NY == 0
    adjX = [z for z in J if P.adj(z, p)]
    adjY = [z for z in Kp if P.adj(z, p)]
    # minuscule identity with N = 0: exactly one of (adjacent element of J, red strand of colour c) on each side
    assert len(adjX) + (1 if c == P.kL else 0) == 1, ("minuscule identity X", adjX)
    assert len(adjY) + (1 if c == P.kR else 0) == 1, ("minuscule identity Y", adjY)
    eX = tmono(P, p, adjX[0]) if adjX else Counter({"u_%d" % c: 1})
    eY = tmono(P, p, adjY[0]) if adjY else Counter({"u_%d" % c: 1})
    g = Counter({k: min(eX.get(k, 0), eY.get(k, 0)) for k in set(eX) | set(eY)})
    lam0, mu0 = mmul(eY, minv(g)), mmul(eX, minv(g))
    chX = chain_of(P, p, J, True)
    chY = chain_of(P, p, Kp, False)

    def coeffs(base, ch, W):
        ys = ch + [W]
        out = []
        for i in range(len(ch)):
            if i == 0:
                cur = mmul(base, tmono(P, ch[0], p), minv(tmono(P, ch[0], ys[1])))
            else:
                cur = mmul(cur, tmono(P, ch[i], ch[i - 1]), minv(tmono(P, ch[i], ys[i + 1])))
            out.append(cur)
        return out
    cX0, cY0 = coeffs(lam0, chX, "WL"), coeffs(mu0, chY, "WR")
    m = Counter()
    for cc in cX0 + cY0:
        for k, v in cc.items():
            if v < 0:
                m[k] = max(m[k], -v)
    return dict(chX=chX, chY=chY, adjX=adjX, adjY=adjY, eX=eX, eY=eY,
                lam=mmul(lam0, m), mu=mmul(mu0, m),
                cX=[mmul(x, m) for x in cX0], cY=[mmul(x, m) for x in cY0])


# ------------------------------------------------------------------ the checks
def random_linext(P, S, rng):
    S = set(S)
    out = []
    while S:
        mins = sorted(q for q in S if not any(P.lt(z, q) for z in S if z != q))
        q = rng.choice(mins)
        out.append(q)
        S.remove(q)
    return out


def run_step(ctx, n, J, p, srcs_sample, rng, chains):
    P = ctx.P
    D = ctx.D
    J = frozenset(J)
    Kp = frozenset(P.elems) - J - {p}
    if chains == "random":
        lJ = random_linext(P, J, rng)
        rK = list(reversed(random_linext(P, Kp, rng)))
        st = L.StepData(ctx, J, p, chains=dict(src=(lJ + [p], rK), tgt=(lJ, rK + [p])))
    else:
        st = L.StepData(ctx, J, p)
    S, T = st.S, st.T
    R = rule_data(P, J, Kp, p)
    nX = lambda U: len(U & J)
    nY = lambda U: len(U & Kp)
    sig = lambda U: (-1) ** len(U)
    sigp = lambda U: (-1) ** (len(U) + nY(U))          # corrected sign of the rho^Y piece
    tw = lambda U: (-1) ** nX(U)
    allS = list(S.vertices())
    srcs = allS if srcs_sample is None or srcs_sample >= len(allS) else rng.sample(allS, srcs_sample)
    A_ = [U for U in srcs if p not in U]
    Bp = [U for U in srcs if p in U]
    el = lambda E1, U1, E2, U2, cf: L.element(E1, U1, E2, U2, cf)
    zero = ctx.zero
    res = Counter()

    def rhoX(U):
        return el(S, U, T, U, 1)

    def rhoY(U):
        return el(S, U, T, U, 1)

    def mono(m, s=1):
        x = D.one()
        for k, v in m.items():
            x *= D(k) ** v
        return s * x

    # polynomials P_X, P_Y at a source U in b' (dots at the source U of S_{J'})
    def PX(U):
        xp = L.dot(S, U, p)
        if R["adjX"]:
            y = R["adjX"][0]
            return ctx.t(p, y) * xp + ctx.t(y, p) * L.dot(S, U, y)
        return ctx.u(P.kL) * xp

    def PY(U):
        xp = L.dot(S, U, p)
        if R["adjY"]:
            y = R["adjY"][0]
            return ctx.t(p, y) * xp + ctx.t(y, p) * L.dot(S, U, y)
        return ctx.u(P.kR) * xp

    # (a)
    for U in Bp:
        comps = {w: x for w, x in S.d(U).items() if p not in w}
        okS = list(comps) == [U - {p}] and comps[U - {p}] == (-1) ** nY(U) * el(S, U, S, U - {p}, 1)
        compsT = {w: x for w, x in T.d(U).items() if p not in w}
        okT = list(compsT) == [U - {p}] and compsT[U - {p}] == el(T, U, T, U - {p}, 1)
        res["(a) F^X fail"] += not okS
        res["(a) F^Y fail"] += not okT
    # (b1)
    for U in A_:
        acc = defaultdict(lambda: zero)
        for u, x in S.d(U).items():
            acc[u] += x * (sig(u) * rhoX(u))
        for w, y in T.d(U).items():
            acc[w] += (sig(U) * rhoX(U)) * y
        res["(b1) sigma rho^X fail"] += any(not v.is_zero() for v in acc.values())
    # (b2) corrected and 09's original
    for name, s in (("(b2) sigma' rho^Y fail", sigp), ("(b2ctl) 09 sigma rho^Y fail", sig)):
        for U in Bp:
            acc = defaultdict(lambda: zero)
            for u, x in S.d(U).items():
                if p in u:
                    acc[u] += x * (s(u) * rhoY(u))
            for w, y in T.d(U).items():
                if p in w:
                    acc[w] += (s(U) * rhoY(U)) * y
            res[name] += any(not v.is_zero() for v in acc.values())
    # (c), (d1)
    for U in Bp:
        Um = U - {p}
        mX = el(S, U, S, Um, 1)
        mY = el(T, U, T, Um, 1)
        PXe = el(S, U, T, Um, PX(U))
        PYe = el(S, U, T, Um, PY(U))
        res["(c) m^X rho^X != P_X e"] += (mX * rhoX(Um)) != PXe
        res["(c) rho^Y m^Y != P_Y e"] += (rhoY(U) * mY) != PYe
        FX = S.d(U)[Um]
        FY = T.d(U)[Um]
        res["(d1) F^X G_AB != tw P_X"] += (FX * (sig(Um) * rhoX(Um))) != tw(U) * PXe
        res["(d1) G_BC F^Y != -tw P_Y"] += ((sigp(U) * rhoY(U)) * FY) != -tw(U) * PYe
        res["(d1ctl) 09: G_BC F^Y != -tw P_Y"] += ((sig(U) * rhoY(U)) * FY) != -tw(U) * PYe
    # (d2) twisted identity b' -> b'' commutes with d; untwisted control
    for name, s in (("(d2) twisted id not a chain map", tw), ("(d2ctl) untwisted id not a chain map", lambda U: 1)):
        for U in Bp:
            acc = defaultdict(lambda: zero)
            for u, x in S.d(U).items():
                if p in u:                                   # d_{b'}, then M
                    acc[u - {p}] += x * el(S, u, T, u - {p}, s(u))
            for w, y in T.d(U - {p}).items():                # M, then d_{b''}
                acc[w] -= el(S, U, T, U - {p}, s(U)) * y
            res[name] += any(not v.is_zero() for v in acc.values())

    # (d3) the full map
    lam, mu = mono(R["lam"]), mono(R["mu"])
    slot = S.slot_of

    def GBB_terms(U, flip=None):
        out = []
        for i, (y, cc) in enumerate(zip(R["chX"], R["cX"])):
            if y not in U:
                outer = sum(1 for z in U & J if slot[z] > slot[y])
                s = (-1) ** i * (-1) ** len(U) * (-1) ** outer
                if flip == (y, U):
                    s = -s
                out.append(((U - {p}) | {y}, s * mono(cc)))
        for i, (y, cc) in enumerate(zip(R["chY"], R["cY"])):
            if y not in U:
                inner = sum(1 for z in U & Kp if slot[z] < slot[y])
                s = -(-1) ** i * (-1) ** len(U) * (-1) ** inner
                if flip == (y, U):
                    s = -s
                out.append(((U - {p}) | {y}, s * mono(cc)))
        return out

    def make(flip=None):
        cache = {}

        def GBB(U):
            if p not in U:
                return {}
            out = defaultdict(lambda: zero)
            for U2, cf in GBB_terms(U, flip):
                out[U2] += el(S, U, T, U2, cf)
            return {w: x for w, x in out.items() if not x.is_zero()}

        def G(U):
            if U in cache:
                return cache[U]
            out = defaultdict(lambda: zero)
            if p not in U:
                out[U] += lam * sig(U) * rhoX(U)
            else:
                out[U] += mu * sigp(U) * rhoY(U)
                for w, x in GBB(U).items():
                    out[w] += x
            cache[U] = {w: x for w, x in out.items() if not x.is_zero()}
            return cache[U]
        return G, GBB

    G, GBB = make()
    for U in Bp:
        acc = defaultdict(lambda: zero)
        for u, x in S.d(U).items():
            if p in u:
                for w, z in GBB(u).items():
                    acc[w] += x * z
        for w, z in GBB(U).items():
            for w2, y in T.d(w).items():
                acc[w2] += z * y
        target = -tw(U) * (lam * el(S, U, T, U - {p}, PX(U)) - mu * el(S, U, T, U - {p}, PY(U)))
        diag = acc.get(U - {p}, zero)
        off = any(not v.is_zero() for w, v in acc.items() if w != U - {p})
        res["(d3) [d,G_BB] diagonal part wrong"] += diag != target
        res["(d3) [d,G_BB] has off-diagonal part"] += off
    nD = 0
    for U in srcs:
        dft = L.anti_chain_defect(st, G, U)
        nD += bool(dft)
    res["(d3) D^2 != 0 (sources)"] = nD
    # negative control: flip one (iii) sign at one source
    neg = None
    tgt = next((U for U in Bp if any(y not in U for y in R["chX"] + R["chY"])), None)
    if tgt is not None:
        y = next(y for y in R["chX"] + R["chY"] if y not in tgt)
        Gf, _ = make(flip=(y, tgt))
        touched = [tgt] + [u for u in allS if tgt in S.d(u)]
        neg = any(L.anti_chain_defect(st, Gf, U) for U in touched)
    mfJ = len({P.colour[q] for q in J}) == len(J)
    mfK = len({P.colour[q] for q in Kp}) == len(Kp)
    return st, R, res, len(A_), len(Bp), neg, mfJ, mfK


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    opts = sys.argv[1:]
    t, rank, node = args[0], int(args[1]), int(args[2])
    sample = int(opts[opts.index("--sample") + 1]) if "--sample" in opts else None
    seed = int(opts[opts.index("--seed") + 1]) if "--seed" in opts else 0
    chains = opts[opts.index("--chains") + 1] if "--chains" in opts else "default"
    which = [int(x) for x in opts[opts.index("--steps") + 1].split(",")] if "--steps" in opts else None
    rng = random.Random(seed)
    P = L.Poset.minuscule(t, rank, node)
    ctx = L.Ctx(P)
    log("case %s%d omega_%d: %s  (kL %d, kR %d); sample %s seed %d chains %s" % (
        t, rank, node, " ".join("%s:%d" % (q, P.colour[q]) for q in P.elems), P.kL, P.kR, sample, seed, chains))
    tot = Counter()
    for n, (J, p) in enumerate(P.adjacent_steps()):
        if which is not None and n not in which:
            continue
        if sum(1 for q in P.elems if P.colour[q] == P.colour[p]) != 1:
            continue
        t0 = time.time()
        st, R, res, na, nb, neg, mfJ, mfK = run_step(ctx, n, J, p, sample, rng, chains)
        Kp = frozenset(P.elems) - frozenset(J) - {p}
        expect_b2ctl = len(Kp) > 0
        expect_d2ctl = len(J) > 0
        corrected = [k for k in res if not k.startswith("(b2ctl)") and not k.startswith("(d1ctl)")
                     and not k.startswith("(d2ctl)")]
        ok = all(res[k] == 0 for k in corrected)
        ctl_b2 = (res["(b2ctl) 09 sigma rho^Y fail"] > 0) == expect_b2ctl
        ctl_d2 = (res["(d2ctl) untwisted id not a chain map"] > 0) == expect_d2ctl
        tot["steps"] += 1
        tot["corrected statement holds"] += ok
        tot["09 sign fails exactly when K' nonempty"] += ctl_b2
        tot["untwisted id fails exactly when J nonempty"] += ctl_d2
        tot["neg. control detected"] += bool(neg)
        tot["blocks multiplicity-free"] += mfJ and mfK
        log("step %d J=%s p=%s |K'|=%d mfJ=%s mfK=%s chains X %s Y %s lam=%s mu=%s | a %d, b' %d sources | %s | %s | negctrl %s [%.1fs]" % (
            n, ",".join(sorted(J, key=lambda q: int(q[1:]))) or "-", p, len(Kp), mfJ, mfK, R["chX"], R["chY"],
            mstr(R["lam"]), mstr(R["mu"]), na, nb, "CORRECTED OK" if ok else "CORRECTED FAILS",
            " ".join("%s=%d" % (k, v) for k, v in sorted(res.items())), neg, time.time() - t0))
    log("SUMMARY %s%d w%d chains %s: %s" % (t, rank, node, chains, dict(tot)))


if __name__ == "__main__":
    main()
