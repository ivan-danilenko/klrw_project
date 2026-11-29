"""
16 -- Task C, last part: port the solver-free one-stack data (16_rules.Datum) into 12's two-stack envelopes and test
whole adjacent steps by direct composition (12_lib.check_all) and the H_0 test (12_unique.h0_test).

    G = s_X lam (R^X, H^X)  +  mu (R^Y, H^Y)          (14 Prop. 1.1; no A -> C part)
with the identifications of 16 section 2 (Koszul sign (-1)^{|U_far|}; X side vertex sign (-1)^{|K|}),
lam e_X = mu e_Y (lam = e_Y m / g, mu = e_X m / g, m least with lam a multiple of M_X and mu of M_Y), s_X = +-1 fixed by
the base vertex (both signs tried, the one passing is reported; it must be the same rule at every step).

    python3 16_port.py TYPE RANK NODE [steps=0,1,..|all] [sample=N] [--negctrl]
"""
import os
import sys
import time
import random
import importlib
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("12_lib")
T = importlib.import_module("16_lib")
RU = importlib.import_module("16_rules")
log = T.log


class Back:
    """one-stack element -> two-stack element (inverse of 16_lib.Converter)"""

    def __init__(self, ctx, side, far_colours):
        self.ctx, self.side = ctx, side
        self.nfar = len(far_colours)
        self.shift = defaultdict(int)
        if side == "Y":
            for c in far_colours:
                self.shift[c] += 1
        self._v = {}

    def var(self, name):
        if name not in self._v:
            if name.startswith("x_"):
                _, c, k = name.split("_")
                self._v[name] = self.ctx.D("x_%s_%d" % (c, int(k) + self.shift[int(c)]))
            else:
                self._v[name] = self.ctx.D(name)
        return self._v[name]

    def element(self, el, envS, U, envT, U2):
        ctx = self.ctx
        acc = ctx.zero
        for b, f in el:
            w = list(b.word())
            if self.side == "Y":
                w = [x + self.nfar + 1 for x in w]
            br = ctx.Braid._element_constructor_(envT.state(U2), tuple(w))
            assert br.left_state() == envS.state(U), ("state mismatch", U, U2)
            names = f.parent().variable_names()
            cf = ctx.D.zero()
            for exps, c in f.dict().items():
                mon = ctx.D(c)
                for nm, e in zip(names, exps):
                    if e:
                        mon *= self.var(nm) ** e
                cf += mon
            acc += ctx.KLRW.term(br, cf)
        return acc


def normalisations(DX, DY):
    """lam, mu with lam e_X = mu e_Y up to sign, lam a multiple of M_X, mu of M_Y, least"""
    from sage.arith.misc import gcd
    from sage.arith.functions import lcm
    BX, BY = DX.B, DY.B
    from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing
    from sage.rings.rational_field import QQ
    names = sorted(set(BX.Rg.variable_names()) | set(BY.Rg.variable_names()))
    Rg = PolynomialRing(QQ, names)
    eX, eY = Rg(str(DX.e)), Rg(str(DY.e))
    MX, MY = Rg(str(DX.M)), Rg(str(DY.M))
    # monomials: take absolute values (signs handled separately)
    ax, ay = Rg(eX.monomials()[0]), Rg(eY.monomials()[0])
    g = gcd(ax, ay)
    lam0, mu0 = Rg(ay / g), Rg(ax / g)
    # least m with lam0 m divisible by MX and mu0 m by MY
    m1 = Rg(lcm(lam0, MX) / lam0)
    m2 = Rg(lcm(mu0, MY) / mu0)
    m = lcm(m1, m2)
    return Rg(lam0 * m), Rg(mu0 * m), Rg, eX, eY


class Port:
    def __init__(self, step):
        self.step = step
        P, ctx = step.P, step.ctx
        S, Tt, p = step.S, step.T, step.p
        self.ySlots = list(Tt.right)              # K'.p
        self.xSlots = list(S.left)                # J.p
        ywd = [P.colour[q] for q in self.ySlots]
        xwd = [P.colour[q] for q in self.xSlots]
        DRc = importlib.import_module("16_dotrec")

        def datum(red, wd, side, M=None):
            if len(set(wd[:-1])) == len(wd) - 1 and side == "Y":
                return RU.Datum(P.ct, red, wd, side, M=M)
            return DRc.FullDatum(P.ct, red, wd, side, M=M)      # recursive dot lemma (16 section 3.4), X side by sigma
        self.DY = datum(P.kR, ywd, "Y")
        self.DX = datum(P.kL, xwd, "X")
        lam, mu, Rg, eX, eY = normalisations(self.DX, self.DY)
        self.lam_mono, self.mu_mono = lam, mu
        # rebuild the data with these normalisations
        self.DY = datum(P.kR, ywd, "Y", M=str(mu))
        self.DX = datum(P.kL, xwd, "X", M=str(lam))
        self.backY = Back(ctx, "Y", [P.colour[q] for q in S.left[:-1]])
        self.backX = Back(ctx, "X", [P.colour[q] for q in S.right])
        self.yslot = {q: i + 1 for i, q in enumerate(self.ySlots)}
        self.xslot = {q: i + 1 for i, q in enumerate(self.xSlots)}
        self.sX = 1
        self.scaleX, self.scaleY = 1, 1
        self._G = {}

    def G(self, U):
        if U in self._G:
            return self._G[U]
        step, ctx = self.step, self.step.ctx
        S, Tt, p = step.S, step.T, step.p
        acc = defaultdict(lambda: ctx.zero)
        UJ = frozenset(q for q in U if q in step.J)
        UK = frozenset(q for q in U if q in step.Kp)
        DX, DY = self.DX, self.DY
        # X side: one-stack J.p
        IX = frozenset(self.xslot[q] for q in U if q in self.xslot)
        mX = DX.O.m
        sgnK = (-1) ** len(UK)
        rows = []
        MXc = ctx.D(str(DX.M))
        MYc = ctx.D(str(DY.M))
        if p not in U:
            rows.append({K: x for K, x in DX.R(IX).items()})
            scal = MXc
        else:
            rows.append(DX.H(IX))
            scal = ctx.D.one()
        for row in rows:
            for K, el in row.items():
                U2 = frozenset(self.xSlots[s - 1] for s in K if s != mX) | UK
                y = self.backX.element(el, S, U, Tt, U2)
                acc[U2] += self.sX * self.scaleX * sgnK * (-1) ** len(K) * scal * y
        # Y side: one-stack K'.p (sources with p in BL only)
        if p in U:
            IY = frozenset(self.yslot[q] for q in UK)
            sgnJ = (-1) ** len(UJ)
            for row, scal in ((DY.R(IY), MYc), (DY.H(IY), ctx.D.one())):
                for K, el in row.items():
                    U2 = frozenset(self.ySlots[s - 1] for s in K) | UJ
                    y = self.backY.element(el, S, U, Tt, U2)
                    acc[U2] += self.scaleY * sgnJ * scal * y
        self._G[U] = {w: x for w, x in acc.items() if not x.is_zero()}
        return self._G[U]


def run_step(P, ctx, J, p, idx, sample=None, negctrl=False, chains=None):
    t0 = time.time()
    step = L.StepData(ctx, J, p, chains=chains)
    try:
        Po = Port(step)
    except AssertionError as e:
        log("step %d (p=%s): not covered (%s)" % (idx, p, str(e)[:60]))
        return None
    except Exception as e:
        log("step %d (p=%s): not covered (%s: %s)" % (idx, p, type(e).__name__, str(e)[:80]))
        return None
    srcs = list(step.S.vertices())
    if sample and len(srcs) > sample:
        srcs = random.Random(idx).sample(srcs, sample)
    srcs = sorted(srcs, key=len)
    # the relative sign of the X part: s_X = (-1)^{N_X + N_Y} (the signs (-1)^N of the renormalised bigons, 12 section 3.1)
    best = (-1) ** (Po.DX.N + Po.DY.N)
    Po.sX = -best
    Po._G = {}
    _, fails_other = L.check_all(step, Po.G, srcs[:min(len(srcs), 24)])
    Po.sX = best
    Po._G = {}
    n, fails = L.check_all(step, Po.G, srcs)
    U = importlib.import_module("12_unique")
    try:
        h0 = U.h0_test(step, Po.G)
    except Exception as e:
        h0 = "error %s" % type(e).__name__
    neg = None
    if negctrl and not fails:
        # negative control: drop the Y homotopy at one source
        Po2 = Port(step)
        Po2.sX = best
        orig = Po2.G
        U0 = frozenset({p})

        def G2(V):
            row = dict(orig(V))
            if V == U0 and row:
                k = sorted(row, key=lambda w: (len(w), sorted(w)))[-1]
                row[k] = 2 * row[k]
            return row
        _, f2 = L.check_all(step, G2, [U0] + [V for V in step.S.vertices() if U0 in step.S.d(V)])
        neg = "detected" if f2 else "NOT detected"
    nt = sum(len(list(x)) for V in srcs for x in Po.G(V).values())
    log("step %d (p=%s, J=%s): words X %s (N=%d) / Y %s (N=%d), lam=%s, mu=%s, s_X=%+d: d G + G d = 0 at %d/%d sources; H_0 non-trivial: %s; terms %d; negctrl %s, other sign fails: %s [%.1fs]" % (
        idx, p, sorted(J), "".join(map(str, Po.DX.B.word)), Po.DX.N, "".join(map(str, Po.DY.B.word)), Po.DY.N,
        Po.lam_mono, Po.mu_mono, best, n - len(fails), n, h0, nt, neg, bool(fails_other), time.time() - t0))
    return dict(idx=idx, ok=not fails, h0=h0)


def run_file(path, sample=None, negctrl=False):
    """the step of a 15 data file, with ITS chains (e.g. the data chain of sl_5 S_9 -> S_8)"""
    LD = importlib.import_module("15_load")
    rec = LD.load_first(path)
    st = rec["step"]
    return run_step(rec["P"], rec["ctx"], st.J, st.p, 0, sample, negctrl, chains=st.chains)


if __name__ == "__main__":
    if sys.argv[1].startswith("file="):
        run_file(sys.argv[1][5:], None, "--negctrl" in sys.argv)
        sys.exit(0)
    t, rank, node = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    steps, sample = "all", None
    for a in sys.argv[4:]:
        if a.startswith("steps="):
            steps = a[6:]
        if a.startswith("sample="):
            sample = int(a[7:])
    P = L.Poset.minuscule(t, rank, node)
    ctx = L.Ctx(P)
    allsteps = P.adjacent_steps()
    idxs = range(len(allsteps)) if steps == "all" else [int(x) for x in steps.split(",")]
    res = []
    for i in idxs:
        J, p = allsteps[i]
        res.append(run_step(P, ctx, J, p, i, sample, "--negctrl" in sys.argv))
    cov = [r for r in res if r is not None]
    log("SUMMARY %s%d w%d: %d steps, covered %d, pass %d, H_0 non-trivial %d" % (
        t, rank, node, len(res), len(cov), sum(1 for r in cov if r["ok"]), sum(1 for r in cov if r.get("h0") is True)))
    sys.stdout.flush()
    os._exit(0)       # skip the interpreter teardown of the (10+ GB) caches, which can take very long
