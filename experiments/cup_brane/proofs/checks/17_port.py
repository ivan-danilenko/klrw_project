"""
17 -- Task C: one-stack data by LOCAL LIFTING (edge with the normalisation nu of 17 section 2, the Y homotopy H) and
the port into 12's two-stack envelopes (16_port's conventions), tested by 12_lib.check_all and the H_0 test.

Y datum of the right stack K'.p (LiftDatum):
    R~ = the lifted edge with bare coefficient nu (17_lift.Lifter), nu = the least predicted generator of 17 section 2,
    scale = mu / nu (mu the final normalisation of the step, 16_port.normalisations with M_Y = lcm(nu, M_dot)),
    H  : C_L -> C_L lifted from   [d_L, H] = mu e x_m - scale * R~ F        (17_lift.GenLifter).
X datum: 16's (Datum / FullDatum) when the left stack has N <= 1 (in particular J = empty).
G = s_X lam (R^X, H^X) + (scale R~, H)  exactly as 16_port.Port.G.

    python3 17_port.py TYPE RANK NODE steps=0 [sample=N] [--negctrl]
"""
import os
import sys
import time
import random
import importlib
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L12 = importlib.import_module("12_lib")
T = importlib.import_module("16_lib")
RU = importlib.import_module("16_rules")
P16 = importlib.import_module("16_port")
L = importlib.import_module("17_lib")
LF = importlib.import_module("17_lift")
CP = importlib.import_module("17_campaign")
log = T.log
FORCE_LIFT = False
NOTHER = 24
PROGRESS = False


class LiftDatum:
    def __init__(self, ct, red, word, side="Y", M=None, nu=None, verbose=True):
        assert side in ("Y", "X")
        self.side = side
        self.st = L.Stack(ct, red, list(word))
        st = self.st
        self.O = st.O
        self.B = T.Bigons(ct, red, list(word))
        B = self.B
        m = st.m
        self.N = st.N
        self.e, self.c0 = B.e_c0(m)
        if nu is None:
            if st.N == 0:
                nu = "1"
            else:
                a, pred = CP.predicted(st)
                gens = CP.minimal_gens(st.S.D, [n for _, n in pred])
                nu = gens[0]
        self.nu = B.Rg(nu)
        self.Mdot = RU.least_monomial(B, self.c0, m - 1)
        from sage.arith.functions import lcm
        if M is None:
            self.M = lcm(self.nu, self.Mdot)
            self.ready = False
            return
        mu = B.Rg(M)
        q, r = mu.quo_rem(self.nu)
        assert r == 0, ("mu not a multiple of nu", mu, self.nu)
        self.mu = mu
        self.M = q                                      # the scale of R~ in G
        t0 = time.time()
        Lf = LF.Lifter(st, str(self.nu), 12)
        ok = Lf.run(joint=1, verbose=verbose)
        assert ok, "edge lift failed"
        self.Rt = Lf.R
        S, O = st.S, st.O
        qD = lambda I: B.to_dot(q, S, S.labels(I))
        target = lambda I: B.to_dot(mu * self.e, S, S.labels(I)) * O.xm(I)

        Rf = lambda J: self.Rt.get(J, {})
        if side == "Y":
            comp = lambda I: T.compose(Rf, O.F, I, O.zero)          # R F on C_L
            srcs, dV = st.CL(), st.dL
            I0 = st.I0
        else:
            comp = lambda I: T.compose(O.F, Rf, I, O.zero)          # F R on C_R
            srcs, dV = st.CR(), st.dR
            I0 = st.Im

        def rhs(I):
            out = {I: target(I) * O.eI(I)}
            return T.addrows(out, {K: qD(I) * x for K, x in comp(I).items()}, coeffs=[1, -1])
        offH = (S.D(str(mu * self.e)) * O.xm(I0) * O.eI(I0)).degree(check_if_homogeneous=True) - O.eI(I0).degree()
        G = LF.GenLifter(st, srcs, srcs, 1, offH, dV, dV, +1, rhs)
        ok = G.run(verbose, "lift H^%s %s mu=%s" % (side, L.wstr(word), mu))
        assert ok, "H lift failed"
        self.Hm = G.X
        # exact re-check of the one-stack equation by direct composition
        bad = 0
        Hf = lambda J: self.Hm.get(J, {})
        for I in srcs:
            lhs = T.addrows({K: qD(I) * x for K, x in comp(I).items()}, T.compose(dV, Hf, I, O.zero), T.compose(Hf, dV, I, O.zero))
            if T.addrows(lhs, {I: target(I) * O.eI(I)}, coeffs=[1, -1]):
                bad += 1
        badR = len(st.anti_chain_defects(self.Rt))
        log("  %s datum %s: nu=%s, M_dot=%s, mu=%s, scale=%s: R~ anti-chain defects %d, (scale R~F / FR~ + [d, H] = mu e x_m) defects %d of %d [%.1fs]" % (
            side, L.wstr(word), self.nu, self.Mdot, mu, q, badR, bad, len(srcs), time.time() - t0))
        self.ready = True

    def R(self, I):
        return self.Rt.get(frozenset(I), {})

    def H(self, I):
        return self.Hm.get(frozenset(I), {})


class Port17(P16.Port):
    def __init__(self, step):
        self.step = step
        P, ctx = step.P, step.ctx
        S, Tt, p = step.S, step.T, step.p
        self.ySlots = list(Tt.right)
        self.xSlots = list(S.left)
        ywd = [P.colour[q] for q in self.ySlots]
        xwd = [P.colour[q] for q in self.xSlots]
        DRc = importlib.import_module("16_dotrec")

        def needs_lift(red, wd):
            st = L.Stack(P.ct, red, wd)
            if st.N == 0:
                return False
            if st.N >= 2:
                return True
            a, pred = CP.predicted(st)
            return all(nu != "1" for _, nu in pred)

        def datum(red, wd, side, M=None):
            if needs_lift(red, wd) or FORCE_LIFT:
                return LiftDatum(P.ct, red, wd, side, M=M)
            if side == "Y" and len(set(wd[:-1])) == len(wd) - 1:
                return RU.Datum(P.ct, red, wd, side, M=M)
            if len(wd) == 1:
                return RU.Datum(P.ct, red, wd, side, M=M)
            return DRc.FullDatum(P.ct, red, wd, side, M=M)
        self.DY = datum(P.kR, ywd, "Y")
        self.DX = datum(P.kL, xwd, "X")
        lam, mu, Rg, eX, eY = P16.normalisations(self.DX, self.DY)
        self.lam_mono, self.mu_mono = lam, mu
        self.DY = datum(P.kR, ywd, "Y", M=str(mu))
        self.DX = datum(P.kL, xwd, "X", M=str(lam))
        self.backY = P16.Back(ctx, "Y", [P.colour[q] for q in S.left[:-1]])
        self.backX = P16.Back(ctx, "X", [P.colour[q] for q in S.right])
        self.yslot = {q: i + 1 for i, q in enumerate(self.ySlots)}
        self.xslot = {q: i + 1 for i, q in enumerate(self.xSlots)}
        self.sX = 1
        self.scaleX, self.scaleY = 1, 1
        self._G = {}


def run_step(P, ctx, J, p, idx, sample=None, negctrl=False):
    t0 = time.time()
    step = L12.StepData(ctx, J, p)
    Po = Port17(step)
    srcs = list(step.S.vertices())
    if sample and len(srcs) > sample:
        srcs = random.Random(idx).sample(srcs, sample)
    srcs = sorted(srcs, key=len)
    best = (-1) ** (Po.DX.N + Po.DY.N)
    Po.sX = -best
    Po._G = {}
    _, fails_other = L12.check_all(step, Po.G, srcs[:min(len(srcs), NOTHER)])
    log("  other sign s_X: %s at the first %d sources [%.1fs]" % ("fails" if fails_other else "passes", min(len(srcs), NOTHER), time.time() - t0))
    Po.sX = best
    Po._G = {}
    fails, n = [], 0
    for i, V in enumerate(srcs):
        _, f1 = L12.check_all(step, Po.G, [V])
        fails += f1
        n += 1
        if PROGRESS:
            log("    source %d/%d (|U| = %d): %s [%.1fs]" % (i + 1, len(srcs), len(V), "FAIL" if f1 else "ok", time.time() - t0))
    U = importlib.import_module("12_unique")
    log("  D^2 = 0 at %d/%d sources; H_0 test ... [%.1fs]" % (n - len(fails), n, time.time() - t0))
    try:
        h0 = U.h0_test(step, Po.G)
    except Exception as e:
        h0 = "error %s" % type(e).__name__
    neg = None
    if negctrl and not fails:
        orig = Po.G
        U0 = frozenset({p})

        def G2(V):
            row = dict(orig(V))
            if V == U0 and row:
                k = sorted(row, key=lambda w: (len(w), sorted(w)))[-1]
                row[k] = 2 * row[k]
            return row
        _, f2 = L12.check_all(step, G2, [U0] + [V for V in step.S.vertices() if U0 in step.S.d(V)])
        neg = "detected" if f2 else "NOT detected"
    nt = sum(len(list(x)) for V in srcs for x in Po.G(V).values())
    log("step %d (p=%s, J=%s): X %s (N=%d, nu=%s) / Y %s (N=%d, nu=%s), lam=%s, mu=%s, s_X=%+d: d G + G d = 0 at %d/%d sources; H_0 non-trivial: %s; "
        "terms %d; negctrl %s; other sign fails: %s [%.1fs]" % (
            idx, p, sorted(J), "".join(map(str, Po.DX.B.word)), Po.DX.N, getattr(Po.DX, "nu", 1),
            "".join(map(str, Po.DY.B.word)), Po.DY.N, getattr(Po.DY, "nu", 1), Po.lam_mono, Po.mu_mono, best,
            n - len(fails), n, h0, nt, neg, bool(fails_other), time.time() - t0))
    return dict(idx=idx, ok=not fails, h0=h0, Po=Po, step=step)


if __name__ == "__main__":
    t, rank, node = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    steps, sample = "0", None
    for a in sys.argv[4:]:
        if a.startswith("steps="):
            steps = a[6:]
        if a.startswith("sample="):
            sample = int(a[7:])
    P = L12.Poset.minuscule(t, rank, node)
    ctx = L12.Ctx(P)
    allsteps = P.adjacent_steps()
    for a in sys.argv[4:]:
        if a.startswith("nother="):
            NOTHER = int(a[7:])
        if a == "--progress":
            PROGRESS = True
    for i in [int(x) for x in steps.split(",")]:
        J, p = allsteps[i]
        run_step(P, ctx, J, p, i, sample, "--negctrl" in sys.argv)
    sys.stdout.flush()
    os._exit(0)
