"""
17 -- the class of R~ F (Task A): for the lifted edge R~ (bare coefficient nu), is there H_div : C_L -> C_L with
    R~ F + [d_L, H_div] = nu Q        (Q = floor(P / zeta zeta') = e x_m + c_0, the renormalised bigon)?
i.e. (Div) of 16 section 1 with the normalisation nu and no further multiplier.  Local lifting (17_lift.GenLifter),
exact re-check by direct composition; negative control: the same with Q replaced by e x_m (c_0 dropped).

    python3 17_hdiv.py TYPE RANK RED WORD nu=<monomial>
"""
import os
import sys
import json
import time
import importlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("17_lib")
LF = importlib.import_module("17_lift")
T = importlib.import_module("16_lib")
log = L.log


def run(ct, red, word, nu, drop_c0=False, R=None):
    t0 = time.time()
    st = L.Stack(ct, red, word)
    S, O, B = st.S, st.O, st.B
    if R is None:
        Lf = LF.Lifter(st, nu, 12)
        assert Lf.run(joint=1, verbose=False)
        R = Lf.R
    Qm, _ = B.Q(st.m)
    e, c0 = B.e_c0(st.m)
    tgt = B.Rg(nu) * (e * B.X[st.m] if drop_c0 else Qm)
    Rf = lambda J: R.get(J, {})

    def rhs(I):
        return T.addrows({I: B.to_dot(tgt, S, S.labels(I)) * O.eI(I)}, T.compose(Rf, O.F, I, O.zero), coeffs=[1, -1])
    I0 = st.I0
    off = (B.to_dot(B.Rg(nu) * e * B.X[st.m], S, S.labels(I0)) * O.eI(I0)).degree(check_if_homogeneous=True) - O.eI(I0).degree()
    G = LF.GenLifter(st, st.CL(), st.CL(), 1, off, st.dL, st.dL, +1, rhs)
    ok = G.run(False)
    bad = None
    if ok:
        Hf = lambda J: G.X.get(J, {})
        bad = sum(1 for I in st.CL() if T.addrows(T.compose(Rf, O.F, I, O.zero), T.compose(st.dL, Hf, I, O.zero),
                                                   T.compose(Hf, st.dL, I, O.zero), rhs(I) and {}, coeffs=[1, 1, 1, 1]) !=
                  T.addrows({I: B.to_dot(tgt, S, S.labels(I)) * O.eI(I)}))
    log("  %s red %d nu=%s: R~ F + [d_L, H] = nu %s: %s%s [%.1fs]" % (
        L.wstr(word), red, nu, "e x_m (c_0 dropped: negative control)" if drop_c0 else "Q", "SOLVABLE" if ok else "not solvable",
        "" if bad is None else ", direct re-check defects %d of %d" % (bad, len(st.CL())), time.time() - t0))
    return ok, R


if __name__ == "__main__":
    ct = [sys.argv[1], int(sys.argv[2])]
    red = int(sys.argv[3])
    word = [int(ch) for ch in sys.argv[4]]
    kw = dict(a.split("=", 1) for a in sys.argv[5:] if "=" in a)
    ok, R = run(ct, red, word, kw["nu"])
    run(ct, red, word, kw["nu"], drop_c0=True, R=R)
