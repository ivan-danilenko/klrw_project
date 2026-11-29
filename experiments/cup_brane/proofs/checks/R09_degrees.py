"""
R09 referee: independent numerical checks of 09 Prop. 2.2 (degree identity behind lambda e_X = kappa mu e_Y)
and of 09 Thm. 7.1(c) (the composite of a leftward and a rightward move of p is one linear bigon) on
tree-formula envelopes, with klrw's own grading.  Envelopes are built with 12_lib (allowed); everything
else here is my own.

    python3 R09_degrees.py A 3 2  D 6 1  E 6 1 ...        (triples type rank node)

For every adjacent step (J, p) (J an ideal, p minimal in P - J):
  rhoX = the dot-free diagram of the identity bijection  S_{J'}(empty) -> S_J(empty)     (p: A -> BR)
  rhoY = the same                                         S_{J'}({p})   -> S_J({p})       (p: BL -> C)
  mX   = the component {p} -> empty of d_{J'} (the elementary move of p, leftwards through X)
  mY   = the component {p} -> empty of d_J   (leftwards through Y)
  e_X, e_Y as in 09 section 2 (klrw parameter elements).
Prop. 2.2 needs:  deg rhoX + deg mX - deg e_X  ==  deg rhoY + deg mY - deg e_Y  (and == deg of a dot on c(p)).
Also checked: the same identity with the vertex degrees at a random vertex U (deg lambda is vertex independent).
Thm 7.1(c) (only when c(p) occurs once): mX * rhoX == P_X * e  and  rhoY * mY == P_Y * e.
"""
import sys
import os
import random
import importlib
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
L = importlib.import_module("12_lib")


def log(*a):
    print(*a, flush=True)


class VDeg:
    """vertex degrees of an envelope, deg(empty) = 0, deg(U) = deg(U - q) - deg(d(U -> U - q)), q = any slot of U
    (checked for consistency over two different q when possible)"""

    def __init__(self, env):
        self.env = env
        self.c = {frozenset(): env.ctx.KLRW.grading_group.zero()}

    def __call__(self, U):
        U = frozenset(U)
        if U not in self.c:
            vals = set()
            for q in sorted(U, key=lambda z: self.env.slot_of[z])[-2:]:
                x = self.env.d(U).get(U - {q})
                if x is None:
                    continue
                vals.add(self(U - {q}) - x.degree(check_if_homogeneous=True))
            assert len(vals) == 1, ("inconsistent vertex degree", U, vals)
            self.c[U] = vals.pop()
        return self.c[U]


def param_elem(ctx, name, state):
    return ctx.KLRW.term(ctx.Braid._element_constructor_(state, ()), ctx.D(name))


def run_case(t, rank, node, rng, nrand=3):
    P = L.Poset.minuscule(t, rank, node)
    ctx = L.Ctx(P)
    G0 = ctx.KLRW.grading_group
    log("case %s%d omega_%d: %d elements, kL %d kR %d: %s" % (t, rank, node, len(P.elems), P.kL, P.kR,
        " ".join("%s:%d" % (q, P.colour[q]) for q in P.elems)))
    steps = P.adjacent_steps()
    nok = nbig = nbig_ok = 0
    for (J, p) in steps:
        st = L.StepData(ctx, J, p)
        S, T = st.S, st.T
        c = P.colour[p]
        E = frozenset()
        Pp = frozenset([p])
        rhoX = L.element(S, E, T, E, 1)
        rhoY = L.element(S, Pp, T, Pp, 1)
        mX = S.d(Pp)[E]
        mY = T.d(Pp)[E]
        # e_X, e_Y
        eX, eY = ctx.D.one(), ctx.D.one()
        NX = sum(1 for z in st.J if P.colour[z] == c)
        NY = sum(1 for z in st.Kp if P.colour[z] == c)
        NEG = os.environ.get("R09_NEG") == "1"      # negative control: drop the factor r_c^{2N}
        eX *= ctx.D("r_%d" % c) ** (0 if NEG else 2 * NX)
        eY *= ctx.D("r_%d" % c) ** (0 if NEG else 2 * NY)
        for z in st.J:
            if P.adj(z, p):
                eX *= ctx.D("t_%d_%d" % (c, P.colour[z]))
        for z in st.Kp:
            if P.adj(z, p):
                eY *= ctx.D("t_%d_%d" % (c, P.colour[z]))
        if c == P.kL:
            eX *= ctx.D("u_%d" % c)
        if c == P.kR:
            eY *= ctx.D("u_%d" % c)
        stt = S.state(E)
        dX = rhoX.degree(check_if_homogeneous=True) + mX.degree(check_if_homogeneous=True) - param_elem(ctx, str(eX), stt).degree(check_if_homogeneous=True)
        dY = rhoY.degree(check_if_homogeneous=True) + mY.degree(check_if_homogeneous=True) - param_elem(ctx, str(eY), stt).degree(check_if_homogeneous=True)
        # degree of a dot on the strand of p (at the state of S({p}))
        dot = L.dot(S, Pp, p)
        ddot = ctx.KLRW.term(ctx.Braid._element_constructor_(S.state(Pp), ()), dot).degree(check_if_homogeneous=True)
        ok = (dX == dY == ddot)
        # vertex independence of deg(lambda): deg rhoX(U) - (Delta_T(U) - Delta_S(U)) constant over U not containing p
        vS, vT = VDeg(S), VDeg(T)
        others = [q for q in P.elems if q != p]
        offs = set()
        for _ in range(nrand):
            U = frozenset(q for q in others if rng.random() < 0.5)
            x = L.element(S, U, T, U, 1)
            offs.add(x.degree(check_if_homogeneous=True) - (vT(U) - vS(U)))
            U2 = U | {p}
            y = L.element(S, U2, T, U2, 1)
            offs.add(("Y", y.degree(check_if_homogeneous=True) - (vT(U2) - vS(U2))))
        offX = set(o for o in offs if not isinstance(o, tuple))
        offY = set(o[1] for o in offs if isinstance(o, tuple))
        vind = (len(offX) == 1 and len(offY) == 1)
        nok += ok and vind
        msg = "  J=%-28s p=%-4s c=%d N_X=%d N_Y=%d  degree identity %s  vertex-independent %s" % (
            ",".join(sorted(J, key=lambda q: int(q[1:]))) or "-", p, c, NX, NY, ok, vind)
        # Thm 7.1(c) when c occurs once
        if sum(1 for q in P.elems if P.colour[q] == c) == 1:
            nbig += 1
            prodX = mX * rhoX
            prodY = rhoY * mY
            ys = [z for z in st.J if P.adj(z, p)]
            yps = [z for z in st.Kp if P.adj(z, p)]
            xp = L.dot(S, Pp, p)
            if ys:
                assert len(ys) == 1
                y = ys[0]
                PX = ctx.D("t_%d_%d" % (c, P.colour[y])) * xp + ctx.D("t_%d_%d" % (P.colour[y], c)) * L.dot(S, Pp, y)
            else:
                assert c == P.kL
                PX = ctx.D("u_%d" % c) * xp
            if yps:
                assert len(yps) == 1
                y = yps[0]
                PY = ctx.D("t_%d_%d" % (c, P.colour[y])) * xp + ctx.D("t_%d_%d" % (P.colour[y], c)) * L.dot(S, Pp, y)
            else:
                assert c == P.kR
                PY = ctx.D("u_%d" % c) * xp
            e = ctx.Braid._element_constructor_(S.state(Pp), ())
            okc = (prodX == ctx.KLRW.term(e, PX)) and (prodY == ctx.KLRW.term(e, PY))
            nbig_ok += okc
            msg += "  | 7.1(c) bigons %s" % okc
        log(msg)
    log("SUMMARY %s%d w%d: Prop 2.2 degree identity + vertex independence %d/%d steps; Thm 7.1(c) %d/%d unique-colour steps"
        % (t, rank, node, nok, len(steps), nbig_ok, nbig))


if __name__ == "__main__":
    args = sys.argv[1:]
    rng = random.Random(1)
    for i in range(0, len(args), 3):
        t0 = time.time()
        run_case(args[i], int(args[i + 1]), int(args[i + 2]), rng)
        log("  [%.1fs]" % (time.time() - t0))
