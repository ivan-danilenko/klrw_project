"""
R19 -- own symbolic proof model of 19 Thm 19.1 (b)-(d) in the labelled bracket calculus (no KLRW algebra; plain python3 +
sympy).  A generic F1 configuration with (H): slots (in this order)
    [y0 or nothing], a, z, j1, z', j2, j3, n,
l0 = y0 (c != k) or W (c = k); j1 (between z and z') has colour adjacent to c(z); j2 (> z') adjacent to c(z');
j3 (> z') adjacent to c(z); all other pairs q = 1.  Generic symbols for every bigon (t_{..}, lam, pi, ...).
Every map is a dict  I -> {(J, tau): coefficient}, tau in {1, x = (a n)}, coefficients in Q(symbols) written in the labels
of the source;  products by 06 (6.1) / 19 Lemma 2.1(a) computed from POSITIONS (own code), coefficients pulled back by tau.
R, X^psi and the basis braids of Rule D / Rule X enter through the dictionary (19 Lemma 2.5, which I checked by hand).
Q is computed from P by Euclidean division (sympy), e = its x_n-coefficient, h(I) = r eps_a [x]_{I -> I-n+a}.
Output: (Div)_Y, (Div)_X, Z = e h at every source; the "cells" (equation, state AZZ', relative target, bijection) with
the names of their non-spectator contributions; controls (each term's sign flipped).
    python3 R19_model.py [W|y0]
"""
import sys, itertools
from collections import defaultdict
import sympy as sp

MODE = sys.argv[1] if len(sys.argv) > 1 else "W"
names = (["y0"] if MODE == "y0" else []) + ["a", "z", "j1", "zp", "j2", "j3", "n"]
slot = {nm: i + 1 for i, nm in enumerate(names)}
lab_of = {v: k for k, v in slot.items()}
m = len(names)
a, z, zp, n = slot["a"], slot["z"], slot["zp"], slot["n"]
LABELS = list(range(1, m + 1)) + ["W"]
X = {l: sp.Symbol("x_" + lab_of[l]) for l in range(1, m + 1)}
r, lam, pi_, t, tp, s, sp_, rho1, rho2, rho3 = sp.symbols("r lam pi t tp s sp rho1 rho2 rho3")
u1, u2, u3 = sp.symbols("u1 u2 u3")


def q(l1, l2):
    """bigon of two labels (generic; dots are the labelled variables x_l)."""
    S = {l1, l2}
    if S == {a, n}:
        return r ** 2
    if MODE == "W":
        if "W" in S and (a in S or n in S):
            o = a if a in S else n
            return lam * X[o]
    else:
        y0 = slot["y0"]
        if y0 in S and (a in S or n in S):
            o = a if a in S else n
            return lam * X[o] + pi_ * X[y0]
    if z in S and (a in S or n in S):
        o = a if a in S else n
        return t * X[o] + s * X[z]
    if zp in S and (a in S or n in S):
        o = a if a in S else n
        return tp * X[o] + sp_ * X[zp]
    j1, j2, j3 = slot["j1"], slot["j2"], slot["j3"]
    if S == {j1, z}:
        return rho1 * X[j1] + u1 * X[z]
    if S == {j2, zp}:
        return rho2 * X[j2] + u2 * X[zp]
    if S == {j3, z}:
        return rho3 * X[j3] + u3 * X[z]
    return sp.Integer(1)


def pos(I, l):
    if l == "W":
        return 0
    return l if l in I else -l


def tau_of(tau, l):
    if tau == "x" and l in (a, n):
        return n if l == a else a
    return l


def comp_tau(t1, t2):
    return "x" if (t1 == "x") != (t2 == "x") else "1"


SW = {X[a]: X[n], X[n]: X[a]}


def pull(f, tau):
    return f.xreplace(SW) if tau == "x" else f


def weight(I, J, K, t1, t2):
    w = sp.Integer(1)
    for l1, l2 in itertools.combinations(LABELS, 2):
        p0 = (pos(I, l1), pos(I, l2))
        p1 = (pos(J, tau_of(t1, l1)), pos(J, tau_of(t1, l2)))
        p2 = (pos(K, tau_of(t2, tau_of(t1, l1))), pos(K, tau_of(t2, tau_of(t1, l2))))
        o0, o1, o2 = (p0[0] < p0[1]), (p1[0] < p1[1]), (p2[0] < p2[1])
        if o0 == o2 and o0 != o1:
            w *= q(l1, l2)
    return w


def eps(I, sl):
    return -1 if sum(1 for i in I if i > sl) % 2 else 1


zeta = X[a] - X[n]
zetap = -zeta


def verts():
    for k in range(m + 1):
        for c in itertools.combinations(range(1, m + 1), k):
            yield frozenset(c)


V = list(verts())
CL = [I for I in V if n not in I]
CR = [I for I in V if n in I]


class Map(dict):
    pass


def term(out, J, tau, coeff, name):
    out.append(((frozenset(J), tau), coeff, name))


# ---------------------------------------------------------------- the maps (19 Sec 2, bracket form)
def dmap(I):
    out = []
    for j in sorted(I):
        if j == n:
            continue
        term(out, I - {j}, "1", sp.Integer(eps(I, j)), "L" + lab_of[j])
    return out


def Fmap(I):
    out = []
    term(out, I - {n}, "1", 1 / zeta, "Xpsi")
    term(out, I - {n}, "x", r / zeta, "Xpsi")
    if a not in I:
        for j, tj in ((z, t), (zp, tp)):
            if j in I:
                term(out, (I - {j, n}) | {a}, "x", -r * tj * eps(I, a) * eps(I, j), "cT" + lab_of[j])
    return out


def Rmap(I, R1=True):
    out = []
    term(out, I | {n}, "1", 1 / zetap, "Rpsi")
    term(out, I | {n}, "x", r / zetap, "Rpsi")
    if R1 and a in I and z not in I:
        term(out, (I - {a}) | {z, n}, "x", -r * lam * eps(I, a) * eps(I, z), "R1")
    return out


def pa_(xx):
    return lam * xx + (pi_ * X[slot["y0"]] if MODE == "y0" else 0)


qn, qa = t * X[n] + s * X[z], t * X[a] + s * X[z]
qpn, qpa = tp * X[n] + sp_ * X[zp], tp * X[a] + sp_ * X[zp]
P = r ** 2 * pa_(X[n]) * qn * qpn
Pp = sp.Poly(sp.expand(P), X[n])
quo, rem = sp.div(Pp, sp.Poly((X[n] - X[a]) ** 2, X[n]))
Q = sp.expand(-quo.as_expr())
e = sp.expand(sp.Poly(Q, X[n]).coeff_monomial(X[n]))
assert sp.Poly(Q, X[n]).degree() == 1
assert sp.expand(P - (-(X[n] - X[a]) ** 2 * Q + rem.as_expr())) == 0
e_lam, e_t = sp.cancel(e / lam), sp.cancel(e / t)


def ruleD(I, flip=()):
    A, Z, Zp = a in I, z in I, zp in I
    f = lambda nm: -1 if nm in flip else 1
    out = []
    if not A:
        term(out, I | {a}, "1", f("D1") * e_lam * eps(I, a), "D1")
    if not Z and not Zp:
        term(out, I | {z}, "1", f("D2") * e_t * eps(I, z), "D2")
    if not A and not Z:
        c3 = f("D3") * r * lam * (qpa if Zp else 1) * eps(I, z) / zetap
        term(out, I | {z}, "x", c3, "D3")
        term(out, I | {z}, "1", c3 * r * (qpn if not Zp else 1), "D3")
    if not A and (Z or Zp):
        q4 = (tp * qn + t * qpa) if (Z and Zp) else (t if Z else tp)
        c4 = f("D4") * r * q4 * eps(I, a) / zetap
        term(out, I | {a}, "x", c4, "D4")
        term(out, I | {a}, "1", c4 * r * (qn if not Z else 1) * (qpn if not Zp else 1), "D4")
    return out


def ruleX(I, flip=()):
    A, Z, Zp = a in I, z in I, zp in I
    f = lambda nm: -1 if nm in flip else 1
    out = []
    if not A and Z == Zp:
        term(out, I | {a}, "1", f("X1") * e_lam * eps(I, a), "X1")
    if not Z and A != Zp:
        term(out, I | {z}, "1", f("X2") * e_t * eps(I, z), "X2")
    if not A and not (Z and Zp):
        q3 = (tp * qn + t * qpa) if (not Z and not Zp) else (t if not Z else tp)
        c3 = f("X3") * (-r) * q3 * eps(I, a) / zeta
        term(out, I | {a}, "x", c3, "X3")
        term(out, I | {a}, "1", c3 * r * (qa if Z else 1) * (qpa if Zp else 1), "X3")
    if A and not Z:
        c4 = f("X4") * (-r) * lam * (qpn if not Zp else 1) * eps(I, z) / zeta
        term(out, I | {z}, "x", c4, "X4")
        term(out, I | {z}, "1", c4 * r * (qpa if Zp else 1), "X4")
    return out


def compose_terms(I, first, second_fn):
    """first: list of ((J,t1), f, name1) at I; second_fn(J) -> list at J.  Returns list of ((K, t), coeff, (name1,name2))."""
    out = []
    for (J, t1), f, n1 in first:
        for (K, t2), g, n2 in second_fn(J):
            w = weight(I, J, K, t1, t2)
            out.append(((K, comp_tau(t1, t2)), f * pull(g, t1) * w, (n1, n2)))
    return out


def rel(I, K):
    add_ = sorted(K - I); rem_ = sorted(I - K)
    s_ = "I" + "".join("+" + lab_of[x] for x in add_) + "".join("-" + lab_of[x] for x in rem_)
    return s_


def state(I):
    return "%d%d%d" % (a in I, z in I, zp in I)


ACTIVE = {"La", "Lz", "Lzp"}


def check(eq, flipD=(), flipX=(), R1=True, record=None):
    """returns number of failing sources; if record is a dict, store the cells."""
    nb = 0
    srcs = CL if eq == "Y" else CR
    for I in srcs:
        contribs = []
        if eq == "Y":
            contribs += compose_terms(I, Rmap(I, R1), Fmap)
            contribs += compose_terms(I, dmap(I), lambda J: ruleD(J, flipD))
            contribs += compose_terms(I, ruleD(I, flipD), dmap)
            rhs = {(I, "1"): Q}
        elif eq == "X":
            contribs += compose_terms(I, Fmap(I), lambda J: Rmap(J, R1))
            contribs += compose_terms(I, dmap(I), lambda J: ruleX(J, flipX))
            contribs += compose_terms(I, ruleX(I, flipX), dmap)
            rhs = {(I, "1"): Q}
        else:  # Z = F H^Y + H^X F
            contribs += compose_terms(I, Fmap(I), lambda J: ruleD(J, flipD))
            contribs += compose_terms(I, ruleX(I, flipX), Fmap)
            rhs = {((I - {n}) | {a}, "x"): r * eps(I, a) * e} if a not in I else {}
        tot = defaultdict(lambda: sp.Integer(0))
        cells = defaultdict(list)
        for key, c, nm in contribs:
            tot[key] += c
            if record is not None and not ({nm[0], nm[1]} & {"L" + lab_of[x] for x in range(1, m + 1)} - ACTIVE):
                cells[key].append((nm, c))
        bad = False
        for key in set(tot) | set(rhs):
            if sp.cancel(sp.together(tot[key] - rhs.get(key, 0))) != 0:
                bad = True
        nb += bad
        if record is not None:
            for key, lst in cells.items():
                if any(sp.cancel(c) != 0 for _, c in lst):
                    cell = (eq, state(I), rel(I, key[0]), key[1])
                    nmset = tuple(sorted(set("%s.%s" % nm_ for nm_, c in lst if sp.cancel(c) != 0)))
                    record[cell].add(nmset)
    return nb


if __name__ == "__main__":
    print("model %s: slots %s; Q = %s ; e = %s" % (MODE, names, sp.factor(Q), e))
    rec = defaultdict(set)
    for eq in ("Y", "X", "Z"):
        nb = check(eq, record=rec)
        print("%s: failing sources %d of %d" % ({"Y": "(Div)_Y", "X": "(Div)_X", "Z": "Z = e h"}[eq], nb, len(CL if eq == "Y" else CR)))
    print("cells (equation, state, target, bijection) with non-spectator contributions: %d" % len(rec))
    for cell in sorted(rec):
        print("  %s %s %-12s [%s] : %s" % (cell[0], cell[1], cell[2], cell[3], " | ".join(", ".join(x) for x in sorted(rec[cell]))))
    print("controls:")
    for nm in ("D1", "D2", "D3", "D4"):
        print("  %s flipped: (Div)_Y fails %d, Z fails %d" % (nm, check("Y", flipD=(nm,)), check("Z", flipD=(nm,))))
    for nm in ("X1", "X2", "X3", "X4"):
        print("  %s flipped: (Div)_X fails %d, Z fails %d" % (nm, check("X", flipX=(nm,)), check("Z", flipX=(nm,))))
    print("  R1 dropped: (Div)_Y fails %d, (Div)_X fails %d" % (check("Y", R1=False), check("X", R1=False)))
