"""
18 -- independent test of L3 (the dot lemma [d', K] = mu c_0 on C(w')) and of 16 Prop. 1.4's criterion, complete ansatz.

For a stack word w = w'.m:  Q_m = floor(P_m / zeta zeta')_{x_m} = e x_m + c_0 (abstract slot variables X_s);
expansion c_0 = sum_j gamma_j Q_j (Q_j the renormalised bigon of slot j of w', triangular, top-down);
mu = least monomial making all mu*gamma_j polynomial.  Then solve [d', K] = mu c_0 * id on C(w') (tree formula, all
vertices; K ranges over all homogeneous elements of the degree), and the same with mu / v for every variable v | mu
(negative controls: 16 Prop. 1.4 predicts unsolvable).

    sage -python 18_l3check.py TYPE RANK RED WORD
"""
import os, sys, time, importlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L18 = importlib.import_module("18_lib")
L6 = importlib.import_module("06_lib")
log = L18.log


def abstract_ring(O):
    from sage.all import PolynomialRing, QQ
    S = O.S
    D = S.D
    names = ["X%d" % s for s in range(1, O.m + 1)]
    # parameters: reuse the parameter generators of D via a fraction field over them
    params = [g for g in D.gens() if not str(g).startswith("x")]
    Rp = PolynomialRing(QQ, [str(g) for g in params])
    Ra = PolynomialRing(Rp.fraction_field(), names)
    return Ra, Rp


def renorm_bigon(O, Ra, Rp, j):
    """Q_j = floor(P_j / zeta_j zeta'_j) in X_j, abstract variables; returns (Q_j, leading coeff)."""
    S = O.S
    X = Ra.gens()
    cj = S.col(j)
    P = Ra.one()
    pr = lambda g: Ra(Rp(str(g)))
    for y in range(1, j):
        cy = S.col(y)
        if cy == cj:
            P *= pr(S.r(cj)) ** 2
        elif L6.adjacent(S, cj, cy):
            P *= pr(S.t(cj, cy)) * X[j - 1] + pr(S.t(cy, cj)) * X[y - 1]
    if cj == O.red:
        P *= pr(S.u(cj)) * X[j - 1]
    zz = Ra.one()
    for y in range(1, j):
        if S.col(y) == cj:
            zz *= -(X[y - 1] - X[j - 1]) ** 2
    from sage.all import PolynomialRing
    xj = X[j - 1]
    Pu = P.polynomial(xj)
    Zu = zz.polynomial(xj)
    q, r = Pu.quo_rem(Zu)
    return Ra(q)


def expansion(O, Ra, Rp):
    X = Ra.gens()
    m = O.m
    Qm = renorm_bigon(O, Ra, Rp, m)
    e = Qm.coefficient({X[m - 1]: 1}).constant_coefficient() if False else Qm.monomial_coefficient(X[m - 1])
    c0 = Qm - e * X[m - 1]
    rem = c0
    gam = {}
    for j in range(m - 1, 0, -1):
        Qj = renorm_bigon(O, Ra, Rp, j)
        lj = Qj.monomial_coefficient(X[j - 1])
        g = rem.monomial_coefficient(X[j - 1]) / lj
        gam[j] = g
        rem = rem - g * Qj
    assert rem == 0, rem
    return c0, gam


def least_mu(Rp, gam):
    from sage.all import lcm
    dens = [Rp(g.denominator()) for g in gam.values() if g != 0]
    mu = Rp.one()
    for dd in dens:
        mu = lcm(mu, dd)
    return mu


def solve_dot(Op, f_abs, Ra, Rp):
    """[d', K] = f on C(w') (Op = Stack of the prefix word); f abstract linear form in X_1..X_{m'}"""
    S = Op.S
    D = S.D
    X = Ra.gens()
    verts = list(L6.subsets(Op.m))
    rhs = {}
    s = None
    for I in verts:
        lab = S.labels(I)
        val = D.zero()
        for idx in range(Op.m):
            cf = f_abs.monomial_coefficient(X[idx])
            if cf == 0:
                continue
            cf = Rp(cf)
            val += D(str(cf)) * S.dotvar(lab, list(lab).index(idx + 1) + 1)
        el = val * S.eI(I)
        if not el.is_zero():
            rhs[(I, I)] = el
            if s is None:
                s = el.degree(check_if_homogeneous=True)
    sysm = L6.ChainMapSystem(S, S.d, S.d, S.deg, S.deg, hdeg=1, sgn=-1, shift=s, verts=verts)
    b = sysm.rhs_vector(rhs)
    A = sysm.matrix()
    try:
        A.solve_right(b)
        return True, len(sysm.vars)
    except ValueError:
        return False, len(sysm.vars)


def main(ct, red, word):
    t0 = time.time()
    O = L18.Stack(ct, red, word)
    Ra, Rp = abstract_ring(O)
    c0, gam = expansion(O, Ra, Rp)
    mu = least_mu(Rp, gam)
    Op = L18.Stack(ct, red, word[:-1])
    X = Ra.gens()
    f = Ra(mu) * c0
    # restrict to the prefix variables (c0 has none of X_m)
    ok, nv = solve_dot(Op, f, Ra, Rp)
    neg = []
    for v in Rp.gens():
        if mu.degree(v) > 0:
            okv, _ = solve_dot(Op, Ra(Rp(mu / v)) * c0, Ra, Rp)
            neg.append("%s:%s" % (v, okv))
    log("  %s red %d (prefix pairs %s): mu = %s ; [d',K] = mu c0 solvable=%s (unknowns %d) ; mu/v solvable: %s [%.0fs]"
        % ("".join(map(str, word)), red, Op.ppairs, mu, ok, nv, " ".join(neg), time.time() - t0))


if __name__ == "__main__":
    main([sys.argv[1], int(sys.argv[2])], int(sys.argv[3]), [int(ch) for ch in sys.argv[4]])
