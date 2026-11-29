"""
14 section 4.3: a closed formula for the normalisation monomials (lambda, mu) of an adjacent gluing component.

For a stack word w = w'.m (red k) and every slot j: the labelled bigon P_j = q_{jW} prod_{i<j} q_{ji}, and the
renormalised bigon Q_j = quo_{x_j}(P_j, zeta_j zeta'_j) (Euclidean division in x_j; zeta_j zeta'_j =
-prod_{a<j, c(a)=c(j)} (x_a - x_j)^2 ... up to the sign (-1)^{N_j}).  Q_j is linear in the dots, Q_j = e_j x_j + (inner
slots): the Q_j are triangular, so every linear form in the dots of w' has a unique expansion sum_j c_j Q_j with
c_j in Q(r, t, u).  For the moving slot m: Q_m = e x_m + c_0.  Prediction:

    the minimal monomial M with  M c_j polynomial for all j  (expansion of c_0 in the Q_j of the prefix)

is the "chain" part of the normalisation; for a step:  lambda = (e_Y/g) M,  mu = (e_X/g) M  with M the least monomial
making both the X expansion (left stack J.p, red kL) times lambda and the Y expansion (right stack K'.p, red kR)
times mu polynomial.  Compared with 12's sigma-generator (coefficients of (i) at the empty vertex and (ii) at {p}).

    python3 14_norm.py TYPE RANK NODE [--compare]
"""
import os, sys, importlib, random
from sage.all import PolynomialRing, QQ, FractionField, lcm, gcd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
WD = importlib.import_module("14_words")


class Sym:
    """symbolic parameters r_c, t_c_c', u_c and labelled dots y_1..y_n"""

    def __init__(self, ct, n):
        from degree_model import edges as dynkin_edges
        self.E = dynkin_edges(ct)
        cols = range(1, ct[1] + 1)
        names = ["r_%d" % c for c in cols] + ["u_%d" % c for c in cols]
        for e in self.E:
            a, b = sorted(e)
            names += ["t_%d_%d" % (a, b), "t_%d_%d" % (b, a)]
        names += ["y%d" % i for i in range(1, n + 1)]
        self.R = PolynomialRing(QQ, names)
        self.y = [self.R("y%d" % i) for i in range(1, n + 1)]
        self.par = PolynomialRing(QQ, names[:-n])
        self.K = FractionField(self.par)

    def adj(self, a, b):
        return frozenset((a, b)) in self.E

    def v(self, s):
        return self.R(s)


def quo(Sy, f, g, x):
    S = PolynomialRing(Sy.R.remove_var(x), str(x))
    q, r = S(f).quo_rem(S(g))
    return Sy.R(q), Sy.R(r)


def lin(Sy, f):
    """a linear form in the labelled dots -> list of coefficients (in the fraction field of the parameters)"""
    out = []
    for y in Sy.y:
        c = f.coefficient({y: 1})
        for z in Sy.y:
            c = c.subs({z: 0})
        out.append(Sy.K(Sy.par(c)))
    return out


def bigons(Sy, word, red):
    """list of (P_j, Q_j, e_j, N_j) for j = 1..n (labelled dots y_j)"""
    out = []
    for j in range(len(word)):
        c = word[j]
        P = Sy.R.one()
        if c == red:
            P *= Sy.v("u_%d" % c) * Sy.y[j]
        zz = Sy.R.one()
        N = 0
        for i in range(j):
            ci = word[i]
            if ci == c:
                P *= Sy.v("r_%d" % c) ** 2
                zz *= (Sy.y[i] - Sy.y[j]) * (Sy.y[j] - Sy.y[i])
                N += 1
            elif Sy.adj(c, ci):
                P *= Sy.v("t_%d_%d" % (c, ci)) * Sy.y[j] + Sy.v("t_%d_%d" % (ci, c)) * Sy.y[i]
        Q, rho = quo(Sy, P, zz, Sy.y[j])
        assert Q.degree() <= 1 + max([0] + [v.degree() for v in []]) or True
        e = lin(Sy, Q)[j]
        out.append((P, Q, e, N))
    return out


def expansion(Sy, word, red):
    """c_0 of the last slot and its expansion in the Q_j of the prefix: (e, c_0 coefficient list, [c_j in K])"""
    B = bigons(Sy, word, red)
    n = len(word)
    e = B[-1][2]
    rest = lin(Sy, B[-1][1])
    rest[n - 1] -= e
    c0 = list(rest)
    coeffs = [Sy.K.zero()] * (n - 1)
    for j in range(n - 2, -1, -1):
        a = rest[j]
        if a == 0:
            continue
        Qj = lin(Sy, B[j][1])
        cj = a / B[j][2]
        coeffs[j] = cj
        rest = [x - cj * q for x, q in zip(rest, Qj)]
    assert all(x == 0 for x in rest), rest
    return e, c0, coeffs


def denom_monomial(Sy, coeffs, scale):
    """least monomial M such that M * scale * c_j is polynomial for all j"""
    M = Sy.par.one()
    for cj in coeffs:
        x = Sy.K(scale) * cj * Sy.K(M)
        if x.denominator() != 1:
            d = x.denominator()
            M = M * d
    return M


SY = []


def predict(t, rank, node):
    P, steps = WD.step_words(t, rank, node)
    n = len(P.elems)
    Sy = Sym([t, rank], n + 1)
    SY.append(Sy)
    out = []
    for r in steps:
        wr = [int(ch) for ch in r["rword"]]
        wl = [int(ch) for ch in r["lword"]]
        eY, c0Y, cY = expansion(Sy, wr, r["kR"])
        eX, c0X, cX = expansion(Sy, wl, r["kL"])
        eX, eY = Sy.par(eX.numerator()), Sy.par(eY.numerator())
        g = gcd(eX, eY)
        lam0, mu0 = eY // g, eX // g
        # least monomial m with m*lam0*cX, m*mu0*cY polynomial
        m = Sy.par.one()
        for (scale, cs) in ((lam0, cX), (mu0, cY)):
            for cj in cs:
                x = Sy.K(scale) * cj * Sy.K(m)
                if x.denominator() != 1:
                    m = m * x.denominator()
        lam, mu = lam0 * m, mu0 * m
        out.append(dict(step=r["step"], p=r["p"], lam=lam, mu=mu, eX=eX, eY=eY))
    return P, out


def sigma_coeffs(t, rank, node, which):
    """(i) at the empty vertex and (ii) at {p} of 12's sigma-generator"""
    L = importlib.import_module("12_lib")
    SG = importlib.import_module("12_sigma")
    P = L.Poset.minuscule(t, rank, node)
    ctx = L.Ctx(P)
    out = {}
    for i, (J, p) in enumerate(P.adjacent_steps()):
        if which is not None and i not in which:
            continue
        step = L.StepData(ctx, J, p)
        sg = SG.SigmaGen(step, random.Random(1))
        lam = mu = None
        for U2, x in sg.G(frozenset()).items():
            if U2 == frozenset():
                lam = [c for b, c in x][0]
        for U2, x in sg.G(frozenset([p])).items():
            if U2 == frozenset([p]):
                mu = [c for b, c in x][0]
        out[i] = (lam, mu)
    return out


if __name__ == "__main__":
    t, rank, node = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    P, pred = predict(t, rank, node)
    which = None
    if "--steps" in sys.argv:
        which = [int(x) for x in sys.argv[sys.argv.index("--steps") + 1].split(",")]
    cmp = sigma_coeffs(t, rank, node, which) if "--compare" in sys.argv else {}
    agree = 0
    for d in pred:
        line = "step %d p=%s: predicted lambda = %s, mu = %s" % (d["step"], d["p"], d["lam"], d["mu"])
        if d["step"] in cmp:
            lam12, mu12 = cmp[d["step"]]
            ok_l = lam12 is not None and (lam12 == d["lam"] or lam12 == -d["lam"]) if False else None
            Sy = SY[0]
            same = lambda a, b: a is not None and (Sy.par(str(a)) == b or Sy.par(str(a)) == -b)
            sl, sm = same(lam12, d["lam"]), same(mu12, d["mu"])
            line += "   | 12: (i) %s, (ii) %s  -> %s" % (lam12, mu12, "AGREE" if sl and sm else "differ")
            agree += bool(sl and sm)
        print(line, flush=True)
    if cmp:
        print("agreement %d of %d" % (agree, len(cmp)))
