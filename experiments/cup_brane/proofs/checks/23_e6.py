"""
23, round 7 -- the Cayley plane X = E_6/P_1 (N = 16, 27 fixed points) and the zero fibre Lambda of the Coulomb-branch
(BFN) Cartan subalgebra on T^*X, by analogy with types A and D (23 section 2):

    Lambda = {(V, x) in T^*X : Delta_{omega_i}(exp(z x)) = 1 identically in z, i = 1..6},

x in g the moment-map image of the cotangent vector (x in the nilradical of the stabiliser of V; x^3 = 0 on V(omega_1)),
Delta_{omega_i}(g) = <v*_{omega_i}, g v_{omega_i}> the principal (highest-weight) matrix coefficients for the fixed Borel.
This is the *definition* of Lambda used here (the identification of the slice \\bar W^{omega_1+omega_6}_0 with the orbit
closure of type 2A_1 through exp is the expected picture, not checked).  Computation in V(omega_1) (27-dim):
  * Delta_1 = g[top, top]; Delta_3, Delta_4 = the principal 2x2, 3x3 minors on the top weights omega_1 > omega_1 - a_1 >
    omega_1 - a_1 - a_3 (V(omega_3) = Lambda^2 V(omega_1), V(omega_4) = Lambda^3 V(omega_1), highest weight vectors = wedges
    of the top weight vectors);
  * Delta_6, Delta_5: V(omega_6) = V(omega_1)^*, g acts by (g^{-1})^T: the 1x1, 2x2 principal minors of exp(-z x) on the
    bottom weights;
  * Delta_2 (adjoint): <e_{-theta}, Ad(g) e_theta> / <e_{-theta}, e_theta> with the trace form of V(omega_1).
The representation: weight basis v_mu, Chevalley generators E_i v_mu = v_{mu + a_i} if <mu, a_i^vee> = -1, F_i v_mu =
v_{mu - a_i} if <mu, a_i^vee> = 1 (0/1 matrices; for a minuscule module these satisfy the Serre relations -- all
alpha_i-strings have length <= 1 -- and [E_i, F_j] = delta_ij H_i; checked below); root vectors by brackets.
Chart at the fixed point mu: V = exp(sum_{g in T_mu} a_g E_g) v_mu, T_mu = {roots g : <mu, g^vee> = -1} (16, commuting);
cotangent vector x = Ad(exp(sum a_g E_g)) (sum_{g in T_mu} b_g E_{-g}).  Coordinate a_g has weight g.
Cocharacter: lambda antidominant (<lambda, a_i> < 0), so the highest weight omega_1 is the 0-dimensional repelling cell;
a_g is repelling iff <lambda, g> < 0.

    sage -python 23_e6.py --check        (representation checks, fixed-point fibres in Lambda, cell dimensions)
"""
import sys
import os
import itertools
import importlib.util
from sage.all import QQ, GF, PolynomialRing, matrix, identity_matrix

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("cnt", os.path.join(HERE, "23_count.py"))
CNT = importlib.util.module_from_spec(spec)
spec.loader.exec_module(CNT)

CART = CNT.cartan("E", 6)
NN = 6
# antidominant generic cocharacter in simple-root pairing: <lambda, a_i> = -LAMS[i]
LAMS = [7 ** (i + 1) for i in range(6)]


def weights():
    """the 27 weights as b = omega_1 - mu in simple-root coordinates, ordered by height, then lexicographically"""
    W = CNT.weights_minuscule(CART, 0)
    return sorted(W, key=lambda b: (sum(b), b))


def pairing(b, i):
    """<mu, a_i^vee> for mu = omega_1 - b"""
    return (1 if i == 0 else 0) - sum(b[j] * CART[j][i] for j in range(NN))


def lam_root(r):
    """<lambda, r> for a root r in simple-root coordinates"""
    return -sum(LAMS[i] * r[i] for i in range(NN))


_REP = {}
PERMINOR = []      # z-degrees of the non-zero coefficients of Delta_i - 1, in the order 1, 3, 4, 6, 5, 2


def rep():
    if _REP:
        return _REP
    W = weights()
    idx = {b: k for k, b in enumerate(W)}
    n = len(W)
    E = []
    F = []
    for i in range(NN):
        Ei = matrix(QQ, n, n)
        Fi = matrix(QQ, n, n)
        for b in W:
            p = pairing(b, i)
            if p == -1:
                nb = tuple(b[j] - (1 if j == i else 0) for j in range(NN))      # mu + a_i
                Ei[idx[nb], idx[b]] = 1
            if p == 1:
                nb = tuple(b[j] + (1 if j == i else 0) for j in range(NN))
                Fi[idx[nb], idx[b]] = 1
        E.append(Ei)
        F.append(Fi)
    # root vectors: positive roots by brackets with simple ones
    R = CNT.positive_roots(CART)
    Rset = set(R)
    Epos = {}
    Eneg = {}
    for i in range(NN):
        r = tuple(1 if j == i else 0 for j in range(NN))
        Epos[r] = E[i]
        Eneg[r] = F[i]
    for r in sorted(R, key=sum):
        if r in Epos:
            continue
        for i in range(NN):
            r0 = tuple(r[j] - (1 if j == i else 0) for j in range(NN))
            if r0 in Epos:
                Epos[r] = E[i] * Epos[r0] - Epos[r0] * E[i]
                Eneg[r] = F[i] * Eneg[r0] - Eneg[r0] * F[i]
                break
        assert r in Epos
    _REP.update(dict(W=W, idx=idx, E=E, F=F, Epos=Epos, Eneg=Eneg, roots=R))
    return _REP


def root_vec(r):
    """E_r for a root r (tuple, positive or negative)"""
    rp = rep()
    if all(x >= 0 for x in r):
        return rp["Epos"][tuple(r)]
    return rp["Eneg"][tuple(-x for x in r)]


def tangent_roots(b):
    """T_mu = roots g with <mu, g^vee> = -1 (simply laced: <mu, g> via the Cartan matrix)"""
    rp = rep()
    out = []
    for r in rp["roots"]:
        for sgn in (1, -1):
            g = tuple(sgn * x for x in r)
            val = sum(g[i] * pairing(b, i) for i in range(NN))
            if val == -1:
                out.append(g)
    return out


def pairing_scale(name):
    """the trace form <E_{-g}, E_g> in V(omega_1) for the chart coordinate a_g (name 'a' + '_'.join(g)): the cotangent
    coordinate b_g pairs with da_g through this constant"""
    g = tuple(int(x.replace("m", "-")) for x in name[1:].split("_"))
    return (root_vec(tuple(-x for x in g)) * root_vec(g)).trace()


def cell_contents():
    return [("%d" % k, b) for k, b in enumerate(weights())]


def chart(k, K0):
    """chart at the fixed point number k; returns ring, base, fibre, equations, base weights (root coordinates of the
    characters), attracting base coordinates, 'minors' = the other weight coordinates of the point (Pluecker-type)"""
    rp = rep()
    W = rp["W"]
    b0 = W[k]
    T = tangent_roots(b0)
    assert len(T) == 16
    T.sort(key=lambda g: (lam_root(g), g))
    nm = lambda g: "_".join(str(x).replace("-", "m") for x in g)
    names = ["a" + nm(g) for g in T] + ["b" + nm(g) for g in T] + ["z"]
    R = PolynomialRing(K0, names, order="degrevlex")
    a = R.gens()[:16]
    bb = R.gens()[16:32]
    z = R.gens()[32]
    n = len(W)
    Msum = sum((a[q] * root_vec(g).change_ring(R) for q, g in enumerate(T)), matrix(R, n, n))
    ga = identity_matrix(R, n) + Msum + Msum * Msum / 2       # Msum^3 = 0 (three levels)
    assert (Msum * Msum * Msum).is_zero()
    gainv = identity_matrix(R, n) - Msum + Msum * Msum / 2
    Xb = sum((bb[q] * root_vec(tuple(-x for x in g)).change_ring(R) for q, g in enumerate(T)), matrix(R, n, n))
    X = ga * Xb * gainv
    g1 = identity_matrix(R, n) + z * X + z ** 2 * X * X / 2
    g1inv = identity_matrix(R, n) - z * X + z ** 2 * X * X / 2
    top = [0, 1, 2]
    bot = [n - 1, n - 2]
    D = []
    D.append(g1[0, 0])
    D.append(g1.matrix_from_rows_and_columns(top[:2], top[:2]).det())
    D.append(g1.matrix_from_rows_and_columns(top, top).det())
    D.append(g1inv[n - 1, n - 1])
    D.append(g1inv.matrix_from_rows_and_columns(bot, bot).det())
    th = max(rp["roots"], key=sum)
    Et = root_vec(th).change_ring(R)
    Emt = root_vec(tuple(-x for x in th)).change_ring(R)
    nrm = (Emt * Et).trace()
    D.append((Emt * g1 * Et * g1inv).trace() / nrm)
    eqs = []
    nv = R.ngens()
    PERMINOR.clear()
    for dm in D:
        dm = dm - 1
        byz = {}
        for mon, cf in dm.dict().items():
            ml = list(mon)
            e = ml[nv - 1]
            byz.setdefault(e, R(0))
            byz[e] += cf * R.monomial(*(ml[:nv - 1] + [0]))
        eqs += [f for f in byz.values() if f != 0]
        PERMINOR.append(sorted(e for e, f in byz.items() if f != 0))
    Rs = PolynomialRing(K0, names[:-1], order="degrevlex")
    phi = R.hom(list(Rs.gens()) + [0], Rs)
    eqs = [phi(f) for f in eqs]
    eqs = [f for f in eqs if f != 0]
    base = list(Rs.gens()[:16])
    fib = list(Rs.gens()[16:32])
    Wts = [list(g) for g in T]
    att = [base[q] for q, g in enumerate(T) if lam_root(g) > 0]
    # weight coordinates of V = ga v_mu: entries of column k of ga (Pluecker-type coordinates of the point)
    col = [phi(ga[r, k].subs({z: 0}) if False else R(ga[r, k])) for r in range(n)]
    minors = [c for c in col if c != 0 and c.degree() >= 2]
    return Rs, base, fib, eqs, Wts, att, minors


def check():
    rp = rep()
    E, F = rp["E"], rp["F"]
    n = 27
    ok = True
    for i in range(NN):
        for j in range(NN):
            c = E[i] * F[j] - F[j] * E[i]
            if i != j:
                ok &= c.is_zero()
            else:
                ok &= c.is_diagonal()
        for j in range(NN):
            if i != j and CART[i][j] == -1:
                ok &= (E[i] * E[i] * E[j] - 2 * E[i] * E[j] * E[i] + E[j] * E[i] * E[i]).is_zero()
                ok &= (F[i] * F[i] * F[j] - 2 * F[i] * F[j] * F[i] + F[j] * F[i] * F[i]).is_zero()
            if i != j and CART[i][j] == 0:
                ok &= (E[i] * E[j] - E[j] * E[i]).is_zero()
    print("27-dim representation: Chevalley/Serre relations %s; %d positive roots" % (ok, len(rp["roots"])))
    W = rp["W"]
    dims = []
    for k in range(27):
        T = tangent_roots(W[k])
        rep_ = sum(1 for g in T if lam_root(g) < 0)
        dims.append(rep_)
    print("cell dimensions (number of repelling tangent roots) by weight index: %s" % dims)
    print("heights of omega_1 - mu: %s" % [sum(b) for b in W])
    assert dims == [sum(b) for b in W], "cell dimension != height"


if __name__ == "__main__":
    if "--check" in sys.argv:
        check()
        if "--chart" in sys.argv:
            k = int(sys.argv[sys.argv.index("--chart") + 1])
            import time
            t0 = time.time()
            Rs, base, fib, eqs, Wts, att, minors = chart(k, GF(32003))
            print("chart %d: %d equations, degrees %s, %d attracting, %d other coordinates [%.0fs]" % (
                k, len(eqs), sorted(e.degree() for e in eqs), len(att), len(minors), time.time() - t0))
            # all cotangent fibres at the point: a = 0 -> equations vanish
            zero = {v: 0 for v in base}
            print("fibre at the fixed point inside Lambda: %s" % all(e.subs(zero) == 0 for e in eqs))
            print("z-degrees of the non-zero coefficients of Delta_i - 1 (i = 1, 3, 4, 6, 5, 2): %s (v = 2, 3, 4, 2, 3, 2)" % PERMINOR)
