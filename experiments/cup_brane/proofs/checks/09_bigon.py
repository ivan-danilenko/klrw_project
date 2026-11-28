"""
09 §5: the renormalised bigon.  For an adjacent step S_K -> S_L (moving element p):

    E_X := F^X . G_AB  : b1 -> b2      (p goes left through X, then right again),
    E_Y := G_BC . F^Y  : b1 -> b2      (p goes right through Y, then left again),

both commuting chain maps (product of two anti-chain maps).  Test, in the complete polynomial
ansatz of their degree, whether

    E_X  ~  alpha * x_p * Id        and      E_Y  ~  beta * x_p * Id        (homotopy d h + h d)

where Id : b1 -> b2 is the identity of the common idempotents and alpha, beta are scalars
(combinations of monomials of the right degree), and compare alpha with lambda*e_X, beta with
mu*e_Y (09 §2).  Also tests whether E_X, E_Y themselves are null-homotopic (they must not be).

    sage -python 09_bigon.py CASE [K L]
"""
import sys, os, importlib, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
L = importlib.import_module("09_lib")
SQ = importlib.import_module("09_square")
DV = importlib.import_module("09_division")
from sage.all import QQ, matrix, vector  # noqa


def commuting_relation(B, target, generators, S, T, dS, dT):
    """solve target = sum a_i gen_i + (dS h + h dT), h: S -> T with hdeg(h) = hdeg(target) + 1
    (target a commuting chain map of hdeg shift -2 relative ... we only need consistency of degrees)."""
    deg = L.map_degree(B, target)
    # hdeg shift of target
    v0 = next(iter(target))
    w0 = next(iter(target[v0]))
    hs = B.V[w0].hdeg - B.V[v0].hdeg
    sysM = L.MapSystem(B, S, T, dS, dT, hshift=hs, shift=deg)
    cols = []
    for g in generators:
        vec, miss = sysM.vector_of(g)
        assert not miss
        cols.append(vec)
    sysH = L.MapSystem(B, S, T, dS, dT, hshift=hs + 1, shift=deg)
    for (v, w, b) in sysH.vars:
        h = {v: {w: b}}
        img = B.add(B.compose(B.restrict(dS, tgt=lambda u: u == v), h), B.compose(h, dT))
        vec, miss = sysM.vector_of(img)
        assert not miss
        cols.append(vec)
    rhs, miss = sysM.vector_of(target)
    assert not miss
    if not cols:
        return rhs.is_zero(), None
    A = matrix(QQ, cols).transpose()
    try:
        x = A.solve_right(rhs)
    except ValueError:
        return False, None
    return True, x[:len(generators)]


def analyse(B, k, l, verbose=True):
    p, a, b1, b2, c = SQ.split(B, k, l)
    dk, dl = B.env_d(k), B.env_d(l)
    db1, db2 = SQ.sub(B, dk, b1, b1), SQ.sub(B, dl, b2, b2)
    g = B.component(k, l)
    GAB, GBC = SQ.sub(B, g, a, b2), SQ.sub(B, g, b1, c)
    FX, FY = SQ.sub(B, dk, b1, a), SQ.sub(B, dl, c, b2)
    EX = B.compose(FX, GAB)
    EY = B.compose(GBC, FY)
    # identity b1 -> b2 times x_p
    Id = {}
    for v in b1:
        w = DV.partner(B, p, v, l, "BR")
        Id[v] = {w: B.dotvar(v, p) * B.el(v, w)}
    tw = DV.sign_twists(B, p, k, l, Id, db1, db2, commuting=True)
    assert tw, "no sign twist makes x_p * Id a chain map"
    Id = tw[0][1]
    out = {}
    for name, E in (("E_X", EX), ("E_Y", EY)):
        degE = L.map_degree(B, E)
        degI = L.map_degree(B, Id)
        mults = DV.scalar_multiples(B, Id, degE - degI)
        ok, x = commuting_relation(B, E, [M for _, M in mults], b1, b2, db1, db2)
        nh, _ = commuting_relation(B, E, [], b1, b2, db1, db2)
        coef = " + ".join("(%s)*%s" % (cf, m) for (m, _), cf in zip(mults, x) if cf) if ok else None
        out[name] = dict(prop_to_xp=ok, coefficient=coef, null_homotopic=nh)
    if verbose:
        print("S_%d -> S_%d  p=%s (c%d):  E_X ~ %s * x_p (%s);  E_Y ~ %s * x_p (%s); null-homotopic: %s, %s" % (
            k, l, p, B.colour[p], out["E_X"]["coefficient"], out["E_X"]["prop_to_xp"],
            out["E_Y"]["coefficient"], out["E_Y"]["prop_to_xp"],
            out["E_X"]["null_homotopic"], out["E_Y"]["null_homotopic"]))
    return out


if __name__ == "__main__":
    case = sys.argv[1]
    B = L.Brane(case)
    args = [a for a in sys.argv[2:] if not a.startswith("--")]
    if args:
        pairs = [(int(args[0]), int(args[1]))]
    else:
        pairs = [(k, l) for k in B.ideal for l in B.ideal
                 if B.ideal[l] < B.ideal[k] and len(B.ideal[k]) == len(B.ideal[l]) + 1]
    noAC = "--noAC" in sys.argv
    for k, l in pairs:
        if noAC:
            p_, a_, b1_, b2_, c_ = SQ.split(B, k, l)
            A_, C_ = set(a_), set(c_)
            print("   regauge to G_AC = 0:", L.regauge(B, k, l, lambda v, w: v in A_ and w in C_))
        t = time.time()
        analyse(B, k, l)
        print("    [%.1fs]" % (time.time() - t))
