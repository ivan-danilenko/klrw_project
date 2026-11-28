"""
09 §10: are the rightward edges the transposes of the leftward ones?

    sage -python 09_mirror.py CASE [K L] [--noAC]

transpose = the anti-involution reading diagrams upside down (no signs; 10 §3).  For an adjacent
step, F^X : b1 -> a is the leftward edge of S_{J'} (tree formula), F^Y : c -> b2 that of S_J.  Test:
  T_X := (F^X)^T : a -> b1 ~= b2    and   T_Y := (F^Y)^T : b2 ~= b1 -> c
(identified through the identity braid between the equal states) -- are they anti-chain maps
(after a vertex sign twist), and is  G_AB ~ alpha * T_X,  G_BC ~ beta * T_Y ?
"""
import sys, os, importlib, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
L = importlib.import_module("09_lib")
SQ = importlib.import_module("09_square")
DV = importlib.import_module("09_division")


def transpose_el(B, el):
    """upside-down reading of an element (sum of coeff*braid, dots at the left)."""
    out = B.KLRW.zero()
    for braid, coeff in el:
        ls, rs = braid.left_state(), braid.right_state()
        w = tuple(int(a) for a in braid.word())
        rev = B.KLRW.element_from_braid(tuple(reversed(w)), left_state=rs)
        out += rev * B.KLRW.term(B.KLRW.KLRWBraid._element_constructor_(ls, ()), coeff)
    return out


def transpose_map(B, M, ident):
    """M : S -> T (dict).  Returns M^T : T -> S, composed with ident (dict S -> S') on the right."""
    out = {}
    for v, row in M.items():
        for w, x in row.items():
            xt = transpose_el(B, x)
            for v2, y in ident[v].items():
                out.setdefault(w, {})
                out[w][v2] = out[w].get(v2, B.KLRW.zero()) + xt * y
    return out


def analyse(B, k, l):
    p, a, b1, b2, c = SQ.split(B, k, l)
    dk, dl = B.env_d(k), B.env_d(l)
    da, db1, db2, dc = SQ.sub(B, dk, a, a), SQ.sub(B, dk, b1, b1), SQ.sub(B, dl, b2, b2), SQ.sub(B, dl, c, c)
    g = B.component(k, l)
    GAB, GBC = SQ.sub(B, g, a, b2), SQ.sub(B, g, b1, c)
    FX, FY = SQ.sub(B, dk, b1, a), SQ.sub(B, dl, c, b2)
    id12 = {v: {DV.partner(B, p, v, l, "BR"): B.el(v, DV.partner(B, p, v, l, "BR"))} for v in b1}
    id21 = {w: {DV.partner(B, p, w, k, "BL"): B.el(w, DV.partner(B, p, w, k, "BL"))} for w in b2}
    TX = transpose_map(B, FX, id12)          # a -> b2
    TY = transpose_map(B, FY, {v: {v: B.KLRW.idempotent(B.V[v].state)} for v in c})   # b2 -> c
    TY = B.compose(B.restrict({w: id21[w] for w in b2}, None), TY) if False else TY
    # TY : b2 -> c ; turn into b1 -> c by precomposing with the identification b1 -> b2
    TY = B.compose(id12, TY)
    res = {}
    for name, T, G, S, Tt, dS, dT in (("R^X", TX, GAB, a, b2, da, db2), ("R^Y", TY, GBC, b1, c, db1, dc)):
        tw = DV.sign_twists(B, p, k, l, T, dS, dT)
        if not tw:
            res[name] = "transpose is not an (anti-)chain map for any vertex twist"
            continue
        twist, Tw = tw[0]
        degG, degT = L.map_degree(B, G), L.map_degree(B, Tw)
        mults = DV.scalar_multiples(B, Tw, degG - degT)
        ok, dirs, x = L.solve_relation(B, G, [M for _, M in mults], S, Tt, dS, dT)
        res[name] = dict(twist=twist, homotopic=ok,
                         alpha=(" + ".join("(%s)*%s" % (cf, m) for (m, _), cf in zip(mults, x) if cf) if ok else None))
    print("S_%d -> S_%d p=%s (c%d): %s" % (k, l, p, B.colour[p], res), flush=True)
    return res


if __name__ == "__main__":
    case = sys.argv[1]
    B = L.Brane(case)
    args = [a for a in sys.argv[2:] if not a.startswith("--")]
    pairs = [(int(args[0]), int(args[1]))] if args else [
        (k, l) for k in B.ideal for l in B.ideal if B.ideal[l] < B.ideal[k] and len(B.ideal[k]) == len(B.ideal[l]) + 1]
    for k, l in pairs:
        if "--noAC" in sys.argv:
            p_, a_, b1_, b2_, c_ = SQ.split(B, k, l)
            A_, C_ = set(a_), set(c_)
            L.regauge(B, k, l, lambda v, w: v in A_ and w in C_)
        analyse(B, k, l)
