"""
09 §4: the four edges of the gluing square are renormalised intertwiners.

    sage -python 09_division.py CASE [K L]

For an adjacent step S_K -> S_L with moving element p (colour c), X = left stack of S_L,
Y = right stack of S_K, and the four natural (intertwiner) moves of p
  Psi^X : a -> b2  (rightwards through X),  Psi^Y : b1 -> c  (rightwards through Y),
  Phi^X : b1 -> a  (leftwards through X),   Phi^Y : c -> b2  (leftwards through Y),
every crossing of p with a strand of its own colour an intertwiner phi = (x_l - x_r) psi - r_c,
and  zeta_X = prod_{y in X, c(y) = c} (x_p - x_y),  zeta_Y likewise  (dots of the labelled strands
at the source; one strand of colour c per factor), we check in the complete polynomial ansatz:

  (D)  Nat = zeta * R + [d, h]  has a solution R (a polynomial map of degree deg Nat - deg zeta);
  (C)  the true edge (G_AB, G_BC of the gluing map; F^X, F^Y of the envelope differentials) is
       homotopic to  alpha * R  for a scalar alpha (a monomial of the right degree times QQ);
       printed: the space of such alpha (it is a line through a non-zero alpha iff the true edge is a
       non-zero multiple of R up to homotopy).
"""
import sys, os, importlib, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
L = importlib.import_module("09_lib")
SQ = importlib.import_module("09_square")
from sage.all import QQ, matrix, vector  # noqa


def partner(B, p, v, env, newstate):
    st = dict(B.V[v].st)
    st[p] = newstate
    return B.vertex(env, st)


def natural(B, p, S, env, newstate, intertwine=True):
    out = {}
    for v in S:
        w = partner(B, p, v, env, newstate)
        out[v] = {w: B.path_el(B.V[v].labels, B.V[w].labels, intertwine)}
    return out


def zeta_map(B, p, S, same, sign=1):
    out = {}
    for v in S:
        z = B.Dalg.one()
        for y in same:
            z *= sign * (B.dotvar(v, p) - B.dotvar(v, y))
        out[v] = {v: z * B.KLRW.idempotent(B.V[v].state)}
    return out


def sign_twists(B, p, k, l, M, dS, dT, commuting=False):
    """vertex sign twists (-1)^f making (-1)^f M an anti-chain map (d M' + M' d = 0); f runs through
    Z/2-combinations of the indicator functions [q in state s] (q an element, s a state), smallest
    combinations first.  (The klrw envelopes carry Koszul signs that depend on the slot order of
    each envelope's words, so the twist can depend on single elements.)  Returns the list of
    (twist, twisted map) of the smallest size found."""
    import itertools
    basic = []
    for q in B.elems:
        if q == p:
            continue
        for st in ("A", "BL", "BR", "C"):
            vals = set(B.V[v].st[q] == st for v in M)
            if len(vals) == 2:
                basic.append((q + st, q, st))
    out = []
    for r in range(len(basic) + 1):
        for comb in itertools.combinations(basic, r):
            def f(v):
                return sum(1 for (_, q, st) in comb if B.V[v].st[q] == st) % 2
            Mt = {v: {w: (-1) ** f(v) * x for w, x in row.items()} for v, row in M.items()}
            if B.is_zero(B.add(B.compose(dS, Mt), B.compose(Mt, dT), coeffs=[1, -1 if commuting else 1])):
                out.append(([c[0] for c in comb], Mt))
        if out:
            return out
    return out


def scalar_multiples(B, M, deg):
    """the maps m * M for all monomials m of the given degree (dict-maps)."""
    out = []
    for m in B.monomials_of_degree(deg):
        out.append((m, {v: {w: m * x for w, x in row.items()} for v, row in M.items()}))
    return out


def edge_data(B, k, l):
    p, a, b1, b2, c = SQ.split(B, k, l)
    col = B.colour[p]
    X = [y for y in B.ideal[l] if B.colour[y] == col]
    Y = [y for y in set(B.elems) - set(B.ideal[k]) if B.colour[y] == col]
    dk, dl = B.env_d(k), B.env_d(l)
    da, db1 = SQ.sub(B, dk, a, a), SQ.sub(B, dk, b1, b1)
    db2, dc = SQ.sub(B, dl, b2, b2), SQ.sub(B, dl, c, c)
    g = B.component(k, l)
    edges = dict(
        RX=dict(S=a, T=b2, dS=da, dT=db2, nat=natural(B, p, a, l, "BR"), true=SQ.sub(B, g, a, b2), same=X),
        RY=dict(S=b1, T=c, dS=db1, dT=dc, nat=natural(B, p, b1, l, "C"), true=SQ.sub(B, g, b1, c), same=Y),
        FX=dict(S=b1, T=a, dS=db1, dT=da, nat=natural(B, p, b1, k, "A"), true=SQ.sub(B, dk, b1, a), same=X),
        FY=dict(S=c, T=b2, dS=dc, dT=db2, nat=natural(B, p, c, l, "BR"), true=SQ.sub(B, dl, c, b2), same=Y),
    )
    return p, edges


def analyse(B, k, l, verbose=True, names=("RX", "RY", "FX", "FY")):
    """for every edge: twist the natural map by vertex signs to an anti-chain map, divide by zeta,
    compare the quotient R with the true edge."""
    p, edges = edge_data(B, k, l)
    out = {}
    for name in names:
        E = edges[name]
        t = time.time()
        Z = zeta_map(B, p, E["S"], E["same"])
        tw = sign_twists(B, p, k, l, E["nat"], E["dS"], E["dT"])
        if not tw:
            out[name] = dict(error="no sign twist makes the natural map an anti-chain map")
            print("   %s: no sign twist" % name)
            continue
        twist, nat = tw[0]
        E["nat"] = nat
        ok, R, dimR, sysR = L.divide(B, nat, Z, E["S"], E["T"], E["dS"], E["dT"])
        info = dict(twist=twist, divisible=ok, dimR=dimR)
        if ok:
            degT = L.map_degree(B, E["true"])
            degR = L.map_degree(B, R)
            if degR is None:
                info["R"] = "zero"
            else:
                mults = scalar_multiples(B, R, degT - degR)
                solv, dirs, x = L.solve_relation(B, E["true"], [M for _, M in mults], E["S"], E["T"], E["dS"], E["dT"])
                info["true ~ alpha R"] = solv
                if solv:
                    info["alpha"] = " + ".join("(%s)*%s" % (c, m) for (m, _), c in zip(mults, x) if c) or "0"
                    info["alpha_free_dirs"] = len(dirs)
                nh, _, _ = L.solve_relation(B, R, [], E["S"], E["T"], E["dS"], E["dT"])
                info["R null-homotopic"] = nh
            E["R"] = R
        info["sec"] = round(time.time() - t, 1)
        out[name] = info
        if verbose:
            print("   %s (same colour %s): %s" % (name, E["same"], info))
    return p, out, edges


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
        (p,) = B.ideal[k] - B.ideal[l]
        print("S_%d -> S_%d  p=%s (c%d)" % (k, l, p, B.colour[p]))
        analyse(B, k, l)
