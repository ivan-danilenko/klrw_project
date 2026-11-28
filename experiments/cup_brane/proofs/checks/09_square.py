"""
09 §1-2: the elementary gluing step as a homotopy-commutative square.

    sage -python 09_square.py CASE K L [--solve]

For the adjacent step S_K -> S_L (J_K = J_L + {p}) split the vertices by the state of p:
  a = S_K with p = A, b1 = S_K with p = BL, b2 = S_L with p = BR, c = S_L with p = C.
The envelope differentials give F^X : b1 -> a (p crosses the left stack leftwards) and
F^Y : c -> b2; the gluing component g = G_AB + G_BC + G_BB (+ G_AC).
Checks:
  (1) G_AC = 0;
  (2) G_AB : a -> b2 and G_BC : b1 -> c are (anti)chain maps: d G + G d = 0;
  (3) F^X G_AB + G_BC F^Y + d G_BB + G_BB d = 0  (the square commutes up to the homotopy G_BB);
with --solve: the spaces of chain maps a -> b2, b1 -> c (complete ansatz, polynomial algebra),
and the null-homotopic ones; dimension of the quotient.
"""
import sys, os, importlib, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
L = importlib.import_module("09_lib")


def split(B, k, l):
    (p,) = B.ideal[k] - B.ideal[l]
    a = [v for v in B.by_env[k] if B.V[v].st[p] == "A"]
    b1 = [v for v in B.by_env[k] if B.V[v].st[p] == "BL"]
    b2 = [v for v in B.by_env[l] if B.V[v].st[p] == "BR"]
    c = [v for v in B.by_env[l] if B.V[v].st[p] == "C"]
    return p, a, b1, b2, c


def sub(B, M, S, T):
    S, T = set(S), set(T)
    return B.restrict(M, src=lambda v: v in S, tgt=lambda w: w in T)


def anti(B, X, Y):
    return B.add(X, Y)


def analyse(B, k, l, solve=False, verbose=True):
    p, a, b1, b2, c = split(B, k, l)
    g = B.component(k, l)
    dk, dl = B.env_d(k), B.env_d(l)
    GAB, GBC, GBB, GAC = sub(B, g, a, b2), sub(B, g, b1, c), sub(B, g, b1, b2), sub(B, g, a, c)
    FX, FY = sub(B, dk, b1, a), sub(B, dl, c, b2)
    da, db1, db2, dc = sub(B, dk, a, a), sub(B, dk, b1, b1), sub(B, dl, b2, b2), sub(B, dl, c, c)
    res = dict(p=p, GAC_zero=B.is_zero(GAC))
    res["GAB_chain"] = B.is_zero(B.add(B.compose(da, GAB), B.compose(GAB, db2)))
    res["GBC_chain"] = B.is_zero(B.add(B.compose(db1, GBC), B.compose(GBC, dc)))
    sq = B.add(B.compose(FX, GAB), B.compose(GBC, FY), B.compose(db1, GBB), B.compose(GBB, db2))
    res["square"] = B.is_zero(sq)
    res["n_terms"] = {name: sum(len(list(x)) for r in M.values() for x in r.values())
                      for name, M in [("GAB", GAB), ("GBC", GBC), ("GBB", GBB), ("GAC", GAC)]}
    if verbose:
        print("S_%d -> S_%d, p = %s (c%d): %s" % (k, l, p, B.colour[p], res))
    if solve:
        for name, S, T, dS, dT, G in [("a->b2", a, b2, da, db2, GAB), ("b1->c", b1, c, db1, dc, GBC)]:
            t = time.time()
            sysM = L.MapSystem(B, S, T, dS, dT, hshift=B.dd)
            M = sysM.matrix()
            ker = M.right_kernel()
            sysH, imgs = L.homotopy_images(B, S, T, dS, dT)
            vecs = []
            for im in imgs:
                vec, miss = sysM.vector_of(im)
                assert not miss, miss[:3]
                vecs.append(vec)
            from sage.matrix.constructor import matrix
            from sage.rings.rational_field import QQ
            Hm = matrix(QQ, vecs) if vecs else matrix(QQ, 0, len(sysM.vars))
            rH = Hm.rank()
            vG, miss = sysM.vector_of(G)
            inH = (Hm.stack(vG).rank() == rH) if vecs else vG.is_zero()
            print("   %s: ansatz %d, chain maps %d, null-homotopic %d, quotient %d; the gluing block null-homotopic: %s  [%.1fs]" % (
                name, len(sysM.vars), ker.dimension(), rH, ker.dimension() - rH, inH, time.time() - t))
            res[name] = (len(sysM.vars), ker.dimension(), rH, inH)
    return res


if __name__ == "__main__":
    case = sys.argv[1]
    B = L.Brane(case)
    solve = "--solve" in sys.argv
    args = [a for a in sys.argv[2:] if not a.startswith("--")]
    if args:
        pairs = [(int(args[0]), int(args[1]))]
    else:
        pairs = [(k, l) for k in B.ideal for l in B.ideal
                 if B.ideal[l] < B.ideal[k] and len(B.ideal[k]) == len(B.ideal[l]) + 1]
    noAC = "--noAC" in sys.argv
    for k, l in pairs:
        if noAC:
            p_, a_, b1_, b2_, c_ = split(B, k, l)
            A_, C_ = set(a_), set(c_)
            print("   regauge to G_AC = 0:", L.regauge(B, k, l, lambda v, w: v in A_ and w in C_))
        analyse(B, k, l, solve=solve)
