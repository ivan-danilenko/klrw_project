"""
R14 (referee of 14/15) -- exact (over QQ) kernel of the homogeneous Massey system of one higher component of a
15 brane, in my own enumeration of the normal-form space (R14_d5w5_lib.Space): is the reported non-uniqueness
("kernel 1 mod p") a genuine non-zero solution over QQ?  A kernel vector X (d_k X + X d_m = 0) is rebuilt and
verified by direct composition; also: does the stored component lie in the space, and is it a solution of the
inhomogeneous equation (re-checked here).

    sage -python R14_kernel.py 15_data/brane_A4_w2.json 7 4 [--noxin]
"""
import os
import sys
import importlib
from collections import defaultdict
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RL = importlib.import_module("R14_d5w5_lib")
LD = importlib.import_module("15_load")
log = RL.log


def main():
    path, k, m = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    noxin = "--noxin" in sys.argv
    br = LD.load_brane(path)
    ctx, env, g, ideal = br["ctx"], br["env"], br["g"], br["ideal"]
    S, T = env[k], env[m]
    G = g[(k, m)]
    rec = br["raw"]["components"]["%d->%d" % (k, m)]
    log("== %s S_%d -> S_%d: order %s, movers %s, stored convention %s, stored kernel (mod p) %s" % (
        os.path.basename(path), k, m, rec.get("order"), rec.get("movers"), rec.get("convention"), rec.get("kernel")))
    dg = RL.Deg(ctx)
    DS, DT = RL.VertexDeg(S, dg), RL.VertexDeg(T, dg)
    # homological shift and degree offset from the stored terms
    hs, offs = set(), set()
    for U, row in G.items():
        for w, x in row.items():
            hs.add(len(w) - len(U))
            offs.add(RL.vsub(RL.vadd(dg.of(x), DS(U)), DT(w)))
    assert len(hs) == 1 and len(offs) == 1, (hs, offs)
    hshift, off = hs.pop(), offs.pop()
    sources = list(S.vertices())
    sp = RL.Space(ctx, S, T, sources, off, hshift=hshift, mono=True, xin5=not noxin, max_dots=4)
    # is the stored component in the space?
    keys = set((c[0], c[1], tuple(c[5].word()), c[2]) for c in sp.coords)
    missing = 0
    for U, row in G.items():
        for w, x in row.items():
            for b, cf in x:
                sig = tuple(sorted(RL.L.term_sigma(S, U, T, w, b).items()))
                if (U, w, tuple(b.word()), sig) not in keys:
                    missing += 1
    log("   stored component: terms outside my space: %d" % missing)
    rowid, cols = RL.assemble(sp)
    res = RL.exact_solve(len(cols), cols, {})
    log("   homogeneous system over QQ: kernel %s" % res.get("kernel_dim"))
    if res.get("kernel_dim"):
        part, kern, free = RL.particular_and_kernel(len(cols), {}, res)
        X = defaultdict(dict)
        for kk, v in kern[0].items():
            if v:
                U, U2 = sp.coords[kk][0], sp.coords[kk][1]
                el = sp.element(kk, ctx.D(v.numerator) / v.denominator)
                X[U][U2] = X[U][U2] + el if U2 in X[U] else el
        X = {U: {w: y for w, y in r.items() if not y.is_zero()} for U, r in X.items()}
        nterms = sum(len(list(y)) for r in X.values() for y in r.values())
        bad = LD.massey_defect(ctx, S, T, X, [])
        log("   kernel vector 1: %d terms; d X + X d = 0 fails at %d/%d sources (direct composition)" % (nterms, len(bad), len(sources)))
        # is it null-homotopic at the bottom vertex? (component at the empty vertex)
        log("   kernel vector at the empty source: %s" % ({tuple(sorted(w)): str(y)[:120] for w, y in X.get(frozenset(), {}).items()}))
    # the stored component solves the inhomogeneous equation
    mids = [l for l in ideal if ideal[m] < ideal[l] < ideal[k] and (k, l) in g and (l, m) in g]
    bad = LD.massey_defect(ctx, S, T, G, [(g[(k, l)], g[(l, m)]) for l in mids])
    log("   stored component: Massey equation fails at %d sources" % len(bad))


if __name__ == "__main__":
    main()
