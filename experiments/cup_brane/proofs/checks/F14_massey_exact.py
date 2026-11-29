"""
F14 (fixer of 14/15, after R14_15 point 5) -- the higher components of a 15 brane, EXACTLY over QQ.

For a component S_k -> S_m of order o >= 2 of a stored brane (15_load): the right-hand side
X = sum_l g_kl g_lm is formed from the STORED lower components (all of them re-verified by 15_load), and the
Massey equation  d_k g + g d_m = -X  is solved, for each linker convention of 15_brane
(in,src | in,sigma | in,src,avail | out,src | out,sigma | mono | none), in the space of 15_lib.Problem, by the
exact elimination of F14_d5w5_rerun (Fractions; certificate of inconsistency re-verified on the original
columns).  Output per convention: coordinates, "no solution (certificate: n rows)" or "solvable, kernel K",
next to what 15 recorded (mod p) in conventions_tried.

    sage -python F14_massey_exact.py 15_data/brane_A4_w2.json [k m ...] [--order O] [--conv in,src,mono]
"""
import os
import sys
import time
import importlib
from fractions import Fraction
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
F = importlib.import_module("15_lib")
LD = importlib.import_module("15_load")
EX = importlib.import_module("F14_d5w5_rerun")
L = F.L
log = L.log
CONVS = ["in,src", "in,sigma", "in,src,avail", "out,src", "out,sigma", "mono", "none"]


def product(A, B, srcs):
    out = {}
    for U in srcs:
        acc = {}
        for u, a in A.get(U, {}).items():
            for w, b in B.get(u, {}).items():
                x = a * b
                acc[w] = acc[w] + x if w in acc else x
        acc = {w: x for w, x in acc.items() if not x.is_zero()}
        if acc:
            out[U] = acc
    return out


def main():
    path = sys.argv[1]
    rest = [a for a in sys.argv[2:]]
    order = int(rest[rest.index("--order") + 1]) if "--order" in rest else None
    convs = rest[rest.index("--conv") + 1].split("+") if "--conv" in rest else CONVS
    pairs = []
    nums = [a for a in rest if a.isdigit() and (rest.index(a) == 0 or rest[rest.index(a) - 1] not in ("--order",))]
    t0 = time.time()
    br = LD.load_brane(path)
    ctx, env, g, ideal, raw = br["ctx"], br["env"], br["g"], br["ideal"], br["raw"]
    gr = F.Grad(ctx)
    vdeg = {k: F.VDeg(env[k], gr) for k in env}
    if nums and "--order" not in rest:
        pairs = [(int(nums[i]), int(nums[i + 1])) for i in range(0, len(nums), 2)]
    else:
        for key, rec in raw["components"].items():
            k, m = [int(z) for z in key.split("->")]
            if rec.get("order", 1) >= 2 and not rec.get("zero") and (order is None or rec["order"] == order):
                pairs.append((k, m))
        pairs.sort(key=lambda km: (raw["components"]["%d->%d" % km]["order"], km))
    log("== %s: %d components [%.0fs]" % (os.path.basename(path), len(pairs), time.time() - t0))
    for (k, m) in pairs:
        rec = raw["components"]["%d->%d" % (k, m)]
        S, T = env[k], env[m]
        movers = ideal[k] - ideal[m]
        o = len(movers)
        mids = [l for l in ideal if ideal[m] < ideal[l] < ideal[k] and (k, l) in g and (l, m) in g]
        X = {}
        degs = set()
        for l in mids:
            Pl = product(g[(k, l)], g[(l, m)], list(S.vertices()))
            for U, row in Pl.items():
                for w, x in row.items():
                    X.setdefault(U, {})
                    X[U][w] = X[U][w] + x if w in X[U] else x
        X = {U: {w: x for w, x in row.items() if not x.is_zero()} for U, row in X.items()}
        X = {U: row for U, row in X.items() if row}
        if not X:
            log("S_%d -> S_%d (order %d): lower products vanish" % (k, m, o))
            continue
        for U, row in X.items():
            for w, x in row.items():
                degs.add(F.vsub(F.vadd(gr.vec(x.degree(check_if_homogeneous=True)), vdeg[k](U)), vdeg[m](w)))
        assert len(degs) == 1, degs
        off = degs.pop()
        nrhs = sum(len(list(x)) for r in X.values() for x in r.values())
        log("S_%d -> S_%d: order %d, movers %s, root %s; rhs %d terms; 15 recorded: convention %s, kernel %s, tried %s" % (
            k, m, o, sorted(movers, key=lambda z: int(z[1:])), rec.get("root"), nrhs, rec.get("convention"), rec.get("kernel"),
            rec.get("conventions_tried")))
        for conv in convs:
            t1 = time.time()
            kw = dict(mono=conv != "none", xin5=conv not in ("mono", "none"),
                      linker=tuple(conv.split(",")) if conv not in ("mono", "none") else ("in", "src"))
            pb = F.Problem(ctx, S, T, movers, o - 1, off, gr=gr, degS=vdeg[k], degT=vdeg[m], verbose=False, **kw)
            pb.assemble()
            rhs = pb.rhs_vector(X)
            cols = list(pb.cols) + [dict(rhs)]
            kr = len(cols) - 1
            res = EX.exact_solve(len(cols), cols, {kr: Fraction(1)})
            if res["consistent"]:
                msg = "solvable, kernel %d" % (res["nfree"] - res["rank"])
            else:
                ok, yb = EX.verify_cert(len(cols), cols, {kr: Fraction(1)}, res["cert"])
                msg = "NO solution (certificate: %d rows, re-verified %s)" % (len(res["cert"]), ok)
            log("   %-13s %6d coords: %s [%.1fs]" % (conv, len(pb.coords), msg, time.time() - t1))
    log("done [%.0fs]" % (time.time() - t0))


if __name__ == "__main__":
    main()
