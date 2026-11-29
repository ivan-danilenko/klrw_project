"""
F14 (fixer of 14/15, after R14_15 point 5) -- the H_0 span at the empty vertex for stored first-order records of 15,
exactly over QQ, with the complete homogeneous hom space (no normal-form restriction).

12's H_0 criterion (PROOFS.md section 2-and-a-half, 12): if G = D K + K D then, the bottom vertex having no outgoing
differential, G(empty -> empty) = sum_{|w'| = 1} K(empty -> w') d_J(w' -> empty).  So if G(empty -> empty) is not in the
span of these products (K(empty -> w') running over ALL homogeneous elements of e_empty A e_w' of the needed degree:
basis braids of all colour-preserving bijections x dots x the forced parameter monomial, 15_lib.Problem with
mono = xin5 = False), G is not null-homotopic.  If the span is EMPTY (no element of the degree), every null-homotopic
map of the degree has zero component empty -> empty; then the (i)-coefficient at the empty vertex is an invariant of
the homotopy class, which is what "N unique in the sense of 10" needs (15 section 1.2, revised).

    sage -python F14_h0.py 15_data/first_A5_w2_s0.json [more files]
    sage -python F14_h0.py brane 15_data/brane_D4_w1.json        (every first-order component of a brane)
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


def one(path, brane=None):
    t0 = time.time()
    if brane is None:
        rec = LD.load_first(path)
        step, G, ctx = rec["step"], rec["G"], rec["ctx"]
        S, T = step.S, step.T
        name = os.path.basename(path)
    else:
        br, (k, m) = brane
        ctx, S, T, G = br["ctx"], br["env"][k], br["env"][m], br["g"][(k, m)]
        name = "%s S_%d->S_%d" % (os.path.basename(path), k, m)
    e0 = frozenset()
    g = G.get(e0, {}).get(e0)
    if g is None:
        log("%s: no component empty -> empty" % name)
        return
    gr = F.Grad(ctx)
    DS, DT = F.VDeg(S, gr), F.VDeg(T, gr)
    off = F.vsub(F.vadd(gr.vec(g.degree(check_if_homogeneous=True)), DS(e0)), DT(e0))
    pb = F.Problem(ctx, S, T, frozenset(), 1, off, [e0], mono=False, xin5=False, max_dots=12, gr=gr, degS=DS, degT=DT,
                   verbose=False)
    rowid = {}
    cols = []
    for k in range(len(pb.coords)):
        U, w1 = pb.coords[k][0], pb.coords[k][1]
        dx = T.d(w1).get(e0)
        col = defaultdict(int)
        if dx is not None:
            F.add_products(col, rowid, (e0, e0), pb.element(k) * dx)
        cols.append({r: v for r, v in col.items() if v})
    nz = sum(1 for c in cols if c)
    tcol = defaultdict(int)
    F.add_products(tcol, rowid, (e0, e0), g)
    cols.append(dict(tcol))
    kt = len(cols) - 1
    res = EX.exact_solve(len(cols), cols, {kt: Fraction(1)})          # sum x_k K_k d + G = 0 solvable?
    targets = sorted(set(c[1] for c in pb.coords), key=lambda w: sorted(w))
    log("%s: candidate components empty -> w' (|w'| = 1) of the degree: %d (on %d vertices w'; too many dots: %d); "
        "with non-zero product K d: %d; span rank %d; G(empty->empty) in the span: %s => %s [%.0fs]" % (
            name, len(pb.coords), len(targets), pb.stats.get("too_many_dots", 0), nz,
            EX.exact_solve(len(cols) - 1, cols[:-1], {})["rank"] if nz else 0, res["consistent"],
            "SPAN EMPTY: (i)(empty) is a homotopy invariant; G not null-homotopic" if nz == 0 else
            ("G not null-homotopic (H_0)" if not res["consistent"] else "H_0 test inconclusive"), time.time() - t0))


if __name__ == "__main__":
    if sys.argv[1] == "brane":                  # all first-order components of a brane file
        br = LD.load_brane(sys.argv[2])
        for key, rec in sorted(br["raw"]["components"].items()):
            k, m = [int(z) for z in key.split("->")]
            if rec.get("order") == 1 and (k, m) in br["g"]:
                one(sys.argv[2], (br, (k, m)))
    else:
        for path in sys.argv[1:]:
            one(path)
