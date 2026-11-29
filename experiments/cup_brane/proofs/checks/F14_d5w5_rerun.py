"""
F14 (fixer of 14/15, after R14_15) -- rerun, WITH LOGS, of the runs behind 15 section 2 "N does not exist at
D_5 omega_5 step 0", and an EXACT certificate over QQ for every inconsistency.

The pipeline up to the linear system is 15's own (15_first.setup_step / gen_offset, 15_lib.Problem with the
linker conventions of 15_lib, the piece "all sources with <= K elements up", the normalisation (i)(empty) =
the coefficient of 12's sigma-generator, optionally enlarged by a monomial).  The system is then solved
  (1) mod p by 15_lib.solve_mod_p (what 15 did), and
  (2) EXACTLY over QQ by an own sparse Gaussian elimination (Python Fractions) that tracks, for every reduced
      row, the combination of original rows it came from.  An inconsistency yields a certificate y (a
      rational combination of original rows) with y A = 0 and y b != 0, which is RE-VERIFIED on the original
      columns.  A consistent system yields the exact rank, hence the exact kernel dimension.

    sage -python F14_d5w5_rerun.py VARIANT [VARIANT ...]
      VARIANT = name:linker:extra:maxdots:xin     e.g.  xin5:in,src::4:1   avail:in,src,avail::4:1
                                                        mono:in,src::4:0   r5:in,src:r_5:4:1
    sage -python F14_d5w5_rerun.py all            (the list ALL below)
    options: --case A 4 2 --step 0 (positive control instead of D 5 5 step 0), --maxup K (default 2)
"""
import os
import sys
import time
import random
import importlib
from fractions import Fraction
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
F = importlib.import_module("15_lib")
L = F.L
FI = importlib.import_module("15_first")
SG = importlib.import_module("12_sigma")
log = L.log

ALL = [
    "xin5:in,src::4:1",
    "avail:in,src,avail::4:1",
    "in_sigma:in,sigma::4:1",
    "out:out,src::4:1",
    "out_sigma:out,sigma::4:1",
    "r5:in,src:r_5:4:1",
    "u5:in,src:u_5:4:1",
    "r3:in,src:r_3:4:1",
    "t53:in,src:t_5_3:4:1",
    "big:in,src:r_3*r_5*t_5_3*t_3_5*u_5:4:1",
    "dots8:in,src::8:1",
    "mono:in,src::4:0",
]


def fr(v):
    """exact Fraction of an int / Sage rational (no truncation)"""
    if isinstance(v, Fraction):
        return v
    if isinstance(v, int):
        return Fraction(v)
    return Fraction(int(v.numerator()), int(v.denominator()))


def exact_solve(ncols, cols, fixed):
    """
    Exact elimination over QQ of  sum_{k not fixed} x_k cols[k] = - sum_{k fixed} fixed[k] cols[k].
    Returns dict(consistent, rank, nfree, cert) where cert = {orig row: Fraction} for an inconsistency.
    """
    rows = defaultdict(dict)
    b = defaultdict(Fraction)
    for k in range(ncols):
        for r, v in cols[k].items():
            v = fr(v)
            if not v:
                continue
            if k in fixed:
                b[r] -= v * fixed[k]
            else:
                rows[r][k] = v
    allr = sorted(set(rows) | set(r for r in b if b[r]))
    pivots = {}                      # col -> (row dict, rhs, combination)
    for r in sorted(allr, key=lambda r: len(rows.get(r, {}))):
        rw = dict(rows.get(r, {}))
        bv = b.get(r, Fraction(0))
        comb = {r: Fraction(1)}
        while True:
            hit = [c for c in rw if c in pivots]
            if not hit:
                break
            for c in hit:
                if c not in rw:
                    continue
                f = rw[c]
                prow, pb, pcomb = pivots[c]
                for c2, v2 in prow.items():
                    nv = rw.get(c2, 0) - f * v2
                    if nv:
                        rw[c2] = nv
                    else:
                        rw.pop(c2, None)
                bv -= f * pb
                for r2, w2 in pcomb.items():
                    nw = comb.get(r2, 0) - f * w2
                    if nw:
                        comb[r2] = nw
                    else:
                        comb.pop(r2, None)
        if not rw:
            if bv:
                return dict(consistent=False, rank=len(pivots), nfree=ncols - len(fixed), cert=comb, certval=bv)
            continue
        c0 = min(rw)
        inv = 1 / rw[c0]
        pivots[c0] = ({c: v * inv for c, v in rw.items()}, bv * inv, {r2: w * inv for r2, w in comb.items()})
    return dict(consistent=True, rank=len(pivots), nfree=ncols - len(fixed), cert=None)


def verify_cert(ncols, cols, fixed, cert):
    """y A = 0 on the free columns and y b != 0, recomputed from the original columns"""
    bad = 0
    yb = Fraction(0)
    for k in range(ncols):
        s = sum((fr(v) * cert[r] for r, v in cols[k].items() if r in cert), Fraction(0))
        if k in fixed:
            yb -= s * fixed[k]
        elif s:
            bad += 1
    return bad == 0 and yb != 0, yb


def describe_row(pb, key):
    U, U2, w, e = key
    return "component %s -> %s, braid %s" % (L.fmt_st(pb.S, U), L.fmt_st(pb.T, U2), w)


def run(ctx, step, gr, off0, c0, sources, spec):
    name, lk, extra, md, xin = spec.split(":")
    lk = tuple(lk.split(","))
    md, xin = int(md), bool(int(xin))
    off = off0
    if extra:
        off = F.vadd(off0, gr.vec(ctx.D.element_degree(ctx.D(extra), gr.G)))
    t0 = time.time()
    log("-- variant %s: linker %s, enlargement %s, max dots %d, %s" % (name, ",".join(lk), extra or "none", md,
                                                                     "monotone + linker condition" if xin else "strand-monotone only"))
    pb = F.Problem(ctx, step.S, step.T, {step.p}, 0, off, sources, max_dots=md, xin5=xin, linker=lk)
    k0 = pb.index_of(frozenset(), frozenset())
    if k0 is None:
        log("   the (i) coordinate at the empty vertex is not in the space (no monomial of this degree): variant void")
        return
    pb.assemble()
    x, ker = F.solve_mod_p(len(pb.coords), pb.cols, fixed={k0: int(c0) % F.PRIME})
    log("   mod p: %s" % ("INCONSISTENT" if x is None else "consistent, kernel %s" % ker))
    res = exact_solve(len(pb.coords), pb.cols, {k0: fr(c0)})
    if res["consistent"]:
        log("   EXACT over QQ: consistent; rank %d of %d free unknowns, kernel %d [%.1fs]" % (
            res["rank"], res["nfree"], res["nfree"] - res["rank"], time.time() - t0))
        return
    ok, yb = verify_cert(len(pb.coords), pb.cols, {k0: fr(c0)}, res["cert"])
    inv_row = {r: key for key, r in pb.rowid.items()}
    log("   EXACT over QQ: INCONSISTENT; certificate = combination of %d original rows; re-verified on the original "
        "columns (y A = 0 on the free unknowns, y b = %s): %s [%.1fs]" % (len(res["cert"]), yb, ok, time.time() - t0))
    for r, w in sorted(res["cert"].items(), key=lambda z: len(z[1].__str__()))[:6]:
        log("      row (weight %s): %s" % (w, describe_row(pb, inv_row[r])))


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    opts = sys.argv[1:]
    K = int(opts[opts.index("--maxup") + 1]) if "--maxup" in opts else 2
    if "--case" in opts:
        i = opts.index("--case")
        t, rk, nd = opts[i + 1], opts[i + 2], opts[i + 3]
        st = opts[opts.index("--step") + 1]
        args = [a for a in args if a not in (t, rk, nd, st)]
    else:
        t, rk, nd, st = "D", "5", "5", "0"
    specs = ALL if args == ["all"] else args
    t0 = time.time()
    ctx, step, info, how = FI.setup_step([t, rk, nd], ["--step", st])
    P, S, T, p = step.P, step.S, step.T, step.p
    log("== %s%s omega_%s step %s (%s): p = %s, J = %s, chains %s" % (t, rk, nd, st, how, p, sorted(step.J), step.chains))
    gr = F.Grad(ctx)
    G0 = SG.SigmaGen(step).G
    off0, c0, e0 = FI.gen_offset(gr, step, G0)
    log("   normalisation: (i) at the empty vertex = %s x the monomial with exponents %s (12's sigma-generator)" % (c0, e0))
    sources = sorted([U for U in S.vertices() if len(U) <= K], key=lambda U: (len(U), sorted(U)))
    closed = all(w in set(sources) for U in sources for w in S.d(U))
    log("   piece: %d sources with at most %d elements up; closed under d_{S_J'}: %s [%.0fs]" % (len(sources), K, closed, time.time() - t0))
    for spec in specs:
        run(ctx, step, gr, off0, c0, sources, spec)
    log("done [%.0fs]" % (time.time() - t0))


if __name__ == "__main__":
    main()
