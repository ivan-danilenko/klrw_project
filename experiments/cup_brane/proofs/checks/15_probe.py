"""
15 -- probe one higher component S_k -> S_m of a brane (15_brane): solve the Massey equation with the N
restrictions relaxed (--nomono, --noxin) and/or the right-hand side multiplied by a monomial (--scale r_2*u_3)
or divided (search over single parameters, --search).

    python3 15_probe.py A4_w2 4 0 [--nomono] [--noxin] [--scale MONO] [--search]
"""
import os
import sys
import time
import importlib
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
F = importlib.import_module("15_lib")
BR = importlib.import_module("15_brane")
L = F.L
log = L.log


def needed(B, k, m):
    """all lower components between k and m"""
    out = set()
    for l in B.ideal:
        if B.ideal[m] < B.ideal[l] < B.ideal[k]:
            out.add((k, l))
            out.add((l, m))
    return out


def solve(B, k, m, X, off, mono=True, xin=True, linker=("in", "src")):
    movers = B.ideal[k] - B.ideal[m]
    S, T = B.env[k], B.env[m]
    pb = F.Problem(B.ctx, S, T, movers, len(movers) - 1, off, gr=B.gr, degS=B.vdeg[k], degT=B.vdeg[m],
                   mono=mono, xin5=xin, verbose=False, linker=linker)
    pb.assemble()
    rhs = pb.rhs_vector(X)
    x, ker = F.solve_mod_p(len(pb.coords), pb.cols, rhs={r: (-int(v)) % F.PRIME for r, v in rhs.items()}, verbose=False)
    return pb, x, ker


def main():
    opts = sys.argv[1:]
    valued = {"--scale", "--linker", "--flip"}
    args = [a for i, a in enumerate(opts) if not a.startswith("--") and not (i and opts[i - 1] in valued)]
    case, k, m = args[0], int(args[1]), int(args[2])
    B = BR.Brane([case] if "_" in case else case.split(","))
    # first-order components and lower ones, in increasing order
    need = sorted(needed(B, k, m), key=lambda km: len(B.ideal[km[0]] - B.ideal[km[1]]))
    for (a, b) in need:
        if len(B.ideal[a] - B.ideal[b]) == 1:
            B.solve_first(a, b)
    for (a, b) in need:
        if len(B.ideal[a] - B.ideal[b]) > 1:
            B.solve_higher(a, b)
    if "--flip" in opts:
        a, b = [int(z) for z in opts[opts.index("--flip") + 1].split(",")]
        B.g[(a, b)] = {U: {w: -x for w, x in row.items()} for U, row in B.g[(a, b)].items()}
    mids = [l for l in B.ideal if B.ideal[m] < B.ideal[l] < B.ideal[k] and (k, l) in B.g and (l, m) in B.g]
    S = B.env[k]
    X = {}
    off = None
    for l in mids:
        Pl = B.product(B.g[(k, l)], B.g[(l, m)], S.vertices())
        if Pl:
            off = F.vadd(B.off[(k, l)], B.off[(l, m)])
        for U, row in Pl.items():
            for w, x in row.items():
                X.setdefault(U, {})
                X[U][w] = X[U][w] + x if w in X[U] else x
    log("S_%d -> S_%d: rhs has %d coordinates" % (k, m, len(F.map_coords(lambda U: X.get(U, {}), S.vertices()))))
    mono, xin = "--nomono" not in opts, "--noxin" not in opts
    scales = [None]
    if "--scale" in opts:
        scales = [opts[opts.index("--scale") + 1]]
    if "--search" in opts:
        scales = [None] + [n for n in B.gr.pnames]
    for sc in scales:
        Xs, offs = X, off
        if sc:
            mm = B.ctx.D(sc)
            Xs = {U: {w: mm * x for w, x in row.items()} for U, row in X.items()}
            offs = F.vadd(off, B.gr.vec(B.ctx.D.element_degree(mm, B.gr.G)))
        t0 = time.time()
        lk = tuple(opts[opts.index("--linker") + 1].split(",")) if "--linker" in opts else ("in", "src")
        pb, x, ker = solve(B, k, m, Xs, offs, mono, xin, lk)
        log("  scale %s mono %s xin5 %s: %d coords -> %s (kernel %s) [%.1fs]" % (sc, mono, xin, len(pb.coords),
            "SOLVED" if x is not None else "no solution", ker, time.time() - t0))
        if x is not None and "--search" in opts and sc is not None:
            break
        if x is not None and "--family" in opts:
            # the solution family v0 + sum lambda_i k_i: values on the coordinates violating Xin5 / Xout5
            pb2 = pb
            _, _ = F.solve_mod_p(len(pb2.coords), pb2.cols, rhs={r: (-int(v)) % F.PRIME for r, v in pb2.rhs_vector(Xs).items()},
                                 verbose=False, want_kernel=5)
            K = getattr(F.solve_mod_p, "kernel_basis", [])
            movers = B.ideal[k] - B.ideal[m]
            for i, c in enumerate(pb2.coords):
                U, U2, sig, dots, e = c
                viol = pb2.xin5_violated(U, U2, dict(sig))
                vals = [F.lift(x[i])] + [F.lift(kv[i]) for kv in K]
                if viol and any(vals):
                    br = L.braid(pb2.S, U, pb2.T, U2, dict(sig))
                    log("    Xin5-violating coordinate: %s | src %s | dots %s | v0, kernel = %s" % (
                        L.describe(pb2.S, U, pb2.T, U2, dict(sig)), L.fmt_st(pb2.S, U), dots, vals))


if __name__ == "__main__":
    main()
