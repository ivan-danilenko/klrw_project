"""
22 -- negative controls of the pipeline: a corrupted module map, a wrong square scalar, a wrong normalisation
monomial lambda (over the polynomial ring), a corrupted term of the output, a corrupted file.  Each must make the
pipeline (or the loader) fail, with the stage and the hypothesis named.

    sage -python 22_negctrl.py A 3 2
"""
import os
import sys
import json
import time
import importlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
BR = importlib.import_module("22_brane")
MM = BR.MM
F = BR.F
log = BR.log
from sage.all import QQ  # noqa: E402


def expect_failure(argv, what):
    t0 = time.time()
    try:
        BR.run(argv)
    except BR.PipelineError as e:
        log("CONTROL %-55s -> FAILED as required: stage %s; hypothesis: %s [%.0fs]" % (what, e.stage, e.hypothesis, time.time() - t0))
        return dict(control=what, detected=True, stage=e.stage, hypothesis=e.hypothesis, message=str(e)[:400])
    log("CONTROL %-55s -> NOT DETECTED [%.0fs]" % (what, time.time() - t0))
    return dict(control=what, detected=False)


def formal_lift(t, rank, node, k, m, lam):
    """lift the single first-order component k -> m over Q[r,t,u] directly (formal parameters, exact multidegree),
    from the generator lam * rho_p; returns (success, message)"""
    B = BR.Brane(t, rank, node)
    B.module_maps()
    sp = MM.Space(B.ctx, "formal")
    B.sp = sp
    B.B.sp = sp
    D = B.Dalg
    x = B.K.term(B.rho_b[(k, m)], D(lam))
    c = sp.vec(x.degree(check_if_homogeneous=True))
    B.pot = dict(B.pot)
    B.pot[k] = F.vadd(B.pot[m], c)
    B.gen[(k, m)] = x
    B.only_edges = {(k, m)}
    B.max_order = 1
    B._Dc = {}
    try:
        B.lift()
    except BR.PipelineError as e:
        return False, "%s (%s)" % (e.hypothesis, e.msg[:200])
    return True, "lifted: %d terms" % sum(len(list(z)) for r in B.g[(k, m)].values() for z in r.values())


if __name__ == "__main__":
    t, rank, node = sys.argv[1], sys.argv[2], sys.argv[3]
    base = [t, rank, node, "--no-save"]
    out = []
    B0 = BR.Brane(t, int(rank), int(node))
    e0 = B0.edges
    (k1, m1, p1) = e0[0]
    (k2, m2, p2) = e0[len(e0) // 2]
    # squares: an edge that lies on a square (for the sign control)
    B0.module_maps()
    sq = B0.squares[0]
    ks, ms = sq["top"], sq["mids"][1]
    out.append(expect_failure(base + ["--corrupt", "dot:%d->%d" % (k1, m1)], "generator x_p*rho_p (zero on H_0) at %d->%d" % (k1, m1)))
    out.append(expect_failure(base + ["--corrupt", "zero:%d->%d" % (k2, m2)], "generator 0 at %d->%d" % (k2, m2)))
    for (k, m, p) in e0:
        try:
            B0._corrupted("braid", k, m)
        except BR.PipelineError:
            continue
        out.append(expect_failure(base + ["--corrupt", "braid:%d->%d" % (k, m)], "generator = another braid of the degree at %d->%d" % (k, m)))
        break
    out.append(expect_failure(base + ["--corrupt", "sign:%d->%d" % (ks, ms)], "square scalar flipped at %d->%d" % (ks, ms)))
    # wrong lambda over the polynomial ring (20 section 3.4): the pipeline's own polynomial generator, divided by one
    # variable, must fail to lift over Q[r,t,u]; the generator itself must lift
    path = os.path.join(HERE, "22_data", "brane_%s%s_w%s.json.gz" % (t, rank, node))
    if os.path.exists(path):
        import gzip
        raw = json.load(gzip.open(path, "rt"))
        for key, mm in raw["module_maps"].items():
            (word, mono, cf), = mm["polynomial_generator"]
            params = {v: e for v, e in mono.items() if not v.startswith("x_")}
            if not params:
                continue
            k, m = [int(z) for z in key.split("->")]
            D = B0.Dalg
            lam = D(QQ(cf))
            for v, e in params.items():
                lam *= D(v) ** e
            ok, msg = formal_lift(t, int(rank), int(node), k, m, lam)
            log("CONTROL (positive) generator %s*rho_p of %s lifted over Q[r,t,u]: %s, %s" % (lam, key, ok, msg))
            out.append(dict(control="positive: lambda = %s at %s, over Q[r,t,u]" % (lam, key), lifted=ok, msg=msg))
            v0 = sorted(params)[0]
            ok2, msg2 = formal_lift(t, int(rank), int(node), k, m, lam // D(v0))
            log("CONTROL lambda/%s at %s over Q[r,t,u] -> %s (%s)" % (v0, key, "FAILED as required" if not ok2 else "NOT DETECTED (lifted)", msg2))
            out.append(dict(control="lambda/%s at %s over Q[r,t,u]" % (v0, key), detected=not ok2, msg=msg2))
            break
    json.dump(out, open(os.path.join(HERE, "22_data", "negctrl_%s%s_w%s.json" % (t, rank, node)), "w"), indent=1)
    log("NEGATIVE CONTROLS: %d of %d detected" % (sum(1 for r in out if r.get("detected")), sum(1 for r in out if "detected" in r)))
