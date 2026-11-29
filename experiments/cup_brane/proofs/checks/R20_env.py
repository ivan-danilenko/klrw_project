"""
R20 -- envelopes and whole brane of a stored brane (15_load: 12_lib tree envelopes with the brane's chains), at every
class of states, with the referee's own e(s)C (klrw braids_by_states basis), own Singular script, own state classes.

  * per envelope S_k and class s: H_h(e(s) S_k) = 0 for h >= 1?  (parameters 1 and R_pol); dim H_0 and its q-degrees
    (parameters 1); Euler-characteristic check  sum_h (-1)^h HS(C_h) == HS(H_0)  (q-grading, dots of degree 2);
  * --whole: the total complex of the whole stored brane (all orders), vertices (k, U), hdeg |J_k| + |U|.

    sage -python R20_env.py 15_data/brane_A3_w2.json [--whole] [--envs 0,1] [--modes one,formal] [--sample N]
"""
import os
import sys
import json
import random
import importlib
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R20_lib as R  # noqa: E402
from sage.all import ZZ, PolynomialRing, LaurentPolynomialRing  # noqa: E402
LD = importlib.import_module("15_load")
from degree_model import edges as dynkin_edges  # noqa: E402

log = R.log
LQ = LaurentPolynomialRing(ZZ, "q")
qq = LQ.gen()


def qdeg(gr, g):
    return gr.vec(g)[gr.qi] if not isinstance(g, int) else 0


def euler(E, K, gr, shift):
    chi = LQ(0)
    for h in E.hs:
        for (V, b) in E.basis[h]:
            chi += (-1) ** h * qq ** (qdeg(gr, K.braid_degree(b)) + shift(V))
    return chi


def h0_series(E, K, gr, res):
    hs = LQ(0)
    for j, dg in res["kb"]:
        V, b = E.basis[0][j]
        hs += qq ** (qdeg(gr, K.braid_degree(b)) + 2 * dg)
    return hs


def main():
    path = sys.argv[1]
    args = sys.argv[2:]
    whole = "--whole" in args
    fast = "--fast" in args
    modes = ["one", "formal"]
    envs = None
    sample = None
    must = None
    for i, a in enumerate(args):
        if a == "--modes":
            modes = args[i + 1].split(",")
        if a == "--envs":
            envs = [int(x) for x in args[i + 1].split(",")]
        if a == "--sample":
            sample = int(args[i + 1])
        if a == "--state":
            must = args[i + 1]
    br = LD.load_brane(path)
    ctx, env, g, ideal = br["ctx"], br["env"], br["g"], br["ideal"]
    K = ctx.KLRW
    gr = R.Grad(K)
    raw = br["raw"]
    E_adj = dynkin_edges(list(raw["cartan"]))
    # all states and classes
    e0 = env[0].state(frozenset())
    blacks = [x for x in e0 if not x.is_framing()]
    reds = [x for x in e0 if x.is_framing()]
    states = R.all_states(K, blacks, reds)
    classes = R.isomorphic_classes(states, E_adj, None)
    reps = [min(c, key=str) for c in classes]
    log("%s: %d states, %d classes" % (os.path.basename(path), len(states), len(classes)))
    if sample and sample < len(reps):
        pick = random.Random(11).sample(range(len(reps)), sample)
        if must is not None:
            j = [i for i, c in enumerate(classes) if any(str(x) == must for x in c)]
            assert j, must
            if j[0] not in pick:
                pick.append(j[0])
        reps = [reps[i] for i in pick]
    m = len(blacks)
    tag = os.path.basename(path).replace(".json", "").replace("brane_", "")
    out = {}

    def vshift(k):
        """q-part of D_k(U) with D_k(empty) = 0"""
        cache = {frozenset(): 0}

        def f(U):
            if U in cache:
                return cache[U]
            for U2, x in env[k].d(U).items():
                if len(U2) == len(U) - 1:
                    cache[U] = f(U2) + qdeg(gr, x.degree(check_if_homogeneous=True))
                    return cache[U]
            raise ValueError
        return f
    if not whole:
        for k in sorted(env):
            if envs is not None and k not in envs:
                continue
            S = env[k]
            sh = vshift(k)
            summ = {md: dict(nonexact=[], h0=[]) for md in modes}
            for s in reps:
                E = R.FreeCx(K, list(S.vertices()), len, S.state, S.d, s, fast=fast)
                for md in modes:
                    res = R.run_singular(R.exactness_script(E, md))
                    if res.get("error"):
                        log("   singular error", res["error"][:300])
                    ok = all(res["H"].values())
                    if not all(res["dsq"].values()):
                        log("   d^2 != 0 at", s)
                    if not ok:
                        summ[md]["nonexact"].append((str(s), sorted(h for h, v in res["H"].items() if not v)))
                    if md == "one":
                        chi = euler(E, K, gr, sh)
                        hs = h0_series(E, K, gr, res) if res["vdim"] and res["vdim"] > 0 else LQ(0)
                        lhs = hs * (1 - qq ** 2) ** m
                        if res["vdim"]:
                            summ[md]["h0"].append((str(s), res["vdim"], str(hs)))
                        if lhs != chi:
                            log("   EULER MISMATCH at S_%d %s: (1-q^2)^m HS(H_0) = %s, chi = %s" % (k, s, lhs, chi))
                            summ[md].setdefault("euler_mismatch", []).append(str(s))
            for md in modes:
                log("S_%d (left %s, right %s) [%s]: classes non-exact in degrees >= 1: %d %s; H_0 != 0 at %d classes %s; euler mismatches %s" % (
                    k, S.left, S.right, md, len(summ[md]["nonexact"]),
                    sorted(set(h for _, hs in summ[md]["nonexact"] for h in hs)), len(summ[md]["h0"]),
                    summ[md]["h0"] if md == "one" else "", len(summ[md].get("euler_mismatch", []))))
            out[k] = summ
        json.dump(out, open(os.path.join(HERE, "R20_logs", "env_%s.json" % tag), "w"), indent=1, default=str)
    else:
        outs = defaultdict(list)
        for (k, mm) in g:
            outs[k].append(mm)
        verts = [(k, U) for k in sorted(env) for U in env[k].vertices()]

        def d(V):
            k, U = V
            r = {(k, U2): x for U2, x in env[k].d(U).items()}
            for mm in outs[k]:
                for U2, x in g[(k, mm)].get(U, {}).items():
                    r[(mm, U2)] = x
            return r

        def st(V):
            return env[V[0]].state(V[1])

        def hd(V):
            return len(ideal[V[0]]) + len(V[1])
        summ = {md: dict(nonexact=[], h0=[]) for md in modes}
        for s in reps:
            E = R.FreeCx(K, verts, hd, st, d, s, fast=fast)
            for md in modes:
                res = R.run_singular(R.exactness_script(E, md), timeout=3000)
                if res.get("error"):
                    log("   singular error", res["error"][:300])
                if not all(res["dsq"].values()):
                    log("   D^2 != 0 at", s)
                ok = all(res["H"].values())
                if not ok:
                    summ[md]["nonexact"].append((str(s), sorted(h for h, v in res["H"].items() if not v)))
                if res["vdim"]:
                    kbq = None
                    if md == "one" and res["vdim"] > 0:
                        kbq = str(h0_series(E, K, gr, res))
                    summ[md]["h0"].append((str(s), res["vdim"], kbq))
            log("   class %s done: %s" % (s, {md: (summ[md]["nonexact"][-1:] if summ[md]["nonexact"] and summ[md]["nonexact"][-1][0] == str(s) else "exact>0") for md in modes}))
        for md in modes:
            log("WHOLE BRANE [%s]: classes non-exact in degrees >= 1: %d (degrees %s); H_0 != 0 at %d classes: %s" % (
                md, len(summ[md]["nonexact"]), sorted(set(h for _, hs in summ[md]["nonexact"] for h in hs)),
                len(summ[md]["h0"]), summ[md]["h0"] if md == "one" else ""))
        json.dump(summ, open(os.path.join(HERE, "R20_logs", "whole_%s.json" % tag), "w"), indent=1, default=str)
    log("DONE")


if __name__ == "__main__":
    main()
