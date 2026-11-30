"""
28 -- Ext^*(L, L) = H(Hom_A(P_., L)) from a stored complex (minimal resolution or brane), L = klrw's E-brane EBrane(omega)
(the cap of klrw.bridge_links, = the cup).  Gradings without klrw (28_load.FastDegree, validated on the small files);
klrw products only for the action of the idempotents and of the entries between summands at cover states.  Compared with
the prediction P28.2: the homology is sum_mu q^{-2(rho, omega - mu)} (mu over the weights of V(omega)), all in t-degree 0.

    python3 22_watch.py --mem-gb 4 --timeout 3600 --log 28_logs/extLL_D5_w5.log -- sage -python 28_extLL.py 26_data/kosz26L_D5_w5.json.gz
    sage -python 28_extLL.py 22_data/brane_D4_w1_stored.json.gz --brane
"""
import os
import sys
import json
import time
import resource
import importlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
LD = importlib.import_module("28_load")
HM = importlib.import_module("28_hom")
log = LD.log

from sage.all import QQ, ZZ, RootSystem, matrix, LaurentPolynomialRing  # noqa: E402


def predicted(cartan, node):
    """sum over the weights mu of V(omega_node) of q^{-2(rho, omega - mu)}: dict {(0, -2i): number}"""
    Phi = RootSystem(cartan)
    W = Phi.weight_lattice()
    I = list(Phi.index_set())
    Ci = matrix(QQ, Phi.cartan_type().cartan_matrix()).inverse()
    lam = W.fundamental_weight(node)
    out = {}
    for mu in lam.orbit():
        diff = lam - mu
        c = matrix(QQ, [[diff.coefficient(i) for i in I]])
        ht = int(sum((c * Ci)[0]))      # (rho, omega - mu) = height of omega - mu in simple roots
        out[(0, -2 * ht)] = out.get((0, -2 * ht), 0) + 1
    return out


def rss_gb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / (1 << 30) if sys.platform == "darwin" else r / (1 << 20)


if __name__ == "__main__":
    path = sys.argv[1]
    args = sys.argv[2:]
    brane = "--brane" in args
    t0 = time.time()
    R = LD.load(path, brane=brane)
    tl = time.time() - t0
    st = R.stats()
    log("%s: %s [load %.1fs, max RSS %.2f GB]" % (os.path.basename(path), json.dumps(st), tl, rss_gb()))
    t1 = time.time()
    gr = R.gradings(fast=True)
    ok = not (gr["inhomogeneous"] or gr["missing"] or gr["inconsistent"] or gr["linearity_violations"] or gr["brane_eq_mismatch"])
    offs = {}
    for o in gr["offsets"].values():
        offs[o] = offs.get(o, 0) + 1
    log("gradings (combinatorial degrees, propagation from the cover): inhomogeneous %d, unreached %d, inconsistent %d, "
        "linearity violations %d, brane eq mismatches %d -> %s; offsets o_T: %s [%.1fs]" % (
            len(gr["inhomogeneous"]), len(gr["missing"]), len(gr["inconsistent"]), len(gr["linearity_violations"]),
            len(gr["brane_eq_mismatch"]), "PASS" if ok else "FAIL", dict(sorted(offs.items())), time.time() - t1))
    assert ok
    pred = predicted(R.cartan, R.node)
    log("prediction P28.2: %s = %s" % (dict(sorted(pred.items())), HM.poly(pred)))
    E = HM.EBraneModule(R)
    log("klrw E-brane %s: %d cover states; summands at cover states: %d" % (
        E.ebrane, len(E.cover_states), sum(1 for s in R.summands if s["state"] in E.cover_states)))
    results = {}
    for name, pt in (("parameters 1", R.ctx.point()), ("random point (seed 7)", R.ctx.point(seed=7))):
        t2 = time.time()
        res = HM.hom_to_ebrane(R, pt, E)
        results[name] = res
        log("%s: Hom(P, L): %d summands at cover states, %d with g L != 0 (types %s); chain ranks %s; non-zero "
            "differential entries %d; homology %s = %s; equals prediction: %s [%.1fs, %d klrw products]" % (
                name, res["relevant"], sum(res["chain"].values()), res["by_type"], dict(sorted(res["chain"].items())),
                res["nonzero_differential"], dict(sorted(res["homology"].items())), HM.poly(res["homology"]),
                res["homology"] == pred, time.time() - t2, R.ctx.nprod))
    tot = time.time() - t0
    log("total %.1fs, max RSS %.2f GB" % (tot, rss_gb()))
    rec = dict(file=path, kind=R.kind, case=R.case, stats=st, prediction={str(k): v for k, v in pred.items()},
               homology={n: {str(k): v for k, v in r["homology"].items()} for n, r in results.items()},
               chain={n: {str(k): v for k, v in r["chain"].items()} for n, r in results.items()},
               nonzero_differential={n: r["nonzero_differential"] for n, r in results.items()},
               equal_prediction={n: r["homology"] == pred for n, r in results.items()},
               load_seconds=tl, total_seconds=tot, max_rss_gb=rss_gb(), klrw_products=R.ctx.nprod)
    with open(os.path.join(HERE, "28_data", "extLL.jsonl"), "a") as fh:
        fh.write(json.dumps(rec) + "\n")
