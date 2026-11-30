"""
28 -- the minimal resolution inside klrw's OWN link-homology interface (no glue/patches.py): the unknot (bridge number 1,
empty braid) and the 2-component unlink (bridge number 2, empty braid), as klrw.bridge_links computes them --
KLRWPerfectComplexToEbrane_Homset(cup, EBrane(lambda)) and KLRWPerfectComplexToEbrane_Homset(cup @ cup,
EBrane(lambda, lambda)) -- with
  * the brane (22_data/brane_*.json.gz, read by 22_load.to_klrw, polynomial algebra over Q), and
  * the minimal resolution, exported as the state complex P^st = P (+) Q (28_load.MinRes.state_complex) and corrected by
    the adapter: minus the classes of Q (summands at cover states on which g acts by 0; for exterior products the
    summands (i, k) at cover states on which g_i (x) g_k acts by 0).
Prints chain ranks, homology, time and memory for both.  (klrw's BraidingFunctor is not run: it needs a Gurobi
replacement / the Laurent dot algebra, both only through glue/patches.py, which this front does not install.)

    sage -python 28_klrw_unknot.py MINRES_FILE BRANE_FILE [--unlink] [--only brane|minres]
"""
import os
import sys
import json
import time
import resource
import importlib
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
LD = importlib.import_module("28_load")
HM = importlib.import_module("28_hom")
L22 = importlib.import_module("22_load")
log = LD.log

from sage.all import QQ, RootSystem  # noqa: E402
from klrw.simple_module import EBrane, KLRWPerfectComplexToEbrane_Homset  # noqa: E402


def rss_gb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / (1 << 30) if sys.platform == "darwin" else r / (1 << 20)


def klrw_hom(cx, eb):
    H = KLRWPerfectComplexToEbrane_Homset(cx, eb)
    hom = H.homology(base_ring=QQ)
    raw = {(int(gr[0]), int(gr[1])): int(g.ngens()) for gr, g in hom.items() if g.ngens()}
    chain = {(int(gr[0]), int(gr[1])): len(rk) for gr, rk in H._relevant_indices_.items()}
    return chain, raw


if __name__ == "__main__":
    mpath, bpath = sys.argv[1], sys.argv[2]
    unlink = "--unlink" in sys.argv
    only = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None
    out = {}
    # --- the brane, klrw only (22's loader)
    t0 = time.time()
    B = L22.load(bpath)
    CB = L22.to_klrw(B)
    raw = B["raw"]
    lam = RootSystem(raw["cartan"]).weight_lattice().fundamental_weight(raw["kL"])
    nB = int(sum(r for _, r in CB.component_rank_iter()))
    chain, hom = klrw_hom(CB, EBrane(lam))
    tB = time.time() - t0
    log("BRANE %s (%d state projectives): klrw Hom(cup, cap): chain %s, homology %s [%.1fs]" % (
        os.path.basename(bpath), nB, dict(sorted(chain.items())), HM.poly(hom), tB))
    out["brane_unknot"] = dict(projectives=nB, chain={str(k): v for k, v in chain.items()},
                               homology={str(k): v for k, v in hom.items()}, seconds=tB)
    # --- the minimal resolution through the adapter
    t0 = time.time()
    R = LD.load(mpath)
    gr = R.gradings(fast=True)
    cx, pos, mdeg = R.state_complex()
    nM = int(sum(r for _, r in cx.component_rank_iter()))
    E = HM.EBraneModule(R)
    chainM, homM = klrw_hom(cx, E.ebrane)
    direct = HM.hom_to_ebrane(R, R.ctx.point(), E)
    junk = defaultdict(int)
    for i, bd in direct["junk"].items():
        junk[bd] += 1
    corr = {k: homM.get(k, 0) - junk.get(k, 0) for k in set(homM) | set(junk)}
    corr = {k: v for k, v in corr.items() if v}
    tM = time.time() - t0
    log("MINRES %s (%d summands, exported as P^st): klrw Hom(P^st, cap): chain %s, homology %s; Q-classes %s; corrected "
        "%s; = brane: %s [%.1fs]" % (os.path.basename(mpath), nM, dict(sorted(chainM.items())), HM.poly(homM),
                                     dict(junk), HM.poly(corr), corr == hom, tM))
    out["minres_unknot"] = dict(summands=nM, chain={str(k): v for k, v in chainM.items()},
                                homology={str(k): v for k, v in corr.items()}, junk={str(k): v for k, v in junk.items()},
                                equal_brane=(corr == hom), seconds=tM)
    if unlink:
        # 2-component unlink: cup @ cup, cap = EBrane(lambda, lambda)
        t0 = time.time()
        if only == "minres":
            # the brane's value from the polynomial identity Hom(cup@cup, cap@cap) = Hom(cup, cap)^2 is NOT used; the
            # comparison value is read from an earlier --only brane record
            prev = [json.loads(l) for l in open(os.path.join(HERE, "28_data", "klrw_unknot.jsonl"))
                    if json.loads(l).get("brane") == bpath and "unlink" in json.loads(l)]
            hom2 = {tuple(int(x) for x in k.strip("()").split(",")): v for k, v in prev[-1]["unlink"]["brane"]["homology"].items()}
            n2, tB2 = prev[-1]["unlink"]["brane"]["projectives"], prev[-1]["unlink"]["brane"]["seconds"]
            chain2 = {}
        else:
            CB2 = CB @ CB
            n2 = int(sum(r for _, r in CB2.component_rank_iter()))
            chain2, hom2 = klrw_hom(CB2, EBrane(lam, lam))
            tB2 = time.time() - t0
        log("BRANE @ BRANE (%d projectives): klrw Hom(cup@cup, cap@cap): chain %s, homology %s [%.1fs]" % (
            n2, dict(sorted(chain2.items())), HM.poly(hom2), tB2))
        out["unlink"] = dict(brane=dict(projectives=n2, homology={str(k): v for k, v in hom2.items()}, seconds=tB2))
        if only == "brane":
            unlink = False
    if unlink:
        t0 = time.time()
        cx2 = cx @ cx
        m2 = int(sum(r for _, r in cx2.component_rank_iter()))
        chainM2, homM2 = klrw_hom(cx2, EBrane(lam, lam))
        # adapter for the exterior product: Q-classes of P^st (x) P^st at cover states = pairs (i, k) with g_i e L = 0 or
        # g_k e L = 0 (the cover states of EBrane(lambda, lambda) are concatenations of cover states)
        rel = [i for i, s in enumerate(R.summands) if s["state"] in E.cover_states]
        junk2 = defaultdict(int)
        for i in rel:
            for k in rel:
                if direct["gscal"][i] == 0 or direct["gscal"][k] == 0:
                    bi = (R.summands[i]["h"] + R.summands[i]["eq"] + R.summands[k]["h"] + R.summands[k]["eq"],
                          R.summands[i]["eq"] + R.summands[k]["eq"])
                    junk2[bi] += 1
        corr2 = {k: homM2.get(k, 0) - junk2.get(k, 0) for k in set(homM2) | set(junk2)}
        corr2 = {k: v for k, v in corr2.items() if v}
        tM2 = time.time() - t0
        log("MINRES @ MINRES (%d summands of P^st @ P^st): klrw Hom: chain %s, homology %s; Q-classes %s; corrected %s; "
            "= brane: %s [%.1fs]" % (m2, dict(sorted(chainM2.items())), HM.poly(homM2), dict(junk2), HM.poly(corr2),
                                     corr2 == hom2, tM2))
        out["unlink"] = dict(brane=dict(projectives=n2, homology={str(k): v for k, v in hom2.items()}, seconds=tB2),
                             minres=dict(summands=m2, homology={str(k): v for k, v in corr2.items()}, seconds=tM2,
                                         equal_brane=(corr2 == hom2)))
    log("max RSS %.2f GB" % rss_gb())
    out["max_rss_gb"] = rss_gb()
    with open(os.path.join(HERE, "28_data", "klrw_unknot.jsonl"), "a") as fh:
        fh.write(json.dumps(dict(minres=mpath, brane=bpath, **out), default=int) + "\n")
