"""
31 -- Stage 1, the differential side: what the stored minimal resolution (26_data/kosz26*_CASE.json[.gz]) uses of the
quiver and of the quadratic relations R.

  * types occurring (m_T(h) != 0 for some h) and arrow pairs occurring as components of d, against all types / arrows;
  * every component is c * m * alpha_{TU} (alpha the canonical arrow of 26_koszul4 / 31_prod, m a Laurent monomial):
    the scalars c (parameters 1) and their distribution;
  * VISIBILITY of R: d^2 = 0 says that for every (T, h, i) -> (V, h-2, k) the vector
        ( (C_{TU,h} C_{UV,h-1})_{ik} )_U          (U over the middle vertices of the 2-paths T -> U -> V)
    lies in R(T, V) (relations of B, in the basis of 2-paths).  The span of these vectors is the part of R the resolution
    of L "sees"; it equals R(T, V) iff the cover column K_. e_c (= B^! e_L) is faithful for B^!_2(T, V).  Counted per pair
    against dim R(T, V) = #2-paths - dim B_2(T, V) (ranks of the stored products at parameters 1).

    sage -python 31_dstats.py CASE
Output: 31_data/dstats_CASE.json, log on stdout.
"""
import os
import sys
import json
import time
import importlib
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sage.all import QQ, matrix  # noqa: E402

REL = importlib.import_module("31_rel")
J = importlib.import_module("26_jsonio")
FILES = {"A3_w2": "kosz26_A3_w2.json", "A4_w2": "kosz26_A4_w2.json", "D4_w1": "kosz26L_D4_w1.json.gz",
         "D5_w1": "kosz26_D5_w1.json", "A5_w2": "kosz26_A5_w2.json", "A5_w3": "kosz26L_A5_w3.json.gz",
         "D5_w5": "kosz26L_D5_w5.json.gz"}
T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


def at1_terms(terms, DN):
    out = defaultdict(lambda: QQ(0))
    for t in terms:
        out[(tuple(int(x) for x in t["word"]), tuple(int(t["dots"].get(nm, 0)) for nm in DN))] += QQ(t["coeff"])
    return {k: c for k, c in out.items() if c}


def main():
    case = sys.argv[1]
    W = importlib.import_module("26_whole")
    C = W.Case(case)
    P0, prods = REL.load_parts(case)
    states = P0["states"]
    terms = json.load(open(os.path.join(HERE, "26_data", "terms_%s.json" % case)))
    cover = terms["cover_type"]
    L = importlib.import_module("23_laur")
    L.init([C.t, C.n], states[cover].replace("V", ""))
    DN = list(L.DN)
    arrows = sorted(tuple(x) for x in P0["arrows"])
    alpha1 = {}
    for k, v in P0["arrow_json"].items():
        a, b = (int(x) for x in k.split("->"))
        alpha1[(a, b)] = at1_terms(v, DN)
    F = J.load(os.path.join(HERE, "26_data", FILES[case]))
    summ = {s["id"]: (s["type"], s["h"], s["koszul_index"]) for s in F["summands"]}
    ntypes = len(terms["types"])
    used_types = set(t for (t, h, i) in summ.values())
    log("%s: %d summands, %d components; types occurring %d of %d" % (
        case, len(summ), len(F["differential"]), len(used_types), ntypes))
    # components -> scalars
    blocks = defaultdict(dict)          # (T, U, h) -> {(i, j): c}
    scal = Counter()
    notprop = 0
    used_arrows = set()
    for comp in F["differential"]:
        (T, h, i) = summ[comp["src"]]
        (U, h1, j) = summ[comp["tgt"]]
        assert h1 == h - 1
        e1 = at1_terms(comp["element"], DN)
        a1 = alpha1[(T, U)]
        k0 = next(iter(a1))
        c = e1.get(k0, QQ(0)) / a1[k0]
        if any(e1.get(k, 0) != c * a1.get(k, 0) for k in set(e1) | set(a1)):
            notprop += 1
        blocks[(T, U, h)][(i, j)] = c
        scal[str(abs(c))] += 1
        used_arrows.add((T, U))
    log("components not proportional to the canonical arrow: %d; arrows used %d of %d; |scalars| %s" % (
        notprop, len(used_arrows), len(arrows), scal.most_common(10)))
    dimK = Counter((t, h) for (t, h, i) in summ.values())
    # visibility of R
    V1 = {key: REL.at1(REL.lvec(t)) for key, t in prods.items()}
    del prods
    pairs2 = defaultdict(list)
    for (T1, T2, T3) in V1:
        pairs2[(T1, T3)].append(T2)
    vis = Counter()
    vis_short = Counter()
    for (T, V), mids in sorted(pairs2.items()):
        vecs = [V1[(T, U, V)] for U in mids]
        b2 = REL.rank_of([v for v in vecs if v]) if any(vecs) else 0
        dimR = len(mids) - b2
        if dimR == 0:
            vis["no relation"] += 1
            continue
        rows = []
        hs = sorted(set(h for (t, h) in dimK if t == T))
        for h in hs:
            if h < 2:
                continue
            mats = []
            for U in mids:
                B1 = blocks.get((T, U, h), {})
                B2 = blocks.get((U, V, h - 1), {})
                M = defaultdict(lambda: QQ(0))
                for (i, j), c in B1.items():
                    for (j2, k), c2 in B2.items():
                        if j2 == j:
                            M[(i, k)] += c * c2
                mats.append(M)
            keys = set(k for M in mats for k in M)
            for ik in keys:
                rows.append({u: mats[u].get(ik, QQ(0)) for u in range(len(mids)) if mats[u].get(ik, QQ(0))})
        rv = REL.rank_of(rows) if rows else 0
        tag = "T=V" if T == V else "T!=V"
        if rv == dimR:
            vis["%s: all of R seen" % tag] += 1
        elif rv == 0:
            vis["%s: nothing seen" % tag] += 1
        else:
            vis["%s: part seen" % tag] += 1
        vis_short["%s dimR=%d seen=%d" % (tag, dimR, rv)] += 1
    log("visibility of R per pair: %s" % dict(vis))
    log("   by (dim R, seen): %s" % sorted(vis_short.items()))
    json.dump(dict(case=case, summands=len(summ), components=len(F["differential"]), types=ntypes,
                   types_used=len(used_types), arrows=len(arrows), arrows_used=len(used_arrows),
                   scalars=dict(scal), notprop=notprop, visibility=dict(vis), visibility_detail=dict(vis_short)),
              open(os.path.join(HERE, "31_data", "dstats_%s.json" % case), "w"))


if __name__ == "__main__":
    main()
