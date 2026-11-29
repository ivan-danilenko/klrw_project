"""
R21b (referee of 21 section 7.3) -- where does the stored minimal complex differ from the brane restricted to the
surviving summands?  A support test of the one-step formula d_min = d_SS - d_{S,X} U d_{Y,S}.

    sage -python R21b_onestep.py

The brane is loaded with the project loader 15_load (front 15; nothing of 21 is used).  For surviving summands a, b
(h(a) = h(b) + 1) put  r_ab = g_a d_brane(v(a) -> v(b)) g_b  (Laurent ring, klrw products via R21b_minres) and
Delta_ab = d_min(a -> b) - r_ab.  The one-step formula predicts: Delta_ab != 0 only if there are vertices v_Y, v_X
with cancelled summands, h(v_Y) = h(v_X) + 1, a brane component v_Y -> v_X, and brane components v(a) -> v_X and
v_Y -> v(b).  Also reported: in how many components the stored Laurent monomials agree exactly with the brane's own
parameter monomials (no correction).
"""
import os
import sys
import json
import importlib
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
M = importlib.import_module("R21b_minres")
LD = importlib.import_module("15_load")
from sage.all import QQ  # noqa: E402

log = M.log


def to_laurent(el):
    out = defaultdict(lambda: defaultdict(lambda: QQ(0)))
    names = [str(v) for v in el.parent().base().gens()]
    assert names == M.NAMES, (names, M.NAMES)
    for b, poly in el:
        b2 = M.K.KLRWBraid._element_constructor_(M.state(" ".join(repr(z) for z in b.right_state())), tuple(b.word()))
        for exp, c in poly.dict().items():
            out[(b2, tuple(exp[i] for i in M.DIDX))][tuple(exp[i] for i in M.PIDX)] += QQ(c)
    return M.clean(out)


def main():
    br = LD.load_brane(os.path.join(HERE, "15_data", "brane_A3_w2.json"))
    env, gm, ideal = br["env"], br["g"], br["ideal"]
    verts = [(k, U) for k in sorted(env) for U in env[k].vertices()]
    hv = {(k, U): len(ideal[k]) + len(U) for (k, U) in verts}
    comp = {}
    for k in sorted(env):
        for U in env[k].vertices():
            for U2, x in env[k].d(U).items():
                comp[((k, U), (k, U2))] = x
    for (k, m), G in gm.items():
        for U, row in G.items():
            for U2, x in row.items():
                comp[((k, U), (m, U2))] = x
    log("brane: %d vertices, %d components" % (len(verts), len(comp)))
    out_of = defaultdict(set)
    for (a, b) in comp:
        out_of[a].add(b)
    d = json.load(open(os.path.join(HERE, "21_data", "minres_A3_w2.json")))
    S = {s["id"]: s for s in d["summands"]}
    ids = sorted(S)
    vkey = {}
    byname = {(k, tuple(sorted(U))): (k, U) for (k, U) in verts}
    for a in ids:
        vkey[a] = byname[(S[a]["envelope"], tuple(S[a]["vertex"]))]
    st_ok = sum(1 for a in ids if M.state(S[a]["state"]) == M.state(" ".join(repr(z) for z in env[vkey[a][0]].state(vkey[a][1]))))
    log("summands mapped to brane vertices: %d; states agree: %d" % (len(ids), st_ok))
    g = {a: M.parse(S[a]["idempotent"]) for a in ids}
    dmin = defaultdict(dict)
    for c in d["differential"]:
        dmin[c["src"]][c["tgt"]] = M.parse(c["element"])
    # vertices with cancelled summands: fewer survivors than summands (number of summands from top_A3_w2.json)
    top = json.load(open(os.path.join(HERE, "21_data", "top_A3_w2.json")))
    nsum = {(v["k"], tuple(sorted(v["U"]))): len(v["summands"]) for v in top["vertex_summands"]}
    surv = Counter((S[a]["envelope"], tuple(S[a]["vertex"])) for a in ids)
    lost = set(byname[key] for key, n in nsum.items() if surv.get(key, 0) < n)
    log("vertices with cancelled summands: %d" % len(lost))
    pivpairs = [(y, x) for (y, x) in comp if y in lost and x in lost and hv[y] == hv[x] + 1]
    log("candidate pivot vertex pairs (brane component between two such vertices, h down by 1): %d" % len(pivpairs))
    byh = defaultdict(list)
    for a in ids:
        byh[S[a]["h"]].append(a)
    same, changed, created, killed, unexplained = 0, 0, 0, 0, []
    negc = Counter()
    for a in ids:
        for b in byh.get(S[a]["h"] - 1, []):
            key = (vkey[a], vkey[b])
            r = M.mul(M.mul(g[a], to_laurent(comp[key])), g[b]) if key in comp else {}
            x = dmin[a].get(b, {})
            if not r and not x:
                continue
            delta = M.add(x, r, -1)
            negx = any(e < 0 for P in x.values() for pp in P for e in pp)
            if not delta:
                same += 1
                negc["uncorrected, negative exponent" if negx else "uncorrected, polynomial"] += 1
                continue
            if x:
                negc["corrected, negative exponent" if negx else "corrected, polynomial"] += 1
            if r and x:
                changed += 1
            elif x:
                created += 1
            else:
                killed += 1
            ok = any(vX in out_of[vkey[a]] and vkey[b] in out_of[vY] for (vY, vX) in pivpairs)
            if not ok:
                unexplained.append((a, b))
    log("pairs of surviving summands: d_min = restricted brane component exactly (Laurent ring): %d" % same)
    log("  corrected: changed %d, created (no brane component) %d, removed (d_min = 0) %d; total %d" % (
        changed, created, killed, changed + created + killed))
    log("  stored components by (corrected?, Laurent exponents): %s" % dict(negc))
    log("  corrections NOT explained by a candidate pivot pair (support test of the one-step formula): %d %s" % (
        len(unexplained), unexplained[:10]))


if __name__ == "__main__":
    main()
