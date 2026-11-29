"""
22 -- regression: a pipeline brane (22 file, built with the chains of a stored brane) against the stored brane of
15 (15_data/brane_*.json, the branes of 20's five cases): are they equal up to gauge?

    sage -python 22_compare.py 22_data/brane_<tag>.json.gz 15_data/brane_<case>.json

Tests (all at parameters 1, i.e. over the Laurent ring by 20 Lemma 1.1, unless said):
  (a) module maps: for every adjacent pair the two generators G(0 -> 0) are one term each on the same braid rho_p;
      their ratio (a Laurent monomial times a rational number) is reported;
  (b) square invariants c_kl c_lm / (c_kl' c_l'm) of the two branes agree on every incomparable square;
  (c) every first-order component: g_pipeline - a * g_stored = d_k h - h d_m for an explicit h, constructed vertex by
      vertex (a = the ratio of (a) at parameters 1); the identity is then re-checked by direct composition.
(a) + (b) + 20 Prop. 7.1 + the vanishing of the ambiguity / obstruction groups computed in 20 section 4 for these
five branes give gauge equivalence of the whole twisted complexes; (c) is a direct check at first order.
"""
import os
import sys
import json
import time
import gzip
import importlib
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
BR = importlib.import_module("22_brane")
LD15 = importlib.import_module("15_load")
F = BR.F
MM = BR.MM
log = BR.log
from sage.all import matrix, vector, QQ  # noqa: E402


def load_into(B, raw):
    """our file's components as klrw elements in the algebra of the Brane B (same chains / numbering)"""
    K, D = B.K, B.Dalg
    proj = raw["projectives"]
    g = defaultdict(lambda: defaultdict(dict))
    for s, t, terms in raw["differential"]:
        S, T = proj[s], proj[t]
        if S["k"] == T["k"]:
            continue
        k, m = S["k"], T["k"]
        U, U2 = frozenset(S["U"]), frozenset(T["U"])
        x = K.zero()
        for word, mono, cf in terms:
            b = B.K.KLRWBraid._element_constructor_(B.env[m].state(U2), tuple(word))
            assert b.left_state() == B.env[k].state(U)
            c = D(QQ(cf))
            for v, e in mono.items():
                c *= D(v) ** e
            x += K.term(b, c)
        g[(k, m)][U][U2] = x
    return {km: dict(v) for km, v in g.items()}


def one_term(x):
    ts = list(x)
    assert len(ts) == 1, "generator is not one term"
    b, cf = ts[0]
    (e, c), = list(cf.iterator_exp_coeff())
    return b, e, QQ(c)


def homotopy_test(B, k, m, delta):
    """find h with delta = d_k h - h d_m (first order, parameters 1), vertex by vertex; returns (ok, nterms, message)"""
    sp, K = B.sp, B.K
    Sk, Sm = B.env[k], B.env[m]
    c = F.vsub(B.pot[k], B.pot[m])
    H = {}
    for U in B.sources(k):
        # equation at U:  sum_U2 h(U -> U2) d_m(U2 -> w) = sum_U' d_k(U -> U') h(U' -> w) - delta(U -> w)
        rhs = defaultdict(lambda: QQ(0))
        for Up, y in Sk.d(U).items():
            for w, z in H.get(Up, {}).items():
                for kk, v in sp.coords(y * z).items():
                    rhs[(w, kk)] += v
        for w, z in delta.get(U, {}).items():
            for kk, v in sp.coords(z).items():
                rhs[(w, kk)] -= v
        rhs = {a: v for a, v in rhs.items() if v}
        if not rhs:
            continue
        unknowns = []
        for U2 in B.verts_of_size(m, len(U) + 1):
            R = F.vadd(F.vsub(B.D(k, U), B.D(m, U2)), c)
            for a in sp.piece(Sk.state(U), Sm.state(U2), R):
                unknowns.append((U2, a))
        keys, cols = {}, []
        for (U2, a) in unknowns:
            col = {}
            for w, y in Sm.d(U2).items():
                for kk, v in sp.coords(a * y).items():
                    i = keys.setdefault((w, kk), len(keys))
                    col[i] = col.get(i, 0) + v
            cols.append(col)
        for kk in rhs:
            keys.setdefault(kk, len(keys))
        M = matrix(QQ, len(keys), max(len(unknowns), 1), sparse=True)
        for j, col in enumerate(cols):
            for i, v in col.items():
                if v:
                    M[i, j] = v
        bb = vector(QQ, len(keys), sparse=True)
        for kk, v in rhs.items():
            bb[keys[kk]] = v
        try:
            x = M.solve_right(bb)
        except ValueError:
            return False, 0, "no homotopy at U = %s" % sorted(U)
        row = defaultdict(lambda: K.zero())
        for (U2, a), xi in zip(unknowns, x):
            if xi:
                row[U2] += xi * a
        H[U] = {U2: e for U2, e in row.items() if not e.is_zero()}
    # direct re-check of delta = d_k h - h d_m at every source (parameters 1)
    bad = 0
    for U in B.sources(k):
        acc = defaultdict(lambda: QQ(0))
        for Up, y in Sk.d(U).items():
            for w, z in H.get(Up, {}).items():
                for kk, v in sp.coords(y * z).items():
                    acc[(w, kk)] += v
        for U2, y in H.get(U, {}).items():
            for w, z in Sm.d(U2).items():
                for kk, v in sp.coords(y * z).items():
                    acc[(w, kk)] -= v
        for w, z in delta.get(U, {}).items():
            for kk, v in sp.coords(z).items():
                acc[(w, kk)] -= v
        bad += any(v for v in acc.values())
    nt = sum(len(list(x)) for r in H.values() for x in r.values())
    return bad == 0, nt, "h has %d terms; direct re-check: %s" % (nt, "pass" if bad == 0 else "FAIL at %d" % bad)


if __name__ == "__main__":
    ours, stored = sys.argv[1], sys.argv[2]
    t0 = time.time()
    raw = json.load(gzip.open(ours, "rt"))
    t, rank, node = raw["case"]
    B = BR.Brane(t, rank, node, chains=stored)
    B.module_maps()        # recomputes potentials and generators (needed for the degree classes)
    gO = load_into(B, raw)
    st = LD15.load_brane(stored)
    gS = {}
    for (k, m), G in st["g"].items():
        # rebuild in B's algebra from the JSON terms (same chains and numbering)
        rec = st["raw"]["components"]["%d->%d" % (k, m)]
        gS[(k, m)] = LD15.build_map(B.ctx, B.env[k], B.env[m], rec["terms_list"])
    names = list(B.Dalg.variable_names())
    fmt = lambda e: "*".join(("%s^%d" % (n, a) if a != 1 else n) for n, a in zip(names, e) if a) or "1"
    res = dict(ours=ours, stored=stored, edges={}, squares=[], homotopy={})
    log("== %s vs %s" % (os.path.basename(ours), os.path.basename(stored)))
    ratio1 = {}
    okA = True
    for (k, m, p) in B.edges:
        bo, eo, co = one_term(gO[(k, m)][frozenset()][frozenset()])
        bs, es, cs = one_term(gS[(k, m)][frozenset()][frozenset()])
        same = (bo == bs)
        okA &= same
        ratio1[(k, m)] = co / cs
        diff = tuple(a - b for a, b in zip(eo, es))
        res["edges"]["%d->%d" % (k, m)] = dict(same_braid=same, ratio_scalar=str(co / cs),
                                               ours_monomial=fmt(eo), stored_monomial=fmt(es))
        log("   S_%d -> S_%d (p = %s): same braid %s; ours %s*%s, stored %s*%s" % (k, m, p, same, co, fmt(eo), cs, fmt(es)))
    okB = True
    for sq in B.squares:
        k, (ma, mb), n = sq["top"], sq["mids"], sq["bottom"]
        io = ratio1[(k, ma)] * ratio1[(ma, n)] / (ratio1[(k, mb)] * ratio1[(mb, n)])
        # equal square invariants <=> the products of the ratios along the two paths agree
        ok = (io == 1)
        okB &= ok
        res["squares"].append(dict(top=k, mids=[ma, mb], bottom=n, ratio_of_path_ratios=str(io), equal=ok))
        log("   square S_%d -> {S_%d, S_%d} -> S_%d: ratio of the path ratios %s (1 = equal invariants)" % (k, ma, mb, n, io))
    okC = True
    for (k, m, p) in B.edges:
        a = ratio1[(k, m)]
        delta = defaultdict(dict)
        for U in set(gO[(k, m)]) | set(gS[(k, m)]):
            for U2 in set(gO[(k, m)].get(U, {})) | set(gS[(k, m)].get(U, {})):
                x = gO[(k, m)].get(U, {}).get(U2, B.K.zero()) - a * gS[(k, m)].get(U, {}).get(U2, B.K.zero())
                if B.sp.coords(x):
                    delta[U][U2] = x
        ok, nt, msg = homotopy_test(B, k, m, dict(delta))
        okC &= ok
        res["homotopy"]["%d->%d" % (k, m)] = dict(ok=ok, terms=nt, msg=msg)
        log("   first order S_%d -> S_%d: g_pipeline - (%s) g_stored = d h - h d at parameters 1: %s (%s)" % (k, m, a, ok, msg))
    res["summary"] = dict(same_generators=okA, same_square_invariants=okB, first_order_homotopic=okC,
                          seconds=round(time.time() - t0))
    log("SUMMARY: generators on the same braid: %s; square invariants equal: %s; every first-order component homotopic to "
        "a scalar multiple of the stored one: %s [%.0fs]" % (okA, okB, okC, time.time() - t0))
    tag = os.path.basename(ours).replace("brane_", "").replace(".json.gz", "")
    json.dump(res, open(os.path.join(HERE, "22_data", "compare_%s.json" % tag), "w"), indent=1)
