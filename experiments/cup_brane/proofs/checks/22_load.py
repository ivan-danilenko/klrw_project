"""
22 -- LOADER for the brane files of 22_brane.py, with an independent re-verification from the file alone.

    sage -python 22_load.py 22_data/brane_A3_w2.json.gz [--check all|N] [--klrw] [--negctrl]

Uses only the file and the klrw library (no project code: no tree formula, no 12/15/20 libraries).  It rebuilds the
KLRW algebra over Q[r, t, u, x] (all three scalings on, parameters NOT inverted), every projective (state, equivariant
degree), every entry of the differential (klrw basis braid with the stored word, coefficient polynomial), and checks
  (1) every braid starts at the source state and ends at the target state;
  (2) every entry is homogeneous of degree eq(target) - eq(source) in klrw's full multigrading;
  (3) homological degrees: h(target) = h(source) - 1;
  (4) D^2 = 0 exactly over Q[r, t, u] at every source (or at N random sources per envelope, plus all sources with
      |U| <= 1) -- envelope differentials and gluing components together;
  (5) --klrw: klrw's own complex class KLRWPerfectComplex is built (its constructor asserts d^2 = 0 again, with klrw's
      matrix products);
  (6) --negctrl: one coefficient doubled is detected by (4);
  (7) (after R22, G2) the shape: h = |J_k| + |U| for every projective, 2^N distinct vertices per envelope (whole
      branes), every entry from S_k to S_m with J_m a subset of J_k (so the levels |J_k| filter the complex; this is
      what the filtration lemma 3.1 of 22_pipeline.md uses).  Exit code 2 if (4) or (7) fails.
  Not checked here: that the diagonal blocks are the tree-formula envelopes (F22_h3.py checks it against the one-stack
  cubes).

FILE FORMAT (format = "22-brane-v1"; gzipped JSON).  Top-level keys:
  case [type, rank, node]; cartan; kL, kR (colours of the left / right red strand); elements [[name, colour], ...]
  (the minuscule poset, names p1.. in a linear extension); less (all pairs a < b); ideals {k: [names]} (envelope k <->
  weight <-> order ideal J_k); levels {k: |J_k|}; chains {k: [left word, right word]} (element names, innermost first);
  regimes {k: {left, right}} (status of the tree formula for each stack word); piece (null, or H: only the vertices of
  total homological degree <= H); variables (the generators of klrw's dot algebra: r_c, t_c_c', u_c, x_c_i);
  rescaling {k: {parameter: exponent}} (S_k was multiplied by this monomial to make every coefficient polynomial;
  dividing by it gives the Laurent version); module_maps {"k->m": {p, word (of rho_p), scalar_at_parameters_1,
  polynomial_generator}}; squares; verification (what 22_brane.py checked); nterms.
  projectives: list of {id, k, U, h, state, eq}: envelope k, vertex U (elements in BL / C), homological degree
     h = |J_k| + |U|, state (klrw node names, e.g. "W2", "V1"), eq = equivariant degree {grading label: coefficient}.
  differential: list of [source id, target id, terms], terms = [[word, {variable: exponent}, "coefficient"], ...].
     The entry is  sum coefficient * monomial * psi_word  in e_source A e_target, psi_word = the klrw braid with this
     word read from the source state (KLRWBraid(target state, word)); dots x_c_i = i-th strand of colour c from the
     left of the source state.  It is right multiplication P_source -> P_target (first-then products), of degree
     eq(target) - eq(source); D lowers h by one; D^2 = 0.
"""
import os
import sys
import json
import gzip
import time
import random
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import sage.all  # noqa: F401,E402
from sage.rings.rational_field import QQ  # noqa: E402
from sage.combinat.root_system.cartan_type import CartanType  # noqa: E402
from klrw.framed_dynkin import FramedDynkinDiagram_with_dimensions, NodeInFramedQuiver  # noqa: E402
from klrw.klrw_algebra import KLRWAlgebra  # noqa: E402


def log(*a):
    print(*a, flush=True)


def read(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as fh:
        raw = json.load(fh)
    assert raw.get("format") == "22-brane-v1", "not a 22 brane file"
    return raw


def node(name):
    return NodeInFramedQuiver(int(name[1:]), framing=(name[0] == "W"))


def algebra(raw, base=QQ, invertible=False):
    ct = CartanType(raw["cartan"])
    DD = FramedDynkinDiagram_with_dimensions(ct)
    DD[NodeInFramedQuiver(raw["kL"], framing=True)] += 1
    DD[NodeInFramedQuiver(raw["kR"], framing=True)] += 1
    for _, c in raw["elements"]:
        DD[NodeInFramedQuiver(c)] += 1
    K = KLRWAlgebra(base, DD, dot_scaling=True, edge_scaling=True, vertex_scaling=True, invertible_parameters=invertible,
                    warnings=True)
    assert list(K.base().variable_names()) == raw["variables"], "variable names differ from the file"
    return K


def load(path, base=QQ, invertible=False):
    """-> dict(raw, K, proj (list of dicts with 'state' (klrw state) and 'deg' (grading element)), E (dict
    (src, tgt) -> klrw element), out (src -> list of tgt)).  base = QQ (default) or ZZ (then every coefficient must be
    an integer; klrw's homotopy solver, used by BraidingFunctor, works over ZZ only); invertible = True: the
    algebra with inverted parameters (the Laurent ring, as klrw.standard_ebranes uses; under Sage 10.7 this needs
    glue/patches.py installed)"""
    raw = read(path)
    K = algebra(raw, base, invertible)
    Dalg = K.base()
    G = K.grading_group
    label = {repr(l): l for l in G.basis().keys()}
    St = K.KLRWBraid.KLRWstate_set
    Braid = K.KLRWBraid
    proj = []
    for p in raw["projectives"]:
        st = St._element_constructor_(tuple(node(x) for x in p["state"]))
        deg = G.sum_of_terms((label[a], int(v)) for a, v in p["eq"].items()) if p["eq"] else G.zero()
        proj.append(dict(p, st=st, deg=deg))
    var = {n: Dalg(n) for n in raw["variables"]}
    E = {}
    out = defaultdict(list)
    nterms = 0
    for s, t, terms in raw["differential"]:
        S, T = proj[s], proj[t]
        assert T["h"] == S["h"] - 1, "entry %d -> %d does not lower the homological degree by one" % (s, t)
        x = K.zero()
        for word, mono, cf in terms:
            b = Braid._element_constructor_(T["st"], tuple(word))
            assert b.left_state() == S["st"], "entry %d -> %d: braid does not start at the source state" % (s, t)
            c = Dalg(base(QQ(cf)))
            for v, e in mono.items():
                c *= var[v] ** int(e)
            x += K.term(b, c)
            nterms += 1
        assert not x.is_zero(), "entry %d -> %d is zero" % (s, t)
        dg = x.degree(check_if_homogeneous=True)
        assert dg == T["deg"] - S["deg"], "entry %d -> %d not of degree eq(target) - eq(source)" % (s, t)
        E[(s, t)] = x
        out[s].append(t)
    partial = raw.get("max_order") is not None or raw.get("only_edges") is not None
    checked = set(tuple(x) for x in raw["checked_pairs"]) if partial else None
    return dict(raw=raw, K=K, proj=proj, E=E, out=out, nterms=nterms, checked=checked)


def check_shape(L):
    """(after R22, G2) the shape that makes the levels a filtration (22_pipeline.md, Lemma 3.1): every projective
    (k, U) has h = |J_k| + |U|, the vertices U of one envelope are distinct and, for a whole brane (piece null), there
    are 2^N of them; every entry goes from S_k to S_m with J_m a subset of J_k (envelope entries when m = k, gluing
    entries when J_m is a proper subset).  Returns a list of violations (empty = PASS)."""
    raw, proj = L["raw"], L["proj"]
    ideal = {int(k): frozenset(v) for k, v in raw["ideals"].items()}
    level = {int(k): int(v) for k, v in raw["levels"].items()}
    N = len(raw["elements"])
    bad = []
    seen = defaultdict(set)
    for p in proj:
        k = p["k"]
        if k not in ideal or level[k] != len(ideal[k]):
            bad.append("projective %d: envelope %s unknown or level != |J_k|" % (p["id"], k))
            continue
        if p["h"] != level[k] + len(p["U"]):
            bad.append("projective %d: h = %d != |J_k| + |U| = %d" % (p["id"], p["h"], level[k] + len(p["U"])))
        U = frozenset(p["U"])
        if U in seen[k]:
            bad.append("projective %d: vertex %s of S_%d occurs twice" % (p["id"], sorted(U), k))
        seen[k].add(U)
    whole = raw.get("piece") is None
    if whole:
        for k in ideal:
            if k in seen and len(seen[k]) != 2 ** N:
                bad.append("S_%d has %d vertices, not 2^%d" % (k, len(seen[k]), N))
        if raw.get("level_interval") is None and set(seen) != set(ideal):
            bad.append("envelopes without projectives: %s" % sorted(set(ideal) - set(seen)))
    for (s, t) in L["E"]:
        ks, kt = proj[s]["k"], proj[t]["k"]
        if not ideal[kt] <= ideal[ks]:
            bad.append("entry %d -> %d goes from S_%d to S_%d, J_m not a subset of J_k" % (s, t, ks, kt))
    return bad


def dsq_at(L, s, E=None):
    """the components of D^2 out of the source s that do not vanish (restricted to the envelope pairs listed in
    checked_pairs when the file holds only some orders / edges)"""
    E = E or L["E"]
    proj = L["proj"]
    cp = L.get("checked")
    k = proj[s]["k"]
    acc = defaultdict(lambda: L["K"].zero())
    for t in L["out"][s]:
        a = E[(s, t)]
        for w in L["out"][t]:
            m = proj[w]["k"]
            if cp is None or m == k or (k, m) in cp:
                acc[w] += a * E[(t, w)]
    return [w for w, x in acc.items() if not x.is_zero()]


def check(L, nsample=None, seed=11):
    by_k = defaultdict(list)
    for p in L["proj"]:
        by_k[p["k"]].append(p["id"])
    rng = random.Random(seed)
    srcs = []
    for k, ids in by_k.items():
        if nsample is None or len(ids) <= nsample:
            srcs += ids
        else:
            small = [i for i in ids if len(L["proj"][i]["U"]) <= 1]
            rest = [i for i in ids if len(L["proj"][i]["U"]) > 1]
            srcs += small + rng.sample(rest, max(0, nsample - len(small)))
    bad = []
    K = L["K"]
    for i, s in enumerate(srcs):
        if i % 50 == 0:
            # klrw's product caches grow without bound (22_pipeline.md, Round 2): keep them below ~0.6 GB
            try:
                if len(K.product_on_basis.cache) + len(K.right_base_action._act_on_bases_.cache) > 300000:
                    K.product_on_basis.clear_cache()
                    K.right_base_action._act_on_bases_.clear_cache()
            except AttributeError:
                pass
        if dsq_at(L, s):
            bad.append(s)
    return len(srcs), bad


def to_klrw(L):
    """klrw's own complex class: KLRWPerfectComplex (projectives by homological degree, differential matrices over
    KLRW.opposite with entry (target position, source position)); the constructor asserts d^2 = 0"""
    from sage.matrix.constructor import matrix
    from klrw.perfect_complex import KLRWPerfectComplex, KLRWIrreducibleProjectiveModule
    K = L["K"]
    by_h = defaultdict(list)
    pos = {}
    for p in L["proj"]:
        pos[p["id"]] = len(by_h[p["h"]])
        by_h[p["h"]].append(KLRWIrreducibleProjectiveModule(p["st"], p["deg"]))
    ent = defaultdict(dict)
    for (s, t), x in L["E"].items():
        h = L["proj"][s]["h"]
        ent[h][(pos[t], pos[s])] = x
    diff = {h: matrix(K.opposite, len(by_h[h - 1]), len(by_h[h]), e, sparse=True) for h, e in ent.items()}
    return KLRWPerfectComplex(ring=K, projectives=dict(by_h), differential=diff, differential_degree=-1)


if __name__ == "__main__":
    path = sys.argv[1]
    args = sys.argv[2:]
    nsample = None
    if "--check" in args:
        v = args[args.index("--check") + 1]
        nsample = None if v == "all" else int(v)
    t0 = time.time()
    L = load(path)
    raw = L["raw"]
    log("%s: %s, %d projectives, %d entries, %d terms; braids start/end at the right states, every entry homogeneous of "
        "degree eq(target) - eq(source), h lowered by 1 [%.0fs]" % (os.path.basename(path), raw["case"], len(L["proj"]),
                                                                   len(L["E"]), L["nterms"], time.time() - t0))
    shape_bad = check_shape(L)
    log("shape (after R22): h = |J_k| + |U|, %s, entries only S_k -> S_m with J_m a subset of J_k: %s" % (
        "2^%d distinct vertices per envelope" % len(raw["elements"]) if raw.get("piece") is None else "distinct vertices",
        "PASS" if not shape_bad else "FAIL (%d) %s" % (len(shape_bad), shape_bad[:5])))
    if "code" in raw:
        log("code that produced the file: %s" % json.dumps(raw["code"]))
    t0 = time.time()
    n, bad = check(L, nsample)
    log("D^2 = 0 over Q[r,t,u] from the file alone: %s at %d of %d sources%s [%.0fs]" % (
        "PASS" if not bad else "FAIL at %d" % len(bad), n, len(L["proj"]),
        "" if n == len(L["proj"]) else " (sample: |U| <= 1 and %d random per envelope)" % nsample, time.time() - t0))
    if "--negctrl" in args:
        keys = sorted(k for k in L["E"] if L["proj"][k[0]]["k"] != L["proj"][k[1]]["k"])
        s, t = random.Random(5).choice(keys)
        E2 = dict(L["E"])
        b, c = list(E2[(s, t)])[0]
        E2[(s, t)] = E2[(s, t)] + L["K"].term(b, c)
        preds = [s] + [a for (a, z) in L["E"] if z == s]
        det = any(dsq_at(L, a, E2) for a in preds)
        log("negative control (one gluing coefficient %d -> %d doubled): %s" % (s, t, "detected" if det else "NOT DETECTED"))
    if "--klrw" in args:
        t0 = time.time()
        C = to_klrw(L)
        log("klrw KLRWPerfectComplex built (constructor asserts d^2 = 0): ranks by homological degree %s [%.0fs]" % (
            {str(g): r for g, r in C.component_rank_iter()}, time.time() - t0))
    if "--klrw" in args and "--negctrl" in args:
        # the klrw constructor's own d^2 check must reject a corrupted differential
        keys = sorted(k for k in L["E"] if L["proj"][k[0]]["k"] != L["proj"][k[1]]["k"])
        s, t = random.Random(5).choice(keys)
        L2 = dict(L)
        L2["E"] = dict(L["E"])
        b, c = list(L2["E"][(s, t)])[0]
        L2["E"][(s, t)] = L2["E"][(s, t)] + L["K"].term(b, c)
        try:
            to_klrw(L2)
            log("klrw negative control: corrupted differential ACCEPTED by KLRWPerfectComplex (its d^2 check did not fire)")
        except AssertionError:
            log("klrw negative control: corrupted differential rejected by KLRWPerfectComplex's d^2 assertion")
    if bad or shape_bad:
        sys.exit(2)
