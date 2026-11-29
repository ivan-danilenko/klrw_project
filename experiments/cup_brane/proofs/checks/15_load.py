"""
15 -- LOADER for the data sets of 15_gluing_data.md (format: section 1.4 there), with an independent check.

    python3 15_load.py 15_data/first_A5_w2_s0.json          # first-order record: rebuild, check d G + G d = 0
    python3 15_load.py 15_data/brane_A3_w2.json             # whole brane: rebuild all components, check D^2 = 0
    options: --noneg (skip the negative control)

As a library (for other fronts, e.g. a division construction to be tested against these maps):
    LD = importlib.import_module("15_load")
    rec = LD.load_first(path)     -> dict(step=StepData (12_lib), G=map U -> {U2: klrw element}, P=poset, ctx=Ctx, raw=json)
    br  = LD.load_brane(path)     -> dict(env={k: Env}, g={(k, m): map}, ideal={k: frozenset}, P, ctx, raw)
A map is a dict  source vertex (frozenset of the elements with eps = 1) -> {target vertex: element of e_U A e_U2}.
The check uses only the JSON terms and the tree-formula envelopes of 12_lib (no solver, no 15_lib).
"""
import os
import sys
import json
import random
import importlib
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
L = importlib.import_module("12_lib")
log = L.log


def poset_of(raw):
    if "elements" in raw:                      # brane files carry the poset explicitly
        ct = list(raw["cartan"])
        elems = [q for q, _ in raw["elements"]]
        colour = {q: c for q, c in raw["elements"]}
        less = {tuple(x) for x in raw["less"]}
        return L.Poset(ct, elems, colour, less, raw["kL"], raw["kR"])
    if "data" in raw:                          # a component of 10's data (dump naming)
        DA = importlib.import_module("12_data")
        case = raw["data"][0] if isinstance(raw["data"], list) else raw["data"].strip("()").split(",")[0].strip(" '")
        return DA.CaseInfo(case.replace("_tree", "")).P
    if "case" in raw:
        t, rank, node = raw["case"]
    else:                                      # older records: the tag is <T><rank>_w<node>_...
        tag = raw["tag"]
        t, rank, node = tag[0], int(tag[1:].split("_")[0]), int(tag[1:].split("_")[1][1:])
    return L.Poset.minuscule(t, int(rank), int(node))


def element_of(ctx, S, U, T, U2, t):
    D = ctx.D
    br = ctx.Braid._element_constructor_(T.state(U2), tuple(t["word"]))
    assert br.left_state() == S.state(U), ("braid does not start at the source state", t["moves"])
    cf = D(L.QQ(t["coeff"]))
    for x, e in list(t["params"].items()) + list(t["dots"].items()):
        cf *= D(x) ** int(e)
    return ctx.KLRW.term(br, cf)


def vertex(env, states):
    return frozenset(q for q in env.slots if states[q] in ("BL", "C"))


def build_map(ctx, S, T, terms):
    M = defaultdict(lambda: defaultdict(lambda: ctx.zero))
    for t in terms:
        U, U2 = vertex(S, t["source"]), vertex(T, t["target"])
        M[U][U2] += element_of(ctx, S, U, T, U2, t)
    return {U: {w: x for w, x in row.items() if not x.is_zero()} for U, row in M.items()}


def load_first(path):
    raw = json.load(open(path))
    P = poset_of(raw)
    ctx = L.Ctx(P)
    ch = raw["chains"]
    chains = dict(src=(list(ch["src"][0]), list(ch["src"][1])), tgt=(list(ch["tgt"][0]), list(ch["tgt"][1])))
    step = L.StepData(ctx, frozenset(raw["J"]), raw["p"], chains=chains)
    G = build_map(ctx, step.S, step.T, raw["N_terms"])
    return dict(step=step, G=G, P=P, ctx=ctx, raw=raw)


def load_brane(path):
    raw = json.load(open(path))
    P = poset_of(raw)
    ctx = L.Ctx(P)
    env = {int(k): L.Env(ctx, v[0], v[1]) for k, v in raw["chains"].items()}
    ideal = {int(k): frozenset(v) for k, v in raw["ideals"].items()}
    g = {}
    for key, rec in raw["components"].items():
        if not rec.get("terms_list"):
            continue
        k, m = [int(z) for z in key.split("->")]
        g[(k, m)] = build_map(ctx, env[k], env[m], rec["terms_list"])
    return dict(env=env, g=g, ideal=ideal, P=P, ctx=ctx, raw=raw)


def massey_defect(ctx, envk, envm, gkm, lower, srcs=None):
    """sources U of S_k where d_k g + g d_m + sum g_kl g_lm != 0 (lower: list of (g_kl, g_lm))"""
    bad = []
    for U in (srcs if srcs is not None else envk.vertices()):
        acc = defaultdict(lambda: ctx.zero)
        for u, a in envk.d(U).items():
            for w, b in gkm.get(u, {}).items():
                acc[w] += a * b
        for u, a in gkm.get(U, {}).items():
            for w, b in envm.d(u).items():
                acc[w] += a * b
        for A, B in lower:
            for u, a in A.get(U, {}).items():
                for w, b in B.get(u, {}).items():
                    acc[w] += a * b
        if any(not x.is_zero() for x in acc.values()):
            bad.append(U)
    return bad


def perturbed(M):
    """double the coefficient of one randomly chosen term"""
    keys = [(U, w) for U, row in M.items() for w in row]
    U, w = random.Random(7).choice(keys)
    x = M[U][w]
    b, c = list(x)[0]
    M2 = {u: dict(r) for u, r in M.items()}
    M2[U][w] = x + x.parent().term(b, c)
    return M2, U


if __name__ == "__main__":
    path = sys.argv[1]
    raw = json.load(open(path))
    if "components" in raw:
        br = load_brane(path)
        ctx, env, g, ideal = br["ctx"], br["env"], br["g"], br["ideal"]
        nbad = 0
        for (k, m), G in sorted(g.items()):
            mids = [l for l in ideal if ideal[m] < ideal[l] < ideal[k] and (k, l) in g and (l, m) in g]
            bad = massey_defect(ctx, env[k], env[m], G, [(g[(k, l)], g[(l, m)]) for l in mids])
            nbad += len(bad)
            log("S_%d -> S_%d: %d terms, %d lower paths; D^2 = 0 on this component: %s" % (
                k, m, sum(len(list(x)) for r in G.values() for x in r.values()), len(mids), "yes" if not bad else "NO at %d sources" % len(bad)))
        # components that are zero: the lower products must cancel
        for k in ideal:
            for m in ideal:
                if not ideal[m] < ideal[k] or (k, m) in g or len(ideal[k] - ideal[m]) < 2:
                    continue
                mids = [l for l in ideal if ideal[m] < ideal[l] < ideal[k] and (k, l) in g and (l, m) in g]
                if not mids:
                    continue
                bad = massey_defect(ctx, env[k], env[m], {}, [(g[(k, l)], g[(l, m)]) for l in mids])
                nbad += len(bad)
                log("S_%d -> S_%d (zero component): sum of lower products vanishes: %s" % (k, m, not bad))
        log("TOTAL: D^2 = 0 on all components: %s" % (nbad == 0))
        if "--noneg" not in sys.argv:
            (k, m) = sorted(g)[0]
            G2, U = perturbed(g[(k, m)])
            bad = massey_defect(ctx, env[k], env[m], G2, [], [U] + [V for V in env[k].vertices() if U in env[k].d(V)])
            log("negative control (one coefficient of S_%d -> S_%d doubled): %s" % (k, m, "detected" if bad else "NOT detected"))
    else:
        if "N_terms" not in raw:               # (added after R14_15 E.1) a no-solution record: nothing to rebuild
            log("%s: no-solution record (solution: %s, %s): nothing to check" % (path, raw.get("solution"), raw.get("piece", "all sources")))
            sys.exit(0)
        rec = load_first(path)
        step, G = rec["step"], rec["G"]
        srcs = None
        if "maxup" in str(raw.get("piece", "")):     # (added after R14_15 E.1) a piece record: check on the piece only
            K = int(str(raw["piece"]).split("maxup")[1].strip(" )"))
            srcs = [U for U in step.S.vertices() if len(U) <= K]
        n, fails = L.check_all(step, lambda U: G.get(U, {}), srcs)
        log("%s: %d terms; d G + G d = 0 at %d/%d sources%s" % (path, len(raw["N_terms"]), n - len(fails), n,
                                                               " (the piece: sources with <= %d up)" % K if srcs is not None else ""))
        if "--noneg" not in sys.argv:
            G2, U = perturbed(G)
            _, f2 = L.check_all(step, lambda V: G2.get(V, {}), [U] + [V for V in step.S.vertices() if U in step.S.d(V)])
            log("negative control (one coefficient doubled): %s" % ("detected" if f2 else "NOT detected"))
