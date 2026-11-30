"""
F22 (fixer of R22) -- the module complex  (+)_k Delta_k  ->  L  of a 22 brane FILE at every state class (or at every
class that meets the support of some Delta_k), with 20_modcomplex.module_complex_script (Singular, exact over Q):
F_j = (+)_{|J_k| = j} e(s) A e_0^k modulo the images of the one-element vertices (= (+) e(s) Delta_k, Delta_k =
H_0(S_k)), maps [a] -> [a . G_km(0 -> 0)] for the first-order pairs.  Everything is read from the FILE: the entries
(one-element vertex -> empty vertex) of every envelope block and the first-order generators G_km(0 -> 0), rebuilt in
klrw's algebra exactly as 22_load.py does (22_load.algebra; braid = KLRWBraid(target state, word)).

A verdict at a class counts only if Singular answered completely: an EXACT line for every level j > min, a CPLX line
(Phi_{j-1} Phi_j inside the relations) for every j >= min + 2, all true, a finite VDIM, no Singular error.  PASS =
exact everywhere, dim H_0 = 1 at the class of L (the state W_L p1 ... pN W_R), 0 elsewhere.

    sage -python F22_modcx.py FILE.json.gz [--spec one|rand] [--seed N] [--classes all|N] [--support H3JSON]
                                           [--negctrl] [--start I] [--stop J]
  --support H3JSON : test only the classes meeting U_k Supp(Delta_k), computed from the one-stack supports of
                     F22_h3.py (Supp(Delta_k) = shuffles of Supp H_0(C(w_L)) and Supp H_0(C(w_R)), Lemma R3.2 +
                     Kuenneth); at every other class all Delta_k vanish, so the module complex is 0 there
  --negctrl        : one first-order generator replaced by 0 (seeded); the classes are scanned until the corrupted
                     complex fails the test
  --resume         : continue from the JSON written so far (every 100 classes); klrw's caches are bounded per class
Output: log to stdout, JSON F22_data/modcx_<tag>_<spec>[_<start>-<stop>].json (one row per class).
"""
import os
import sys
import json
import gzip
import time
import random
import itertools
import importlib
from types import SimpleNamespace
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
for _p in (ROOT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
L20 = importlib.import_module("20_lib")
MC = importlib.import_module("20_modcomplex")
LD = importlib.import_module("22_load")
H3 = importlib.import_module("F22_h3")
from sage.rings.rational_field import QQ  # noqa: E402
from cupbrane import NodeInFramedQuiver  # noqa: E402
from degree_model import edges as dynkin_edges  # noqa: E402


def log(*a):
    print(*a, flush=True)


class FileEnv:
    """the envelope block S_k of the file, as far as module_complex_script needs it: vertices (the empty and the
    one-element ones), states, and d(w) = {empty vertex: entry} for one-element w"""

    def __init__(self, k, verts, states, d):
        self.k, self._v, self._st, self._d = k, verts, states, d

    def vertices(self):
        return list(self._v)

    def state(self, U):
        return self._st[frozenset(U)]

    def d(self, U):
        return self._d.get(frozenset(U), {})


def build(raw):
    K = LD.algebra(raw)
    Dalg = K.base()
    St = K.KLRWBraid.KLRWstate_set
    Braid = K.KLRWBraid
    var = {n: Dalg(n) for n in raw["variables"]}
    proj = raw["projectives"]
    st = {p["id"]: St._element_constructor_(tuple(LD.node(x) for x in p["state"])) for p in proj}
    small = {p["id"] for p in proj if len(p["U"]) <= 1}

    def elem(s, t, terms):
        x = K.zero()
        for word, mono, cf in terms:
            b = Braid._element_constructor_(st[t], tuple(word))
            assert b.left_state() == st[s]
            c = Dalg(QQ(cf))
            for v, e in mono.items():
                c *= var[v] ** int(e)
            x += K.term(b, c)
        return x
    level = {int(k): v for k, v in raw["levels"].items()}
    ideal = {int(k): frozenset(v) for k, v in raw["ideals"].items()}
    d = defaultdict(dict)
    first = {}
    for s, t, terms in raw["differential"]:
        if s not in small or t not in small:
            continue
        ps, pt = proj[s], proj[t]
        if ps["k"] == pt["k"] and len(ps["U"]) == 1 and not pt["U"]:
            d[ps["k"]][frozenset(ps["U"])] = {frozenset(): elem(s, t, terms)}
        elif not ps["U"] and not pt["U"] and level[ps["k"]] - level[pt["k"]] == 1:
            assert ideal[pt["k"]] < ideal[ps["k"]]
            first[(ps["k"], pt["k"])] = elem(s, t, terms)
    envs = {}
    for k in ideal:
        verts = [frozenset(p["U"]) for p in proj if p["k"] == k and len(p["U"]) <= 1]
        states = {frozenset(p["U"]): st[p["id"]] for p in proj if p["k"] == k and len(p["U"]) <= 1}
        envs[k] = FileEnv(k, verts, states, d[k])
    return K, envs, first, level, ideal


# ------------------------------------------------------------------------------------------ classes (tokens)
def all_classes(raw):
    """state classes of the two-red algebra: tokens int = black colour, 'L' / 'R' = the red strands; swaps with
    psi^2 = 1.  Returns (list of classes as lists of token tuples, the class index of every state)"""
    E = set(frozenset(e) for e in dynkin_edges(list(raw["cartan"])))
    red = {"L": raw["kL"], "R": raw["kR"]}
    blacks = sorted(c for _, c in raw["elements"])
    n = len(blacks) + 2

    def sw(a, b):
        if isinstance(a, str) and isinstance(b, str):
            return False
        if isinstance(a, str) or isinstance(b, str):
            r, bl = (a, b) if isinstance(a, str) else (b, a)
            return red[r] != bl
        return a != b and frozenset((a, b)) not in E
    perms = sorted(set(itertools.permutations(blacks)))
    states = []
    for i, j in itertools.combinations(range(n), 2):
        for pm in perms:
            it = iter(pm)
            states.append(tuple("L" if x == i else "R" if x == j else next(it) for x in range(n)))
    idx = {s: a for a, s in enumerate(states)}
    par = list(range(len(states)))

    def f(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a
    for a, s in enumerate(states):
        for p in range(n - 1):
            if sw(s[p], s[p + 1]):
                b = idx[s[:p] + (s[p + 1], s[p]) + s[p + 2:]]
                ra, rb = f(a), f(b)
                if ra != rb:
                    par[ra] = rb
    cl = defaultdict(list)
    for a, s in enumerate(states):
        cl[f(a)].append(s)
    classes = sorted((sorted(v, key=str) for v in cl.values()), key=lambda v: str(v[0]))
    cid = {}
    for i, v in enumerate(classes):
        for s in v:
            cid[s] = i
    return classes, cid


def kstate(K, raw, tok):
    St = K.KLRWBraid.KLRWstate_set
    return St._element_constructor_(tuple(NodeInFramedQuiver(raw["kL"], framing=True) if x == "L" else
                                          NodeInFramedQuiver(raw["kR"], framing=True) if x == "R" else
                                          NodeInFramedQuiver(x) for x in tok))


def support_classes(raw, h3, cid):
    """the classes meeting U_k Supp(Delta_k): shuffles of a state of Supp H_0(C(w_L)) (red 'W' -> 'L') and one of
    Supp H_0(C(w_R)) ('W' -> 'R'), red L before red R"""
    col = {q: c for q, c in raw["elements"]}
    out = set()
    nst = 0
    for k, (wl, wr) in raw["chains"].items():
        kl = "%d:%s" % (raw["kL"], "".join(str(col[q]) for q in wl))
        kr = "%d:%s" % (raw["kR"], "".join(str(col[q]) for q in wr))
        sl = [("W",)] if not wl else [tuple(x) for x in h3["words"][kl]["supp"]]
        sr = [("W",)] if not wr else [tuple(x) for x in h3["words"][kr]["supp"]]
        for a in sl:
            a = tuple("L" if x == "W" else x for x in a)
            for b in sr:
                b = tuple("R" if x == "W" else x for x in b)
                n = len(a) + len(b)
                for pos in itertools.combinations(range(n), len(a)):
                    ia, ib = iter(a), iter(b)
                    s = tuple(next(ia) if x in pos else next(ib) for x in range(n))
                    if s.index("L") < s.index("R"):
                        out.add(cid[s])
                        nst += 1
    return sorted(out), nst


# ------------------------------------------------------------------------------------------ one class
def bound_caches(K, limit=100000):
    """klrw's product caches grow without bound (22_pipeline.md, Round 2): clear them above `limit` entries; also the
    braid enumeration cache of 20_lib (caches only; results do not change)"""
    try:
        pc, ac = K.product_on_basis.cache, K.right_base_action._act_on_bases_.cache
        if len(pc) + len(ac) > limit:
            K.product_on_basis.clear_cache()
            K.right_base_action._act_on_bases_.clear_cache()
        if len(K.braid_degree.cache) > limit:
            K.braid_degree.clear_cache()
    except AttributeError:
        pass
    if len(L20._BRAIDS) > 5000:
        L20._BRAIDS.clear()


def test_class(K, raw, envs, first, level, tok, spec, isL):
    bound_caches(K)
    br = dict(env=envs, ctx=SimpleNamespace(KLRW=K, D=K.base()))
    s = kstate(K, raw, tok)
    scr, F0, off = MC.module_complex_script(br, s, spec, first, level)
    out = L20.run_singular(scr, timeout=3600)
    lv = sorted(set(level.values()))
    cplx, ddim = {}, {}
    for line in out["raw"].splitlines():
        w = line.split()
        if len(w) == 3 and w[0] == "CPLX":
            cplx[int(w[1])] = (w[2] == "1")
        if len(w) == 3 and w[0] == "DDIM":
            ddim[int(w[1])] = int(w[2])
    complete = set(out["exact"]) == set(lv[1:]) and set(cplx) == set(j for j in lv if j >= lv[0] + 2) \
        and out["vdim"] is not None
    err = out.get("singular_error", "")[:200]
    exact = complete and all(out["exact"].values())
    ok = exact and all(cplx.values()) and not err and out["vdim"] == (1 if isL else 0)
    return dict(state=str(tok), L_class=isL, exact_pos=exact, complex_ok=all(cplx.values()), complete=complete,
                h0=out["vdim"], delta_dims=ddim, error=err, ok=ok, secs=round(out["time"], 2))


def main():
    path = sys.argv[1]
    args = sys.argv[2:]
    opt = lambda name, dflt: args[args.index(name) + 1] if name in args else dflt
    spec_name = opt("--spec", "one")
    seed = int(opt("--seed", "1"))
    ncls = opt("--classes", "all")
    start, stop = int(opt("--start", "0")), opt("--stop", None)
    raw = json.load(gzip.open(path, "rt"))
    tag = raw["tag"]
    t0 = time.time()
    K, envs, first, level, ideal = build(raw)
    D = K.base()
    if spec_name == "one":
        spec = "one"
    else:
        spec = H3.spec_values(D, spec_name, seed)[0]          # the same values (by name) as F22_h3.py --spec rand
    log("== %s: %d envelopes, %d first-order generators, levels %s; spec %s%s [%.0fs]" % (
        tag, len(envs), len(first), sorted(set(level.values())), spec_name,
        "" if spec == "one" else " " + json.dumps(spec), time.time() - t0))
    classes, cid = all_classes(raw)
    col = {q: c for q, c in raw["elements"]}
    Ltok = ("L",) + tuple(col[q] for q, _ in raw["elements"]) + ("R",)
    Lc = cid[Ltok]
    log("   %d states, %d classes; the class of L (%s) has %d states [%.0fs]" % (
        len(cid), len(classes), Ltok, len(classes[Lc]), time.time() - t0))
    todo = list(range(len(classes)))
    sup = None
    if "--support" in args:
        h3 = json.load(open(opt("--support", None)))
        sup, nst = support_classes(raw, h3, cid)
        log("   support reduction (%s): U_k Supp(Delta_k) = %d shuffled states, meeting %d of %d classes (L class among "
            "them: %s); every other class has e(s)Delta_k = 0 for all k" % (
                os.path.basename(opt("--support", None)), nst, len(sup), len(classes), Lc in sup))
        todo = sup
    if ncls != "all":
        rng = random.Random(seed)
        rest = [c for c in todo if c != Lc]
        todo = [Lc] + rng.sample(rest, min(int(ncls), len(rest)))
    else:
        todo = sorted(todo, key=lambda c: (c != Lc, c))
    stop = len(todo) if stop is None else int(stop)
    todo = todo[start:stop]
    suffix = "" if (start == 0 and stop >= len(todo) + start and ncls == "all") else "_%d-%d" % (start, stop)
    outp = os.path.join(HERE, "F22_data", "modcx_%s_%s%s%s.json" % (tag, spec_name, "_supp" if sup is not None else "", suffix))
    rec = dict(file=os.path.basename(path), tag=tag, spec=spec_name, seed=seed, values=None if spec == "one" else spec,
               nclasses=len(classes), nstates=len(cid), tested=0, rows=[], support=sup is not None)
    nbad = 0
    done = set()
    if "--resume" in args and os.path.exists(outp):
        old = json.load(open(outp))
        rec["rows"] = [r for r in old["rows"] if r["class"] in set(todo)]
        done = {r["class"] for r in rec["rows"]}
        nbad = sum(not r["ok"] for r in rec["rows"])
        log("   resumed from %s: %d classes already done (%d failures)" % (os.path.basename(outp), len(done), nbad))
    for i, c in enumerate(todo):
        if c in done:
            continue
        tok = classes[c][0]
        r = test_class(K, raw, envs, first, level, tok, spec, c == Lc)
        r["class"] = c
        r["class_size"] = len(classes[c])
        rec["rows"].append(r)
        nbad += not r["ok"]
        if not r["ok"] or i % 50 == 0 or c == Lc:
            log("   [%d/%d] class %d %s%s: exact %s, complex %s, complete %s, dim H_0 %s, dims Delta by level %s %s [%.0fs]" % (
                i + 1, len(todo), c, tok, " (L)" if c == Lc else "", r["exact_pos"], r["complex_ok"], r["complete"],
                r["h0"], r["delta_dims"], "OK" if r["ok"] else "FAIL " + r["error"], time.time() - t0))
        if i % 100 == 99:
            rec["tested"] = i + 1
            json.dump(rec, open(outp, "w"), indent=0)
    rec["tested"] = len(todo)
    rec["failures"] = nbad
    log("== module complex %s: %s at %d classes (%s) [%.0fs]" % (
        tag, "PASS" if not nbad else "FAIL at %d" % nbad, len(todo),
        "all" if (ncls == "all" and sup is None and len(todo) == len(classes)) else "see above", time.time() - t0))
    if "--negctrl" in args:
        rng = random.Random(seed + 6)
        km = rng.choice(sorted(first))
        f2 = dict(first)
        f2[km] = K.zero()
        order = [Lc] + [c for c in (sup if sup is not None else range(len(classes))) if c != Lc]
        rng.shuffle(order[1:])
        det = None
        for j, c in enumerate(order):
            r = test_class(K, raw, envs, f2, level, classes[c][0], spec, c == Lc)
            if not r["ok"]:
                det = (j + 1, c, classes[c][0], r["complex_ok"], r["exact_pos"], r["h0"])
                break
        rec["negctrl"] = dict(generator="%d->%d" % km, detected=det is not None, at=None if det is None else str(det))
        log("== negative control (generator S_%d -> S_%d replaced by 0): %s" % (
            km[0], km[1], "detected at the %d-th class scanned, class %d %s (complex %s, exact %s, dim H_0 %s)" % det
            if det else "NOT DETECTED at any class"))
    rec["seconds"] = round(time.time() - t0)
    json.dump(rec, open(outp, "w"), indent=0)


if __name__ == "__main__":
    main()
