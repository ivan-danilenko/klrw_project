"""
12 -- the stored normal-form (N) gluing maps of 10 (`10_data/*.json`) inside the framework of 12_lib:
same poset naming, same chains, tree-formula envelopes; a stored adjacent component becomes a map
G(U) -> {U2: element} that can be composed directly with the tree-formula envelope differentials.

    python3 12_data.py A3_w2_tree          # load all records of the case, test d G + G d = 0 per component
    cases: A3_w2_tree, A3_w2 (local2, klrw envelopes), A4_w2 (local, dump), D4_w1 (batch nfin5), D4_w3_tree, D4_w3

For records built on klrw's envelopes the envelope differentials differ from the tree formula by a
vertex-sign coboundary (10 section 12.2); the loaded map is then a chain map only after the matching
vertex signs, which `find_vertex_signs` reconstructs (propagation along the terms).
"""
import os
import sys
import json
import glob
import importlib
from collections import defaultdict, Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
L = importlib.import_module("12_lib")
log = L.log
HERE = os.path.dirname(os.path.abspath(__file__))
DATA10 = os.path.join(HERE, "10_data")
GLUE = os.path.join(L.ROOT, "glue", "data")


def _names(word):
    cnt = Counter()
    out = []
    for c in word:
        cnt[c] += 1
        out.append((c, cnt[c]))
    return out


class CaseInfo:
    """poset, red colours, ideals and chains of every envelope (10's conventions)"""

    def __init__(self, base):
        self.base = base
        path = os.path.join(GLUE, base + ".json")
        if os.path.exists(path):
            D = json.load(open(path))
            envs = D["envelopes"]
            canon = _names(envs[-1]["left_word"] + envs[-1]["right_word"])
            name = {x: "p%d" % (i + 1) for i, x in enumerate(canon)}
            self.elems = [name[x] for x in canon]
            self.colour = {name[x]: x[0] for x in canon}
            self.chain = {}
            self.ideal = {}
            for e in envs:
                ch = [name[x] for x in _names(e["left_word"] + e["right_word"])]
                self.chain[e["index"]] = (ch, len(e["left_word"]))
                self.ideal[e["index"]] = frozenset(ch[:len(e["left_word"])])
            self.ct = list(D["cartan_type"])
            self.kL = int(D["left_framing"][1:])
            self.kR = int(D["right_framing"][1:])
        else:
            recs = sorted(glob.glob(os.path.join(DATA10, "local2_%s_tree_*.json" % base))) + \
                sorted(glob.glob(os.path.join(DATA10, "local2_%s_[0-9]*.json" % base)))
            r = json.load(open(recs[0]))
            self.elems = [x for x, _ in r["elements"]]
            self.colour = dict((x, c) for x, c in r["elements"])
            self.chain, self.ideal = {}, {}
            for f in recs:
                r2 = json.load(open(f))
                if "chains" not in r2:
                    continue
                for j, v in r2["chains"].items():
                    if int(j) in self.chain:
                        assert self.chain[int(j)] == (v[0], v[1]), (f, j)
                    self.chain[int(j)] = (v[0], v[1])
                for j, v in r2["ideals"].items():
                    self.ideal[int(j)] = frozenset(v)
            self.ct = list(r["cartan"])
            self.kL, self.kR = r["red"]
        ideals = list(self.ideal.values())
        less = {(a, b) for a in self.elems for b in self.elems
                if a != b and all(a in I for I in ideals if b in I)}
        self.P = L.Poset(self.ct, self.elems, self.colour, less, self.kL, self.kR)

    def chains_for(self, k, j):
        def conv(env):
            ch, nl = self.chain[env]
            return (list(ch[:nl]), list(reversed(ch[nl:])))
        return dict(src=conv(k), tgt=conv(j))

    def U_of_eps(self, env, eps):
        ch, nl = self.chain[env]
        return frozenset(q for q, e in zip(ch, eps) if e)


def records(case):
    """(base case name, list of (step k, record)) for the N-representatives of a case"""
    base = case.replace("_tree", "")
    out = []
    if case in ("A3_w2_batch", "D4_w1"):
        base = case.replace("_batch", "")
        D = json.load(open(os.path.join(DATA10, "batch_%s_nfin5.json" % base)))
        for r in D["steps"]:
            out.append((r["step"], r))
        return base, out
    if case == "A4_w2":
        for f in sorted(glob.glob(os.path.join(DATA10, "local_A4_w2_*.json"))):
            r = json.load(open(f))
            if r.get("chosen") == "(b1)+Xin5":
                out.append((r["step"], r))
        return base, out
    pat = "local2_%s_[0-9]*.json" % case if not case.endswith("_tree") else "local2_%s_*.json" % case
    for f in sorted(glob.glob(os.path.join(DATA10, pat))):
        r = json.load(open(f))
        if r.get("chosen") == "(b1)+Xin5":
            out.append((r["step"], r))
    return base, out


def component_map(ci, ctx, step, rec, k, j):
    """the adjacent component S_k -> S_j of a record as a 12_lib map (dict U -> {U2: element})"""
    S, T = step.S, step.T
    D = ctx.D
    M = defaultdict(lambda: defaultdict(lambda: ctx.zero))
    n = 0
    for t in rec["rep_terms"]:
        if t["tgt_env"] != j:
            continue
        U = ci.U_of_eps(k, t["src_eps"])
        U2 = ci.U_of_eps(j, t["tgt_eps"])
        br = ctx.Braid._element_constructor_(T.state(U2), tuple(t["word"]))
        assert br.left_state() == S.state(U), t
        cf = D(L.QQ(t["coeff"]))
        for x, e in list(t["params"].items()) + list(t["dots"].items()):
            cf *= D(x) ** e
        M[U][U2] += ctx.KLRW.term(br, cf)
        n += 1
    out = {U: {w: x for w, x in row.items() if not x.is_zero()} for U, row in M.items()}
    return out, n


def as_function(M):
    return lambda U: M.get(U, {})


def load_case(case, only_adjacent=True):
    """yield (k, j, p, step, M, n_terms) for every adjacent component of the stored records"""
    base, recs = records(case)
    ci = CaseInfo(base)
    ctx = L.Ctx(ci.P)
    for k, rec in recs:
        covers = rec.get("covers") or sorted({t["tgt_env"] for t in rec["rep_terms"]})
        for j in covers:
            if only_adjacent and not (ci.ideal[j] < ci.ideal[k] and len(ci.ideal[k] - ci.ideal[j]) == 1):
                continue
            (p,) = ci.ideal[k] - ci.ideal[j]
            step = L.StepData(ctx, ci.ideal[j], p, chains=ci.chains_for(k, j))
            M, n = component_map(ci, ctx, step, rec, k, j)
            yield ci, ctx, k, j, p, step, M, n


if __name__ == "__main__":
    case = sys.argv[1]
    for ci, ctx, k, j, p, step, M, n in load_case(case):
        G = as_function(M)
        nchk, fails = L.check_all(step, G)
        # with the vertex twist (-1)^{|U|}
        Gt = lambda U, _M=M: {w: (-1) ** len(U) * x for w, x in _M.get(U, {}).items()}
        _, fails_t = L.check_all(step, Gt, stop_after=1)
        log("%s S_%d -> S_%d (p=%s, %d terms): d G + G d = 0 at %d/%d sources; with (-1)^|U| twist: %s" % (
            case, k, j, p, n, nchk - len(fails), nchk, "ok" if not fails_t else "fails"))
