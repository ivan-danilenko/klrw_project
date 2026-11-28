"""
Library for proofs/09_gluing_structure.md: the glued cup brane in poset language, over the
polynomial (non-inverted) KLRW algebra, rebuilt from the dumps glue/data/<case>.json.

    sage -python -c "import importlib; L = importlib.import_module('09_lib'); B = L.Brane('A3_w2')"

Conventions (those of klrw / the dumps, checked in check_dump.py):
  * products a*b = first a, then b; an element of e_v A e_w is a component v -> w;
  * a component v -> w of a degree-0 map has degree  deg(w) - deg(v)  (klrw's sign);
  * the glued complex is a twisted complex:  D = sum of the envelope differentials and the
    gluing components; D^2 = 0;
  * labelled states: positions -> element names p1..pN of the minuscule poset (named by the
    order of the chain lambda -> lowest weight, i.e. the left word of the last envelope), or
    'WL', 'WR'.  State of an element in an envelope: A (in the ideal, left of WL), BL (ideal,
    right of WL), BR (not in the ideal, left of WR), C (not in the ideal, right of WR).
  * polynomial normalisation: every envelope S_k rescaled by the unit monomial of
    glue_analyze.nonneg_rescaling (the normalisation of GLUING.md section 3).
"""
import os, sys, json, itertools
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
for p in (ROOT, os.path.join(ROOT, "glue"), HERE):
    if p not in sys.path:
        sys.path.insert(0, p)
from cupbrane import *          # noqa  (sage, klrw)
import glue_analyze as analyze  # noqa
from klrw.stable_envelopes import braid_from_marked_state  # noqa
from sage.rings.rational_field import QQ  # noqa
from sage.rings.integer_ring import ZZ  # noqa
from degree_model import edges as dynkin_edges  # noqa


def node_from_name(name):
    return NodeInFramedQuiver(int(name[1:]), framing=(name[0] == "W"))


def algebra_for(D, invertible=False, base=QQ):
    ct = CartanType(D["cartan_type"])
    DD = FramedDynkinDiagram_with_dimensions(ct)
    counts = defaultdict(int)
    for name in D["projectives"][0]["state"]:
        counts[name] += 1
    for name, c in counts.items():
        DD[node_from_name(name)] += c
    for v in DD.quiver.vertices():
        DD.dimensions_dict[v] += 0
    return KLRWAlgebra(base, DD, dot_scaling=True, edge_scaling=True, vertex_scaling=True,
                       invertible_parameters=invertible, warnings=True)


class Vertex:
    __slots__ = ("idx", "env", "eps", "hdeg", "state", "labels", "st", "degree")

    def __repr__(self):
        return "v%d[S%d %s]" % (self.idx, self.env, " ".join("%s=%s" % kv for kv in sorted(self.st.items(), key=lambda kv: int(kv[0][1:]))))


class Brane:
    def __init__(self, case, poly=True, base=QQ, data_dir=None):
        data_dir = data_dir or os.path.join(ROOT, "glue", "data")
        D = json.load(open(os.path.join(data_dir, case + ".json")))
        self.case, self.D = case, D
        self.ct = D["cartan_type"]
        self.E = dynkin_edges(self.ct)
        self.kL = int(D["left_framing"][1:])
        self.kR = int(D["right_framing"][1:])
        inside = [t for t in D["terms"] if t["src_envelope"] == t["tgt_envelope"]]
        glue = [t for t in D["terms"] if t["src_envelope"] != t["tgt_envelope"]]
        self.resc = [dict() for _ in D["envelopes"]]
        if poly:
            self.resc, glue = analyze.nonneg_rescaling(D, glue, D["variables"])
        self.poly = poly
        self.KLRW = algebra_for(D, invertible=not poly, base=base)
        self.Dalg = self.KLRW.base()
        self.G = self.KLRW.grading_group
        self.base = base
        label_of = {repr(l): l for l in self.G.basis().keys()}
        var_deg = {x: self.Dalg.element_degree(self.Dalg(x), self.G) for x in D["variables"]}
        self.var_deg = var_deg
        # ---- element names ------------------------------------------------------------
        envs = D["envelopes"]

        def names(word):
            cnt = Counter(); out = []
            for c in word:
                cnt[c] += 1; out.append((c, cnt[c]))
            return out
        canon = names(envs[-1]["left_word"] + envs[-1]["right_word"])
        self.elem_name = {x: "p%d" % (i + 1) for i, x in enumerate(canon)}
        self.elems = ["p%d" % (i + 1) for i in range(len(canon))]
        self.colour = {self.elem_name[x]: x[0] for x in canon}
        self.chain = {}
        self.ideal = {}
        for e in envs:
            ch = [self.elem_name[x] for x in names(e["left_word"] + e["right_word"])]
            self.chain[e["index"]] = (ch, len(e["left_word"]))
            self.ideal[e["index"]] = frozenset(ch[:len(e["left_word"])])
        # poset order: p < q iff p in every ideal containing q ... computed from the ideals
        self.below = {p: set() for p in self.elems}
        for p in self.elems:
            for q in self.elems:
                if p != q and all(p in J for J in self.ideal.values() if q in J):
                    self.below[q].add(p)
        # ---- vertices --------------------------------------------------------------------
        State = self.KLRW.KLRWBraid.KLRWstate_set
        self._State = State
        self.V = []
        for pr in D["projectives"]:
            v = Vertex()
            v.idx, v.env, v.eps, v.hdeg = pr["index"], pr["envelope"], tuple(pr["eps"]), pr["hom_deg"]
            v.state = State._element_constructor_(tuple(node_from_name(n) for n in pr["state"]))
            v.labels, v.st = self.layout(v.env, v.eps)
            v.degree = self.G.sum_of_terms((label_of[k], c) for k, c in pr["equivariant_degree_dict"].items()) \
                + self.G.sum([e * var_deg[x] for x, e in self.resc[v.env].items()])
            self.V.append(v)
        self.vindex = {(v.env, v.eps): v.idx for v in self.V}
        self.by_env = defaultdict(list)
        for v in self.V:
            self.by_env[v.env].append(v.idx)
        self.dd = D["differential_degree"]
        # ---- differential --------------------------------------------------------------
        Braid = self.KLRW.KLRWBraid
        self.d = defaultdict(lambda: defaultdict(lambda: self.KLRW.zero()))
        for t in inside + glue:
            right = State._element_constructor_(tuple(node_from_name(n) for n in t["right_state"]))
            braid = Braid._element_constructor_(right, tuple(t["word"]))
            coeff = self.Dalg(base(t["coeff"]))
            for name, e in list(t["params"].items()) + list(t["dots"].items()):
                coeff *= self.Dalg(name) ** e
            self.d[t["source"]][t["target"]] += self.KLRW.term(braid, coeff)
        self.d = {s: {t: el for t, el in row.items() if not el.is_zero()} for s, row in self.d.items()}
        self._mono_cache = {}

    # ---- poset language ----------------------------------------------------------------
    def layout(self, env, eps):
        chain, nl = self.chain[env]
        left = list(range(nl)); right = list(range(nl, len(chain)))
        pos = [chain[s] for s in reversed(left) if eps[s] == 0] + ["WL"] + [chain[s] for s in left if eps[s] == 1] \
            + [chain[s] for s in right if eps[s] == 0] + ["WR"] + [chain[s] for s in reversed(right) if eps[s] == 1]
        st = {}
        for s in left:
            st[chain[s]] = "A" if eps[s] == 0 else "BL"
        for s in right:
            st[chain[s]] = "BR" if eps[s] == 0 else "C"
        return tuple(pos), st

    def find(self, env, **states):
        """vertices of envelope env with the given states (p1='A', ...)."""
        return [i for i in self.by_env[env] if all(self.V[i].st[p] == s for p, s in states.items())]

    def vertex(self, env, st):
        """the vertex of envelope env with the state dict st (all elements)."""
        (i,) = [i for i in self.by_env[env] if self.V[i].st == st]
        return i

    def adjacent(self, a, b):
        return frozenset((a, b)) in self.E

    # ---- elements --------------------------------------------------------------------------
    def dotvar(self, v, elem):
        """dot variable on the strand of element ``elem`` at the vertex v (klrw naming)."""
        V = self.V[v]
        pos = V.labels.index(elem)
        c = self.colour[elem]
        idx = sum(1 for x in V.labels[:pos + 1] if x not in ("WL", "WR") and self.colour[x] == c)
        return self.Dalg("x_%d_%d" % (c, idx))

    def mono(self, **params):
        m = self.Dalg.one()
        for x, e in params.items():
            m *= self.Dalg(x) ** e
        return m

    def braid(self, v, w, sigma=None):
        """basis braid from vertex v to vertex w; sigma: element -> element whose slot (in w) the
        strand of the element (in v) reaches (default identity)."""
        sigma = sigma or {}
        left = list(self.V[v].labels)
        inv = {sigma.get(p, p): p for p in self.elems}
        right = [x if x in ("WL", "WR") else inv[x] for x in self.V[w].labels]
        word = braid_from_marked_state(left, right)
        b = self.KLRW.KLRWBraid._element_constructor_(self.V[w].state, word)
        assert b.left_state() == self.V[v].state
        return b

    def el(self, v, w, sigma=None, coeff=1):
        return self.KLRW.term(self.braid(v, w, sigma), self.Dalg(coeff))

    def word_el(self, v, word, coeff=1):
        """element given by a word of crossings (1-based positions) read from the state of v."""
        e = self.KLRW.element_from_braid(tuple(word), left_state=self.V[v].state)
        return self.Dalg(coeff) * e

    def gen(self, labels, i, intertwine=True):
        """g_i on a labelled state (1-based positions i, i+1): phi_i = (x_i - x_{i+1}) psi_i - r_c for two
        black strands of the same colour (if intertwine), psi_i otherwise.  Returns (element, new labels)."""
        a, b = labels[i - 1], labels[i]
        state = self._state_of_labels(labels)
        ps = self.KLRW.element_from_braid((i,), left_state=state)
        new = list(labels)
        new[i - 1], new[i] = b, a
        if intertwine and a not in ("WL", "WR") and b not in ("WL", "WR") and self.colour[a] == self.colour[b]:
            e = self.KLRW.idempotent(state)
            xa = self._dot_at(labels, i) * e
            xb = self._dot_at(labels, i + 1) * e
            el = (xa - xb) * ps - self.Dalg("r_%d" % self.colour[a]) * e
            return el, tuple(new)
        return ps, tuple(new)

    def _state_of_labels(self, labels):
        nodes = []
        for x in labels:
            if x == "WL":
                nodes.append(NodeInFramedQuiver(self.kL, framing=True))
            elif x == "WR":
                nodes.append(NodeInFramedQuiver(self.kR, framing=True))
            else:
                nodes.append(NodeInFramedQuiver(self.colour[x]))
        return self._State._element_constructor_(tuple(nodes))

    def _dot_at(self, labels, pos):
        x = labels[pos - 1]
        c = self.colour[x]
        idx = sum(1 for y in labels[:pos] if y not in ("WL", "WR") and self.colour[y] == c)
        return self.Dalg("x_%d_%d" % (c, idx))

    def path_el(self, labels, target, intertwine=True):
        """product of generators g along the insertion-sort reduced word from the labelled state
        ``labels`` to the labelled state ``target`` (a permutation of it)."""
        lab = tuple(labels)
        el = self.KLRW.idempotent(self._state_of_labels(lab))
        word = braid_from_marked_state(list(lab), list(target))
        for i in word:
            g, lab = self.gen(lab, i, intertwine)
            el = el * g
        assert lab == tuple(target), (lab, target)
        return el

    def sigma_of(self, v, w, braid):
        """element -> element: the strand of element p (at v) ends in the slot of sigma[p] (at w)."""
        lab = list(self.V[v].labels)
        for letter in braid.word():
            lab[letter - 1], lab[letter] = lab[letter], lab[letter - 1]
        tgt = self.V[w].labels
        return {a: b for a, b in zip(lab, tgt) if a not in ("WL", "WR")}

    def terms(self, v, w, el):
        """list of (sigma, word, coefficient polynomial) of an element of e_v A e_w."""
        out = []
        for braid, coeff in el:
            out.append((self.sigma_of(v, w, braid), tuple(int(a) for a in braid.word()), coeff))
        return out

    def describe_term(self, v, w, sigma):
        sv, sw = self.V[v].st, self.V[w].st
        ch = []
        for p in self.elems:
            q = sigma[p]
            if sv[p] != sw[q] or q != p:
                ch.append("%s:%s>%s%s" % (p, sv[p], sw[q], "" if q == p else "(%s)" % q))
        return " ".join(ch)

    def show(self, v, w, el, indent="   "):
        lines = []
        for sigma, word, coeff in self.terms(v, w, el):
            lines.append("%s[%s]  %s" % (indent, self.describe_term(v, w, sigma), coeff))
        return "\n".join(lines)

    # ---- maps as dicts v -> {w: el} ----------------------------------------------------
    def component(self, k, l):
        """the component S_k -> S_l of the total differential (dict v -> dict w -> el)."""
        out = {}
        for v in self.by_env[k]:
            row = {w: e for w, e in self.d.get(v, {}).items() if self.V[w].env == l}
            if row:
                out[v] = row
        return out

    def compose(self, A, B):
        out = {}
        for v, row in A.items():
            acc = defaultdict(lambda: self.KLRW.zero())
            for u, a in row.items():
                for w, b in B.get(u, {}).items():
                    acc[w] += a * b
            acc = {w: x for w, x in acc.items() if not x.is_zero()}
            if acc:
                out[v] = acc
        return out

    def add(self, *maps, coeffs=None):
        coeffs = coeffs or [1] * len(maps)
        acc = defaultdict(lambda: defaultdict(lambda: self.KLRW.zero()))
        for M, c in zip(maps, coeffs):
            for v, row in M.items():
                for w, x in row.items():
                    acc[v][w] += self.Dalg(c) * x
        return {v: {w: x for w, x in row.items() if not x.is_zero()} for v, row in acc.items()
                if any(not x.is_zero() for x in row.values())}

    def restrict(self, M, src=None, tgt=None):
        out = {}
        for v, row in M.items():
            if src is not None and not src(v):
                continue
            r = {w: x for w, x in row.items() if tgt is None or tgt(w)}
            if r:
                out[v] = r
        return out

    def is_zero(self, M):
        return all(x.is_zero() for row in M.values() for x in row.values())

    def env_d(self, k):
        return self.component(k, k)

    def D2(self, verts=None):
        """components of D^2 (restricted to a set of vertices), non-zero ones."""
        verts = set(range(len(self.V))) if verts is None else set(verts)
        Dm = {v: {w: x for w, x in self.d.get(v, {}).items() if w in verts} for v in verts}
        return self.compose(Dm, Dm)

    # ---- homogeneous bases -------------------------------------------------------------------
    def _degree_data(self):
        if not hasattr(self, "_dd"):
            gens = list(self.Dalg.gens())
            vecs = [tuple(int(a) for a in self.Dalg.element_degree(g, self.G)._vector_()) for g in gens]
            from scipy.optimize import linprog
            import numpy as np
            A = -np.array(vecs, dtype=float)
            res = linprog(np.zeros(len(vecs[0])), A_ub=A, b_ub=-np.ones(len(vecs)), bounds=(-50, 50), method="highs")
            assert res.status == 0
            f = [int(round(4 * a)) for a in res.x]
            w = [sum(a * b for a, b in zip(f, v)) for v in vecs]
            assert all(x > 0 for x in w), w
            n, dim = len(gens), len(vecs[0])
            last = []
            for k in range(n):
                cand = [i for i in range(dim) if vecs[k][i] and not any(vecs[l][i] for l in range(k + 1, n))]
                last.append(cand[0] if cand else None)
            self._dd = (gens, vecs, f, w, last)
        return self._dd

    def monomials_of_degree(self, degree):
        key = tuple(int(a) for a in degree._vector_())
        if key in self._mono_cache:
            return self._mono_cache[key]
        gens, vecs, f, w, last = self._degree_data()
        n = len(gens)
        out = []

        def rec(k, rest, acc):
            if sum(a * b for a, b in zip(f, rest)) < 0:
                return
            if k == n:
                if not any(rest):
                    out.append(tuple(acc))
                return
            i = last[k]
            if i is not None:
                e, rem = divmod(rest[i], vecs[k][i])
                if rem or e < 0:
                    return
                rec(k + 1, tuple(a - e * b for a, b in zip(rest, vecs[k])), acc + [e])
                return
            e = 0
            cur = rest
            while sum(a * b for a, b in zip(f, cur)) >= 0:
                rec(k + 1, cur, acc + [e])
                e += 1
                cur = tuple(a - b for a, b in zip(cur, vecs[k]))

        rec(0, key, [])
        res = []
        for exps in out:
            m = self.Dalg.one()
            for g, e in zip(gens, exps):
                if e:
                    m *= g ** e
            res.append(m)
        self._mono_cache[key] = res
        return res

    def basis(self, v, w, degree=None):
        """homogeneous basis of e_v A e_w of the degree deg(w) - deg(v) (+ given extra degree)."""
        deg = self.V[w].degree - self.V[v].degree if degree is None else degree
        out = []
        for braid in self.KLRW.KLRWBraid.braids_by_states(self.V[v].state, self.V[w].state):
            for m in self.monomials_of_degree(deg - self.KLRW.braid_degree(braid)):
                out.append(self.KLRW.term(braid, m))
        return out


# ---- linear algebra ------------------------------------------------------------------------
def coords(el):
    out = {}
    for braid, coeff in el:
        for exp, c in coeff.iterator_exp_coeff():
            out[(braid.left_state(), braid.right_state(), braid.word(), exp)] = c
    return out


class MapSystem:
    """
    Unknown map g = (g_{vw}) from the vertex set Src to Tgt, g_{vw} homogeneous of degree
    deg(w) - deg(v) + shift, hdeg(w) = hdeg(v) + hshift.  ``allowed(v, w, basis_element)`` may
    restrict the ansatz.  The equation is that of a twisted-complex component:

        sum_u dS_{vu} g_{uw} + sum_u g_{vu} dT_{uw} = rhs_{vw}     (first-then products)

    where dS, dT are dict-maps (the differentials of the source and target complexes).
    """

    def __init__(self, B, Src, Tgt, dS, dT, hshift=-1, shift=None, allowed=None, eq_src=None, eq_tgt=None):
        self.B = B
        self.vars = []
        shift = B.G.zero() if shift is None else shift
        for v in Src:
            for w in Tgt:
                if B.V[w].hdeg != B.V[v].hdeg + hshift:
                    continue
                for b in B.basis(v, w, B.V[w].degree - B.V[v].degree + shift):
                    if allowed is None or allowed(v, w, b):
                        self.vars.append((v, w, b))
        self.rows = {}
        self.entries = defaultdict(lambda: QQ(0))
        for k, (v, w, b) in enumerate(self.vars):
            # sum_u dS_{u' v}... : contributions (v', w) from dS_{v' v} * b
            for v2, row in dS.items():
                if v in row:
                    self._add(k, (v2, w), row[v] * b)
            for w2, a in dT.get(w, {}).items():
                self._add(k, (v, w2), b * a)

    def _row(self, key):
        if key not in self.rows:
            self.rows[key] = len(self.rows)
        return self.rows[key]

    def _add(self, k, vw, el, s=1):
        for c, val in coords(el).items():
            self.entries[self._row((vw, c)), k] += s * val

    def matrix(self):
        from sage.matrix.constructor import matrix
        return matrix(QQ, len(self.rows), len(self.vars), dict(self.entries), sparse=True)

    def vector_of(self, M):
        """coordinates of a dict-map (components must lie in the ansatz)."""
        from sage.modules.free_module_element import vector
        index = {}
        for k, (v, w, b) in enumerate(self.vars):
            ((braid, mon),) = list(b)
            ((exp, _),) = list(mon.iterator_exp_coeff())
            index[(v, w, braid.word(), exp)] = k
        vec = vector(QQ, len(self.vars), sparse=True)
        missing = []
        for v, row in M.items():
            for w, el in row.items():
                for braid, coeff in el:
                    for exp, c in coeff.iterator_exp_coeff():
                        key = (v, w, braid.word(), exp)
                        if key not in index:
                            missing.append(key)
                        else:
                            vec[index[key]] += c
        return vec, missing

    def rhs_vector(self, R):
        from sage.modules.free_module_element import vector
        vals = defaultdict(lambda: QQ(0))
        for v, row in R.items():
            for w, el in row.items():
                for c, val in coords(el).items():
                    vals[self._row(((v, w), c))] += val
        vec = vector(QQ, len(self.rows), sparse=True)
        for i, x in vals.items():
            vec[i] = x
        return vec

    def assemble(self, x):
        B = self.B
        M = defaultdict(lambda: defaultdict(lambda: B.KLRW.zero()))
        for k, (v, w, b) in enumerate(self.vars):
            if x[k] != 0:
                M[v][w] += B.Dalg(x[k]) * b
        return {v: dict(r) for v, r in M.items()}


def homotopy_images(B, Src, Tgt, dS, dT, shift=None, allowed=None):
    """the maps dS h - h dT (null-homotopic anti-chain maps) for all basis homotopies h (hdeg preserving), as list of dict-maps
    together with the list of h's."""
    sysH = MapSystem(B, Src, Tgt, dS, dT, hshift=0, shift=shift, allowed=allowed)
    out = []
    for (v, w, b) in sysH.vars:
        h = {v: {w: b}}
        img = B.add(B.compose(B.restrict(dS, tgt=lambda u: u == v), h), B.compose(h, dT), coeffs=[1, -1])  # gauge (1+h)D(1-h)
        out.append(img)
    return sysH, out


# ---- relations up to homotopy -----------------------------------------------------------
def map_degree(B, M):
    for v, row in M.items():
        for w, x in row.items():
            if not x.is_zero():
                return x.degree(check_if_homogeneous=True) - (B.V[w].degree - B.V[v].degree)
    return None


def _hom_images(B, S, T, dS, dT, shift, hshift=0):
    sysH = MapSystem(B, S, T, dS, dT, hshift=hshift, shift=shift)
    imgs = []
    for (v, w, b) in sysH.vars:
        h = {v: {w: b}}
        imgs.append(B.add(B.compose(B.restrict(dS, tgt=lambda u: u == v), h), B.compose(h, dT), coeffs=[1, -1]))  # d h - h d
    return sysH, imgs


def solve_relation(B, target, generators, S, T, dS, dT, hshift=-1):
    """
    Solve  target = sum_i a_i * gen_i + [d, h]   (gen_i dict-maps S -> T of the degree of target, a_i in QQ,
    h a homotopy S -> T of the same degree).  Returns (solvable, list of a-vectors spanning the affine
    solution set's direction in the a-coordinates, a particular solution a).
    """
    from sage.matrix.constructor import matrix
    from sage.modules.free_module_element import vector
    deg = map_degree(B, target)
    sysM = MapSystem(B, S, T, dS, dT, hshift=hshift, shift=deg)
    cols = []
    for g in generators:
        vec, miss = sysM.vector_of(g)
        assert not miss, ("generator outside ansatz", miss[:2])
        cols.append(vec)
    sysH, imgs = _hom_images(B, S, T, dS, dT, deg, hshift=hshift + 1)
    for im in imgs:
        vec, miss = sysM.vector_of(im)
        assert not miss
        cols.append(vec)
    rhs, miss = sysM.vector_of(target)
    assert not miss
    if not cols:
        return rhs.is_zero(), [], None
    A = matrix(QQ, cols).transpose()
    try:
        x = A.solve_right(rhs)
    except ValueError:
        return False, [], None
    K = A.right_kernel_matrix()
    n = len(generators)
    dirs = [K.row(i)[:n] for i in range(K.nrows()) if any(K.row(i)[:n])]
    return True, dirs, x[:n]


def divide(B, Nat, zeta, S, T, dS, dT, hshift=-1, allowed=None):
    """
    Find a polynomial map R : S -> T (degree deg(Nat) - deg(zeta), complete ansatz) and a homotopy h with
        Nat = zeta * R + [d, h]          (zeta: dict v -> {v: polynomial*e_v} on S, at the source).
    Returns (solvable, R (dict-map) or None, dimension of the space of such R (affine), sysR).
    """
    from sage.matrix.constructor import matrix
    from sage.modules.free_module_element import vector
    degN = map_degree(B, Nat)
    degz = map_degree(B, zeta)
    sysN = MapSystem(B, S, T, dS, dT, hshift=hshift, shift=degN)
    sysR = MapSystem(B, S, T, dS, dT, hshift=hshift, shift=degN - degz, allowed=allowed)
    cols = []
    for (v, w, b) in sysR.vars:
        vec, miss = sysN.vector_of(B.compose(zeta, {v: {w: b}}))
        assert not miss
        cols.append(vec)
    nR = len(cols)
    sysH, imgs = _hom_images(B, S, T, dS, dT, degN, hshift=hshift + 1)
    for im in imgs:
        vec, miss = sysN.vector_of(im)
        assert not miss
        cols.append(vec)
    rhs, miss = sysN.vector_of(Nat)
    assert not miss
    A = matrix(QQ, cols).transpose()
    try:
        x = A.solve_right(rhs)
    except ValueError:
        return False, None, None, sysR
    K = A.right_kernel_matrix()
    dimR = matrix(QQ, [K.row(i)[:nR] for i in range(K.nrows())]).rank() if K.nrows() else 0
    R = sysR.assemble(x[:nR])
    return True, R, dimR, sysR


def regauge(B, k, l, zero_block):
    """Replace the component S_k -> S_l of B.d by g + (d h - h d) for a homotopy h : S_k -> S_l
    (complete ansatz) such that the new component vanishes on the pairs (v, w) with zero_block(v, w).
    Only this component is changed (enough for the pairwise tests; the higher components of the
    glued complex would change too).  Returns True if possible."""
    from sage.matrix.constructor import matrix
    from sage.modules.free_module_element import vector
    Sk, Sl = B.by_env[k], B.by_env[l]
    dk, dl = B.env_d(k), B.env_d(l)
    g = B.component(k, l)
    sysM = MapSystem(B, Sk, Sl, dk, dl, hshift=B.dd)
    sysH, imgs = _hom_images(B, Sk, Sl, dk, dl, B.G.zero(), hshift=B.dd + 1)
    rows = [i for i, (v, w, b) in enumerate(sysM.vars) if zero_block(v, w)]
    vg, miss = sysM.vector_of(g)
    assert not miss
    cols = []
    for im in imgs:
        vec, miss = sysM.vector_of(im)
        assert not miss
        cols.append(vec)
    if not rows:
        return True
    A = matrix(QQ, [[c[i] for i in rows] for c in cols]).transpose() if cols else matrix(QQ, len(rows), 0)
    rhs = vector(QQ, [-vg[i] for i in rows])
    try:
        x = A.solve_right(rhs)
    except ValueError:
        return False
    new = vg + sum((x[j] * cols[j] for j in range(len(cols)) if x[j]), vector(QQ, len(vg), sparse=True))
    G = sysM.assemble(new)
    for v in Sk:
        row = B.d.get(v, {})
        for w in list(row):
            if B.V[w].env == l:
                del row[w]
        for w, el in G.get(v, {}).items():
            if not el.is_zero():
                row[w] = el
        B.d[v] = row
    return True
