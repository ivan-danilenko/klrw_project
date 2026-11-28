"""
10 -- the symmetry sigma = mirror o transpose of the cup brane.

    sage -python 10_sym.py CASE [choice]       (choice of representatives at the non-unique steps:
                                               klrw | mono  -- as in 10_batch.py)

* transpose (flip): the anti-automorphism reading a diagram upside down (psi_i -> psi_i, x -> x,
  order of products reversed); it maps a complex to its dual and reverses the direction of every
  map.  Relations are preserved without signs (x1 psi - psi x2 = r  <->  psi x1 - x2 psi = r).
* mirror: reflection in a vertical line, psi_i -> (-1)^{[equal black colours]} psi_{N-i},
  dot at position i -> position N+1-i.  With this sign it is an automorphism of the presentation
  (same r, t, u): checked on the relations of README_FOR_PROVERS (the sign is needed for
  x1 psi - psi x2 = r and for the defects of the braid relation, which contain exactly one
  equal-colour crossing).
* on the poset: p -> p*, the colour-preserving order-reversing bijection; states A<->C, BL<->BR;
  envelope of the ideal J -> envelope of the ideal (P - J)*.

The script builds the glued complex (all components, with provenance), applies sigma to every
term, expands in the klrw basis and compares with the complex itself, component by component,
up to a sign per vertex and a monomial per pair of envelopes.
"""
import sys
import os
import importlib
from collections import defaultdict, Counter
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("10_lib")
import glue as G  # noqa: E402
from sage.all import QQ, ZZ  # noqa: E402

DUAL = {"A": "C", "C": "A", "BL": "BR", "BR": "BL"}
NF_PRED = {
    "mono": lambda p: p["nonmono_s"],
    "nfmin": lambda p: p["nonmono_s"] or (p["x_notmin"] and p["adjacent"]),
    "nfmax": lambda p: p["nonmono_s"] or (p["x_notmax"] and p["adjacent"]),
    "nfin": lambda p: p["nonmono_s"] or (p["x_notin"] and p["adjacent"]),
    "nfout": lambda p: p["nonmono_s"] or (p["x_notout"] and p["adjacent"]),
    "fullin": lambda p: p["nonmono_s"] or p["x_notin"],
    "nfin2": lambda p: p["nonmono_s"] or p["x_notin2"],
    "nfin3": lambda p: p["nonmono_s"] or p["x_notin3"],
    "nfin5": lambda p: p["nonmono_s"] or p["x_notin5"],
    "nfout5": lambda p: p["nonmono_s"] or p["x_notout5"],
}


class Sigma:
    def __init__(self, C):
        self.C = C
        K = C.KQ
        self.K = K
        self.D = K.base()
        self.States = K.KLRWBraid.KLRWstate_set
        # p -> p*
        self.star = self._star()
        self.env_star = {}
        for k in range(C.nenv):
            Jc = frozenset(self.star[p] for p in C.elems if p not in C.ideal[k])
            (j,) = [j for j in range(C.nenv) if C.ideal[j] == Jc]
            self.env_star[k] = j
        self.node = {}
        for p in C.elems:
            self.node[p] = self._node_of_colour(C.colour[p])
        self.node["W"] = C.lf
        self.node["W'"] = C.rf

    def _node_of_colour(self, c):
        from klrw.framed_dynkin import NodeInFramedQuiver
        return NodeInFramedQuiver(c)

    def _star(self):
        """colour-preserving order-reversing bijection of the poset, from the chains of the envelopes"""
        C = self.C
        # order relation: p < q iff every ideal containing q contains p
        ideals = [C.ideal[k] for k in range(C.nenv)]
        less = {(p, q) for p in C.elems for q in C.elems if p != q and all(p in I for I in ideals if q in I)}
        import itertools
        for perm in itertools.permutations(C.elems):
            f = dict(zip(C.elems, perm))
            if any(C.colour[p] != C.colour[f[p]] for p in C.elems):
                continue
            if all(((f[q], f[p]) in less) for (p, q) in less) and len(less) == len(
                    {(f[q], f[p]) for (p, q) in less}):
                return f
        raise ValueError("no colour-preserving anti-automorphism")

    def vertex(self, k, eps):
        """sigma of the vertex (k, eps): (k*, eps*)"""
        C = self.C
        _, st = C.layout(k, eps)
        ks = self.env_star[k]
        chain, nl = C.info[ks]
        st_star = {self.star[p]: DUAL[s] for p, s in st.items()}
        eps_s = tuple((0 if st_star[chain[s]] == "A" else 1) if s < nl else (0 if st_star[chain[s]] == "BR" else 1)
                      for s in range(len(chain)))
        # the mirrored layout must be the layout of the image vertex
        pos, _ = C.layout(k, eps)
        mir = [{"W": "W'", "W'": "W"}.get(x, self.star.get(x, x)) for x in reversed(pos)]
        pos_s, _ = C.layout(ks, eps_s)
        assert mir == pos_s, (k, eps, mir, pos_s)
        return ks, eps_s

    def state(self, names):
        return self.States._element_constructor_(tuple(self.node[x] for x in names))

    def dots_element(self, names, dots_at):
        """product of dots at the given 1-based positions of the state `names` (times the idempotent)"""
        st = self.state(names)
        poly = self.D.one()
        for pos in dots_at:
            idx = st.index_among_same_color(pos - 1)
            poly *= self.D.dot_variable(st[pos - 1], idx).monomial
        return poly * self.K.idempotent(st)

    def image(self, src_env, src_eps, tgt_env, tgt_eps, word, params, dots, coeff):
        """sigma of one term; returns (new src (env, eps), new tgt (env, eps), element of the algebra)"""
        C = self.C
        pos_s, _ = C.layout(src_env, src_eps)
        pos_t, _ = C.layout(tgt_env, tgt_eps)
        N = len(pos_s)
        # dots: x_c_k = k-th strand of colour c from the left of the source state
        dot_positions = []
        for name, e in dots:
            _, c, kk = name.split("_")
            c, kk = int(c), int(kk)
            cols = [i for i, x in enumerate(pos_s) if x not in ("W", "W'") and C.colour[x] == c]
            dot_positions += [cols[kk - 1] + 1] * e
        # sign of the mirror: equal black colours at a crossing
        lab = list(pos_s)
        sign = 1
        for letter in word:
            a, b = lab[letter - 1], lab[letter]
            if a not in ("W", "W'") and b not in ("W", "W'") and C.colour[a] == C.colour[b]:
                sign = -sign
            lab[letter - 1], lab[letter] = b, a
        assert [C.colour.get(x, x) for x in lab] == [C.colour.get(x, x) for x in pos_t]
        mir = lambda names: [{"W": "W'", "W'": "W"}.get(x, self.star.get(x, x)) for x in reversed(names)]
        new_word = tuple(N - i for i in reversed(word))
        left = mir(pos_t)
        el = self.K.element_from_braid(new_word, left_state=self.state(left)) if new_word else self.K.idempotent(self.state(left))
        if dot_positions:
            el = el * self.dots_element(mir(pos_s), [N + 1 - p for p in dot_positions])
        pm = self.D.one()
        for n, e in params:
            pm *= self.D(n) ** e
        el = (self.D(QQ(coeff) * sign) * pm) * el
        return self.vertex(tgt_env, tgt_eps), self.vertex(src_env, src_eps), el

    def terms_of(self, el):
        out = {}
        names = self.C.names
        for braid, poly in el.value if hasattr(el, "value") else el:
            for exp, c in poly.iterator_exp_coeff():
                if c == 0:
                    continue
                params, dots = {}, {}
                for p_, e in G.exp_items(exp):
                    (dots if names[p_].startswith("x_") else params)[names[p_]] = e
                out[(tuple(int(a) for a in braid.word()), tuple(sorted(params.items())), tuple(sorted(dots.items())))] = c
        return out


def complex_terms(C, glued):
    """all terms of the differential of a Glued, keyed by ((src env, eps), (tgt env, eps))"""
    E = glued.E
    out = defaultdict(dict)
    dd = G.hint(E.differential.degree().homological_part()) if hasattr(E.differential.degree(), "homological_part") else -1
    for g, mat in E.differential:
        h = G.hint(g)
        for (i, j), entry in mat.dict(copy=False).items():
            src = glued.prov[h][j]
            tgt = glued.prov[h + dd][i]
            for t in G.element_terms(C.KQ, entry):
                key = (tuple(t["word"]), tuple(sorted(t["params"].items())), tuple(sorted(t["dots"].items())))
                out[(src[0], tuple(src[1])), (tgt[0], tuple(tgt[1]))][key] = QQ(t["coeff"])
    return out, dd


def vertex_signs(edges):
    """solve rho(v,w) = eps(v) eps(w) over GF(2) (union-find with parity); returns 'consistent' or a conflict"""
    parent, par = {}, {}

    def find(x):
        if x not in parent:
            parent[x], par[x] = x, 0
        if parent[x] == x:
            return x, 0
        r, p = find(parent[x])
        parent[x], par[x] = r, par[x] ^ p
        return r, par[x]
    for v, w, rho in edges:
        if rho not in (1, -1):
            return "ratio %s not a sign" % rho
        b = 0 if rho == 1 else 1
        (rv, pv), (rw, pw) = find(v), find(w)
        if rv == rw:
            if pv ^ pw != b:
                return "INCONSISTENT at %s -> %s" % (v, w)
        else:
            parent[rv], par[rv] = rw, pv ^ pw ^ b
    return "consistent (%d components, %d vertices)" % (len(edges), len(parent))


def build(C, choice="klrw", reps=None):
    NF = importlib.import_module("10_nf")
    gl = L.Glued.start(C, 0)
    for k in range(1, C.nenv):
        st = L.Step(C, k, gl, verbose=False)
        v = st.ext_rep()
        if reps is not None and k in reps:
            v = reps[k](st, v)
        elif choice in NF_PRED and st.dimB:
            P = [NF.props(C, k, kk) for kk in st.keys]
            sol, dim = L.affine_solve(v, st.Bmod.basis(), [i for i in range(len(st.keys)) if NF_PRED[choice](P[i])])
            assert sol is not None, (k, choice)
            v = sol
        gl = gl.cone(k, st.element(v))
    return gl


def compare(C, S, T, edges=None):
    """sigma(T) versus T: per pair of envelopes, the ratio sigma(T)_comp / T_comp (if proportional)"""
    ratios = defaultdict(Counter)
    bad = []
    if edges is None:
        edges = []
    for (src, tgt), terms in T.items():
        img = None
        for key, c in terms.items():
            (s2, t2, el) = S.image(src[0], src[1], tgt[0], tgt[1], key[0], key[1], key[2], c)
            img = el if img is None else img + el
        tt = S.terms_of(img)
        target = T.get((s2, t2), {})
        if not tt and not target:
            continue
        # proportional?
        keys = set(tt) | set(target)
        rs = set()
        for kk in keys:
            a, b = tt.get(kk, 0), target.get(kk, 0)
            rs.add(None if (a == 0 or b == 0) else a / b)
        if len(rs) == 1 and None not in rs:
            rho = rs.pop()
            ratios[(src[0], tgt[0])][rho] += 1
            edges.append((src, tgt, rho))
        else:
            bad.append(((src, tgt), (s2, t2), tt, target))
            ratios[(src[0], tgt[0])]["not proportional"] += 1
    return ratios, bad


if __name__ == "__main__":
    case = sys.argv[1]
    choice = sys.argv[2] if len(sys.argv) > 2 else "klrw"
    C = L.Case(case)
    S = Sigma(C)
    print("p -> p*:", S.star, "  envelope -> envelope:", S.env_star)
    gl = build(C, choice)
    T, dd = complex_terms(C, gl)
    edges = []
    ratios, bad = compare(C, S, T, edges)
    for (a, b), r in sorted(ratios.items()):
        print("  S_%d -> S_%d  (image: S_%d -> S_%d):  %s" % (a, b, S.env_star[b], S.env_star[a], dict(r)))
    print("non-proportional components:", len(bad))
    print("vertex signs eps with ratio = eps(v) eps(w) on every component:", vertex_signs(edges))
    for (st, (s2, t2), tt, target) in bad[:6]:
        print("  component", st, "-> image", (s2, t2))
        print("     sigma:", tt)
        print("     actual:", target)
