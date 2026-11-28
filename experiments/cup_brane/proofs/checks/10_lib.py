"""
10 -- framework for ONE gluing step over the polynomial (non-inverted) KLRW algebra, base QQ.
(proofs/10_gluing_normal_form.md)

    sage -python 10_lib.py A3_w2 1        # self-test: dims of Z, B at step 1, poset description

Set-up exactly as glue/glue_poly.py, glue/poly_step.py (same chains, same algebra, same shifts,
envelope S_k rescaled by the unit monomial m_k of glue_analyze.nonneg_rescaling), but:

  * the codomain of a step can be the full glued complex C_{<k} (built from representatives
    chosen by the caller, e.g. a normal form) or any sub-family of envelopes;
  * the spaces are explicit:  M = graded maps S_k[shift] -> codomain (hdeg 0),
    H = graded maps S_k[shift] -> codomain[-1] (homotopies),  Dn: M -> M' (d g - g d),
    Dp: H -> M (d h + h d up to the klrw sign),  Z = ker Dn,  B = im Dp;
  * every coordinate has a key  (tgt_env, tgt_eps, src_eps, word, params, dots)  and a poset
    description (element: state_source > state_target (label)).

Poset language (glue/poset_table.py): element p in envelope of ideal J is in state
A (in J, left of W), BL (in J, right of W), BR (not in J, left of W'), C (not in J, right of W').
"""
import os
import sys
import json
import time
import itertools
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
CUP = os.path.abspath(os.path.join(HERE, "..", ".."))
GLUE = os.path.join(CUP, "glue")
for p in (GLUE, CUP):
    if p not in sys.path:
        sys.path.insert(0, p)
import patches  # noqa: E402

patches.install()
import glue as G  # noqa: E402
import glue_analyze as analyze  # noqa: E402
from sage.all import QQ, ZZ, matrix, vector, CartanType, RootSystem  # noqa: E402
from klrw.framed_dynkin import FramedDynkinDiagram_with_dimensions, NodeInFramedQuiver  # noqa: E402
from klrw.klrw_algebra import KLRWAlgebra  # noqa: E402
from klrw.stable_envelopes import stable_envelope  # noqa: E402
from klrw.standard_ebranes import weight_poset_in_minuscule_rep, moving_strands_from_weights  # noqa: E402
from klrw.free_complex import ShiftedObject  # noqa: E402

DATA10 = os.path.join(HERE, "10_data")
STATE_ORDER = {"A": 0, "BL": 1, "BR": 2, "C": 3}


def log(*a):
    print(*a, flush=True)


def mono_str(params):
    if isinstance(params, dict):
        params = sorted(params.items())
    return " ".join(n if e == 1 else "%s^%d" % (n, e) for n, e in params) or "1"


class Case:
    """
    Algebra, envelopes, shifts and poset naming.

      Case("A3_w2")                    from the dump glue/data/A3_w2.json (shift: polynomial
                                       normalisation of GLUING.md section 3)
      Case("D4_w3")                    minuscule case without dump (chains from klrw; no rescaling;
                                       step-local work only, shift from the coefficient rule)
      Case(spec=dict(...))             artificial: ct=[T, r], kL, kR (colours of the red strands),
                                       elements=[(name, colour), ...] in a linear extension,
                                       less=[(a, b), ...] (a < b; transitively closed by the code),
                                       envelopes=[(left names innermost first, right names outermost
                                       first), ...] in gluing order.
    """

    def __init__(self, case=None, spec=None):
        self.case = case if case is not None else spec.get("name", "artificial")
        path = os.path.join(GLUE, "data", "%s.json" % case) if case else None
        self.has_dump = bool(path and os.path.exists(path))
        from klrw.framed_dynkin import NodeInFramedQuiver as NQ
        if spec is None:
            T, rest = case[0], case[1:]
            rank, node = rest.split("_w")
            ct = CartanType([T, int(rank)])
            self.ct = ct
            Phi = RootSystem(ct)
            lambd = Phi.weight_lattice().fundamental_weight(int(node))
            pos = weight_poset_in_minuscule_rep(Phi, lambd)
            pos_dual = pos.dual()
            seqs = {}
            for mu in pos:
                rs = tuple(moving_strands_from_weights(iter(next(pos_dual.maximal_chains_iterator([mu])))))
                ls = tuple(moving_strands_from_weights(reversed(next(pos.maximal_chains_iterator([mu])))))
                seqs[mu] = (ls, rs)
            (lam_index, _), = tuple(lambd)
            self.lf = NQ(lam_index, framing=True)
            self.rf = NQ(ct.opposition_automorphism()[lam_index], framing=True)
            self.weights = list(pos_dual.linear_extension())
            env_seqs = [seqs[mu] for mu in self.weights]
            words = [([int(x.node) for x in l], [int(x.node) for x in r]) for l, r in env_seqs]
            self.cartan = [T, int(rank)]
            explicit = None
        else:
            ct = CartanType(spec["ct"])
            self.ct = ct
            self.cartan = list(spec["ct"])
            self.lf = NQ(spec["kL"], framing=True)
            self.rf = NQ(spec["kR"], framing=True)
            colour = dict(spec["elements"])
            env_seqs = [(tuple(NQ(colour[x]) for x in l), tuple(NQ(colour[x]) for x in r))
                        for l, r in spec["envelopes"]]
            words = [([colour[x] for x in l], [colour[x] for x in r]) for l, r in spec["envelopes"]]
            self.weights = list(range(len(env_seqs)))
            explicit = spec
        self.env_seqs = env_seqs
        if self.has_dump:
            D = json.load(open(path))
            self.D = D
            glue_terms = [t for t in D["terms"] if t["src_envelope"] != t["tgt_envelope"]]
            self.resc, _ = analyze.nonneg_rescaling(D, glue_terms, D["variables"])
            assert [str(w) for w in self.weights] == D["weights_in_gluing_order"]
        else:
            self.D = None
            self.resc = [dict() for _ in env_seqs]
        DD = FramedDynkinDiagram_with_dimensions(ct)
        DD[self.lf] += 1
        DD[self.rf] += 1
        l0, r0 = env_seqs[0]
        for nd in l0 + r0:
            DD[nd] += 1
        for v in DD.quiver.vertices():
            DD.dimensions_dict[v] += 0
        self.KZ = KLRWAlgebra(ZZ, DD, dot_scaling=True, edge_scaling=True, vertex_scaling=True,
                              invertible_parameters=False, warnings=True)
        self.n = len(l0) + len(r0)
        self.vert = defaultdict(list)
        for eps in itertools.product(range(2), repeat=self.n):
            self.vert[sum(eps)].append(eps)
        self._stab = {}
        self.KQ = self.KZ._replace_(base_R=QQ)
        self.Gr = self.KQ.grading_group
        self.Dalg = self.KQ.base()
        self.names = list(self.Dalg.variable_names())
        self.nenv = len(env_seqs)
        if explicit is None:
            def names(word):
                cnt = Counter()
                out = []
                for c in word:
                    cnt[c] += 1
                    out.append((c, cnt[c]))
                return out
            canon = names(words[-1][0] + words[-1][1])
            self.elem_name = {x: "p%d" % (i + 1) for i, x in enumerate(canon)}
            self.colour = {self.elem_name[x]: x[0] for x in canon}
            self.info = {i: ([self.elem_name[x] for x in names(l + r)], len(l)) for i, (l, r) in enumerate(words)}
        else:
            self.colour = dict(explicit["elements"])
            self.info = {i: (list(l) + list(r), len(l)) for i, (l, r) in enumerate(explicit["envelopes"])}
        self.elems = sorted(self.colour, key=lambda x: int(x[1:]))
        self.ideal = {i: frozenset(self.info[i][0][:self.info[i][1]]) for i in range(self.nenv)}
        if explicit is None:
            ideals = list(self.ideal.values())
            self.less = {(p, q) for p in self.elems for q in self.elems
                         if p != q and all(p in I for I in ideals if q in I)}
        else:
            less = set(map(tuple, explicit.get("less", [])))
            changed = True
            while changed:
                changed = False
                for (a, b) in list(less):
                    for (c, d) in list(less):
                        if b == c and (a, d) not in less:
                            less.add((a, d))
                            changed = True
            self.less = less
        from degree_model import edges as dyn_edges
        self.E = dyn_edges(self.cartan)
        self.adj = lambda a, b: frozenset((a, b)) in self.E
        self.index = {p: int(p[1:]) for p in self.elems}

    def stab_sequences(self, k):
        return self.env_seqs[k]

    def depth(self, k):
        """element -> ('L' or 'R', depth in its stack of envelope k; 1 = innermost, next to the red strand)"""
        chain, nl = self.info[k]
        out = {}
        for s, p in enumerate(chain):
            out[p] = ("L", s + 1) if s < nl else ("R", len(chain) - s)
        return out

    def linkers(self, a, b):
        """elements strictly between a < b (same colour) whose colour is adjacent to c(a), by index"""
        if (b, a) in self.less:
            a, b = b, a
        return sorted((z for z in self.elems if (a, z) in self.less and (z, b) in self.less
                       and self.adj(self.colour[z], self.colour[a])), key=lambda z: self.index[z])

    # ------------------------------------------------------------------ envelopes
    use_tree = False   # True: build every envelope from the tree formula instead of klrw's solver

    def stab_tree(self, k):
        """
        The envelope S_k from the tree formula (formula.Stack with two punctures, global numbering,
        NOTES section 2 "two punctures"; klrw basis braids via fast.braid_for), as a
        KLRWPerfectComplex in the vertex order of this Case (itertools.product over the chain:
        left stack innermost first, right stack outermost first).  Equivariant degrees: 0 at the
        vertex eps = 0, propagated along the differential (deg P_v = deg P_w - deg d_vw).
        """
        from cupbrane import Cube
        from formula import Stack
        from sample_verify import element as tree_element
        from klrw.perfect_complex import KLRWPerfectComplex, KLRWIrreducibleProjectiveModule
        chain, nl = self.info[k]
        left, right = chain[:nl], chain[nl:]
        lw = [self.colour[x] for x in left]
        rw_in = [self.colour[x] for x in reversed(right)]
        P = [(int(self.lf.node), lw), (int(self.rf.node), rw_in)]
        cube = Cube(self.KQ, P, build=False)
        st = Stack(self.cartan, lw + rw_in, puncture=[0] * len(lw) + [1] * len(rw_in))
        n = len(chain)

        def to_cube(eps):
            return tuple(eps[:nl]) + tuple(reversed(eps[nl:]))
        verts = [eps for eps in itertools.product(range(2), repeat=n)]
        I_of = {eps: frozenset(s + 1 for s, e in enumerate(to_cube(eps)) if e) for eps in verts}
        eps_of = {I: eps for eps, I in I_of.items()}
        St = self.KQ.KLRWBraid.KLRWstate_set
        from klrw.framed_dynkin import NodeInFramedQuiver as NQ
        for eps in verts[:4] + verts[-4:]:
            pos, _ = self.layout(k, eps)
            mine = St._element_constructor_(tuple(self.lf if x == "W" else self.rf if x == "W'" else NQ(self.colour[x]) for x in pos))
            assert cube.state(to_cube(eps)) == mine, (k, eps)
        cache = {}
        d = {}
        for eps in verts:
            I = I_of[eps]
            out = defaultdict(lambda: self.KQ.zero())
            for term in st.terms_from(I):
                out[eps_of[term[0]]] += tree_element(cube, st, I, term, cache)
            d[eps] = {w: x for w, x in out.items() if not x.is_zero()}
        # degrees
        G = self.Gr
        deg = {tuple([0] * n): G.zero()}
        pending = True
        while pending:
            pending = False
            for v in verts:
                if v in deg:
                    continue
                for w, x in d[v].items():
                    if w in deg:
                        deg[v] = deg[w] - x.degree(check_if_homogeneous=True)
                        pending = True
                        break
        assert len(deg) == len(verts)
        for v in verts:
            for w, x in d[v].items():
                assert deg[w] - deg[v] == x.degree(check_if_homogeneous=True)
        projectives = {}
        pos_of = {}
        for h, lst in self.vert.items():
            projectives[h] = [KLRWIrreducibleProjectiveModule(cube.state(to_cube(eps)), deg[eps]) for eps in lst]
            for i, eps in enumerate(lst):
                pos_of[eps] = i
        diff = {}
        for h, lst in self.vert.items():
            if h == 0:
                continue
            ent = {}
            for eps in lst:
                for w, x in d[eps].items():
                    ent[(pos_of[w], pos_of[eps])] = x
            diff[h] = matrix(self.KQ.opposite, len(projectives[h - 1]), len(projectives[h]), ent, sparse=True)
        return KLRWPerfectComplex(ring=self.KQ, projectives=projectives, differential=diff, differential_degree=-1)

    def stab(self, k):
        if k not in self._stab and self.use_tree:
            self._stab[k] = self.stab_tree(k)
        if k not in self._stab:
            ls, rs = self.env_seqs[k]
            st = stable_envelope(self.KZ, self.lf, self.rf, left_sequence=ls, right_sequence=rs)
            self._stab[k] = st.base_change(self.KQ)
        return self._stab[k]

    def mdeg(self, mono):
        return self.Gr.sum([e * self.Dalg.element_degree(self.Dalg(x), self.Gr) for x, e in mono.items() if e])

    def shifted(self, k, extra=None):
        """S_k[shift] as in glue_poly (polynomial normalisation)."""
        lseq, rseq = self.env_seqs[k]
        Gr = self.Gr
        degree = sum(Gr.crossing_grading(lseq[i], lseq[j]) for j in range(len(lseq)) for i in range(j))
        degree += sum(Gr.crossing_grading(lseq[i], self.lf) for i in range(len(lseq)))
        shift_h = -len(lseq) + 1
        eq = -degree + self.mdeg(self.resc[k]) - self.mdeg(self.resc[0])
        if extra is not None:
            eq = eq + extra
        return self.stab(k)[shift_h, eq]

    def base_complex(self, k):
        """S_k (unshifted, equivariant shift of the polynomial normalisation relative to S_0) with provenance."""
        st = self.stab(k)
        prov = {G.hint(g): [(k, self.vert[G.hint(g)][p]) for p in range(len(projs))]
                for g, projs in st.projectives().items()}
        return st, prov

    def covers(self, k):
        """envelopes j whose ideal is the ideal of k minus one element"""
        Ik = self.ideal[k]
        return [j for j in range(self.nenv) if self.ideal[j] < Ik and len(Ik - self.ideal[j]) == 1]

    def below(self, k):
        Ik = self.ideal[k]
        return [j for j in range(self.nenv) if self.ideal[j] < Ik]

    # ------------------------------------------------------------------ poset language
    def layout(self, env, eps):
        chain, nl = self.info[env]
        left = list(range(nl))
        right = list(range(nl, len(chain)))
        pos = [chain[s] for s in reversed(left) if eps[s] == 0] + ["W"] + [chain[s] for s in left if eps[s] == 1] \
            + [chain[s] for s in right if eps[s] == 0] + ["W'"] + [chain[s] for s in reversed(right) if eps[s] == 1]
        state = {}
        for s in left:
            state[chain[s]] = "A" if eps[s] == 0 else "BL"
        for s in right:
            state[chain[s]] = "BR" if eps[s] == 0 else "C"
        return pos, state

    def sigma(self, env_s, eps_s, env_t, eps_t, word):
        """bijection: element whose strand starts at source position -> element at the end position"""
        pos_s, _ = self.layout(env_s, eps_s)
        pos_t, _ = self.layout(env_t, eps_t)
        lab = list(pos_s)
        for letter in word:
            lab[letter - 1], lab[letter] = lab[letter], lab[letter - 1]
        return {a: b for a, b in zip(lab, pos_t) if a not in ("W", "W'")}

    def describe(self, env_s, eps_s, env_t, eps_t, word):
        """(moves string, source state string, sigma, states)"""
        _, st_s = self.layout(env_s, eps_s)
        _, st_t = self.layout(env_t, eps_t)
        sig = self.sigma(env_s, eps_s, env_t, eps_t, word)
        ch = []
        for p in self.elems:
            q = sig[p]
            if st_s[p] != st_t[q] or q != p:
                ch.append("%s:%s>%s%s" % (p, st_s[p], st_t[q], "" if q == p else "(%s)" % q))
        return " ".join(ch), " ".join("%s=%s" % (p, st_s[p]) for p in self.elems), sig, st_s, st_t


# ---------------------------------------------------------------------- glued complexes
class Glued:
    """A twisted complex built by iterated cones, with provenance (hdeg -> list of (env, eps))."""

    def __init__(self, case, complex_, prov, envs):
        self.case, self.E, self.prov, self.envs = case, complex_, prov, list(envs)

    @staticmethod
    def start(case, k=0):
        st, prov = case.base_complex(k)
        return Glued(case, st, prov, [k])

    @staticmethod
    def local(case, envs, extras=None):
        """
        Direct sum of the envelopes `envs` (increasing), each shifted exactly as it sits inside the
        iterated cone (S_0 unshifted, S_j as shifted(j)[differential degree]), no differential
        between them: the iterated cone of ZERO maps.  Codomain of the step-local computation.
        """
        envs = sorted(envs)
        j = envs[0]
        extras = extras or {}
        if j == 0:
            assert extras.get(0) is None
            gl = Glued.start(case, 0)
        else:
            sh = case.shifted(j, extras.get(j))
            T = sh[sh.differential.degree()]
            hs = G.hint(T.hom_shift())
            prov = {G.hint(g): [(j, case.vert[G.hint(g) + hs][p]) for p in range(len(projs))]
                    for g, projs in T.projectives().items()}
            gl = Glued(case, T, prov, [j])
        for j in envs[1:]:
            hom = case.shifted(j, extras.get(j)).hom_set(gl.E)
            gl = gl.cone(j, hom.zero())
        return gl

    def cone(self, k, rep):
        """Cone(rep: S_k[shift] -> self)"""
        new = rep.cone()
        dsh = new._domain_shifted
        hs2 = G.hint(dsh.hom_shift())
        new_prov = {}
        for g, projs in new.projectives().items():
            h = G.hint(g)
            nd = dsh.component_rank(g)
            new_prov[h] = [(k, self.case.vert[h + hs2][p]) for p in range(nd)] + self.prov.get(h, [])
            assert len(new_prov[h]) == len(projs)
        _ = new.differential  # forces d^2 = 0 check
        return Glued(self.case, new, new_prov, self.envs + [k])


def complex_keys(case, homset, dom_k, cod_prov, cod_hs):
    """keys of the ambient coordinates of a homset S_k[shift] -> codomain (shifted by cod_hs)"""
    amb = homset.basis
    names = case.names
    dom = homset.domain
    hs = G.hint(dom.hom_shift())
    keys = []
    for type_ in amb.types():
        gc = amb.graded_component_of_type(type_)
        g = G.hint(type_.grading)
        src_eps = case.vert[g + hs][type_.domain_index]
        tgt_env, tgt_eps = cod_prov[g + cod_hs][type_.codomain_index]
        for braid, exp in gc.basis(as_tuples=True):
            params, dots = {}, {}
            for p_, e in G.exp_items(exp):
                (dots if names[p_].startswith("x_") else params)[names[p_]] = e
            keys.append((tgt_env, tuple(tgt_eps), tuple(src_eps), tuple(int(a) for a in braid.word()),
                         tuple(sorted(params.items())), tuple(sorted(dots.items()))))
    assert len(keys) == len(amb)
    return keys


class Step:
    """
    The spaces of one gluing step  S_k[shift] -> glued (a Glued).
      self.keys  : coordinates of M (graded maps of hdeg 0)
      self.hkeys : coordinates of H (homotopies)
      self.Dn    : sparse matrix M -> M'  (Z = right kernel)
      self.Dp    : sparse matrix H -> M   (B = column space)
    """

    def __init__(self, case, k, glued, extra=None, verbose=True):
        t0 = time.time()
        self.case, self.k, self.glued = case, k, glued
        self.shifted = case.shifted(k, extra)
        hom_set = self.shifted.hom_set(glued.E)
        self.hom_set = hom_set
        self.amb_set = hom_set.basis._ambient_homset
        amb = self.amb_set.basis
        self.keys = complex_keys(case, self.amb_set, k, glued.prov, 0)
        self.index = {kk: i for i, kk in enumerate(self.keys)}
        self.Dn = hom_set.basis.next_differential
        self.Dp = hom_set.basis.previous_differential
        prev_set = self.amb_set.shift_codomain(-glued.E.differential.degree())
        self.prev_set = prev_set
        # hom shift of the shifted codomain relative to the original
        cod_shift = (G.hint(prev_set.codomain.hom_shift()) if hasattr(prev_set.codomain, "hom_shift") else 0) \
            - (G.hint(glued.E.hom_shift()) if hasattr(glued.E, "hom_shift") else 0)
        self.hkeys = complex_keys(case, prev_set, k, glued.prov, cod_shift)
        assert self.Dp.ncols() == len(self.hkeys) and self.Dp.nrows() == len(self.keys)
        self.Zmat = self.Dn.right_kernel_matrix()  # rows = basis of Z
        self.Bmod = self.Dp.sparse_matrix().column_module()
        self.dimZ = self.Zmat.nrows()
        self.dimB = self.Bmod.rank()
        self.seconds = time.time() - t0
        if verbose:
            log("step %d (S_%d -> envs %s): graded maps %d, homotopy coords %d, chain maps %d, null-homotopic %d [%.1fs]"
                % (k, k, glued.envs, len(self.keys), len(self.hkeys), self.dimZ, self.dimB, self.seconds))

    # -- conversions
    def element(self, vec):
        """ambient vector -> chain map element of hom_set"""
        amb_el = self.amb_set.basis._element_from_vector_(vector(QQ, vec) if not hasattr(vec, "dict") else vec,
                                                          check=False)
        return self.hom_set._element_constructor_(amb_el, check=False)

    def vec_of(self, terms):
        """dict key -> coeff  ->  ambient vector"""
        v = vector(QQ, len(self.keys), sparse=True)
        for kk, c in terms.items():
            v[self.index[kk]] = c
        return v

    def is_cycle(self, v):
        return (self.Dn * v).is_zero()

    def ext_rep(self):
        """the klrw representative of the Ext generator (ambient vector)"""
        ext_basis = self.hom_set.homology().basis
        assert len(ext_basis) == 1, len(ext_basis)
        rep = ext_basis(0).representative()
        return self.amb_set.basis._vector_from_element_(rep)

    def terms(self, v):
        return {self.keys[i]: c for i, c in v.dict().items() if c}

    def homotopy_image(self, j):
        """d h + h d for the j-th homotopy basis element, as dict key -> coeff"""
        col = self.Dp.column(j)
        return {self.keys[i]: c for i, c in col.dict().items() if c}

    # -- descriptions
    def desc(self, key):
        tgt_env, tgt_eps, src_eps, word, params, dots = key
        ch, st, sig, st_s, st_t = self.case.describe(self.k, src_eps, tgt_env, tgt_eps, word)
        return ch, st

    def table(self, v, file=None, title=None, show_state=True):
        lines = []
        if title:
            lines.append(title)
        rows = []
        for i, c in sorted(v.dict().items()):
            if not c:
                continue
            kk = self.keys[i]
            ch, st = self.desc(kk)
            rows.append((kk[0], ch, mono_str(kk[4]), mono_str(kk[5]), c, st, len(kk[3])))
        rows.sort(key=lambda r: (r[0], r[1], r[2], r[3], r[5]))
        for r in rows:
            lines.append("  ->S%d  %+3s  %-50s  %-22s dots %-10s | %s" % (r[0], r[4], "[" + r[1] + "]", r[2], r[3],
                                                                       r[5] if show_state else ""))
        out = "\n".join(lines)
        if file:
            file.write(out + "\n")
        return out

    def shapes(self, v):
        """grouped description: (env, moves, monomial, dots, |coeff|) -> count"""
        sh = Counter()
        for i, c in v.dict().items():
            if not c:
                continue
            kk = self.keys[i]
            ch, st = self.desc(kk)
            sh[(kk[0], ch, mono_str(kk[4]), mono_str(kk[5]), abs(c))] += 1
        return sh


def dump_terms(case, k, targets):
    """
    The terms of the stored (Laurent, klrw-representative) glued complex glue/data/<case>.json from
    envelope k to the envelopes `targets`, rescaled to the polynomial model, as {key: coeff}.
    """
    D = case.D
    glue_terms = [t for t in D["terms"] if t["src_envelope"] != t["tgt_envelope"]]
    _, new = analyze.nonneg_rescaling(D, glue_terms, D["variables"])
    P = D["projectives"]
    out = {}
    for t in new:
        if t["src_envelope"] != k or t["tgt_envelope"] not in targets:
            continue
        s, g = P[t["source"]], P[t["target"]]
        key = (g["envelope"], tuple(g["eps"]), tuple(s["eps"]), tuple(t["word"]),
               tuple(sorted(t["params"].items())), tuple(sorted(t["dots"].items())))
        out[key] = out.get(key, 0) + QQ(t["coeff"])
    return out


def l1_min(step, v0, Bbasis=None, fixed_zero=None, weights=None):
    """
    Among v0 + span(Bbasis) (Bbasis rows), minimise the weighted l1 norm, exactly (PPL).
    fixed_zero: list of coordinates forced to 0.  Returns the minimising vector (or None if infeasible).
    """
    from sage.numerical.mip import MixedIntegerLinearProgram
    if Bbasis is None:
        Bbasis = step.Bmod.basis()
    B = list(Bbasis)
    N = len(v0)
    p = MixedIntegerLinearProgram(solver="PPL", maximization=False)
    y = p.new_variable(real=True, nonnegative=False)
    s = p.new_variable(real=True, nonnegative=True)
    support = sorted(set(i for i, c in v0.dict().items() if c) | set(i for b in B for i in b.dict()))
    fz = set(fixed_zero or [])
    for i in support:
        expr = v0[i] + p.sum(b[i] * y[j] for j, b in enumerate(B) if b[i])
        if i in fz:
            p.add_constraint(expr == 0)
        else:
            p.add_constraint(s[i] - expr >= 0)
            p.add_constraint(s[i] + expr >= 0)
    w = weights or {}
    p.set_objective(p.sum(w.get(i, 1) * s[i] for i in support if i not in fz))
    try:
        p.solve()
    except Exception:
        return None
    yv = p.get_values(y)
    out = v0 + sum((yv[j] * b for j, b in enumerate(B)), vector(QQ, N, sparse=True))
    return out


def affine_solve(v0, Bbasis, zero_coords):
    """
    Representatives v0 + b (b in span Bbasis) with all coordinates in zero_coords equal to 0.
    Returns (particular solution or None, dimension of the solution space).
    """
    zc = sorted(zero_coords)
    if len(list(Bbasis)) == 0:
        ok = all(v0[i] == 0 for i in zc)
        return (v0, 0) if ok else (None, None)
    B = matrix(QQ, list(Bbasis), sparse=True)  # rows
    if not zc:
        return v0, B.rank()
    M = B.matrix_from_columns(zc)  # rows: b restricted
    rhs = vector(QQ, [-v0[i] for i in zc])
    try:
        y = M.solve_left(rhs)
    except ValueError:
        return None, None
    ker = M.left_kernel().dimension()
    return v0 + y * B, ker


if __name__ == "__main__":
    case = sys.argv[1] if len(sys.argv) > 1 else "A3_w2"
    k = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    C = Case(case)
    log("elements:", " ".join("%s:c%d" % (p, C.colour[p]) for p in C.elems))
    for j in range(C.nenv):
        log("  S_%d ideal %s, left word %s, right word %s" % (j, sorted(C.ideal[j], key=lambda x: int(x[1:])),
                                                          C.info[j][0][:C.info[j][1]], C.info[j][0][C.info[j][1]:]))
    gl = Glued.start(C, 0)
    for j in range(1, k):
        st = Step(C, j, gl)
        gl = gl.cone(j, st.element(st.ext_rep()))
    st = Step(C, k, gl)
    v = st.ext_rep()
    print(st.table(v, title="klrw representative at step %d" % k))
    for j in range(len(st.hkeys)):
        im = st.homotopy_image(j)
        if im:
            print("homotopy", j, st.desc(st.hkeys[j]), mono_str(st.hkeys[j][4]), mono_str(st.hkeys[j][5]),
                  "->", len(im), "terms")
