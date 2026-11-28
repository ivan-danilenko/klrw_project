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
    """Algebra, envelopes, shifts and poset naming for one case of glue/data."""

    def __init__(self, case):
        self.case = case
        D = json.load(open(os.path.join(GLUE, "data", case + ".json")))
        self.D = D
        glue_terms = [t for t in D["terms"] if t["src_envelope"] != t["tgt_envelope"]]
        self.resc, _ = analyze.nonneg_rescaling(D, glue_terms, D["variables"])
        ct = CartanType([D["cartan_type"][0], D["cartan_type"][1]])
        self.ct = ct
        Phi = RootSystem(ct)
        lambd = Phi.weight_lattice().fundamental_weight(D["node"])
        pos = weight_poset_in_minuscule_rep(Phi, lambd)
        pos_dual = pos.dual()
        seqs = {}
        for mu in pos:
            rs = tuple(moving_strands_from_weights(iter(next(pos_dual.maximal_chains_iterator([mu])))))
            ls = tuple(moving_strands_from_weights(reversed(next(pos.maximal_chains_iterator([mu])))))
            seqs[mu] = (ls, rs)
        (lam_index, _), = tuple(lambd)
        self.lf = NodeInFramedQuiver(lam_index, framing=True)
        self.rf = NodeInFramedQuiver(ct.opposition_automorphism()[lam_index], framing=True)
        DD = FramedDynkinDiagram_with_dimensions(ct)
        DD[self.lf] += 1
        DD[self.rf] += 1
        l0, r0 = next(iter(seqs.values()))
        for nd in l0 + r0:
            DD[nd] += 1
        for v in DD.quiver.vertices():
            DD.dimensions_dict[v] += 0
        self.KZ = KLRWAlgebra(ZZ, DD, dot_scaling=True, edge_scaling=True, vertex_scaling=True,
                              invertible_parameters=False, warnings=True)
        self.weights = list(pos_dual.linear_extension())
        assert [str(w) for w in self.weights] == D["weights_in_gluing_order"]
        self.seqs = seqs
        self.n = len(l0) + len(r0)
        self.vert = defaultdict(list)
        for eps in itertools.product(range(2), repeat=self.n):
            self.vert[sum(eps)].append(eps)
        self._stab = {}
        self.KQ = self.KZ._replace_(base_R=QQ)
        self.Gr = self.KQ.grading_group
        self.Dalg = self.KQ.base()
        self.names = list(self.Dalg.variable_names())
        # poset naming
        envs = D["envelopes"]

        def names(word):
            cnt = Counter()
            out = []
            for c in word:
                cnt[c] += 1
                out.append((c, cnt[c]))
            return out
        canon = names(envs[-1]["left_word"] + envs[-1]["right_word"])
        self.elem_name = {x: "p%d" % (i + 1) for i, x in enumerate(canon)}
        self.colour = {self.elem_name[x]: x[0] for x in canon}
        self.elems = sorted(self.colour, key=lambda x: int(x[1:]))
        self.info = {e["index"]: ([self.elem_name[x] for x in names(e["left_word"] + e["right_word"])],
                                  len(e["left_word"])) for e in envs}
        self.ideal = {e["index"]: frozenset(self.info[e["index"]][0][:self.info[e["index"]][1]]) for e in envs}
        self.nenv = len(envs)
        # poset order (p < q iff every ideal containing q contains p) and Dynkin adjacency
        ideals = list(self.ideal.values())
        self.less = {(p, q) for p in self.elems for q in self.elems
                     if p != q and all(p in I for I in ideals if q in I)}
        from degree_model import edges as dyn_edges
        self.E = dyn_edges([D["cartan_type"][0], D["cartan_type"][1]])
        self.adj = lambda a, b: frozenset((a, b)) in self.E
        self.index = {p: int(p[1:]) for p in self.elems}

    def linkers(self, a, b):
        """elements strictly between a < b (same colour) whose colour is adjacent to c(a), by index"""
        if (b, a) in self.less:
            a, b = b, a
        return sorted((z for z in self.elems if (a, z) in self.less and (z, b) in self.less
                       and self.adj(self.colour[z], self.colour[a])), key=lambda z: self.index[z])

    # ------------------------------------------------------------------ envelopes
    def stab(self, k):
        if k not in self._stab:
            mu = self.weights[k]
            st = stable_envelope(self.KZ, self.lf, self.rf, left_sequence=self.seqs[mu][0],
                                 right_sequence=self.seqs[mu][1])
            self._stab[k] = st.base_change(self.KQ)
        return self._stab[k]

    def mdeg(self, mono):
        return self.Gr.sum([e * self.Dalg.element_degree(self.Dalg(x), self.Gr) for x, e in mono.items() if e])

    def shifted(self, k, extra=None):
        """S_k[shift] as in glue_poly (polynomial normalisation)."""
        mu = self.weights[k]
        lseq, rseq = self.seqs[mu]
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
        cod_shift = G.hint(prev_set.codomain.hom_shift())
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
