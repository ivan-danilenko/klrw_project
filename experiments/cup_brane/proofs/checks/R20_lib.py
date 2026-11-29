"""
R20 -- referee's own library for the report on proofs/20_module_level.md.

Independent of 20_lib / 20_modmaps / 15_lib: only klrw (the algebra), cupbrane.make_algebra and, where stated, the
envelopes of 10_lib (klrw's own stable_envelope or the tree formula) or of the stored branes (15_load).

* Grad: degree vectors in klrw's grading group; the lattice of parameter degrees; my own solver for the forced
  parameter monomial (exact rational linear algebra, integrality and sign checked).
* pieces(s, t, R, mode): a basis of the degree-R piece of e(s) A e(t) (klrw's braids_by_states, all dot monomials,
  the forced parameter monomial; mode "formal": exponents >= 0; mode "one": any sign, parameters evaluated at 1).
* coords(x, mode): coordinates of an element (braid word, dot/param exponents); "one": parameters set to 1.
* FreeCx: e(s) C as a complex of free Pol(s)-modules (basis = klrw's braids_by_states), and Singular scripts
  (my own) for exactness (syz / reduce), H_0 (vdim, kbase), Ann of a homology class.
"""
import os
import sys
import itertools
import subprocess
import tempfile
import time
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
CUP = os.path.abspath(os.path.join(HERE, "..", ".."))
for p in (CUP, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

from sage.all import QQ, ZZ, matrix, vector  # noqa: E402

SINGULAR = "/opt/anaconda3/envs/sage/bin/Singular"


def log(*a):
    print(*a, flush=True)


class Grad:
    def __init__(self, K):
        self.K = K
        self.D = K.base()
        self.G = K.grading_group
        self.names = list(self.D.variable_names())
        self.pnames = [n for n in self.names if not n.startswith("x_")]
        self.xnames = [n for n in self.names if n.startswith("x_")]
        self.pidx = [i for i, n in enumerate(self.names) if not n.startswith("x_")]
        self.xidx = [i for i, n in enumerate(self.names) if n.startswith("x_")]
        self.dim = len(self.D.element_degree(self.D(self.pnames[0]), self.G)._vector_())
        self.pdeg = {n: self.vec(self.D.element_degree(self.D(n), self.G)) for n in self.pnames}
        self.xdeg = {n: self.vec(self.D.element_degree(self.D(n), self.G)) for n in self.xnames}
        qs = [i for i in range(self.dim) if all(v[i] == 0 for v in self.pdeg.values())
              and all(v[i] == 2 for v in self.xdeg.values())]
        assert len(qs) == 1
        self.qi = qs[0]
        self.A = matrix(QQ, [list(self.pdeg[n]) for n in self.pnames]).transpose()   # dim x nparams
        self.rank = self.A.rank()

    def vec(self, g):
        if isinstance(g, int) or not hasattr(g, "_vector_"):
            assert g == 0
            return (0,) * self.dim
        return tuple(int(a) for a in g._vector_())

    def lattice_report(self):
        """rank of the parameter lattice, Smith form of the quotient G / Lambda"""
        A = matrix(ZZ, self.A)
        S = A.smith_form()[0]
        diag = [S[i, i] for i in range(min(S.nrows(), S.ncols())) if S[i, i] != 0]
        return dict(nparams=len(self.pnames), dim=self.dim, rank=self.rank,
                    quotient_free_rank=self.dim - len(diag), torsion=[d for d in diag if d != 1])

    def solve(self, R):
        """the unique exponent vector e (any sign) with sum e_n deg(n) = R, or None"""
        try:
            e = self.A.solve_right(vector(QQ, R))
        except ValueError:
            return None
        if any(x.denominator() != 1 for x in e):
            return None
        assert self.A * e == vector(QQ, R)
        return tuple(int(x) for x in e)


def sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def add(a, b):
    return tuple(x + y for x, y in zip(a, b))


def cocode_word(perm):
    """klrw basis word (PROOFS 1.4): perm[i] = target position of the strand at source position i (0-based);
    w = prod_p (p-1, p-2, ..., p-l_p), l_p = #{p' < p : perm[p'] > perm[p]}, 1-based letters"""
    w = []
    for i in range(len(perm)):
        l = sum(1 for j in range(i) if perm[j] > perm[i])
        w += [j + 1 for j in range(i - 1, i - l - 1, -1)]
    return tuple(w)


def own_braids(K, s, t):
    """all colour-preserving bijections s -> t (red strands in order) with the cocode word, as klrw braids"""
    sl = [(int(x.node), x.is_framing()) for x in s]
    tl = [(int(x.node), x.is_framing()) for x in t]
    pos_t = defaultdict(list)
    for i, x in enumerate(tl):
        pos_t[x].append(i)
    src = defaultdict(list)
    for i, x in enumerate(sl):
        src[x].append(i)
    keys = sorted(src)
    out = []
    for choice in itertools.product(*[itertools.permutations(pos_t[x]) if not x[1] else [tuple(pos_t[x])]
                                      for x in keys]):
        perm = [None] * len(sl)
        for x, ch in zip(keys, choice):
            for i, j in zip(src[x], ch):
                perm[i] = j
        b = K.KLRWBraid._element_constructor_(t, cocode_word(perm))
        assert b.left_state() == s
        out.append(b)
    return out


class Pieces:
    def __init__(self, K, mode, fast=False):
        assert mode in ("formal", "one")
        self.K, self.mode = K, mode
        self.fast = fast
        self.gr = Grad(K)
        self.D = K.base()
        self._br = {}
        self._pc = {}

    def braids(self, s, t):
        key = (str(s), str(t))
        if key not in self._br:
            if self.fast:
                self._br[key] = tuple(own_braids(self.K, s, t))
            else:
                self._br[key] = tuple(self.K.KLRWBraid.braids_by_states(s, t))
        return self._br[key]

    def bdeg(self, b):
        return self.gr.vec(self.K.braid_degree(b))

    def dot_vars(self, s):
        """dot variables of the state s, by colour (klrw: x_c_i, i-th strand of colour c from the left)"""
        cnt = defaultdict(int)
        for x in s:
            if not x.is_framing():
                cnt[int(x.node)] += 1
        return [("x_%d_%d" % (c, i + 1)) for c in sorted(cnt) for i in range(cnt[c])]

    def piece(self, s, t, R, maxdots=12):
        key = (str(s), str(t), tuple(R))
        if key in self._pc:
            return self._pc[key]
        gr, D = self.gr, self.D
        out = []
        xs = self.dot_vars(s)
        for b in self.braids(s, t):
            Rb = sub(R, self.bdeg(b))
            if Rb[gr.qi] % 2 or Rb[gr.qi] < 0:
                continue
            nd = Rb[gr.qi] // 2
            if nd > maxdots:
                raise RuntimeError("piece needs %d dots" % nd)
            for mono in itertools.combinations_with_replacement(xs, nd):
                Rp = Rb
                for v in mono:
                    Rp = sub(Rp, gr.xdeg[v])
                e = gr.solve(Rp)
                if e is None:
                    continue
                if self.mode == "formal" and min(e, default=0) < 0:
                    continue
                m = D.one()
                if self.mode == "formal":
                    for n, a in zip(gr.pnames, e):
                        if a:
                            m *= D(n) ** a
                for v in mono:
                    m *= D(v)
                out.append(self.K.term(b, m))
        self._pc[key] = out
        return out

    def coords(self, x):
        out = defaultdict(lambda: QQ(0))
        for b, cf in x:
            w = (str(b.right_state()), tuple(b.word()))
            for e, c in cf.iterator_exp_coeff():
                e = tuple(e)
                if self.mode == "one":
                    e = tuple(e[i] for i in self.gr.xidx)
                out[(w, e)] += QQ(c)
        return {k: v for k, v in out.items() if v}


def qmat(rows, keys=None):
    """list of coordinate dicts -> sparse QQ matrix (rows), with a key index"""
    keys = {} if keys is None else keys
    for r in rows:
        for k in r:
            keys.setdefault(k, len(keys))
    M = matrix(QQ, len(rows), max(len(keys), 1), sparse=True)
    for i, r in enumerate(rows):
        for k, v in r.items():
            M[i, keys[k]] = v
    return M, keys


# ------------------------------------------------------------------------------------------------- free complexes
class FreeCx:
    """e(s) C for a complex given by vertices, hdeg, state(V), d(V) = {V2: element}; basis = klrw braids_by_states"""

    def __init__(self, K, verts, hdeg, state, d, s, fast=False):
        self.K, self.s = K, s
        self.basis = defaultdict(list)
        self.idx = {}
        for V in verts:
            h = hdeg(V)
            for b in (own_braids(K, s, state(V)) if fast else K.KLRWBraid.braids_by_states(s, state(V))):
                self.idx[(V, b)] = (h, len(self.basis[h]))
                self.basis[h].append((V, b))
        self.hs = sorted(self.basis)
        self.mats = defaultdict(dict)       # h -> {(row, col): poly}; column = image of basis element of C_h
        for h in self.hs:
            for col, (V, b) in enumerate(self.basis[h]):
                mb = K.monomial(b)
                for V2, y in d(V).items():
                    for b2, cf in mb * y:
                        if (V2, b2) not in self.idx and V2 not in set(verts):
                            continue
                        h2, row = self.idx[(V2, b2)]
                        assert h2 == h - 1, (h, h2)
                        M = self.mats[h]
                        M[(row, col)] = M.get((row, col), 0) + cf
            self.mats[h] = {k: v for k, v in self.mats[h].items() if v != 0}

    def rank(self, h):
        return len(self.basis.get(h, []))


def poly_str(p, D, mode):
    names = list(D.variable_names())
    terms = []
    for e, c in p.iterator_exp_coeff():
        mon = []
        for n, a in zip(names, e):
            if not a:
                continue
            if mode == "one" and not n.startswith("x_"):
                continue
            mon.append(n if a == 1 else "%s^%d" % (n, a))
        terms.append("(%s)%s" % (c, ("*" + "*".join(mon)) if mon else ""))
    return "+".join(terms) if terms else "0"


def collect(M, D, mode):
    """matrix entries as Singular strings, parameters set to 1 in mode one (entries recombined after evaluation)"""
    out = {}
    for k, p in M.items():
        if mode == "one":
            names = list(D.variable_names())
            q = D.zero()
            for e, c in p.iterator_exp_coeff():
                m = D(c)
                for n, a in zip(names, e):
                    if a and n.startswith("x_"):
                        m *= D(n) ** a
                q += m
            p = q
        if p != 0:
            out[k] = poly_str(p, D, mode)
    return out


def ring_line(D, mode):
    names = list(D.variable_names())
    keep = [n for n in names if n.startswith("x_")] if mode == "one" else names
    return "ring R = 0, (%s), dp;" % ",".join(keep)


def exactness_script(E, mode, h0=True):
    D = E.K.base()
    L = [ring_line(D, mode), "option(redSB);"]
    rk = {h: E.rank(h) for h in E.hs}
    top = max(E.hs)
    for h in range(1, top + 1):
        r0, r1 = rk.get(h - 1, 0), rk.get(h, 0)
        if r0 and r1:
            L.append("matrix A%d[%d][%d];" % (h, r0, r1))
            for (i, j), sp in collect(E.mats[h], D, mode).items():
                L.append("A%d[%d,%d] = %s;" % (h, i + 1, j + 1, sp))
    for h in range(1, top):
        if rk.get(h - 1) and rk.get(h) and rk.get(h + 1):
            L.append('if (size(module(A%d*A%d)) == 0) {print("DSQ %d ok");} else {print("DSQ %d FAIL");}' % (h, h + 1, h, h))
    for h in range(1, top + 1):
        r0, r1, r2 = rk.get(h - 1, 0), rk.get(h, 0), rk.get(h + 1, 0)
        if not r1:
            continue
        if r0:
            # kernel of A_h : columns-combinations with A_h * v = 0
            L.append("module Z%d = syz(module(A%d));" % (h, h))
        else:
            L.append("module Z%d = freemodule(%d);" % (h, r1))
        if r2:
            L.append("module B%d = std(module(A%d));" % (h, h + 1))
            L.append('if (size(reduce(Z%d, B%d)) == 0) {print("H %d zero");} else {print("H %d NONZERO");}' % (h, h, h, h))
        else:
            L.append('if (size(Z%d) == 0) {print("H %d zero");} else {print("H %d NONZERO");}' % (h, h, h))
    if h0 and rk.get(0):
        if rk.get(1):
            L.append("module Q = std(module(A1));")
        else:
            L.append("module Q = std(freemodule(%d)*0);" % rk[0])
        L.append("int vd = vdim(Q); if (rank(Q) < %d) { vd = -1; }" % rk[0])
        L.append('print("VDIM " + string(vd));')
        L.append('if (vd > 0 and vd < 2000) { module kb = kbase(Q); int i; int j; for (i = 1; i <= size(kb); i++) '
                 '{ for (j = 1; j <= nrows(kb); j++) { if (kb[i][j] != 0) { print("KB " + string(j) + " " + string(deg(kb[i][j]))); } } } }')
    L.append("quit;")
    return "\n".join(L)


def run_singular(script, timeout=1200):
    with tempfile.NamedTemporaryFile("w", suffix=".sing", delete=False) as f:
        f.write(script)
        path = f.name
    try:
        t0 = time.time()
        out = subprocess.run([SINGULAR, "-q", "--no-rc", path], capture_output=True, text=True, timeout=timeout)
    finally:
        os.unlink(path)
    res = dict(H={}, dsq={}, vdim=None, kb=[], raw=out.stdout, err=out.stderr, time=time.time() - t0)
    for line in out.stdout.splitlines():
        w = line.split()
        if not w:
            continue
        if w[0] == "H":
            res["H"][int(w[1])] = (w[2] == "zero")
        elif w[0] == "DSQ":
            res["dsq"][int(w[1])] = (w[2] == "ok")
        elif w[0] == "VDIM":
            res["vdim"] = int(w[1])
        elif w[0] == "KB":
            res["kb"].append((int(w[1]) - 1, int(w[2])))
    if out.stderr.strip():
        res["error"] = out.stderr[:1500]
    return res


# ------------------------------------------------------------------------------------------------- states
def isomorphic_classes(states, E_adj, red_colours_of):
    """union-find on states under swaps of neighbours with psi^2 = 1: distinct non-adjacent black colours, or a
    black strand and a red strand of a different colour.  states: list of klrw states."""
    def swappable(a, b):
        if a.is_framing() and b.is_framing():
            return False
        if a.is_framing() or b.is_framing():
            red, bl = (a, b) if a.is_framing() else (b, a)
            return int(red.node) != int(bl.node)
        if int(a.node) == int(b.node):
            return False
        return frozenset((int(a.node), int(b.node))) not in E_adj
    key = {str(s): i for i, s in enumerate(states)}
    par = list(range(len(states)))

    def f(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i
    St = states[0].parent()
    for i, s in enumerate(states):
        seq = list(s)
        for p in range(len(seq) - 1):
            if swappable(seq[p], seq[p + 1]):
                t = list(seq)
                t[p], t[p + 1] = t[p + 1], t[p]
                j = key[str(St._element_constructor_(tuple(t)))]
                a, b = f(i), f(j)
                if a != b:
                    par[a] = b
    cls = defaultdict(list)
    for i in range(len(states)):
        cls[f(i)].append(states[i])
    return list(cls.values())


def all_states(K, blacks, reds):
    """all orderings of the black nodes with the red nodes in their fixed order"""
    St = K.KLRWBraid.KLRWstate_set
    n = len(blacks) + len(reds)
    seen = {}
    for rp in itertools.combinations(range(n), len(reds)):
        oth = [i for i in range(n) if i not in rp]
        for perm in set(itertools.permutations(range(len(blacks)))):
            seq = [None] * n
            for i, r in zip(rp, reds):
                seq[i] = r
            for i, j in zip(oth, perm):
                seq[i] = blacks[j]
            s = St._element_constructor_(tuple(seq))
            seen[str(s)] = s
    return list(seen.values())
