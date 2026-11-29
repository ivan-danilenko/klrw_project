"""
20 -- library for proofs/20_module_level.md: the envelopes as complexes of modules.

For a cube complex C of projectives P_U = A e_U (one-stack cube of 06_lib, or a two-stack envelope of 12_lib)
and a state s of the algebra, e(s) C = Hom_A(A e(s), C) is a complex of FREE modules over the dot ring Pol(s)
(F1: e(s) A e_U is free over the dots at s, basis = the klrw basis braids s -> state(U); klrw stores dots at the
left = at s).  Its matrices are obtained from klrw products  (basis braid) * d(U -> U2).  We hand them to Singular
(exact arithmetic over Q):
    * spec = "one"    : all parameters r, t, u set to 1 (by the torus argument of 20 section 1.1 this is the same,
                        up to isomorphism, as ANY non-zero values, i.e. as generic numerical parameters);
    * spec = "rand"   : random non-zero integers (control for the torus argument);
    * spec = "formal" : parameters kept as polynomial variables (the polynomial ring R_pol = Q[r, t, u]).
and test exactness at every homological degree i >= 1 (ker d_i inside im d_{i+1}, d_n injective) and compute
the Q-dimension / graded basis of H_0 = e(s) Delta.

    sage -python 20_lib.py A 3 2 2132          # self-test: one-stack cube of the word 2132 (red 2), all states
"""
import os
import sys
import itertools
import random
import subprocess
import tempfile
import time
import importlib
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
for _p in (ROOT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

L6 = importlib.import_module("06_lib")
from cupbrane import NodeInFramedQuiver  # noqa: E402
from klrw.stable_envelopes import braid_from_marked_state  # noqa: E402
from degree_model import edges as dynkin_edges  # noqa: E402

SINGULAR = "/opt/anaconda3/envs/sage/bin/Singular"


def log(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------------------------ complexes
class OneStack:
    """one-stack cube C(w) (red colour `red`, word `word`), tree formula, 06_lib conventions."""

    def __init__(self, ct, red, word):
        self.ct, self.red, self.word = list(ct), red, tuple(word)
        self.S = L6.Setup(ct, red, word)
        self.K = self.S.KLRW
        self.D = self.K.base()
        self.m = len(self.word)
        self.reds = [NodeInFramedQuiver(red, framing=True)]
        self.blacks = [NodeInFramedQuiver(c) for c in self.word]
        self.E = dynkin_edges(self.ct)
        self.kcols = {red}

    def vertices(self):
        return list(L6.subsets(self.m))

    def hdeg(self, U):
        return len(U)

    def state(self, U):
        return self.S.state(self.S.labels(U))

    def d(self, U):
        return self.S.d(U)

    def shift(self, U):
        return self.S.deg(U)


class TwoStack:
    """two-stack envelope (12_lib.Env)."""

    def __init__(self, env):
        self.env = env
        self.K = env.ctx.KLRW
        self.D = self.K.base()
        P = env.ctx.P
        self.ct = P.ct
        self.reds = [NodeInFramedQuiver(P.kL, framing=True), NodeInFramedQuiver(P.kR, framing=True)]
        self.blacks = [NodeInFramedQuiver(P.colour[q]) for q in P.elems]
        self.E = dynkin_edges(self.ct)
        self.kcols = {P.kL, P.kR}
        self._shift = {}

    def vertices(self):
        return list(self.env.vertices())

    def hdeg(self, U):
        return len(U)

    def state(self, U):
        return self.env.state(U)

    def d(self, U):
        return self.env.d(U)

    def shift(self, U):
        """D(U) - D(empty): the component U -> U2 of the differential has degree D(U) - D(U2)"""
        U = frozenset(U)
        if U in self._shift:
            return self._shift[U]
        if not U:
            self._shift[U] = self.K.grading_group.zero()
            return self._shift[U]
        for U2, x in self.env.d(U).items():
            if len(U2) == len(U) - 1:
                self._shift[U] = self.shift(U2) + x.degree(check_if_homogeneous=True)
                return self._shift[U]
        raise ValueError("no outgoing term at %s" % sorted(U))


# ------------------------------------------------------------------------------------ states
def all_states(C):
    """all states: arrangements of the black nodes with the red nodes inserted in their fixed order"""
    K = C.K
    St = K.KLRWBraid.KLRWstate_set
    blacks = C.blacks
    nb = len(blacks)
    nr = len(C.reds)
    n = nb + nr
    seen = set()
    out = []
    for red_pos in itertools.combinations(range(n), nr):
        others = [i for i in range(n) if i not in red_pos]
        for perm in set(itertools.permutations(range(nb))):
            seq = [None] * n
            for rp, rn in zip(red_pos, C.reds):
                seq[rp] = rn
            for i, j in zip(others, perm):
                seq[i] = blacks[j]
            key = tuple(repr(x) for x in seq)
            if key in seen:
                continue
            seen.add(key)
            out.append(tuple(seq))
    return [St._element_constructor_(s) for s in out], out


def _colour(node):
    return node.unmark().node if hasattr(node, "unmark") else node.node


def swappable(C, a, b):
    """e(..a b..) and e(..b a..) are isomorphic (psi^2 = 1, degree 0): distinct non-adjacent black colours,
    or a black colour not equal to the colour of a red strand it crosses."""
    ra, rb = a.is_framing(), b.is_framing()
    if ra and rb:
        return False
    if ra or rb:
        red, bl = (a, b) if ra else (b, a)
        return red.node != bl.node
    if a.node == b.node:
        return False
    return frozenset((a.node, b.node)) not in C.E


def state_classes(C):
    """representatives of the classes of states under the degree-0 isomorphisms e(s) = psi e(s') psi"""
    states, seqs = all_states(C)
    idx = {tuple(repr(x) for x in s): i for i, s in enumerate(seqs)}
    parent = list(range(len(seqs)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, s in enumerate(seqs):
        for p in range(len(s) - 1):
            if swappable(C, s[p], s[p + 1]):
                t = list(s)
                t[p], t[p + 1] = t[p + 1], t[p]
                j = idx[tuple(repr(x) for x in t)]
                a, b = find(i), find(j)
                if a != b:
                    parent[a] = b
    classes = defaultdict(list)
    for i in range(len(seqs)):
        classes[find(i)].append(i)
    reps = [states[min(v)] for v in classes.values()]
    state_classes.sizes = {str(states[min(v)]): len(v) for v in classes.values()}
    state_classes.members = {str(states[min(v)]): [str(states[i]) for i in v] for v in classes.values()}
    return reps, len(states)


# ------------------------------------------------------------------------------------ e(s) C
_BRAIDS = {}


def braids(K, s, t):
    """all klrw basis braids s -> t (colour-preserving bijections, reduced words of braid_from_marked_state; the red
    strands keep their order).  Same set as klrw's braids_by_states (checked), without enumerating every braid out of s."""
    key = (id(K), str(s), str(t))
    if key in _BRAIDS:
        return _BRAIDS[key]
    sl = [(x.node, x.is_framing()) for x in s]
    tl = [(x.node, x.is_framing()) for x in t]
    by = defaultdict(list)
    for i, x in enumerate(tl):
        by[x].append(i)
    groups = defaultdict(list)
    for i, x in enumerate(sl):
        groups[x].append(i)
    out = []
    keys = sorted(groups)
    for choice in itertools.product(*[list(itertools.permutations(by[x])) if not x[1] else [tuple(by[x])] for x in keys]):
        lab = [None] * len(sl)
        for x, perm in zip(keys, choice):
            for i, j in zip(groups[x], perm):
                lab[i] = j
        word = braid_from_marked_state(tuple(lab), tuple(range(len(tl))))
        b = K.KLRWBraid._element_constructor_(t, word)
        out.append(b)
    _BRAIDS[key] = out
    return out

class EComplex:
    """e(s) C as a complex of free Pol-modules: basis[h] = list of (U, braid); mats[h] = dict (row, col) -> poly,
    the matrix of d_h : C_h -> C_{h-1} (column = image of a basis element of C_h)."""

    def __init__(self, C, s, verts=None, drop_top=False):
        self.C, self.s = C, s
        K = C.K
        restricted = verts is not None or drop_top
        verts = verts if verts is not None else C.vertices()
        if drop_top:                      # negative control: remove the top vertex (then H_{top-1} != 0)
            mx = max(C.hdeg(U) for U in verts)
            verts = [U for U in verts if C.hdeg(U) < mx]
        self.basis = defaultdict(list)
        self.index = {}
        for U in verts:
            for b in braids(K, s, C.state(U)):
                h = C.hdeg(U)
                self.index[(U, b)] = (h, len(self.basis[h]))
                self.basis[h].append((U, b))
        self.top = max(self.basis) if self.basis else 0
        self.mats = defaultdict(dict)
        for h in range(1, self.top + 1):
            for col, (U, b) in enumerate(self.basis[h]):
                mb = K.monomial(b)
                for U2, y in C.d(U).items():
                    z = mb * y
                    for b2, cf in z:
                        key = (U2, b2)
                        if key not in self.index:
                            assert restricted, ("target outside the complex", key)
                            continue          # target vertex not kept
                        h2, row = self.index[key]
                        assert h2 == h - 1
                        M = self.mats[h]
                        M[(row, col)] = M.get((row, col), 0) + cf
                M = self.mats[h]
                for k in [k for k, v in M.items() if v == 0]:
                    del M[k]

    def ranks(self):
        return {h: len(self.basis[h]) for h in range(self.top + 1)}

    def qshift(self, h, j):
        """q-degree of the basis element j of C_h (A-degree of the braid + D(U)), as an integer"""
        U, b = self.basis[h][j]
        g = self.C.K.braid_degree(b) + self.C.shift(U)
        return g


# ------------------------------------------------------------------------------------ Singular
def _param_names(D):
    return [str(g) for g in D.gens() if not str(g).startswith("x_")]


def _dot_names(D):
    return [str(g) for g in D.gens() if str(g).startswith("x_")]


def poly_to_singular(p, D, spec_vals, keep):
    """polynomial of D -> Singular string; spec_vals: name -> rational value for substituted variables;
    keep: list of variable names kept as ring variables."""
    gens = [str(g) for g in D.gens()]
    terms = []
    for exps, c in p.dict().items():
        coeff = c
        mon = []
        for g, e in zip(gens, exps):
            if not e:
                continue
            if g in spec_vals:
                coeff = coeff * spec_vals[g] ** e
            else:
                mon.append("%s^%d" % (g, e) if e > 1 else g)
        if coeff == 0:
            continue
        s = "(%s)" % coeff
        if mon:
            s += "*" + "*".join(mon)
        terms.append(s)
    return "+".join(terms) if terms else "0"


def specialisation(D, spec, seed=1):
    params = _param_names(D)
    if spec == "one":
        return {p: 1 for p in params}, _dot_names(D)
    if spec == "rand":
        rng = random.Random(seed)
        return {p: rng.choice([x for x in range(-9, 10) if x not in (0,)]) for p in params}, _dot_names(D)
    if spec == "formal":
        return {}, params + _dot_names(D)
    if isinstance(spec, dict):           # partial specialisation: given values, the rest formal
        keep = [p for p in params if p not in spec] + _dot_names(D)
        return dict(spec), keep
    raise ValueError(spec)


def singular_script(E, spec, seed=1, want_h0=True, check=None):
    D = E.C.D
    vals, keep = specialisation(D, spec, seed)
    # Singular names: replace nothing (x_1_1 etc. are valid identifiers)
    lines = ["ring R = 0, (%s), dp;" % ",".join(keep), "option(redSB);", "option(noredefine);"]
    rk = E.ranks()
    for h in range(1, E.top + 1):
        r0, r1 = rk.get(h - 1, 0), rk.get(h, 0)
        if r0 == 0 or r1 == 0:
            continue
        lines.append("matrix D%d[%d][%d];" % (h, r0, r1))
        for (row, col), p in E.mats[h].items():
            s = poly_to_singular(p, D, vals, keep)
            if s != "0":
                lines.append("D%d[%d,%d] = %s;" % (h, row + 1, col + 1, s))
        lines.append("module M%d = D%d;" % (h, h))
    # d^2 = 0 (control)
    for h in range(1, E.top):
        if all(rk.get(x, 0) for x in (h - 1, h, h + 1)):
            lines.append('if (size(module(D%d*D%d)) == 0) { print("DSQ %d 1"); } else { print("DSQ %d 0"); }' % (h, h + 1, h, h))
    # exactness at h = 1 .. top
    for h in range(1, E.top + 1):
        r0, r1 = rk.get(h - 1, 0), rk.get(h, 0)
        if r1 == 0:
            lines.append('print("EXACT %d 1 (zero)");' % h)
            continue
        if r0 == 0:
            lines.append("module K%d = freemodule(%d);" % (h, r1))
        else:
            lines.append("module K%d = syz(M%d);" % (h, h))
        r2 = rk.get(h + 1, 0)
        if r2 == 0:
            lines.append('if (size(K%d) == 0) { print("EXACT %d 1"); } else { print("EXACT %d 0"); }' % (h, h, h))
        else:
            lines.append("module B%d = std(M%d);" % (h + 1, h + 1))
            lines.append("module Rd%d = reduce(K%d, B%d);" % (h, h, h + 1))
            lines.append('if (size(Rd%d) == 0) { print("EXACT %d 1"); } else { print("EXACT %d 0"); }' % (h, h, h))
    if want_h0 and rk.get(0, 0):
        if rk.get(1, 0):
            lines.append("module H0 = std(M1);")
        else:
            lines.append("module H0;")
        lines.append("int vd = vdim(H0);")
        # Singular's vdim ignores free components beyond the largest component used (rank): then H_0 is infinite
        lines.append("if (size(H0) == 0 or rank(H0) < %d) { vd = -1; }" % rk[0])
        lines.append('print("VDIM " + string(vd));')
        lines.append("if (vd >= 0 and vd < 5000) { module kb = kbase(H0); int i; int j;"
                     " for (i = 1; i <= size(kb); i++) { for (j = 1; j <= nrows(kb); j++) {"
                     " if (kb[i][j] != 0) { print(\"KB \" + string(j) + \" \" + string(deg(kb[i][j]))); } } } }")
    lines.append("quit;")
    return "\n".join(lines)


def run_singular(script, timeout=600):
    with tempfile.NamedTemporaryFile("w", suffix=".sing", delete=False, dir=os.environ.get("TMPDIR")) as f:
        f.write(script)
        path = f.name
    try:
        t0 = time.time()
        out = subprocess.run([SINGULAR, "-q", "--no-rc", path], capture_output=True, text=True, timeout=timeout)
        dt = time.time() - t0
    finally:
        os.unlink(path)
    if out.returncode != 0 and not out.stdout:
        raise RuntimeError(out.stderr[:2000])
    res = dict(exact={}, vdim=None, kb=[], time=dt, raw=out.stdout, err=out.stderr)
    for line in out.stdout.splitlines():
        w = line.split()
        if not w:
            continue
        if w[0] == "DSQ":
            res.setdefault("dsq", {})[int(w[1])] = (w[2] == "1")
        elif w[0] == "EXACT":
            res["exact"][int(w[1])] = (w[2] == "1")
        elif w[0] == "VDIM":
            res["vdim"] = int(w[1])
        elif w[0] == "KB":
            res["kb"].append((int(w[1]) - 1, int(w[2])))
    if "?" in out.stderr or "error" in out.stderr.lower():
        res["singular_error"] = out.stderr[:2000]
    return res


def qdeg_of(g):
    """the q-component of a grading-group element (klrw: the symbol d_{0})"""
    for k, c in g.monomial_coefficients().items() if hasattr(g, "monomial_coefficients") else []:
        if repr(k) in ("d_{0}", "0"):
            return int(c)
    s = repr(g)
    return _parse_q(s)


def _parse_q(s):
    import re
    m = re.search(r"(-?\d*)\*?d_\{0\}", s.replace(" ", ""))
    if not m:
        return 0
    t = m.group(1)
    if t in ("", "+"):
        return 1
    if t == "-":
        return -1
    return int(t)


def h0_graded(E, res):
    """graded dims of e(s) Delta from the kbase: q-degree = q(shift of component) + 2 * (number of dots)"""
    out = defaultdict(int)
    for j, dg in res["kb"]:
        q = qdeg_of(E.qshift(0, j))
        out[q + 2 * dg] += 1
    return dict(sorted(out.items()))


if __name__ == "__main__":
    t, rank, red, word = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), tuple(int(c) for c in sys.argv[4])
    spec = sys.argv[5] if len(sys.argv) > 5 else "one"
    C = OneStack([t, rank], red, word)
    reps, nall = state_classes(C)
    log("one-stack", t, rank, "red", red, "word", word, "states", nall, "classes", len(reps), "spec", spec)
    t0 = time.time()
    bad = 0
    for s in reps:
        E = EComplex(C, s)
        res = run_singular(singular_script(E, spec))
        ok = all(res["exact"].get(h, True) for h in range(1, E.top + 1))
        bad += not ok
        log("  ", s, "ranks", list(E.ranks().values()), "exact>0:", ok, "H0 vdim", res["vdim"],
            "graded", h0_graded(E, res) if res["vdim"] is not None and res["vdim"] >= 0 else "-",
            "[%.1fs]" % res["time"], res.get("singular_error", ""))
    log("RESULT word", word, "states classes", len(reps), "non-exact:", bad, "[%.0fs]" % (time.time() - t0))


# ------------------------------------------------------------------------------------ diagnostics
def homology_details_script(E, spec, h, seed=1, maxgens=12):
    """Singular script: generators of H_h (kernel elements not in the image, leading terms) and Ann(H_h)."""
    base = singular_script(E, spec, seed, want_h0=False).replace("quit;", "")
    rk = E.ranks()
    lines = [base]
    r2 = rk.get(h + 1, 0)
    lines.append("module Bx = %s;" % ("std(M%d)" % (h + 1) if r2 else "std(freemodule(1)*0)"))
    lines.append("module Kx = K%d;" % h)
    lines.append("module Kr = reduce(Kx, Bx);")
    lines.append("int i; int cnt = 0;")
    lines.append("for (i = 1; i <= size(Kx); i++) { if (Kr[i] != 0 and cnt < %d) { cnt++; "
                 "print(\"GEN \" + string(i) + \" LEAD \" + string(leadmonom(Kx[i])) + \" COMP \" + string(leadexp(Kx[i])[nvars(basering)+1]) + \" TERMS \" + string(size(Kx[i]))); } }" % maxgens)
    lines.append("module Mh = %s;" % ("M%d" % (h + 1) if r2 else "freemodule(1)*0"))
    lines.append("module Pres = modulo(Kx, Mh);")
    lines.append("ideal An = quotient(Pres, freemodule(size(Kx)));")
    lines.append("An = std(An);")
    lines.append('print("ANN " + string(An));')
    lines.append("quit;")
    return "\n".join(lines)
