"""
12 -- library for proofs/12_gluing_formula.md: one adjacent gluing step S_{J'} -> S_J of the cup
brane, envelopes from the TREE FORMULA (formula.Stack, two punctures, global numbering, klrw basis
braids), a GENERATED gluing map, and the chain-map test by DIRECT COMPOSITION (no solver, no hom space).

    python3 12_lib.py A 3 2 1        # self-test: sl_4 omega_2, the step moving the element of index 1

Conventions (those of 09/10 and of formula.py):
  * products a*b = first a, then b; a component v -> w of a map is an element of e_v A e_w;
  * an envelope = two stacks: left stack (red W_L, colour kL) word = list of elements innermost first,
    right stack (red W_R, colour kR) likewise; global slot order = left slots then right slots
    (innermost first in each); a vertex = the set U of elements whose eps = 1 (BL in the left stack,
    C in the right stack); states A / BL / BR / C as in 09/10;
  * d_U = the tree formula at the slot set of U (formula.Stack.terms_from, signs kappa and connector);
  * the twisted-complex condition for a gluing component G : S_{J'} -> S_J (J' = J + {p}) is
        d_{J'} G + G d_J = 0      (first-then products).
Exterior-algebra encoding (12 section 2): the vertex U of an envelope E <-> the wedge g_U of the odd
generators g_q (q in U) in the slot order of E.  The tree formula is then an intrinsic operator
sum kappa' iota_R(g_j) theta_F; a gluing term is (coefficient) * (diagram) * P o O with P = (-1)^{|U|}
and O an exterior operator (identity, in-place replacement g_p -> g_y, ...); its sign at U is the
coefficient of g_{U2} (slot order of the target envelope) in P O g_U.
"""
import os
import sys
import itertools
import time
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
for _p in (ROOT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import sage.all  # noqa: F401,E402
from sage.rings.rational_field import QQ  # noqa: E402
from sage.rings.integer_ring import ZZ  # noqa: E402
from sage.combinat.root_system.cartan_type import CartanType  # noqa: E402
from cupbrane import make_algebra, Cube, minuscule_word  # noqa: E402
from klrw.stable_envelopes import braid_from_marked_state  # noqa: E402
from formula import Stack, perm_sign  # noqa: E402
from fast import braid_for, exp_for  # noqa: E402
from degree_model import edges as dynkin_edges  # noqa: E402


def log(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------------------------------ poset
class Poset:
    """Elements p1..pN (named by a linear extension), colours, order `less` (set of pairs (a, b), a < b)."""

    def __init__(self, ct, elems, colour, less, kL, kR):
        self.ct = list(ct)
        self.elems = list(elems)
        self.colour = dict(colour)
        self.less = set(less)
        self.kL, self.kR = kL, kR
        self.E = dynkin_edges(self.ct)
        self.index = {q: i for i, q in enumerate(self.elems)}

    @staticmethod
    def minuscule(t, rank, node, word=None):
        ct = [t, rank]
        word = list(word or minuscule_word(ct, node))
        E = dynkin_edges(ct)
        n = len(word)
        elems = ["p%d" % (i + 1) for i in range(n)]
        colour = {elems[i]: c for i, c in enumerate(word)}
        less = set()
        for j in range(n):
            for i in range(j):
                if word[i] == word[j] or frozenset((word[i], word[j])) in E:
                    less.add((elems[i], elems[j]))
        changed = True
        while changed:
            changed = False
            for (a, b) in list(less):
                for (c, d) in list(less):
                    if b == c and (a, d) not in less:
                        less.add((a, d))
                        changed = True
        kR = CartanType(ct).opposition_automorphism()[node]
        return Poset(ct, elems, colour, less, node, kR)

    def adj(self, a, b):
        return frozenset((self.colour[a], self.colour[b])) in self.E

    def lt(self, a, b):
        return (a, b) in self.less

    def comparable(self, a, b):
        return (a, b) in self.less or (b, a) in self.less

    def ideals(self):
        """all order ideals, as frozensets"""
        out = [frozenset()]
        seen = {frozenset()}
        frontier = [frozenset()]
        while frontier:
            new = []
            for J in frontier:
                for q in self.elems:
                    if q in J:
                        continue
                    if all(a in J for (a, b) in self.less if b == q):
                        J2 = J | {q}
                        if J2 not in seen:
                            seen.add(J2)
                            out.append(J2)
                            new.append(J2)
            frontier = new
        return out

    def linext(self, S):
        return sorted(S, key=lambda q: self.index[q])

    def adjacent_steps(self):
        """all (J, p) with J an ideal, p minimal in P - J"""
        out = []
        for J in self.ideals():
            for q in self.elems:
                if q not in J and all(a in J for (a, b) in self.less if b == q):
                    out.append((J, q))
        return out

    def partners(self, q):
        out = []
        for z in self.elems:
            if z == q or self.colour[z] != self.colour[q] or not self.comparable(q, z):
                continue
            a, b = (q, z) if self.lt(q, z) else (z, q)
            if not any(self.colour[w] == self.colour[q] and self.lt(a, w) and self.lt(w, b) for w in self.elems):
                out.append(z)
        return out

    def linkers(self, a, b):
        if self.lt(b, a):
            a, b = b, a
        return [z for z in self.elems if self.lt(a, z) and self.lt(z, b) and self.adj(z, a)]


# ------------------------------------------------------------------------------------------ envelopes
class Ctx:
    """the algebra (all strands of the poset plus two red strands), shared by all envelopes"""

    def __init__(self, P, base=QQ):
        self.P = P
        word = [P.colour[q] for q in P.elems]
        self.KLRW = make_algebra(P.ct, [(P.kL, word), (P.kR, [])], base=base)
        self.D = self.KLRW.base()
        self.zero = self.KLRW.zero()
        self.Braid = self.KLRW.KLRWBraid
        self._mono = {}

    def var(self, name):
        return self.D(name)

    def t(self, a, b):
        """t(a -> b) = t_{c(a), c(b)}; b may be 'WL' / 'WR' (then u_{c(a)})"""
        if b in ("WL", "WR"):
            return self.D("u_%d" % self.P.colour[a])
        return self.D("t_%d_%d" % (self.P.colour[a], self.P.colour[b]))

    def r(self, a):
        return self.D("r_%d" % self.P.colour[a])

    def u(self, c):
        return self.D("u_%d" % c)


class Env:
    """One envelope: left stack word `left`, right stack word `right` (element names, innermost first)."""

    def __init__(self, ctx, left, right):
        self.ctx = ctx
        P = ctx.P
        self.left, self.right = list(left), list(right)
        self.slots = self.left + self.right
        self.slot_of = {q: i + 1 for i, q in enumerate(self.slots)}
        self.side = {q: "L" for q in self.left}
        self.side.update({q: "R" for q in self.right})
        lw = [P.colour[q] for q in self.left]
        rw = [P.colour[q] for q in self.right]
        self.stack = Stack(P.ct, lw + rw, puncture=[0] * len(lw) + [1] * len(rw))
        self.cube = Cube(ctx.KLRW, [(P.kL, lw), (P.kR, rw)], build=False)
        self.n = len(self.slots)
        self._d = {}
        self._tcache = {}

    # -- vertices
    def eps(self, U):
        return tuple(1 if q in U else 0 for q in self.slots)

    def I(self, U):
        return frozenset(self.slot_of[q] for q in U)

    def U_of_I(self, I):
        return frozenset(self.slots[s - 1] for s in I)

    def st(self, U):
        out = {}
        for q in self.left:
            out[q] = "BL" if q in U else "A"
        for q in self.right:
            out[q] = "C" if q in U else "BR"
        return out

    def U_of_st(self, st):
        return frozenset(q for q in self.slots if st[q] in ("BL", "C"))

    def labels(self, U):
        out = []
        for x in self.cube.labels(self.eps(U)):
            if isinstance(x, tuple):
                out.append("WL" if x[1] == 0 else "WR")
            else:
                out.append(self.slots[x])
        return tuple(out)

    def state(self, U):
        return self.cube.state(self.eps(U))

    def vertices(self):
        for e in itertools.product(range(2), repeat=self.n):
            yield frozenset(q for q, x in zip(self.slots, e) if x)

    def order(self):
        return self.slot_of

    # -- differential (tree formula), lazily
    def d(self, U):
        if U not in self._d:
            from sample_verify import element as tree_element
            I = self.I(U)
            out = defaultdict(lambda: self.ctx.zero)
            for term in self.stack.terms_from(I):
                out[self.U_of_I(term[0])] += tree_element(self.cube, self.stack, I, term, self._tcache)
            self._d[U] = {w: x for w, x in out.items() if not x.is_zero()}
        return self._d[U]

    def d_terms(self, U):
        """tree terms out of U as (U2, sigma elem->elem, monomial tuple, sign)"""
        I = self.I(U)
        out = []
        for (J, sigma, mono, sign) in self.stack.terms_from(I):
            sg = {self.slots[s]: self.slots[sigma[s] - 1] for s in range(self.n)}
            out.append((self.U_of_I(J), sg, mono, sign))
        return out


def braid(envS, U, envT, U2, sigma=None):
    """klrw basis braid from vertex U of envS to vertex U2 of envT; sigma: element -> element whose
    target slot the strand of the element reaches (default identity)."""
    sigma = sigma or {}
    left = list(envS.labels(U))
    inv = {sigma.get(q, q): q for q in envS.slots}
    right = [x if x in ("WL", "WR") else inv[x] for x in envT.labels(U2)]
    word = braid_from_marked_state(left, right)
    b = envS.ctx.Braid._element_constructor_(envT.state(U2), word)
    assert b.left_state() == envS.state(U), (U, U2, sigma)
    return b


def element(envS, U, envT, U2, coeff, sigma=None):
    ctx = envS.ctx
    return ctx.KLRW.term(braid(envS, U, envT, U2, sigma), ctx.D(coeff))


def dot(env, U, q):
    """dot variable on the strand of element q at the vertex U (klrw naming: k-th strand of the colour
    from the left)"""
    lab = env.labels(U)
    pos = lab.index(q)
    c = env.ctx.P.colour[q]
    k = sum(1 for x in lab[:pos + 1] if x not in ("WL", "WR") and env.ctx.P.colour[x] == c)
    return env.ctx.D("x_%d_%d" % (c, k))


# ------------------------------------------------------------------------------------------ signs
def wedge_sign(seq, order):
    """sign of sorting the wedge of the generators in `seq` (a list of element names) into `order`
    (dict name -> position); 0 if a generator repeats"""
    if len(set(seq)) != len(seq):
        return 0
    return perm_sign([order[x] for x in seq])


def ext_sign(envS, U, envT, U2, replace=None):
    """
    Sign of the term U -> U2 under P o O: P = (-1)^{|U|}, O = in-place replacement of the generators
    g_a by g_{replace[a]} (a in U, replace[a] not in U - a); the result is read in the slot order of envT.
    replace=None: O = identity (then U2 = U).
    """
    seq = sorted(U, key=lambda q: envS.slot_of[q])
    rep = replace or {}
    seq2 = [rep.get(q, q) for q in seq]
    assert frozenset(seq2) == U2, (U, U2, replace)
    return (-1) ** len(U) * wedge_sign(seq2, envT.slot_of)


def strand_sign(envS, U, envT, U2, sigma=None):
    """
    Strand-following exterior sign of a term U -> U2 with strand bijection sigma (element -> element
    whose target slot the strand reaches): P = (-1)^{|U|}; every source generator g_q (q in U) is
    transported along its strand: to g_{sigma(q)} if the strand ends up (sigma(q) in U2); the strands
    ending down are replaced in place by the generators of the strands that start down and end up
    (matched in increasing source / target slot order); then sorted into the slot order of envT.
    Returns 0 if |U| != |U2|.
    """
    sigma = sigma or {}
    sg = lambda q: sigma.get(q, q)
    if len(U) != len(U2):
        return 0
    seq = sorted(U, key=lambda q: envS.slot_of[q])
    removed = [q for q in seq if sg(q) not in U2]
    added = sorted([sg(q) for q in envS.slots if q not in U and sg(q) in U2], key=lambda z: envT.slot_of[z])
    match = dict(zip(removed, added))
    seq2 = [sg(q) if sg(q) in U2 else match[q] for q in seq]
    return (-1) ** len(U) * wedge_sign(seq2, envT.slot_of)


def term_sigma(envS, U, envT, U2, b):
    """strand bijection of a klrw braid b from U to U2"""
    lab = list(envS.labels(U))
    for letter in b.word():
        lab[letter - 1], lab[letter] = lab[letter], lab[letter - 1]
    return {a: c for a, c in zip(lab, envT.labels(U2)) if a not in ("WL", "WR")}


# ------------------------------------------------------------------------------------------ the step
class StepData:
    """
    The adjacent step S_{J'} -> S_J, J' = J + {p}.  Default chains: left(S_J) = J in the order of the
    linear extension (innermost = minimal first), left(S_{J'}) = left(S_J) + [p] (p outermost);
    right(S_{J'}) = K' = P - J' in decreasing order (innermost = maximal first),
    right(S_J) = right(S_{J'}) + [p] (p outermost).  Explicit chains can be passed.
    """

    def __init__(self, ctx, J, p, chains=None):
        P = ctx.P
        self.ctx, self.P, self.p = ctx, P, p
        self.J = frozenset(J)
        self.Jp = self.J | {p}
        self.K = frozenset(P.elems) - self.J          # contains p
        self.Kp = self.K - {p}
        if chains is None:
            lJ = P.linext(self.J)
            rK = list(reversed(P.linext(self.Kp)))
            chains = dict(src=(lJ + [p], rK), tgt=(lJ, rK + [p]))
        self.chains = chains
        self.S = Env(ctx, *chains["src"])   # S_{J'}
        self.T = Env(ctx, *chains["tgt"])   # S_J
        assert set(self.S.left) == self.Jp and set(self.T.left) == self.J

    def vertex_T(self, st):
        return self.T.U_of_st(st)

    def target_of(self, U, changes):
        """S_J vertex obtained from the S_{J'} vertex U by changing states (dict element -> new state)"""
        st = self.S.st(U)
        st.update(changes)
        return self.T.U_of_st(st)


# ------------------------------------------------------------------------------------------ checks
def compose_row(maps_first, row, maps_second_fn):
    """sum_u row[u] * second(u)   (row: dict u -> element; second(u): dict w -> element)"""
    acc = defaultdict(lambda: None)
    for u, a in row.items():
        for w, b in maps_second_fn(u).items():
            x = a * b
            acc[w] = x if acc[w] is None else acc[w] + x
    return {w: x for w, x in acc.items() if x is not None and not x.is_zero()}


def anti_chain_defect(step, G, U):
    """(d_{J'} G + G d_J)(U) as dict w -> element (nonzero components only)"""
    S, T = step.S, step.T
    acc = defaultdict(lambda: step.ctx.zero)
    for u, a in S.d(U).items():
        for w, b in G(u).items():
            acc[w] += a * b
    for u, a in G(U).items():
        for w, b in T.d(u).items():
            acc[w] += a * b
    return {w: x for w, x in acc.items() if not x.is_zero()}


def check_all(step, G, sources=None, verbose=False, stop_after=None):
    """direct composition at the given S_{J'} vertices (default: all).  Returns (n_checked, failures)"""
    fails = []
    n = 0
    srcs = list(sources) if sources is not None else list(step.S.vertices())
    for U in srcs:
        n += 1
        bad = anti_chain_defect(step, G, U)
        if bad:
            fails.append((U, bad))
            if verbose:
                log("   defect at", fmt_st(step.S, U), ":", len(bad), "components")
            if stop_after and len(fails) >= stop_after:
                break
    return n, fails


def fmt_st(env, U):
    st = env.st(U)
    return " ".join("%s=%s" % (q, st[q]) for q in sorted(st, key=lambda x: int(x[1:])))


def describe(envS, U, envT, U2, sigma=None):
    sigma = sigma or {}
    s, t = envS.st(U), envT.st(U2)
    out = []
    for q in sorted(s, key=lambda x: int(x[1:])):
        e = sigma.get(q, q)
        if s[q] != t[e] or e != q:
            out.append("%s:%s>%s%s" % (q, s[q], t[e], "" if e == q else "(%s)" % e))
    return " ".join(out)


def show_element(step, U, U2, x, envS=None, envT=None):
    """list of (moves, coefficient) of an element from U to U2"""
    envS = envS or step.S
    envT = envT or step.T
    lab = list(envS.labels(U))
    out = []
    for b, cf in x:
        l2 = list(lab)
        for letter in b.word():
            l2[letter - 1], l2[letter] = l2[letter], l2[letter - 1]
        tl = envT.labels(U2)
        sig = {a: c for a, c in zip(l2, tl) if a not in ("WL", "WR")}
        out.append((describe(envS, U, envT, U2, sig), cf))
    return out


if __name__ == "__main__":
    t, rank, node = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    P = Poset.minuscule(t, rank, node)
    log("poset", P.ct, "kL", P.kL, "kR", P.kR, [(q, P.colour[q]) for q in P.elems])
    log("adjacent steps:", len(P.adjacent_steps()))
    ctx = Ctx(P)
    J, p = P.adjacent_steps()[int(sys.argv[4]) if len(sys.argv) > 4 else 0]
    st = StepData(ctx, J, p)
    log("step J =", sorted(J), "p =", p, "chains", st.chains)
    t0 = time.time()
    for env in (st.S, st.T):
        bad = 0
        for U in env.vertices():
            acc = defaultdict(lambda: ctx.zero)
            for u, a in env.d(U).items():
                for w, b in env.d(u).items():
                    acc[w] += a * b
            bad += any(not x.is_zero() for x in acc.values())
        log("  envelope d^2 = 0 failures:", bad, "[%.1fs]" % (time.time() - t0))
