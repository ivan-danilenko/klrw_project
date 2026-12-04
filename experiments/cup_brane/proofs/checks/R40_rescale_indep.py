"""
R40 -- independent test of the rescaling isomorphism F_p : A_1 (x) S -> A_p (Theorem 40.5 of 40_main_theorem.md).

Written by the referee R40 from his own hand derivation (R40_referee.md, section 4), NOT from 40_rescale.py.

Scalars (derived by hand, R40 section 4):
  lambda_root = 1, lambda_{c'} = lambda_c * t_{c'c} / t_{cc'} along each edge c - c' directed away from the root;
  mu_c = 1 / (lambda_c r_c);  A_{cc'} = lambda_c / t_{cc'} (= lambda_{c'} / t_{c'c});  B_k = lambda_k / u_k.
  F(e(s)) = e(s), F(x_{q,s}) = lambda_{s_q} x_{q,s}, F(psi_{i,s}) = nu(s_i, s_{i+1}) psi_{i,s}  (labels read at the LEFT
  state of the crossing, left label first), where nu(c,c) = mu_c and, for an adjacent pair / a black k with a red k,
  nu(a,b) nu(b,a) = A_{ab} / B_k; every other nu is 1.  How A and B are split between the two orientations is the
  SPLIT mode:
    split40  : A on (a,b) with a < b, B on (black k, red k)              [40's choice]
    flip     : A on (a,b) with a > b, B on (red k, black k)
    asym     : for c < c': nu(c,c') = lambda_c, nu(c',c) = 1/t_{cc'}; nu(k,W) = lambda_k, nu(W,k) = 1/u_k
  Negative controls (with split40): ctl_ratio (inverse edge ratio in lambda), ctl_mu (mu = 1/r), ctl_B (B = 1/u),
  ctl_sign (nu(c,c) = -mu), ctl_double (A on both orientations), ctl_Apair (A_{cc'} = lambda_{c'}/t_{cc'}).

The point p is the UNIVERSAL unit point: klrw over the Laurent ring Z[r^{+-1}, t^{+-1}, u^{+-1}] (invertible_parameters),
all parameters kept as variables, so a pass covers every unit point of every commutative ring (base change).

Tests (mode):
  rel     : the images under F of every defining relation of A_1 (CONVENTIONS section 3, every state, every position;
            far commutation, dots away from / through crossings, the two same-colour dot rules, bigons, triple points)
            vanish in A_p.  'selftest' checks the same relation list with F = id against klrw at symbolic parameters
            (validates the relation list, defect signs included).
  expand  : GLOBAL test, independent of any relation list: for random words w (dots and crossings, from random states),
            expand w in A_1's basis (klrw product at symbolic parameters, then parameters -> 1), apply F term by term
            (dots scaled by lambda, each basis braid by the product of the nu along its stored word) and compare with
            scalar(w) * w computed in A_p.  If F is a well defined homomorphism these agree.
  pushpull: for chosen pairs of states with runs, every run-minimal colour-preserving bijection d: s -> t, two reduced
            words for d (bubble sort from the left and from the right): F(g_s) = g_s^{(p)}, and
            F(Phi_D^{(1)}) = m_D(p) Phi_D^{(p)} with Phi_D = g_s psi_d psi_{w^t} g_t and
            m_D = prod_{p'<q' inverted by d} nu(s_{p'}, s_{q'}) * prod_c mu_c^{l_c(w^t)} (Theorem 40.5(c)).
            Controls: mD_nomu (drop the mu factor), mD_rev (nu(s_{q'}, s_{p'}) instead).

Usage:  sage -python R40_rescale_indep.py CASE MODE [SPLIT] [ROOT] [NWORDS] [SEED]
Prediction written before the first run (R40_referee.md section 4): rel/expand/pushpull pass for split40, flip, asym and
for every root; every control fails at least once where it changes a scalar that occurs.
"""
import os, sys, random, itertools
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "glue"))
import patches
patches.install()
from alg import Alg
from sage.combinat.root_system.cartan_type import CartanType

CASES = {
    # name: (cartan type, token string (one state), default root)
    "A3a": (["A", 3], "1 2 W2 1 3", 1),          # 5 strands, repeated colour 1, red on 2
    "A3b": (["A", 3], "2 2 W2 1", 2),             # run of two 2's next to a red 2
    "A3c": (["A", 3], "2 2 2 W2 3", 3),           # run of three
    "A3d": (["A", 3], "W1 1 2 3 2 W3", 2),        # two red strands, 6 strands
    "D4a": (["D", 4], "1 3 W2 2 4", 2),           # trivalent node 2 with all neighbours, red on the node
    "D4b": (["D", 4], "2 1 W1 2 3", 1),           # red on a leaf, (2,1,2) triples
    "D4c": (["D", 4], "W1 2 1 2 4 W3", 4),        # two red strands, 6 strands
    "D4d": (["D", 4], "1 1 W1 2", 2),             # run of 1's next to red 1
}


def tok(t):
    return ("W", int(t[1:])) if t[0] == "W" else int(t)


def node_tok(node):
    return ("W", int(node.node)) if node.is_framing() else int(node.node)


class Setup:
    def __init__(self, case, split="split40", root=None, ctl=None):
        ct, seq, droot = CASES[case]
        self.ct = ct
        self.toks = [tok(t) for t in seq.split()]
        self.seqstr = seq
        self.A = Alg(ct, seq, invertible=True)
        self.K = self.A.K
        self.D = self.A.D
        C = CartanType(ct)
        cm = C.cartan_matrix()
        idx = list(C.index_set())
        self.colours = idx
        self.adj = {c: [d for d in idx if d != c and cm[idx.index(c), idx.index(d)] != 0] for c in idx}
        self.root = droot if root is None else root
        self.split = split
        self.ctl = ctl
        self.reds = [t for t in self.toks if isinstance(t, tuple)]
        # lambda along the tree
        lam = {self.root: self.D.one()}
        todo = [self.root]
        while todo:
            c = todo.pop()
            for d in self.adj[c]:
                if d not in lam:
                    if ctl == "ctl_ratio":
                        lam[d] = lam[c] * self.A.t(c, d) / self.A.t(d, c)
                    else:
                        lam[d] = lam[c] * self.A.t(d, c) / self.A.t(c, d)
                    todo.append(d)
        self.lam = lam
        self.mu = {c: (1 / self.A.r(c) if ctl == "ctl_mu" else 1 / (lam[c] * self.A.r(c))) for c in idx}
        self.Aval = {}
        for c in idx:
            for d in self.adj[c]:
                if ctl == "ctl_Apair":
                    self.Aval[(c, d)] = lam[d] / self.A.t(c, d)
                else:
                    self.Aval[(c, d)] = lam[c] / self.A.t(c, d)
        redcols = sorted(set(k for (_, k) in self.reds))
        self.Bval = {k: (1 / self.A.u(k) if ctl == "ctl_B" else lam[k] / self.A.u(k)) for k in redcols}

    # ---- the scalar of a crossing with left label a, right label b
    def nu(self, a, b):
        ab, bb = not isinstance(a, tuple), not isinstance(b, tuple)
        one = self.D.one()
        if ab and bb:
            if a == b:
                return -self.mu[a] if self.ctl == "ctl_sign" else self.mu[a]
            if b in self.adj[a]:
                if self.ctl == "ctl_double":
                    return self.Aval[(min(a, b), max(a, b))]
                if self.split == "split40":
                    return self.Aval[(a, b)] if a < b else one
                if self.split == "flip":
                    return self.Aval[(a, b)] if a > b else one
                if self.split == "asym":
                    return self.lam[a] if a < b else 1 / self.A.t(b, a)
                raise ValueError(self.split)
            return one
        if ab and not bb:      # black a left of red b
            if b[1] == a:
                if self.split in ("split40",):
                    return self.Bval[a]
                if self.split == "flip":
                    return one
                if self.split == "asym":
                    return self.lam[a]
            return one
        if bb and not ab:      # red a left of black b
            if a[1] == b:
                if self.split == "split40":
                    return one
                if self.split == "flip":
                    return self.Bval[b]
                if self.split == "asym":
                    return 1 / self.A.u(b)
            return one
        raise ValueError("two red strands cross")

    # ---- states
    def states(self):
        out = set()
        blacks = [t for t in self.toks if not isinstance(t, tuple)]
        n = len(self.toks)
        for redpos in itertools.combinations(range(n), len(self.reds)):
            rest = [i for i in range(n) if i not in redpos]
            for perm in set(itertools.permutations(blacks)):
                st = [None] * n
                for i, rp in enumerate(redpos):
                    st[rp] = self.reds[i]
                for i, rp in enumerate(rest):
                    st[rp] = perm[i]
                out.add(tuple(st))
        return sorted(out, key=str)

    def sstr(self, st):
        return " ".join(("W%d" % t[1]) if isinstance(t, tuple) else str(t) for t in st)

    # ---- generators and their images
    def e(self, st):
        return self.A.e(self.sstr(st))

    def psi(self, st, i):       # 1-based position
        return self.A.x(self.sstr(st), i)

    def dot(self, st, p):
        return self.A.dot(self.sstr(st), p)

    def Fpsi(self, st, i):
        return self.nu(st[i - 1], st[i]) * self.psi(st, i)

    def Fdot(self, st, p):
        return self.lam[st[p - 1]] * self.dot(st, p)

    # ---- coefficient maps: params -> 1 ; dots x_{c,n} -> lambda_c x_{c,n}
    def coeff_maps(self):
        if hasattr(self, "_phi"):
            return self._phi
        names = self.D.variable_names()
        gens = self.D.gens()
        im1, iml = [], []
        for nm, g in zip(names, gens):
            if nm.startswith("x_"):
                c = int(nm.split("_")[1])
                im1.append(g)
                iml.append(self.lam[c] * g)
            else:
                im1.append(self.D.one())
                iml.append(g)
        phi1 = self.D.hom(im1, self.D)
        phil = self.D.hom(iml, self.D)
        self._phi = (phi1, phil)
        return self._phi

    def word_scalar(self, st, word):
        st = list(st)
        s = self.D.one()
        for i in word:
            s *= self.nu(st[i - 1], st[i])
            st[i - 1], st[i] = st[i], st[i - 1]
        return s

    def F_terms(self, elem_R):
        """F applied term by term to the A_1-element obtained from elem_R by parameters -> 1."""
        phi1, phil = self.coeff_maps()
        res = None
        for braid, coeff in elem_R:
            c1 = phi1(coeff)
            if c1 == 0:
                continue
            lst = tuple(node_tok(nd) for nd in braid.left_state())
            word = tuple(braid.word())
            prod = self.K.element_from_braid(word, left_state=braid.left_state())
            term = phil(c1) * self.word_scalar(lst, word) * prod
            res = term if res is None else res + term
        return res if res is not None else 0 * self.e(self.toks)


def is_black(t):
    return not isinstance(t, tuple)


def relation_residuals(S, st, image=True):
    """Yield (name, residual) for every relation instance at state st.  image=True: F applied to A_1's relations,
    compared in A_p.  image=False ('selftest'): F = id, relations of A_p with parameters (validates the list)."""
    n = len(st)
    D = S.D
    one = D.one()
    if image:
        Fp, Fx = S.Fpsi, S.Fdot
        R = lambda c: one
        T = lambda a, b: one
        U = lambda k: one
    else:
        Fp, Fx = S.psi, S.dot
        R = lambda c: S.A.r(c)
        T = lambda a, b: S.A.t(a, b)
        U = lambda k: S.A.u(k)

    def ok(i):  # crossing i (1-based) allowed at state x
        return lambda x: not (isinstance(x[i - 1], tuple) and isinstance(x[i], tuple))

    def act(x, i):
        x = list(x); x[i - 1], x[i] = x[i], x[i - 1]; return tuple(x)

    e = S.e(st)
    for i in range(1, n):
        if not ok(i)(st):
            continue
        a, b = st[i - 1], st[i]
        t1 = act(st, i)
        # far commutation
        for j in range(i + 2, n):
            if ok(j)(st):
                lhs = Fp(st, i) * Fp(t1, j)
                rhs = Fp(st, j) * Fp(act(st, j), i)
                yield ("far", lhs - rhs)
        # dots away from the crossing
        for p in range(1, n + 1):
            if p in (i, i + 1) or not is_black(st[p - 1]):
                continue
            yield ("dotfar", Fx(st, p) * Fp(st, i) - Fp(st, i) * Fx(t1, p))
        if is_black(a) and is_black(b) and a == b:
            yield ("dotsame1", Fx(st, i) * Fp(st, i) - Fp(st, i) * Fx(t1, i + 1) - R(a) * e)
            yield ("dotsame2", Fp(st, i) * Fx(t1, i) - Fx(st, i + 1) * Fp(st, i) - R(a) * e)
        else:
            if is_black(a):
                yield ("dotslide1", Fx(st, i) * Fp(st, i) - Fp(st, i) * Fx(t1, i + 1))
            if is_black(b):
                yield ("dotslide2", Fx(st, i + 1) * Fp(st, i) - Fp(st, i) * Fx(t1, i))
        # bigon
        big = Fp(st, i) * Fp(t1, i)
        if is_black(a) and is_black(b):
            if a == b:
                q = 0 * e
            elif b in S.adj[a]:
                q = T(a, b) * Fx(st, i) + T(b, a) * Fx(st, i + 1)
            else:
                q = e
        elif is_black(a):
            q = U(a) * Fx(st, i) if b[1] == a else e
        else:
            q = U(b) * Fx(st, i + 1) if a[1] == b else e
        yield ("bigon", big - q)
        # triple point
        if i + 2 <= n and ok(i + 1)(st) and ok(i)(act(st, i + 1)) and ok(i + 1)(t1):
            c0, c1, c2 = st[i - 1], st[i], st[i + 1]
            l = Fp(st, i) * Fp(t1, i + 1) * Fp(act(t1, i + 1), i)
            t2 = act(st, i + 1)
            r = Fp(st, i + 1) * Fp(t2, i) * Fp(act(t2, i), i + 1)
            C = 0
            if is_black(c0) and is_black(c2) and c0 == c2:
                if is_black(c1) and c1 in S.adj[c0]:
                    C = R(c0) * T(c0, c1)
                elif not is_black(c1) and c1[1] == c0:
                    C = R(c0) * U(c0)
            yield ("triple", l - r - C * e)


def random_word(S, rng, length):
    sts = S.states()
    st = rng.choice(sts)
    word = []
    cur = st
    n = len(st)
    for _ in range(length):
        opts = []
        for i in range(1, n):
            if not (isinstance(cur[i - 1], tuple) and isinstance(cur[i], tuple)):
                opts.append(("psi", i))
        for p in range(1, n + 1):
            if is_black(cur[p - 1]):
                opts.append(("dot", p))
        psis = [o for o in opts if o[0] == "psi"]
        dots = [o for o in opts if o[0] == "dot"]
        g = rng.choice(psis) if (psis and (not dots or rng.random() < 0.7)) else rng.choice(dots)
        word.append(g)
        if g[0] == "psi":
            c = list(cur); c[g[1] - 1], c[g[1]] = c[g[1]], c[g[1] - 1]; cur = tuple(c)
    return st, word


def eval_word(S, st, word, scaled):
    cur = st
    el = S.e(st)
    for g in word:
        if g[0] == "psi":
            el = el * (S.Fpsi(cur, g[1]) if scaled else S.psi(cur, g[1]))
            c = list(cur); c[g[1] - 1], c[g[1]] = c[g[1]], c[g[1] - 1]; cur = tuple(c)
        else:
            el = el * (S.Fdot(cur, g[1]) if scaled else S.dot(cur, g[1]))
    return el


# ---------------- push-pull elements
def runs(st):
    out = []
    i = 0
    n = len(st)
    while i < n:
        j = i
        while j + 1 < n and is_black(st[i]) and st[j + 1] == st[i]:
            j += 1
        out.append((i, j))
        i = j + 1
    return out


def run_of(st):
    m = {}
    for k, (a, b) in enumerate(runs(st)):
        for p in range(a, b + 1):
            m[p] = k
    return m


def run_minimal_bijections(s, t):
    n = len(s)
    labels = sorted(set(s), key=str)
    choices = []
    for lab in labels:
        ps = [i for i in range(n) if s[i] == lab]
        qs = [i for i in range(n) if t[i] == lab]
        if len(ps) != len(qs):
            return []
        if isinstance(lab, tuple):
            choices.append([tuple(zip(ps, qs))])
        else:
            choices.append([tuple(zip(ps, perm)) for perm in itertools.permutations(qs)])
    rs, rt = run_of(s), run_of(t)
    out = []
    for combo in itertools.product(*choices):
        d = {}
        for pairs in combo:
            for p, q in pairs:
                d[p] = q
        good = True
        for p in range(n):
            for q in range(p + 1, n):
                if rs[p] == rs[q] and d[p] > d[q]:
                    good = False
                dinv_p = d[p]
        inv = {v: k for k, v in d.items()}
        for p2 in range(n):
            for q2 in range(p2 + 1, n):
                if rt[p2] == rt[q2] and inv[p2] > inv[q2]:
                    good = False
        # reds must not be inverted with each other (fixed order) -- automatic
        if good:
            out.append(d)
    return out


def bubble_word(target_of_strand, n, from_right=False):
    """Reduced word moving strand at position p to target_of_strand[p]; letters 1-based, first letter first."""
    arr = list(range(n))
    word = []
    while True:
        rng_ = range(n - 2, -1, -1) if from_right else range(n - 1)
        found = None
        for i in rng_:
            if target_of_strand[arr[i]] > target_of_strand[arr[i + 1]]:
                found = i
                break
        if found is None:
            break
        arr[found], arr[found + 1] = arr[found + 1], arr[found]
        word.append(found + 1)
    return tuple(word)


def g_state(S, st, at_p=True):
    """divided-power idempotent g_s = prod over runs r_c^{-l} x^delta psi_{w0} (dots delta = (k-1,...,1,0))."""
    el = S.e(st)
    for (a, b) in runs(st):
        k = b - a + 1
        if k == 1:
            continue
        c = st[a]
        l = k * (k - 1) // 2
        dots = S.e(st)
        for j in range(k - 1):
            for _ in range(k - 1 - j):
                dots = dots * S.dot(st, a + 1 + j)
        w0 = []
        for top in range(k - 1, 0, -1):
            for i in range(top):
                w0.append(a + 1 + i)
        w0 = tuple(w0)
        piece = dots * S.K.element_from_braid(w0, left_state=S.A.state(S.sstr(st)))
        sc = (1 / S.A.r(c)) ** l
        el = el * (sc * piece)
    return el


def pushpull(S, s, t, d, from_right=False):
    n = len(s)
    wd = bubble_word(d, n, from_right)
    # pieces and block reversal on t
    rs, rt = run_of(s), run_of(t)
    inv = {v: k for k, v in d.items()}
    wt_target = {}
    for (a, b) in runs(t):
        blocks = []
        for q in range(a, b + 1):
            src_run = rs[inv[q]]
            if blocks and blocks[-1][0] == src_run:
                blocks[-1][1].append(q)
            else:
                blocks.append([src_run, [q]])
        newpos = a
        for blk in reversed(blocks):
            for q in blk[1]:
                wt_target[q] = newpos
                newpos += 1
    ww = bubble_word(wt_target, n, from_right)
    sst, tst = S.A.state(S.sstr(s)), S.A.state(S.sstr(t))
    el = g_state(S, s) * S.K.element_from_braid(wd, left_state=sst) * S.K.element_from_braid(ww, left_state=tst) * g_state(S, t)
    # m_D
    m = S.D.one()
    for p in range(n):
        for q in range(p + 1, n):
            if d[p] > d[q]:
                m *= S.nu(s[p], s[q])
    lw = {}
    for (a, b) in runs(t):
        pass
    for i in ww:
        c = t[i - 1]
    # count crossings of w^t by colour: every letter crosses two strands of one colour inside a run of t
    cur = list(t)
    mu_part = S.D.one()
    for i in ww:
        mu_part *= S.mu[cur[i - 1]]
        cur[i - 1], cur[i] = cur[i], cur[i - 1]
    return el, m, mu_part, wd, ww


def main():
    case = sys.argv[1]
    mode = sys.argv[2]
    split = sys.argv[3] if len(sys.argv) > 3 else "split40"
    root = int(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4] != "-" else None
    nwords = int(sys.argv[5]) if len(sys.argv) > 5 else 60
    seed = int(sys.argv[6]) if len(sys.argv) > 6 else 1
    ctl = split if split.startswith("ctl_") else None
    if ctl:
        split = "split40"
    S = Setup(case, split=split, root=root, ctl=ctl)
    print("# case", case, S.ct, S.seqstr, "| mode", mode, "| split", split, "| control", ctl, "| root", S.root)
    print("# lambda:", {c: str(v) for c, v in S.lam.items()})
    sts = S.states()
    print("# states:", len(sts))
    if mode in ("rel", "selftest"):
        cnt = {}
        fails = 0
        for st in sts:
            for name, res in relation_residuals(S, st, image=(mode == "rel")):
                k = cnt.setdefault(name, [0, 0])
                if res == 0:
                    k[0] += 1
                else:
                    k[1] += 1
                    fails += 1
                    if fails <= 3:
                        print("  FAIL", name, "at", S.sstr(st), ":", res)
        tot = sum(v[0] + v[1] for v in cnt.values())
        print("# per relation (pass/fail):", {k: "%d/%d" % tuple(v) for k, v in sorted(cnt.items())})
        print("# RESULT %s: %d instances, %d failures" % (mode, tot, fails))
    elif mode == "expand":
        rng = random.Random(seed)
        fails = 0
        nonid = 0
        nzero = 0
        for w in range(nwords):
            L = rng.randint(3, 9)
            st, word = random_word(S, rng, L)
            W = eval_word(S, st, word, scaled=False)
            FW = eval_word(S, st, word, scaled=True)
            FT = S.F_terms(W)
            # how many basis terms does the expansion have (a measure of how many relations were used)
            terms = list(W)
            if len(terms) > 1 or (len(terms) == 1 and len(terms[0][1].monomials()) > 1):
                nonid += 1
            if len(terms) == 0:
                nzero += 1
            if FT != FW:
                fails += 1
                if fails <= 3:
                    print("  FAIL word", S.sstr(st), word, "\n   F_terms:", FT, "\n   scalar*w:", FW)
        print("# RESULT expand: %d random words, %d non-trivial expansions (several basis braids or a non-monomial coefficient), %d zero, %d failures" % (nwords, nonid, nzero, fails))
    elif mode == "pushpull":
        # pairs (s, t): all ordered pairs of states having at least one run of length >= 2, capped
        rng = random.Random(seed)
        withruns = [s for s in sts if any(b > a for (a, b) in runs(s))]
        pairs = []
        pool = withruns if split.endswith("RUNS") else sts
        for s in pool:
            for t in sts:
                pairs.append((s, t))
        rng.shuffle(pairs)
        # half of the sample from sources with runs (divided powers), half from all sources (same-colour inversions)
        pr = [(s, t) for (s, t) in pairs if s in set(withruns)]
        pairs = pr[: nwords // 2] + [x for x in pairs if x not in pr[: nwords // 2]][: nwords - nwords // 2]
        fails = {"g": 0, "pp": 0, "pp_right": 0, "mD_nomu": 0, "mD_rev": 0}
        nontriv = {"mD_nomu": 0, "mD_rev": 0}
        npp = 0
        nsame = 0
        for s in withruns[: max(1, nwords // 10)]:
            g = g_state(S, s)
            if g * g != g:
                print("  g not idempotent at", S.sstr(s))
            if S.F_terms(g) != g:
                fails["g"] += 1
        for (s, t) in pairs:
            for d in run_minimal_bijections(s, t):
                for fr in (False, True):
                    el, m, mu_part, wd, ww = pushpull(S, s, t, d, from_right=fr)
                    if el == 0:
                        continue
                    FT = S.F_terms(el)
                    ok = (FT == m * mu_part * el)
                    if not ok:
                        fails["pp_right" if fr else "pp"] += 1
                        if fails["pp"] + fails["pp_right"] <= 3:
                            print("  FAIL pushpull", S.sstr(s), "->", S.sstr(t), d, wd, ww)
                    if not fr:
                        npp += 1
                        if any(s[p] == s[q] and d[p] > d[q] for p in range(len(s)) for q in range(p + 1, len(s))):
                            nsame += 1
                        # controls
                        if mu_part != S.D.one():
                            nontriv["mD_nomu"] += 1
                            if FT == m * el:
                                pass
                            else:
                                fails["mD_nomu"] += 1
                        mrev = S.D.one()
                        for p in range(len(s)):
                            for q in range(p + 1, len(s)):
                                if d[p] > d[q]:
                                    mrev *= S.nu(s[q], s[p])
                        if mrev != m:
                            nontriv["mD_rev"] += 1
                            if FT != mrev * mu_part * el:
                                fails["mD_rev"] += 1
        print("# push-pull elements tested: %d (non-zero), with same-colour inversions: %d" % (npp, nsame))
        print("# RESULT pushpull: g failures %d; F(Phi) = m_D Phi failures: left words %d, right words %d" %
              (fails["g"], fails["pp"], fails["pp_right"]))
        print("# CONTROLS pushpull: mD_nomu detected %d of %d non-vacuous; mD_rev detected %d of %d non-vacuous" %
              (fails["mD_nomu"], nontriv["mD_nomu"], fails["mD_rev"], nontriv["mD_rev"]))
    else:
        raise SystemExit("unknown mode")


if __name__ == "__main__":
    main()
