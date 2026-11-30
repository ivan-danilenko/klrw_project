"""
F13 (fixer of 13 after R13): the recursion of 13_recursion.md, implemented from the REVISED TEXT alone --
Defs. 2.1-2.4 (kiss order as stated in Def. 2.4: greedy linear extension), 2.5 (cyclic element, (3u) copies),
2.5' (the transport T with the sign delta and the Koszul sign kappa_V written out), 2.5'' (the generator h_k:
tree part = 11 Def. 4.5, hand-over part (5) with the filter s not in K, cyclic part) and 2.6 (the division).
Nothing is taken from 13_lib.py, 11_transport.py or 11_local.py.  Adapted from the referee's R13_rec.py (the
parts that are 13's text: drawings, kiss, in-between, copies), with the changes listed in 13's REVISION NOTES.

Infrastructure only: 06_lib.Setup (states, crossings, dots, Phi, terms_of, deg_mixed), formula.py (Stack:
admissible tree configurations, perm_sign), fast.braid_for (reading stored files), cyclefree.find_cycle (piece
mode only: Def. 2.6's tree-formula shortcut for cycle-free prefixes).

    sage -python F13_rec.py cube TYPE RANK RED WORD [opt=val ...] [cmp13=FILE] [ref08=FILE]
    sage -python F13_rec.py piece PIECEFILE [opt=val ...] [extra=...]

Options (defaults = the text):
    filter=notinK   Def. 2.5'' (ii)(a): hand-over terms of d_{k-1}(V -> K) transported only if s not in K;
           none     the text before R13 (no filter; R13 B1: fails on 112211212, ...);
           fix      the alternative "tau(s) = s" (R13 B1)
    kissorder=greedy  Def. 2.4 as revised (default); min = R13's reading; insert = the naive reading
    checkT=1        diagnostic: T applied to the tree-shaped terms of d_{k-1} (actual coefficients) is compared
                    with the tree part (11 Def. 4.5) -- Remark 2.5''.1
    degcheck=0/1    diagnostic: degree of every transported hand-over term, and of every term removed by the
                    filter, against the degree that a component of h_k(I -> J) must have
    cyc=0, copies=0, Tdelta=0, jplace=0   negative controls
    shortcut=0/1    use the tree formula for cycle-free prefixes (Def. 2.6; default 1 in piece mode, 0 for cubes)
"""
import sys, os, importlib, itertools, time, json
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", ".."))
L6 = importlib.import_module("06_lib")
from formula import Stack, perm_sign            # noqa: E402
from degree_model import edges as dyn_edges     # noqa: E402

OPT = dict(filter="notinK", kissorder="greedy", checkT=1, degcheck=0, Tdelta=1, cyc=1, copies=1, jplace=1,
           shortcut=0)
STR_OPTS = ("filter", "kissorder")


def interl(p, q):
    (a, b), (a2, b2) = sorted((p, q))
    return a < a2 < b < b2


def greedy_extension(can, before):
    """Def. 2.4: the greedy linear extension of the constraints `before` (pairs (u, v): u before v), ties broken
    by the canonical order `can`; None if the constraints admit no linear order."""
    rank = {v: i for i, v in enumerate(can)}
    rest = list(can)
    out = []
    while rest:
        free = [v for v in rest if not any(b == v and a in rest for a, b in before)]
        if not free:
            return None
        v = min(free, key=lambda z: rank[z])
        out.append(v)
        rest.remove(v)
    return out


class Rec:
    def __init__(self, ct, red, word, shortcut=False):
        self.ct, self.red, self.word = ct, red, tuple(word)
        self.S = L6.Setup(ct, red, word)
        self.m = len(word)
        self.Edges = dyn_edges(ct)
        self.stack = Stack(ct, self.word)
        self.shortcut = shortcut
        self._D, self._h, self._E, self._cycK, self._stp, self._cyc = {}, {}, {}, {}, {}, {}
        self.nondiv = defaultdict(list)
        self.stats = Counter()
        self.handover_log = []
        self.filtered_log = []
        self.zero = self.S.KLRW.zero()
        self._dm = {}

    # ---------------------------------------------------------------- basics
    def col(self, s):
        return self.word[s - 1]

    def adj(self, c, c2):
        return frozenset((c, c2)) in self.Edges

    def same(self, k):
        return [a for a in range(1, k) if self.col(a) == self.col(k)]

    def lab(self, I):
        return self.S.labels(frozenset(I))

    def var(self, lab, label):
        return self.S.dotvar(tuple(lab), list(lab).index(label) + 1)

    def r(self, c):
        return self.S.r(c)

    def t(self, c, c2):
        return self.S.t(c, c2)

    def el_poly(self, lab, poly):
        return poly * self.S.e(tuple(lab))

    def word_el(self, lab, letters):
        return self.S.word_el(tuple(lab), tuple(letters))

    def prefix_stack(self, k):
        """the stack of the prefix w_{<k} (slots 1..k-1)"""
        if k not in self._stp:
            self._stp[k] = Stack(self.ct, self.word[:k - 1])
        return self._stp[k]

    # ------------------------------------------- transport-type drawing (11 Def. 4.5 items 1, 2, 5)
    def transport_drawing(self, k, I, pi):
        """Z_{j'} LS_{j'} W_{j'} beta for the slot bijection pi (dict) at the source I; j' = pi^{-1}(k)."""
        I = frozenset(I)
        inv = {v: x for x, v in pi.items()}
        jp = inv[k]
        assert jp not in I and k in I
        Same = self.same(k)
        lab0 = self.lab(I)
        Lam = [y for y in Same if y not in I and jp < y < k]
        Z = self.S.D.one()
        for a in Same:
            if a != jp and a not in Lam:
                Z *= self.var(lab0, a) - self.var(lab0, k)
        p = lab0.index(jp) + 1
        Y = [y for y in range(jp + 1, k) if y not in I]
        n = len(Y)
        assert set(lab0[p - 1 - n:p - 1]) == set(Y), (lab0, jp, Y)
        LS = [p - 1 - i for i in range(n)]
        el, s1 = self.word_el(lab0, LS)
        el = self.el_poly(lab0, Z) * el
        Wp = self.S.D.one()
        for y in Lam:
            Wp *= self.var(s1, y) - self.var(s1, k)
        el = el * self.el_poly(s1, Wp)
        J = frozenset(pi[x] for x in I)
        s2 = [x if x == "W" else inv[x] for x in self.lab(J)]
        rank = {x: i for i, x in enumerate(s2)}
        cur = list(s1)
        beta = []
        while True:                                  # leftmost bubble sort
            for i in range(len(cur) - 1):
                if rank[cur[i]] > rank[cur[i + 1]]:
                    cur[i], cur[i + 1] = cur[i + 1], cur[i]
                    beta.append(i + 1)
                    break
            else:
                break
        b_el, fin = self.word_el(s1, beta)
        assert list(fin) == s2
        return J, el * b_el

    # ------------------------------------------- Def. 2.1: pure pair configurations rooted at an arc
    def links(self, Q):
        return [(p, q) for p, q in itertools.combinations(Q, 2)
                if interl(p, q) and self.adj(self.col(p[0]), self.col(q[0]))]

    def pure_configs(self, k, I):
        """connected unblocked Q = {(j,k)} u F at I (j in Same - I; a not in I, b in I, b < k, a != j);
        every first Betti number.  Returns [(j, Q, b1)]."""
        I = frozenset(I)
        if not hasattr(self, "_pc"):
            self._pc = {}
        if (k, I) in self._pc:
            return self._pc[(k, I)]
        out = []
        self._pc[(k, I)] = out
        for j in self.same(k):
            if j in I:
                continue
            arc = (j, k)
            P = [(a, b) for a in range(1, k) for b in range(a + 1, k)
                 if self.col(a) == self.col(b) and a not in I and b in I and a != j]
            seen = set()

            def ok_add(Q, p):
                for q in Q:
                    if set(p) & set(q):
                        return False
                    if interl(p, q) and self.col(p[0]) == self.col(q[0]):
                        return False
                return True

            def grow(Q):
                key = tuple(sorted(Q))
                if key in seen:
                    return
                seen.add(key)
                out.append((j, key, len(self.links(key)) - len(key) + 1))
                for p in P:
                    if p in Q or not ok_add(Q, p):
                        continue
                    if any(interl(p, q) and self.adj(self.col(p[0]), self.col(q[0])) for q in Q):
                        grow(Q + [p])
            grow([arc])
        return out

    def cyc_targets(self, k, I, s):
        """Def. 2.5'' (ii)(b): targets K = sigma_Q(I) - {s} of the configurations Q at I rooted at (s, k) with
        b1 = 1 (supported or tadpole); also returns the targets of those with b1 >= 2 (not excluded; counted)."""
        key = (k, I, s)
        if key not in self._cycK:
            one, two = set(), set()
            for j, Q, b1 in self.pure_configs(k, I):
                if j != s or b1 < 1:
                    continue
                sig = {x: x for x in range(1, self.m + 1)}
                for a, b in Q:
                    sig[a], sig[b] = b, a
                K = frozenset(sig[x] for x in I) - {s}
                (one if b1 == 1 else two).add(K)
            self._cycK[key] = (one, two - one)
        return self._cycK[key]

    # ------------------------------------------- Def. 2.2: signs
    def kappa(self, k, I, Q, tree_links, epsQ):
        arc = [q for q in Q if q[1] == k][0]
        nbr = defaultdict(list)
        for p, q in tree_links:
            nbr[p].append(q); nbr[q].append(p)
        parent = {arc: None}
        queue = [arc]
        while queue:
            x = queue.pop(0)
            for y in nbr[x]:
                if y not in parent:
                    parent[y] = x; queue.append(y)
        assert len(parent) == len(Q)
        coeff = self.S.D(epsQ) * (-self.r(self.col(k)))
        for q in Q:
            if q == arc:
                continue
            p = parent[q]
            x = p[1] if p[0] < q[0] else p[0]          # the connector: the parent's slot inside q
            cq = self.col(q[0])
            coeff *= self.r(cq) * self.t(cq, self.col(x)) * (-1 if x in I else 1)
        return coeff

    # ------------------------------------------- Def. 2.3: time-ordered drawings
    def drawing_actions(self, I, Q, k, left_order, right_order):
        lab = list(self.lab(I))
        place = {x: x for x in lab if x != "W"}
        arc = [q for q in Q if q[1] == k][0]
        acts = []
        for node in left_order:
            a, b = node
            acts.append(("start", "L", node))
            p = lab.index(a)
            while p - 1 >= 0 and place[lab[p - 1]] < b:
                passed = lab[p - 1]
                acts.append(("psi", p, a, passed, place[passed], ("L", node)))
                lab[p - 1], lab[p] = lab[p], lab[p - 1]
                p -= 1
            place[a] = b
            acts.append(("end", "L", node))
            if node == arc:
                acts.append(("Wj",))
        for node in right_order:
            a, b = node
            acts.append(("start", "R", node))
            p = lab.index(b)
            while lab[p - 1] != "W" and place[lab[p - 1]] > a:
                passed = lab[p - 1]
                acts.append(("psi", p, b, passed, place[passed], ("R", node)))
                lab[p - 1], lab[p] = lab[p], lab[p - 1]
                p -= 1
            place[b] = a
            acts.append(("end", "R", node))
        return acts, lab

    def eval_actions(self, I, k, j, acts):
        I = frozenset(I)
        Same = self.same(k)
        lab = self.lab(I)
        Lam = [y for y in Same if y not in I and j < y < k]
        Z = self.S.D.one()
        for a in Same:
            if a != j and a not in Lam:
                Z *= self.var(lab, a) - self.var(lab, k)
        el = self.el_poly(lab, Z)
        run = []

        def flush(el, lab, run):
            if run:
                g, lab = self.word_el(lab, run)
                el = el * g
            return el, lab, []
        for act in acts:
            if act[0] == "psi":
                run.append(act[1])
            elif act[0] == "Wj":
                el, lab, run = flush(el, lab, run)
                Wp = self.S.D.one()
                for y in Lam:
                    Wp *= self.var(lab, y) - self.var(lab, k)
                el = el * self.el_poly(lab, Wp)
            elif act[0] == "dot":
                el, lab, run = flush(el, lab, run)
                el = el * self.el_poly(lab, self.var(lab, act[1]))
        el, lab, run = flush(el, lab, run)
        return el, lab

    # ------------------------------------------- Def. 2.4: the kiss order
    def kiss_order(self, can, first, second, L, e):
        """the order of one side's events in which `first` precedes `second` (the wrong order for the link e),
        every other link of Gamma(Q) keeping its canonical relative order; None if there is none."""
        others = [l for l in L if set(l) != set(e)]
        pos = {q: i for i, q in enumerate(can)}
        if OPT["kissorder"] == "insert":
            o = [q for q in can if q != first]
            o.insert(o.index(second), first)
            return o
        if OPT["kissorder"] == "min":
            best, bestd = None, None
            for perm in itertools.permutations(can):
                i1, i2 = perm.index(first), perm.index(second)
                if i2 != i1 + 1:
                    continue
                ip = {q: i for i, q in enumerate(perm)}
                if any((ip[p] < ip[q]) != (pos[p] < pos[q]) for p, q in others):
                    continue
                dist = sum(1 for p, q in itertools.combinations(can, 2) if (ip[p] < ip[q]) != (pos[p] < pos[q]))
                if bestd is None or dist < bestd:
                    best, bestd = list(perm), dist
            return best
        before = [(p, q) if pos[p] < pos[q] else (q, p) for p, q in others] + [(first, second)]
        return greedy_extension(can, before)

    # ------------------------------------------- Def. 2.5: the cyclic element
    def cyclic_element(self, k, I, j, Q):
        """dict (source, target) -> element for Q with b1 = 1, arc on the cycle; None if not covered."""
        I = frozenset(I)
        c = self.col(k)
        arc = (j, k)
        L = self.links(Q)
        alive = set(Q)
        changed = True
        while changed:
            changed = False
            for v in list(alive):
                if sum(1 for p, q in L if (p == v and q in alive) or (q == v and p in alive)) <= 1:
                    alive.discard(v); changed = True
        cyc = alive
        cyc_links = [(p, q) for p, q in L if p in cyc and q in cyc]
        if arc not in cyc:
            self.stats["E_Q: tadpole (arc off the cycle), nothing"] += 1
            return None
        sigma = {x: x for x in range(1, self.m + 1)}
        for a, b in Q:
            sigma[a], sigma[b] = b, a
        J = frozenset(sigma[x] for x in I)
        epsQ = perm_sign([sigma[x] for x in sorted(I)])
        nb = {v: [w for p, q in cyc_links for (v1, w) in ((p, q), (q, p)) if v1 == v] for v in cyc}
        left_can = sorted(Q, key=lambda q: -q[1])
        right_can = sorted(Q, key=lambda q: q[1])
        out = defaultdict(lambda: self.zero)
        cvals = {}
        for e in cyc_links:
            tree = [l for l in L if l != e]
            kap = self.kappa(k, I, Q, tree, epsQ)
            for u, u2 in (e, e[::-1]):
                ce = kap * self.t(self.col(u[0]), self.col(u2[0]))
                cvals[(e, u)] = ce
                n1, n2 = nb[u]
                small = n1 if n1[1] < n2[1] else n2
                if u[1] < n1[1] and u[1] < n2[1] or u[1] > n1[1] and u[1] > n2[1]:
                    # source / sink: kiss drawing, side R iff the other end of e is the smaller neighbour
                    side = "R" if u2 == small else "L"
                    x, y = sorted(e, key=lambda q: q[1])     # b_x < b_y
                    if side == "R":
                        ro = self.kiss_order(right_can, y, x, L, e)
                        lo = left_can
                        sx, sy = x[1], y[1]
                    else:
                        lo = self.kiss_order(left_can, x, y, L, e)
                        ro = right_can
                        sx, sy = x[0], y[0]
                    if lo is None or ro is None:
                        self.stats["E_Q dropped: kiss not realisable (no order)"] += 1
                        return None
                    acts, fin = self.drawing_actions(I, Q, k, lo, ro)
                    idx = [i for i, a in enumerate(acts) if a[0] == "psi" and {a[2], a[3]} == {sx, sy}]
                    if len(idx) != 2:
                        self.stats["E_Q dropped: kiss not realisable (%d crossings)" % len(idx)] += 1
                        return None
                    first_mover = acts[idx[0]][2]
                    lu = u[1] if side == "R" else u[0]
                    new = []
                    for i, a in enumerate(acts):
                        if i == idx[0]:
                            if lu != first_mover:          # the strand moving second: dot at the 1st touch
                                new.append(("dot", lu))
                        elif i == idx[1]:
                            if lu == first_mover:          # the strand moving first: dot at the 2nd touch
                                new.append(("dot", lu))
                        else:
                            new.append(a)
                    el, fl = self.eval_actions(I, k, j, new)
                    out[(I, J)] += ce * el
                    self.stats["kiss drawings"] += 1
                else:
                    # in-between node n = u: per link, dots on a's (L) and b's (R) strand, summed
                    acts, fin = self.drawing_actions(I, Q, k, left_can, right_can)
                    a_, b_ = u
                    larger_end = u[1] > u2[1]
                    for strand, sd in ((a_, "L"), (b_, "R")):
                        evs = [i for i, a in enumerate(acts) if a[0] == "psi" and a[5] == (sd, u)]
                        st = [i for i, a in enumerate(acts) if a[0] == "start" and a[1] == sd and a[2] == u][0]
                        en = [i for i, a in enumerate(acts) if a[0] == "end" and a[1] == sd and a[2] == u][0]
                        if larger_end:
                            pos = st if sd == "L" else en + 1     # x_a before a's move, x_b after b's move
                        elif OPT["jplace"]:
                            cand = [i for i in evs if (acts[i][4] > j if sd == "L" else acts[i][4] < j)]
                            pos = cand[0] if cand else en         # the j-place
                        else:
                            pos = en + 1 if sd == "L" else st
                        el, fl = self.eval_actions(I, k, j, acts[:pos] + [("dot", strand)] + acts[pos:])
                        out[(I, J)] += ce * el
                    self.stats["in-between drawings"] += 1
        ca = [cvals[(e, arc)] for e in cyc_links if arc in e]
        if ca[0] != ca[1]:
            self.stats["WARNING c(arc): the two links disagree"] += 1
        carc = ca[0]
        if OPT["copies"]:
            lower = [(q[1], q) for q in Q if q != arc and q[1] < j and self.col(q[0]) == c]
            used = {x for q in Q for x in q}
            lower += [(u, None) for u in self.same(k) if u < j and u not in I and u not in used]
            for bq, q in lower:
                tau = {x: x for x in range(1, self.m + 1)}
                tau[bq], tau[j] = j, bq
                pi1 = {x: tau[sigma[x]] for x in sigma}            # target copy, at I
                pi2 = {x: sigma[tau[x]] for x in sigma}            # source copy, at (I - b) + j
                I2 = frozenset((set(I) - {bq}) | {j})
                for src, pi in ((I, pi1), (I2, pi2)):
                    epsc = perm_sign([pi[x] for x in sorted(src)])
                    Jc, el = self.transport_drawing(k, src, pi)
                    out[(src, Jc)] += carc * self.r(c) * epsc * epsQ * el
                    self.stats["rule-H copies (%s)" % ("pair" if q else "free slot")] += 1
        self.stats["cyclic elements"] += 1
        return out

    def E_at(self, k, I):
        key = (k, I)
        if key not in self._E:
            tot = defaultdict(lambda: self.zero)
            for j, Q, b1 in self.pure_configs(k, I):
                if b1 == 0:
                    continue
                if b1 >= 2:
                    self.stats["E_Q: b1 >= 2, nothing"] += 1
                    continue
                res = self.cyclic_element(k, I, j, Q)
                if res is None:
                    continue
                for key2, v in res.items():
                    tot[key2] += v
            self._E[key] = dict(tot)
        return self._E[key]

    # ------------------------------------------- Def. 2.5': the transport T
    @staticmethod
    def kappa_V(V, tau, s):
        """(-1)^{#{x in V : x > s}} * sgn (tau(x))_{x in V - s, increasing}  (V with spectators)"""
        Vs = sorted(V)
        rest = [tau[x - 1] for x in Vs if x != s]
        return (-1) ** sum(1 for x in Vs if x > s) * perm_sign(rest)

    def T(self, k, V, K, tau, coeff, s):
        """T(a beta_tau) for a klrw term of d_{k-1}(V -> K) whose crossing strand is s:  returns (I, J, element)."""
        c = self.col(k)
        I = frozenset((set(V) - {s}) | {k})
        pi = {}
        for x in range(1, self.m + 1):
            y = s if x == k else (k if x == s else x)
            pi[x] = tau[y - 1]
        nroot = sum(1 for b in V if b != s and tau[b - 1] < s < b and self.adj(self.col(b), self.col(s)))
        delta = perm_sign([pi[x] for x in sorted(I)]) * self.kappa_V(V, tau, s) * (-1) ** nroot
        if not OPT["Tdelta"]:
            delta = 1
        labV, labI = self.lab(V), self.lab(I)
        sub = {}
        for p, lbl in enumerate(labV):
            if lbl != "W":
                sub[self.S.dotvar(labV, p + 1)] = self.var(labI, lbl)
        a = self.S.D(coeff).subs(sub) if sub else coeff
        J, dr = self.transport_drawing(k, I, pi)
        return I, J, (delta * (-self.r(c)) * a) * dr

    # ------------------------------------------- Def. 2.5'': the generator h_k
    def tree_part(self, k, I):
        """(i): 11 Def. 4.5 over all tree configurations (s; F) of the prefix at V = (I - k) + s."""
        I = frozenset(I)
        c = self.col(k)
        row = defaultdict(lambda: self.zero)
        for s in self.same(k):
            if s in I:
                continue
            V = frozenset((I - {k}) | {s})
            Vp = frozenset(x for x in V if x < k)
            for F, parent in self.prefix_stack(k).admissible(Vp, s).items():
                pi = {x: x for x in range(1, self.m + 1)}
                pi[k], pi[s] = s, k
                for a, b in F:
                    pi[a], pi[b] = b, a
                eps = perm_sign([pi[x] for x in sorted(I)])
                coeff = self.S.D(eps) * (-self.r(c))
                for (a, b), (p, conn) in parent.items():
                    coeff *= self.r(self.col(a)) * self.t(self.col(a), self.col(conn)) * (-1 if conn in I else 1)
                J, dr = self.transport_drawing(k, I, pi)
                row[J] += coeff * dr
                self.stats["T: tree terms (Def. 4.5)"] += 1
        return row

    def expected_degree(self, k, I, J):
        if k not in self._dm:
            self._dm[k] = (L6.deg_mixed(self.S, k), L6.deg_mixed(self.S, k - 1))
        dk, dk1 = self._dm[k]
        # Gamma^(k) : C^(k-1) -> C^(k) has degree 0, so its component I -> J (h_k, k in I, k not in J) is an element
        # of degree deg_{k-1}(I) - deg_k(J)  (the diagonal zeta_k(I) has degree deg_{k-1}(I) - deg_k(I))
        return dk1(I) - dk(J)

    def handover_part(self, k, I, check_rows=None):
        """(ii): T of the non-involution terms of d_{k-1}(V -> K), s not in K, K not a cyclic target of s;
        check_rows (dict) receives T of the tree-shaped terms of d_{k-1} (diagnostic, Remark 2.5''.1)."""
        I = frozenset(I)
        row = defaultdict(lambda: self.zero)
        for s in self.same(k):
            if s in I:
                continue
            V = frozenset((I - {k}) | {s})
            Vp = frozenset(x for x in V if x < k)
            cycK, cycK2 = self.cyc_targets(k, I, s)
            trees = None
            for K, el in self.D(k - 1, V).items():
                for tau, w, coeff in L6.terms_of(self.S, V, K, el):
                    cross = [x for x in V if tau[x - 1] not in K]
                    if cross != [s]:
                        continue
                    inv = all(tau[tau[x - 1] - 1] == x for x in range(1, self.m + 1))
                    if inv:
                        if check_rows is not None:
                            if trees is None:
                                trees = set(self.prefix_stack(k).admissible(Vp, s))
                            F = tuple(sorted((x, tau[x - 1]) for x in range(1, self.m + 1) if tau[x - 1] > x))
                            if F in trees:
                                I2, J, e2 = self.T(k, V, K, tau, coeff, s)
                                check_rows[J] += e2
                        continue                                   # involution-shaped: not transported
                    if s in K:
                        self.stats["(5) terms with s in K"] += 1
                        if OPT["filter"] == "notinK":
                            if OPT["degcheck"]:
                                self._degtest(k, V, K, tau, coeff, s, "filtered (s in K)")
                            self.filtered_log.append((tuple(sorted(I)), s, tuple(tau), tuple(sorted(K))))
                            continue
                    if OPT["filter"] == "fix" and tau[s - 1] != s:
                        self.stats["(5) terms skipped by tau(s) = s"] += 1
                        continue
                    if K in cycK:
                        self.stats["(5) terms in cyclic components (b1 = 1), skipped"] += 1
                        continue
                    if K in cycK2:
                        self.stats["(5) terms in components of b1>=2 configurations (transported)"] += 1
                    if s not in K and tau[s - 1] != s:
                        self.stats["(5) transported with s not in K and tau(s) != s"] += 1
                    I2, J, e2 = self.T(k, V, K, tau, coeff, s)
                    if OPT["degcheck"]:
                        self._degtest(k, V, K, tau, coeff, s, "transported")
                    row[J] += e2
                    self.stats["(5) terms transported"] += 1
                    self.handover_log.append((k, tuple(sorted(I)), s, tuple(tau), tuple(sorted(K))))
        return row

    def _degtest(self, k, V, K, tau, coeff, s, what):
        I, J, e2 = self.T(k, V, K, tau, coeff, s)
        if e2.is_zero():
            self.stats["degcheck %s: zero" % what] += 1
            return
        try:
            dg = e2.degree(check_if_homogeneous=True)
        except Exception:
            self.stats["degcheck %s: NOT homogeneous" % what] += 1
            return
        ok = dg == self.expected_degree(k, I, J)
        self.stats["degcheck %s: degree %s" % (what, "as required" if ok else "WRONG")] += 1

    def h(self, k, I):
        """off-diagonal part of h_k at I (k in I): dict J -> element."""
        I = frozenset(I)
        key = (k, I)
        if key in self._h:
            return self._h[key]
        row = defaultdict(lambda: self.zero)
        tree = self.tree_part(k, I)
        for J, v in tree.items():
            row[J] += v
        chk = defaultdict(lambda: self.zero) if OPT["checkT"] else None
        for J, v in self.handover_part(k, I, chk).items():
            row[J] += v
        if chk is not None:
            for J in set(chk) | set(tree):
                if (chk.get(J, self.zero) - tree.get(J, self.zero)).is_zero():
                    self.stats["checkT: components with T(tree terms of d) = Def. 4.5"] += 1
                else:
                    self.stats["checkT: components with T(tree terms of d) != Def. 4.5"] += 1
        if OPT["cyc"]:
            srcs = {I}
            Same = self.same(k)
            for j in Same:
                if j in I:
                    for bq in Same:
                        if bq < j:
                            if bq not in I:
                                srcs.add(frozenset((I - {j}) | {bq}))   # pair copy: source I - j + b_q
                            srcs.add(frozenset(I - {j}))                # free-slot copy: source I - j
            for I0 in srcs:
                if k not in I0:
                    continue
                for (src, J), v in self.E_at(k, I0).items():
                    if src == I:
                        row[J] += v
        if OPT["degcheck"]:
            for J, v in row.items():
                if v.is_zero():
                    continue
                try:
                    ok = v.degree(check_if_homogeneous=True) == self.expected_degree(k, I, J)
                    self.stats["degcheck h_k components: %s" % ("degree as required" if ok else "WRONG degree")] += 1
                except Exception:
                    self.stats["degcheck h_k components: NOT homogeneous"] += 1
        self._h[key] = {J: v for J, v in row.items() if not v.is_zero()}
        return self._h[key]

    # ------------------------------------------- Def. 2.6: the recursion
    def zeta_poly(self, k, I):
        lab = self.lab(I)
        z = self.S.D.one()
        for a in self.same(k):
            z *= self.var(lab, a) - self.var(lab, k)
        return z

    def is_cyclic(self, k):
        if k not in self._cyc:
            from cyclefree import find_cycle
            self._cyc[k] = find_cycle(Stack(self.ct, self.word[:k]), max_pairs=4) is not None
        return self._cyc[k]

    def tree_D(self, k, I):
        key = ("tree", k, I)
        if key not in self._D:
            out = defaultdict(lambda: self.zero)
            for term in self.stack.terms_from(I):
                J, sigma, mono, sign = term
                if any(sigma[s - 1] != s for s in range(k + 1, self.m + 1)):
                    continue
                (j,) = [s for s in I if s not in J and sigma[s - 1] == s]
                if j > k:
                    continue
                out[J] += L6.tree_element(self.S.cube, self.stack, I, term, self.S._mono)
            self._D[key] = {J: v for J, v in out.items() if not v.is_zero()}
        return self._D[key]

    def D(self, k, I):
        I = frozenset(I)
        if k == 0:
            return {}
        if self.shortcut and not self.is_cyclic(k):
            return self.tree_D(k, I)
        if k not in I:
            return self.D(k - 1, I)
        key = (k, I)
        if key in self._D:
            return self._D[key]
        out = dict(self.D(k - 1, I))
        E = defaultdict(lambda: self.zero)
        E[I - {k}] += self.S.sign0(I, k) * self.S.Phi(I, k)
        for J, x in self.D(k - 1, I).items():
            assert k in J
            for K, y in self.h(k, J).items():
                E[K] += x * y
        for J, y in self.h(k, I).items():
            assert k not in J
            for K, x in self.D(k - 1, J).items():
                E[K] -= y * x
        z = self.zeta_poly(k, I)
        for K, v in E.items():
            if v.is_zero():
                continue
            q = self.S.KLRW.zero()
            ok = True
            for braid, cf in v:
                qq, rr = self.S.D(cf).quo_rem(z)
                if not rr.is_zero():
                    ok = False
                    break
                q += self.S.KLRW.term(braid, qq)
            if not ok:
                self.nondiv[k].append((tuple(sorted(I)), tuple(sorted(K))))
                continue
            out[K] = q
        out = {K: v for K, v in out.items() if not v.is_zero()}
        self._D[key] = out
        return out


# ------------------------------------------------------------------ checks against stored data
def check_d2(R, verts):
    m = R.m
    bad = []
    for I in verts:
        tot = defaultdict(lambda: R.zero)
        for J, x in R.D(m, I).items():
            for K, y in R.D(m, J).items():
                tot[K] += x * y
        if any(not v.is_zero() for v in tot.values()):
            bad.append(tuple(sorted(I)))
    return bad


def load_json(R, path):
    from fast import braid_for
    data = json.load(open(path))
    assert tuple(data["word"]) == R.word, (data["word"], R.word)
    out = defaultdict(lambda: defaultdict(lambda: R.zero))
    for src, tgt, sg, mono, cf in data["terms"]:
        I, K = frozenset(src), frozenset(tgt)
        if not tgt and not sg:
            out[I]
            continue
        e = R.S.D(int(cf))
        for nm, pw in mono.items():
            e *= R.S.D(nm) ** pw
        _, _, braid = braid_for(R.S.cube, I, K, tuple(sg))
        out[I][K] += R.S.KLRW.term(braid, e)
    kernel = []
    for vec in data.get("kernel_terms", []) or []:
        kv = defaultdict(lambda: R.zero)
        for src, tgt, sg, params, dots, cf in vec:
            I, K = frozenset(src), frozenset(tgt)
            e = R.S.D(int(cf))
            for nm, pw in list(params.items()) + list(dots.items()):
                e *= R.S.D(nm) ** pw
            _, _, braid = braid_for(R.S.cube, I, K, tuple(sg))
            kv[(I, K)] += R.S.KLRW.term(braid, e)
        kernel.append(dict(kv))
    return data, out, kernel


def compare(R, ref, kernel, sources, skip=None):
    """components out of `sources` equal / different; if different, is the difference in span(kernel)?"""
    m = R.m
    diff, neq = {}, 0
    for I in sources:
        mine = R.D(m, I)
        for K in set(mine) | set(ref[I]):
            if skip and skip(I, K):
                continue
            d = mine.get(K, R.zero) - ref[I].get(K, R.zero)
            if d.is_zero():
                neq += 1
            else:
                diff[(I, K)] = d
    if not diff:
        return neq, 0, True
    if not kernel:
        return neq, len(diff), False
    from sage.all import matrix, QQ, vector
    keys = {}

    def coords(dct):
        out = {}
        for IK, el in dct.items():
            for cc, v in L6.coords(el).items():
                kk = keys.setdefault((IK, cc), len(keys))
                out[kk] = out.get(kk, 0) + int(v)
        return out
    srcset = set(sources)
    dv = coords(diff)
    kvs = [coords({IK: el for IK, el in kv.items() if IK[0] in srcset}) for kv in kernel]
    A = matrix(QQ, len(keys), len(kvs), sparse=True)
    for i, kv in enumerate(kvs):
        for r_, v in kv.items():
            A[r_, i] = v
    b = vector(QQ, len(keys), sparse=True)
    for r_, v in dv.items():
        b[r_] = v
    try:
        A.solve_right(b)
        return neq, len(diff), True
    except ValueError:
        return neq, len(diff), False


def report_common(R, t0):
    nd = {k: v for k, v in R.nondiv.items() if v}
    print("   non-divisible by step: %s" % ({k: len(v) for k, v in nd.items()} or "none"), flush=True)
    for k, v in nd.items():
        for I, K in v[:8]:
            print("     step %d: %s -> %s" % (k, I, K), flush=True)
    print("   stats: %s" % dict(sorted(R.stats.items())), flush=True)
    for hl in R.handover_log[:12]:
        print("   (5) transported: step %d, I=%s, s=%d, tau=%s, K=%s" % hl, flush=True)
    for fl in R.filtered_log[:12]:
        print("   (5) removed by the filter s in K: I=%s, s=%d, tau=%s, K=%s" % fl, flush=True)
    return nd


def main(argv):
    opts = dict(a.split("=", 1) for a in argv if "=" in a)
    pos = [a for a in argv if "=" not in a]
    for kk, vv in opts.items():
        if kk in OPT:
            OPT[kk] = vv if kk in STR_OPTS else int(vv)
    t0 = time.time()
    if pos[0] == "cube":
        ct = [pos[1], int(pos[2])]; red = int(pos[3]); word = tuple(int(ch) for ch in pos[4])
        R = Rec(ct, red, word, shortcut=bool(OPT["shortcut"]))
        m = R.m
        tag = "%s%d red %d %s" % (ct[0], ct[1], red, pos[4])
        print("== F13_rec cube %s  OPT %s" % (tag, OPT), flush=True)
        for k in range(1, m + 1):
            for I in L6.subsets(m):
                if k in I:
                    R.D(k, I)
            print("   step %d: non-divisible components %d   [%.0fs]" % (k, len(R.nondiv[k]), time.time() - t0), flush=True)
        verts = list(L6.subsets(m))
        bad = check_d2(R, verts)
        print("   d^2 = 0 fails at %d of %d vertices  [%.0fs]" % (len(bad), len(verts), time.time() - t0), flush=True)
        nd = report_common(R, t0)
        res = []
        for key in ("cmp13", "ref08"):
            if key in opts:
                data, ref, kernel = load_json(R, opts[key])
                neq, ndf, ok = compare(R, ref, kernel if key == "ref08" else [], verts)
                print("   vs %s (%s): %d components equal, %d differ%s" % (os.path.basename(opts[key]), key, neq, ndf,
                      "" if not ndf else ("; difference in span(stored kernel, dim %s): %s" % (data.get("kernel_dim"), ok))),
                      flush=True)
                res.append("%s %s" % (key, "equal" if not ndf else ("mod kernel" if ok else "DIFFERENT")))
        verdict = "PASS" if not nd and not bad else "FAIL"
        print("RESULT %s %s: nondiv %s, d2-bad %d, %s  [%.0fs]" % (verdict, tag, {k: len(v) for k, v in nd.items()} or 0,
              len(bad), ", ".join(res) or "no reference", time.time() - t0), flush=True)
        return R
    if pos[0] == "piece":
        path = pos[1]
        data = json.load(open(path))
        ct, red, word = list(data["cartan_type"]), data["red"], tuple(data["word"])
        if "shortcut" not in opts:
            OPT["shortcut"] = 1
        R = Rec(ct, red, word, shortcut=bool(OPT["shortcut"]))
        m = R.m
        verts = [frozenset(v) for v in data["vertices"]]
        srcs = [I for I in verts if m in I]
        print("== F13_rec piece %s (%d vertices, %d sources)  OPT %s" % (os.path.basename(path), len(verts), len(srcs), OPT),
              flush=True)
        for I in sorted(srcs, key=lambda I: (-len(I), sorted(I))):
            R.D(m, I)
        print("   computed  [%.0fs]" % (time.time() - t0), flush=True)
        bad = check_d2(R, verts)
        print("   d^2 != 0 at %d of %d piece vertices  [%.0fs]" % (len(bad), len(verts), time.time() - t0), flush=True)
        nd = report_common(R, t0)
        data, ref, kernel = load_json(R, path)
        neq, ndf, ok = compare(R, ref, kernel, srcs, skip=lambda I, K: m in K)
        print("   vs stored N_T^mon, components out of the sources moving slot %d: %d equal, %d differ" % (m, neq, ndf),
              flush=True)
        verdict = "PASS" if not nd and not bad else "FAIL"
        print("RESULT %s %s: nondiv %s, d2-bad %d, stored: %s  [%.0fs]" % (verdict, os.path.basename(path),
              {k: len(v) for k, v in nd.items()} or 0, len(bad), "equal" if not ndf else "%d differ" % ndf,
              time.time() - t0), flush=True)
        return R


if __name__ == "__main__":
    main(sys.argv[1:])
