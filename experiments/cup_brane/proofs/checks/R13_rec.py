"""
R13 referee: an independent implementation of the recursion of 13_recursion.md, section 6 (with Defs. 2.1-2.6
and 2.5'), written from the TEXT of 13 only.  13_lib.py was not read before the first comparison (see the
report, section B, for every point where the text did not determine the implementation and what was chosen).

Algebra infrastructure only: 06_lib.Setup (states, crossings, dots, Phi, terms_of; refereed in R06), formula.py
(tree configurations `admissible`, `koszul`, `perm_sign`; the authoritative tree formula).

The recursion is run on the cube of the whole word w (slots > k are spectators at step k), exactly as 13 §6 says:
    d_0 = 0;  d_k(I) = d_{k-1}(I) if k not in I;  for k in I the components fixing k are those of d_{k-1}(I) and
    zeta_k(I) d_k(I->K) = s0 Phi_k(I) [K = I-k] + sum_{J ni k} d_{k-1}(I->J) h_k(J->K) - sum_{J not ni k} h_k(I->J) d_{k-1}(J->K)
with h_k = (off-diagonal part of the one-step map) = T(...) + sum_Q E_Q (+ rule-H copies).

    sage -python R13_rec.py TYPE RANK RED WORD [opt=val ...] [cmp=FILE.json] [author=1]

Options (all default on; off = negative control / reading variant):
    T=0          no transport part at all
    Tother=0     transport only of tree terms (no ingredient (5))
    Tdelta=0     plain sign in T (no delta)
    cyc=0        no cyclic elements
    copies=0     no rule-H copies
    (kiss drawings: the two crossings of the wrong-order word are deleted, the dots put at the deleted letters'
                 times -- the only mode implemented; the option `kissmode` is a placeholder)
    kissorder=min|insert  'min' (default): y IMMEDIATELY before x (R) / x before y (L), every other link in its
                 canonical relative order, fewest inverted pairs;  'insert': the naive reading (move one event)
    jplace=0     in-between nodes with the v1/v2 rule (no j-place)
    koszulH=gen|neg|one  the Koszul sign kappa_V of a non-involution term (text does not define it): 'gen' (default)
                 = formula.koszul generalised (images of all strands of V in place, the crossing strand removed);
                 'neg', 'one': controls
    Tnotin=1     the code's unstated filter of 13_lib.T_other_row: no (5)-transport from components V -> K with s in K
    Tfix=1       alternative filter: only hand-overs with tau(s) = s
"""
import sys, os, importlib, itertools, time, json
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", ".."))
L6 = importlib.import_module("06_lib")
from formula import Stack, perm_sign            # noqa: E402
from degree_model import edges as dyn_edges     # noqa: E402

OPT = dict(T=1, Tother=1, Tdelta=1, cyc=1, copies=1, kissmode="lit", jplace=1, koszulH="gen", kissorder="min", Tfix=0, Tnotin=0)


def interl(p, q):
    (a, b), (a2, b2) = sorted((p, q))
    return a < a2 < b < b2


class Rec:
    def __init__(self, ct, red, word):
        self.ct, self.red, self.word = ct, red, tuple(word)
        self.S = L6.Setup(ct, red, word)
        self.m = len(word)
        self.Edges = dyn_edges(ct)
        self.stack = Stack(ct, self.word)
        self._D, self._h, self._E, self._cyct = {}, {}, {}, {}
        self.nondiv = defaultdict(list)
        self.stats = Counter()
        self.handover_log = []
        self.zero = self.S.KLRW.zero()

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
        el, new = self.S.word_el(tuple(lab), tuple(letters))
        return el, new

    # ------------------------------------------------- generic transport-type drawing (11 Def. 4.5 shape)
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
        while True:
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

    # ------------------------------------------------- configurations
    def configs_prefix(self, k, V, s):
        """connected unblocked configurations (s; F) at V of the prefix w_{<k} (pairs among slots < k):
        list of (F, n_links); used for: cyclic components (13 Def. 2.5' (5))."""
        cs = self.col(s)
        P = [(a, b) for a in range(1, k) for b in range(a + 1, k)
             if self.col(a) == self.col(b) and a not in V and b in V and s not in (a, b)]
        out = []

        def ok_add(F, p):
            if p[0] < s < p[1] and self.col(p[0]) == cs:
                return False
            for q in F:
                if set(p) & set(q):
                    return False
                if interl(p, q) and self.col(p[0]) == self.col(q[0]):
                    return False
            return True

        def linked_mover(p):
            return p[0] < s < p[1] and self.adj(self.col(p[0]), cs)

        def linked(p, q):
            return interl(p, q) and self.adj(self.col(p[0]), self.col(q[0]))

        seen = set()

        def grow(F):
            key = tuple(sorted(F))
            if key in seen:
                return
            seen.add(key)
            nl = sum(1 for p in F if linked_mover(p)) + sum(1 for p, q in itertools.combinations(F, 2) if linked(p, q))
            out.append((key, nl))
            for p in P:
                if p in F or not ok_add(F, p):
                    continue
                if linked_mover(p) or any(linked(p, q) for q in F):
                    grow(F + [p])
        grow([])
        return out

    def cyc_targets(self, k, V, s):
        key = (k, V, s)
        if key not in self._cyct:
            tg = set()
            for F, nl in self.configs_prefix(k, V, s):
                if nl > len(F):
                    tg.add(frozenset((set(V) - {s} - {b for a, b in F}) | {a for a, b in F}))
            self._cyct[key] = tg
        return self._cyct[key]

    def pure_configs(self, k, I):
        """Def. 2.1: Q = {(j,k)} u F, j in Same\\I, unblocked, connected link graph."""
        I = frozenset(I)
        c = self.col(k)
        out = []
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

            def linked(p, q):
                return interl(p, q) and self.adj(self.col(p[0]), self.col(q[0]))

            def grow(Q):
                key = tuple(sorted(Q))
                if key in seen:
                    return
                seen.add(key)
                out.append((j, key))
                for p in P:
                    if p in Q or not ok_add(Q, p):
                        continue
                    if any(linked(p, q) for q in Q):
                        grow(Q + [p])
            grow([arc])
        return out

    # ------------------------------------------------- the cyclic element E_Q (Defs. 2.2-2.5, (3u))
    def links(self, Q):
        return [(p, q) for p, q in itertools.combinations(Q, 2)
                if interl(p, q) and self.adj(self.col(p[0]), self.col(q[0]))]

    def kappa(self, k, I, Q, tree_links, epsQ):
        """Def. 2.2 for a spanning tree (list of links) rooted at the arc."""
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
            x = p[1] if p[0] < q[0] else p[0]
            cq = self.col(q[0])
            coeff *= self.r(cq) * self.t(cq, self.col(x)) * (-1 if x in I else 1)
        return coeff

    def drawing_actions(self, I, Q, k, left_order, right_order):
        """time-ordered drawing (Def. 2.3): list of actions; places are slot numbers."""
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
        """Z_j at the source, W_j at the marker, dots ('dot', label), crossings."""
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
            elif act[0] == "touch":
                el, lab, run = flush(el, lab, run)
                lo, hi = act[1], act[2]
                pos = sorted([list(lab).index(lo), list(lab).index(hi)])
                if pos[1] - pos[0] != 1:
                    self.stats["kiss: strands not adjacent at the touching point"] += 1
        el, lab, run = flush(el, lab, run)
        return el, lab

    def minimal_order(self, can, first, second, L, e):
        """Def. 2.4 reading: an order of the events of one side in which `first` comes right before `second`,
        every link other than e keeps its canonical relative order, and the number of pairs whose order differs
        from the canonical one is minimal.  OPT kissorder='insert' instead moves `first` right before `second`."""
        if OPT.get("kissorder", "min") == "insert":
            o = [q for q in can if q != first]
            o.insert(o.index(second), first)
            return o
        pos = {q: i for i, q in enumerate(can)}
        best, bestd = [], None
        others = [l for l in L if set(l) != set(e)]
        for perm in itertools.permutations(can):
            i1, i2 = perm.index(first), perm.index(second)
            if i2 != i1 + 1:
                continue
            ip = {q: i for i, q in enumerate(perm)}
            if any((ip[p] < ip[q]) != (pos[p] < pos[q]) for p, q in others):
                continue
            dist = sum(1 for p, q in itertools.combinations(can, 2) if (ip[p] < ip[q]) != (pos[p] < pos[q]))
            if bestd is None or dist < bestd:
                best, bestd = [list(perm)], dist
            elif dist == bestd:
                best.append(list(perm))
        if not best:
            self.stats["kiss: no order keeps the other links"] += 1
            o = [q for q in can if q != first]
            o.insert(o.index(second), first)
            return o
        if len(best) > 1:
            self.stats["kiss: %d minimal orders (first taken)" % len(best)] += 1
        return best[0]

    def cyclic_element(self, k, I, j, Q):
        """returns dict (source, target) -> element, for Q with one cycle through the arc."""
        I = frozenset(I)
        c = self.col(k)
        arc = (j, k)
        L = self.links(Q)
        if len(L) != len(Q):
            self.stats["unsupported: b1 = %d" % (len(L) - len(Q) + 1)] += 1
            return None
        # the cycle: strip leaves
        deg = Counter()
        for p, q in L:
            deg[p] += 1; deg[q] += 1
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
            self.stats["unsupported: arc off the cycle (tadpole)"] += 1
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
                    # source / sink: kiss element
                    side = "R" if u2 == small else "L"
                    x, y = sorted(e, key=lambda q: q[1])     # b_x < b_y
                    if side == "R":
                        ro = self.minimal_order(right_can, y, x, L, e)
                        lo = left_can
                        sx, sy = x[1], y[1]
                    else:
                        lo = self.minimal_order(left_can, x, y, L, e)
                        ro = right_can
                        sx, sy = x[0], y[0]
                    # check "all other links keeping their order"
                    for l in L:
                        if set(l) == set(e):
                            continue
                        for orig, new in ((left_can, lo), (right_can, ro)):
                            if (orig.index(l[0]) < orig.index(l[1])) != (new.index(l[0]) < new.index(l[1])):
                                self.stats["kiss: another link changes its order"] += 1
                    acts, fin = self.drawing_actions(I, Q, k, lo, ro)
                    idx = [i for i, a in enumerate(acts) if a[0] == "psi" and {a[2], a[3]} == {sx, sy}]
                    assert len(idx) == 2, (Q, e, side, idx)
                    first_mover = acts[idx[0]][2]
                    second_mover = sy if first_mover == sx else sx
                    lu = u[1] if side == "R" else u[0]
                    new = []
                    for i, a in enumerate(acts):
                        if i == idx[0]:
                            new.append(("touch", sx, sy))
                            if lu == second_mover:
                                new.append(("dot", lu))
                        elif i == idx[1]:
                            new.append(("touch", sx, sy))
                            if lu == first_mover:
                                new.append(("dot", lu))
                        else:
                            new.append(a)
                    el, fl = self.eval_actions(I, k, j, new)
                    out[(I, J)] += ce * el
                    self.stats["kiss elements"] += 1
                else:
                    # in-between node
                    acts, fin = self.drawing_actions(I, Q, k, left_can, right_can)
                    a_, b_ = u
                    larger_end = u[1] > u2[1]
                    for strand, sd in ((a_, "L"), (b_, "R")):
                        new = []
                        evs = [i for i, a in enumerate(acts) if a[0] == "psi" and a[5] == (sd, u)]
                        st = [i for i, a in enumerate(acts) if a[0] == "start" and a[1] == sd and a[2] == u][0]
                        en = [i for i, a in enumerate(acts) if a[0] == "end" and a[1] == sd and a[2] == u][0]
                        if larger_end:
                            pos = st if sd == "L" else en + 1           # x_a before a's move, x_b after b's move
                        elif OPT["jplace"]:
                            if sd == "L":
                                cand = [i for i in evs if acts[i][4] > j]
                            else:
                                cand = [i for i in evs if acts[i][4] < j]
                            pos = cand[0] if cand else en
                        else:
                            pos = en + 1 if sd == "L" else st     # v1: x_a after, x_b before
                        new = acts[:pos] + [("dot", strand)] + acts[pos:]
                        el, fl = self.eval_actions(I, k, j, new)
                        out[(I, J)] += ce * el
                    self.stats["in-between elements"] += 1
        # common value at the arc
        ca = [cvals[(e, arc)] for e in cyc_links if arc in e]
        if ca[0] != ca[1]:
            self.stats["c(arc): the two links disagree"] += 1
        carc = ca[0]
        if OPT["copies"]:
            lower = [(q[1], q) for q in Q if q != arc and q[1] < j and self.col(q[0]) == c]
            used = {x for q in Q for x in q}
            lower += [(u, None) for u in self.same(k) if u < j and u not in I and u not in used]
            for bq, q in lower:
                tau = {x: x for x in range(1, self.m + 1)}
                tau[bq], tau[j] = j, bq
                pi1 = {x: tau[sigma[x]] for x in sigma}
                pi2 = {x: sigma[tau[x]] for x in sigma}
                I2 = frozenset((set(I) - {bq}) | {j})
                for src, pi in ((I, pi1), (I2, pi2)):
                    epsc = perm_sign([pi[x] for x in sorted(src)])
                    Jc, el = self.transport_drawing(k, src, pi)
                    out[(src, Jc)] += carc * self.r(c) * epsc * epsQ * el
                    self.stats["rule-H copies"] += 1
        return out

    def E_at(self, k, I):
        key = (k, I)
        if key not in self._E:
            tot = defaultdict(lambda: self.zero)
            for j, Q in self.pure_configs(k, I):
                L = self.links(Q)
                if len(L) < len(Q):
                    continue     # tree: covered by T
                self.stats["cyclic pure pair configurations"] += 1
                res = self.cyclic_element(k, I, j, Q)
                if res is None:
                    continue
                for key2, v in res.items():
                    tot[key2] += v
            self._E[key] = dict(tot)
        return self._E[key]

    # ------------------------------------------------- the transport T (Def. 2.5')
    def koszul_gen(self, V, sigma, s):
        img = [sigma[x - 1] for x in sorted(V)]
        pos = sorted(V).index(s)
        rest = img[:pos] + img[pos + 1:]
        return (-1) ** (len(img) - 1 - pos) * perm_sign(rest)

    def T_row(self, k, I):
        I = frozenset(I)
        c = self.col(k)
        row = defaultdict(lambda: self.zero)
        labI = self.lab(I)
        for s in self.same(k):
            if s in I:
                continue
            V = frozenset((I - {k}) | {s})
            labV = self.lab(V)
            Vp = frozenset(x for x in V if x < k)
            trees = None
            for K, el in self.D(k - 1, V).items():
                for sigma, w, coeff in L6.terms_of(self.S, V, K, el):
                    cross = [x for x in range(1, self.m + 1) if (x in V) != (sigma[x - 1] in K)]
                    if cross != [s]:
                        continue
                    inv = all(sigma[sigma[x - 1] - 1] == x for x in range(1, self.m + 1))
                    if inv:
                        F = tuple(sorted((min(x, sigma[x - 1]), max(x, sigma[x - 1]))
                                         for x in range(1, self.m + 1) if sigma[x - 1] > x))
                        if trees is None:
                            trees = set(tuple(sorted(f)) for f in self.stack_prefix(k).admissible(Vp, s))
                        if F not in trees:
                            self.stats["T: involution non-tree terms skipped"] += 1
                            continue
                        kap = self.stack.koszul(V, s, F)
                        self.stats["T: tree terms"] += 1
                    else:
                        if OPT.get("Tnotin", 0) and s in K:
                            self.stats["T: non-involution terms skipped (s in K)"] += 1
                            continue
                        if OPT.get("Tfix", 0) and sigma[s - 1] != s:
                            self.stats["T: non-involution terms skipped (mover not fixed)"] += 1
                            continue
                        if not OPT["Tother"] or K in self.cyc_targets(k, V, s):
                            self.stats["T: non-involution terms skipped"] += 1
                            continue
                        kap = self.koszul_gen(V, sigma, s)
                        if OPT["koszulH"] == "neg":
                            kap = -kap
                        elif OPT["koszulH"] == "one":
                            kap = 1
                        elif OPT["koszulH"] == "tgt":     # crossing strand located by its image
                            img = [sigma[x - 1] for x in sorted(V)]
                            pos = sorted(V).index(s)
                            kap = (-1) ** (len(img) - 1 - pos) * perm_sign(img[:pos] + img[pos + 1:]) * perm_sign([sigma[x - 1] for x in sorted(V)])
                        self.stats["T: non-involution terms transported"] += 1
                        self.handover_log.append((tuple(sorted(I)), s, tuple(sigma), tuple(sorted(K)), kap))
                    pi = {}
                    for x in range(1, self.m + 1):
                        y = s if x == k else (k if x == s else x)
                        pi[x] = sigma[y - 1]
                    nroot = sum(1 for b in V if b != s and sigma[b - 1] != b and sigma[b - 1] in K
                                and sigma[b - 1] < s < b and self.adj(self.col(b), self.col(s)))
                    delta = perm_sign([pi[x] for x in sorted(I)]) * kap * (-1) ** nroot
                    if not OPT["Tdelta"]:
                        delta = 1
                    # coefficient: dots by label from std V to std I
                    sub = {}
                    for p, lbl in enumerate(labV):
                        if lbl != "W":
                            sub[self.S.dotvar(labV, p + 1)] = self.var(labI, lbl)
                    a = self.S.D(coeff).subs(sub) if sub else coeff
                    J, dr = self.transport_drawing(k, I, pi)
                    row[J] += (delta * (-self.r(c)) * a) * dr
        return row

    def stack_prefix(self, k):
        if not hasattr(self, "_stp"):
            self._stp = {}
        if k not in self._stp:
            self._stp[k] = Stack(self.ct, self.word[:k - 1])
        return self._stp[k]

    def h(self, k, I):
        """off-diagonal part of the one-step map at I (k in I): dict J -> element."""
        I = frozenset(I)
        key = (k, I)
        if key in self._h:
            return self._h[key]
        row = defaultdict(lambda: self.zero)
        if OPT["T"]:
            for J, v in self.T_row(k, I).items():
                row[J] += v
        if OPT["cyc"]:
            # E_Q of the configurations at I, and copies landing at I from other sources I0 = I - j + b_q
            srcs = {I}
            Same = self.same(k)
            for j in Same:
                if j in I:
                    for bq in Same:
                        if bq < j:
                            I0 = frozenset((I - {j}) | {bq}) if bq not in I else None
                            if I0 is not None:
                                srcs.add(I0)
                            I0b = frozenset(I - {j})     # unaffected slot: source I0 = I - j (u not in I0)
                            if k in I0b:
                                srcs.add(I0b)
            for I0 in srcs:
                if k not in I0:
                    continue
                for (src, J), v in self.E_at(k, I0).items():
                    if src == I:
                        row[J] += v
        self._h[key] = {J: v for J, v in row.items() if not v.is_zero()}
        return self._h[key]

    # ------------------------------------------------- the recursion (Def. 2.6 / §6)
    def zeta_poly(self, k, I):
        lab = self.lab(I)
        z = self.S.D.one()
        for a in self.same(k):
            z *= self.var(lab, a) - self.var(lab, k)
        return z

    def D(self, k, I):
        I = frozenset(I)
        if k == 0:
            return {}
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
        self._D[key] = out
        return out


def check_d2(R, verts=None):
    m = R.m
    bad = []
    verts = verts if verts is not None else list(L6.subsets(m))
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
    out = defaultdict(lambda: defaultdict(lambda: R.zero))
    for src, tgt, sg, mono, cf in data["terms"]:
        I, K = frozenset(src), frozenset(tgt)
        e = R.S.D(int(cf))
        for nm, pw in mono.items():
            e *= R.S.D(nm) ** pw
        _, _, braid = braid_for(R.S.cube, I, K, tuple(sg))
        out[I][K] += R.S.KLRW.term(braid, e)
    return out


def main(argv):
    opts = dict(a.split("=", 1) for a in argv if "=" in a)
    pos = [a for a in argv if "=" not in a]
    for kk, vv in opts.items():
        if kk in OPT:
            OPT[kk] = vv if kk in ("kissmode", "koszulH", "kissorder") else int(vv)
    ct = [pos[0], int(pos[1])]
    red = int(pos[2])
    word = tuple(int(ch) for ch in pos[3])
    t0 = time.time()
    R = Rec(ct, red, word)
    m = R.m
    print("== R13_rec %s%d red %d word %s  OPT %s" % (ct[0], ct[1], red, pos[3], OPT), flush=True)
    for k in range(1, m + 1):
        for I in L6.subsets(m):
            if k in I:
                R.D(k, I)
        print("   step %d: non-divisible components %d   [%.0fs]" % (k, len(R.nondiv[k]), time.time() - t0), flush=True)
    bad = check_d2(R)
    print("   d^2 = 0 fails at %d of %d vertices" % (len(bad), 2 ** m), flush=True)
    print("   stats:", dict(R.stats), flush=True)
    for hl in R.handover_log[:20]:
        print("   transported non-involution term: I=%s s=%d sigma=%s K=%s kappa_V=%d" % hl, flush=True)
    nd = {k: v for k, v in R.nondiv.items() if v}
    print("   non-divisible:", {k: v[:6] for k, v in nd.items()}, flush=True)
    if "cmp" in opts:
        ref = load_json(R, opts["cmp"])
        ndiff, ncomp = 0, 0
        diffs = []
        for I in L6.subsets(m):
            mine = R.D(m, I)
            for K in set(mine) | set(ref[I]):
                ncomp += 1
                if not (mine.get(K, R.zero) - ref[I].get(K, R.zero)).is_zero():
                    ndiff += 1
                    diffs.append((sorted(I), sorted(K)))
        print("   vs %s: %d components, %d differ %s" % (os.path.basename(opts["cmp"]), ncomp, ndiff, diffs[:8]), flush=True)
    if opts.get("author") == "1":
        R13 = importlib.import_module("13_lib")
        A = R13.Rec(ct, red, word)
        ndA, nc, dl = 0, 0, []
        for I in L6.subsets(m):
            mine, theirs = R.D(m, I), A.D(m, I)
            for K in set(mine) | set(theirs):
                nc += 1
                if not (mine.get(K, R.zero) - theirs.get(K, R.zero)).is_zero():
                    ndA += 1; dl.append((sorted(I), sorted(K)))
        print("   vs 13_lib.Rec (author, v6 defaults): %d components, %d differ %s; author's non-divisible %s"
              % (nc, ndA, dl[:8], {k: len(v) for k, v in A.nondiv.items() if v}), flush=True)
    print("RESULT %s%d red %d %s: nondiv %s, d2-bad %d  [%.0fs]" % (ct[0], ct[1], red, pos[3],
          {k: len(v) for k, v in nd.items()} or 0, len(bad), time.time() - t0), flush=True)
    return R


if __name__ == "__main__":
    main(sys.argv[1:])
