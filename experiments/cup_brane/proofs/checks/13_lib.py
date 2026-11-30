"""
13 -- the recursion d_k = zeta_k^{-1}( Phi_k - [d_{k-1}, h_k] ) as a formula (proofs/13_recursion.md).

Everything lives in the klrw algebra of the FULL word w (06_lib.Setup).  At a step k the slots > k are
spectators (left of everything if not in I, right of everything if in I), and

    D(k, I)  = the components out of I of the differential of the interpolating cube C^(k) (06 Rem. 5.3)
               that move only slots <= k   (dict K -> element; the Koszul sign (-1)^{#spectators in I}
               is included, as in the tree formula);
    H(k, I)  = the one-step homotopy row at I (dict J -> element, the diagonal zeta_k(I) included):
               tree transport (11 Def. 4.5, 11_transport.transport_row) + cyclic elements (section 1 of 13).

Division at step k, I containing k (06 Prop. 5.2, with the sign of the spectators):

    zeta_k(I) F(I -> K) = s0(I,k) Phi_k(I)[K = I-k] + sum_{J in C_R} D(k-1, I->J) H(k, J->K) - sum_{J in C_L} H(k, I->J) D(k-1, J->K).

    import importlib; R13 = importlib.import_module("13_lib")
    R = R13.Rec(["A", 3], 1, (1,2,2,1,1,2,2,1))
    R.D(8, frozenset({4,6,7,8}))
"""
import os, sys, time, json, importlib, itertools
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", ".."))
L6 = importlib.import_module("06_lib")
TR = importlib.import_module("11_transport")
LOC = importlib.import_module("11_local")
from formula import perm_sign, Stack  # noqa: E402

# ---------------------------------------------------------------------------------------------
# options of the generator (negative controls and variants)
#   OPT["cyclic"]   : include cyclic elements at all
#   OPT["dots_at"]  : "s1" (dotted part read after LS_j W_j) or "src" (at the source of I)
#   OPT["inbetween"]: include the in-between dot differences (08 'mix' rule)
#   OPT["ruleH"]    : include the rule-H copies (two nodes of one colour, b_q < a_p)
#   OPT["flip"]     : set of pieces whose sign is flipped (negative controls): "dot", "inb", "H"
# ---------------------------------------------------------------------------------------------
OPT = {"cyclic": True, "dots_at": "kiss", "inbetween": True, "ruleH": True, "flip": set(),
       "max_b1": 1, "arc_term": "jm", "ruleHu": "arc", "ruleHu_sign": -1, "ruleH_mode": "uniform", "T_other": "handover", "inb_mode": "jplace", "ruleH_sign": "koszul", "T_sign": "delta"}


def _reordered(order, constraints):
    """linear order respecting constraints (a before b), greedy with `order` as tie-break (cycle3.reordered);
    None if the constraints admit no order.  This is the kiss order of 13 Def. 2.4 (as stated after R13 B3)."""
    rank = {ev: i for i, ev in enumerate(order)}
    remaining = set(order)
    out = []
    while remaining:
        free = [ev for ev in remaining if not any(b == ev and a in remaining for a, b in constraints)]
        if not free:
            return None
        ev = min(free, key=lambda e: rank[e])
        out.append(ev)
        remaining.discard(ev)
    return out


def interlaced(p, q):
    (a, b), (a2, b2) = sorted((p, q))
    return a < a2 < b < b2


class Gen:
    """the homotopy h_k: tree transport + cyclic elements of pure pair configurations."""

    def __init__(self, S, dprev=None, dtree=None):
        self.S = S
        self.dprev = dprev          # function (k, V) -> D(k, V): the prefix differential (for T_other)
        self.dtree = dtree          # function (k, V) -> tree terms of D(k, V)
        self.stats = defaultdict(int)
        self.T_log = []
        self._cfg = {}
        self._rows = {}
        self._extra = defaultdict(lambda: defaultdict(lambda: None))   # (k, I) -> J -> element (copies)
        self._done_src = set()

    # ---- configurations -------------------------------------------------------------------
    def configs(self, I, k):
        """connected unblocked pure pair configurations P containing an arc (j, k), j in Same - I,
        all other pairs (a<b<k, a not in I, b in I); first Betti number <= OPT['max_b1'].
        Returns list of (j, P tuple of pairs incl. the arc, links list of index pairs)."""
        key = (I, k, OPT["max_b1"])
        if key in self._cfg:
            return self._cfg[key]
        S = self.S
        c = S.col(k)
        out = []
        for j in range(1, k):
            if S.col(j) != c or j in I:
                continue
            arc = (j, k)
            avail = [(a, b) for a, b in L6.pairs_of(S) if b < k and a not in I and b in I and a != j]
            found = {(arc,): []}
            frontier = [(arc,)]
            while frontier:
                new = []
                for P in frontier:
                    used = {x for p in P for x in p}
                    for p in avail:
                        if p in P or p[0] in used or p[1] in used:
                            continue
                        Q = tuple([arc] + sorted(P[1:] + (p,)))
                        if Q in found:
                            continue
                        links = []
                        ok = True
                        for (u, v) in itertools.combinations(range(len(Q)), 2):
                            if interlaced(Q[u], Q[v]):
                                cu, cv = S.col(Q[u][0]), S.col(Q[v][0])
                                if cu == cv:
                                    ok = False
                                    break
                                if L6.adjacent(S, cu, cv):
                                    links.append((u, v))
                        if not ok:
                            continue
                        # connected?
                        adj = defaultdict(set)
                        for u, v in links:
                            adj[u].add(v); adj[v].add(u)
                        seen = {0}; todo = [0]
                        while todo:
                            for y in adj[todo.pop()]:
                                if y not in seen:
                                    seen.add(y); todo.append(y)
                        if len(seen) != len(Q):
                            # may become connected later?  only grow connected ones (leaf growth)
                            continue
                        b1 = len(links) - (len(Q) - 1)
                        if b1 > OPT["max_b1"]:
                            continue
                        found[Q] = links
                        new.append(Q)
                frontier = new
            for Q, links in found.items():
                out.append((j, Q, links))
        self._cfg[key] = out
        return out

    # ---- signs and monomials ------------------------------------------------------------------
    def kappa(self, I, k, Q, tree_links):
        """coefficient of the tree T (index pairs) of the pure pair configuration Q rooted at the arc Q[0]:
        eps * (-r_c) * prod_{q != arc} r_q t_{c(q), c(x_q)} (-1)^[x_q in I]   (11 Def. 4.5, step 4)."""
        S = self.S
        img = {}
        for a, b in Q:
            img[b] = a
        eps = perm_sign([img.get(x, x) for x in sorted(I)])
        coeff = S.D(eps) * (-S.r(S.col(k)))
        adj = defaultdict(list)
        for u, v in tree_links:
            adj[u].append(v); adj[v].append(u)
        seen = {0}; todo = [0]
        while todo:
            p = todo.pop()
            for q in adj[p]:
                if q in seen:
                    continue
                seen.add(q); todo.append(q)
                P_, Q_ = Q[p], Q[q]
                conn = P_[1] if P_[0] < Q_[0] else P_[0]
                assert Q_[0] < conn < Q_[1]
                coeff *= S.r(S.col(Q_[0])) * S.t(S.col(Q_[0]), S.col(conn))
                if conn in I:
                    coeff = -coeff
        assert len(seen) == len(Q)
        return coeff

    @staticmethod
    def cycle_of(Q, links):
        """the links on the cycle (b1 = 1) and the cycle nodes."""
        alive = set(range(len(links)))
        while True:
            deg = defaultdict(int)
            for i in alive:
                deg[links[i][0]] += 1; deg[links[i][1]] += 1
            drop = [i for i in alive if deg[links[i][0]] == 1 or deg[links[i][1]] == 1]
            if not drop:
                break
            alive -= set(drop)
        nodes = {x for i in alive for x in links[i]}
        return sorted(alive), nodes

    # ---- diagrams ------------------------------------------------------------------------------
    def head(self, I, k, jp):
        """Z_j * LS_j * W_j of 11 Def. 4.5 for the arc (jp, k); returns (element, labelled state after LS)."""
        S = self.S
        c = S.col(k)
        lab = S.labels(I)
        same = [a for a in range(1, k) if S.col(a) == c]
        p = lab.index(jp) + 1
        n = sum(1 for y in range(jp + 1, k) if y not in I)
        LS, lab1 = S.word_el(lab, tuple(range(p - 1, p - 1 - n, -1)))
        Lam = [y for y in same if y not in I and jp < y < k]
        Zj = S.eI(I)
        for s in same:
            if s != jp and s not in Lam:
                Zj = Zj * (S.dot_of(lab, s) - S.dot_of(lab, k))
        Wj = S.e(lab1)
        for y in Lam:
            Wj = Wj * (S.dot_of(lab1, y) - S.dot_of(lab1, k))
        return Zj * LS * Wj, lab1

    def transport_diagram(self, I, k, sigma, J, poly_at=None):
        """Z LS W [poly] beta_sigma, beta = leftmost bubble sort from s_1 to sigma^{-1} std J;
        the arc is jp = sigma^{-1}(k).  poly_at: function lab1 -> element at lab1 (dots), or None."""
        S = self.S
        jp = [s for s in range(1, S.m + 1) if sigma[s - 1] == k][0]
        hd, lab1 = self.head(I, k, jp)
        tgt = L6.relabelled_state(S, J, tuple(sigma))
        beta, lab2 = S.word_el(lab1, L6.reduced_word(lab1, tgt))
        assert lab2 == tgt
        mid = poly_at(lab1) if poly_at is not None else S.e(lab1)
        return hd * mid * beta

    def drawing(self, lab1, Q, I, k):
        """canonical time-ordered drawing of the pure pair configuration Q after LS (the arc's left event):
        left events (a -> b) by decreasing b (arc excluded, done), right events (b -> a) by increasing b.
        Returns (word, spans {('L'|'R', pair): (start, end)}, crossings list of (label_moving, label_passed))."""
        state = list(lab1)
        place = {x: x for x in state if x != "W"}
        arc = Q[0]
        place[arc[0]] = arc[1]
        word, spans, cross = [], {}, []

        passed = []           # place of the passed strand at every letter

        def swap(pos):        # 0-based pos, pos+1
            word.append(pos + 1)
            cross.append((state[pos + 1], state[pos]))
            passed.append(place[state[pos]] if state[pos] != "W" else None)
            state[pos], state[pos + 1] = state[pos + 1], state[pos]

        lefts = sorted([p for p in Q[1:]], key=lambda p: -p[1])
        rights = sorted(Q, key=lambda p: p[1])
        for p in lefts:
            a, b = p
            st = len(word)
            pos = state.index(a)
            while pos - 1 >= 0 and state[pos - 1] != "W" and place[state[pos - 1]] < b:
                swap(pos - 1); pos -= 1
            place[a] = b
            spans["L", p] = (st, len(word))
        w = state.index("W")
        for p in rights:
            a, b = p
            st = len(word)
            pos = state.index(b)
            while pos - 1 > state.index("W") and place[state[pos - 1]] > a:
                swap(pos - 1); pos -= 1
            place[b] = a
            spans["R", p] = (st, len(word))
        self._passed = passed
        return tuple(word), spans, state

    def simulate(self, I, Q, left_order, right_order):
        """time-ordered drawing of the pure pair configuration Q at I from std I (the arc Q[0] included):
        all left events (strand a: place a -> place b) in left_order, then all right events
        (strand b: place b -> place a) in right_order.  Returns (word, spans, crossings, end state)."""
        state = list(self.S.labels(I))
        place = {x: x for x in state if x != "W"}
        word, spans, cross = [], {}, []

        def swap(pos):
            word.append(pos + 1)
            cross.append(frozenset((state[pos + 1], state[pos])))
            state[pos], state[pos + 1] = state[pos + 1], state[pos]

        for p in left_order:
            a, b = p
            st = len(word)
            pos = state.index(a)
            while pos - 1 >= 0 and place[state[pos - 1]] < b:
                swap(pos - 1); pos -= 1
            place[a] = b
            spans["L", p] = (st, len(word))
        for p in right_order:
            a, b = p
            st = len(word)
            pos = state.index(b)
            while state[pos - 1] != "W" and place[state[pos - 1]] > a:
                swap(pos - 1); pos -= 1
            place[b] = a
            spans["R", p] = (st, len(word))
        return list(word), spans, cross, tuple(state)

    def el_dots(self, lab, word, dots):
        """the word from lab with dots inserted: dots = list of (index, label or None, factor-function);
        a factor-function f(lab_at_that_time) -> element at that state (e.g. W_j), or a label for a single dot."""
        S = self.S
        dots = sorted(dots, key=lambda d: d[0])
        el = S.e(lab)
        cur = lab
        pos = 0
        for idx, f in dots:
            g, cur = S.word_el(cur, word[pos:idx])
            el = el * g
            el = el * (S.dot_of(cur, f) if not callable(f) else f(cur))
            pos = idx
        g, cur = S.word_el(cur, word[pos:])
        return el * g

    def kiss(self, I, k, Q, links, li, side):
        """08/NOTES §6 'kiss' drawing of the link links[li] = (x, y) (b_x < b_y) as a bigon on `side`.
        Returns (D_x, D_y): the drawing elements (from std I, Z_j and W_j included) with the dot of x resp. y
        at its touching point; None if not realisable."""
        S = self.S
        rel = []
        for (u, v) in links:
            rel.append((u, v) if Q[u][1] < Q[v][1] else (v, u))
        x, y = rel[li]
        other = [r for i, r in enumerate(rel) if i != li]
        ro = sorted(range(len(Q)), key=lambda v: Q[v][1])
        lo = list(reversed(ro))
        ro_ = _reordered(ro, other + [(y, x)]) if side == "R" else ro
        lo_ = _reordered(lo, [(b, a) for a, b in other] + [(x, y)]) if side == "L" else lo
        if ro_ is None or lo_ is None:
            return None
        if side == "R":
            sx, sy = Q[x][1], Q[y][1]
            first, second = sy, sx
        else:
            sx, sy = Q[x][0], Q[y][0]
            first, second = sx, sy
        word, spans, cross, end = self.simulate(I, Q, [Q[v] for v in lo_], [Q[v] for v in ro_])
        hits = [i for i, cc in enumerate(cross) if cc == frozenset((sx, sy))]
        if len(hits) != 2:
            return None
        t1, t2 = hits
        red = word[:t1] + word[t1 + 1:t2] + word[t2 + 1:]
        return self._kiss_els(I, k, Q, red, spans, t1, t2, first, second, sx)

    def _kiss_els(self, I, k, Q, red, spans, t1, t2, first, second, sx):
        S = self.S
        j = Q[0][0]
        lab = S.labels(I)
        c = S.col(k)
        same = [a for a in range(1, k) if S.col(a) == c]
        Lam = [y for y in same if y not in I and j < y < k]
        Z = S.eI(I)
        for s in same:
            if s != j and s not in Lam:
                Z = Z * (S.dot_of(lab, s) - S.dot_of(lab, k))
        # W_j right after the arc's left event (index in the reduced word)
        eL = spans["L", Q[0]][1]
        eL -= sum(1 for t in (t1, t2) if t < eL)

        def Wf(cur):
            el = S.e(cur)
            for yy in Lam:
                el = el * (S.dot_of(cur, yy) - S.dot_of(cur, k))
            return el
        d_second = Z * self.el_dots(lab, red, [(eL, Wf), (t1, second)])
        d_first = Z * self.el_dots(lab, red, [(eL, Wf), (t2 - 1, first)])
        return (d_first, d_second) if first == sx else (d_second, d_first)

    def el_with_dot(self, lab, word, idx, label):
        """the word from lab with a dot on the strand `label` inserted after the first idx letters."""
        S = self.S
        pre, mid = S.word_el(lab, word[:idx])
        suf, end = S.word_el(mid, word[idx:])
        return pre * S.dot_of(mid, label) * suf

    # ---- the cyclic element ---------------------------------------------------------------------
    def cyclic_element(self, I, k, j, Q, links):
        """dict (source, target) -> element for the cyclic pure pair configuration Q (arc (j,k) = Q[0]).
        Supported: one cycle through the arc (tails allowed).  Returns None if unsupported."""
        S = self.S
        c = S.col(k)
        cyc, cnodes = self.cycle_of(Q, links)
        if 0 not in cnodes:
            self.stats["unsupported: arc off the cycle"] += 1
            return None
        sigma = list(range(1, S.m + 1))
        for a, b in Q:
            sigma[a - 1], sigma[b - 1] = b, a
        J = frozenset(sigma[x - 1] for x in I)
        # c_e(v) for the cycle links
        ce = {}
        for i in cyc:
            tree = [links[t] for t in range(len(links)) if t != i]
            kap = self.kappa(I, k, Q, tree)
            u, v = links[i]
            ce[i, u] = kap * S.t(S.col(Q[u][0]), S.col(Q[v][0]))
            ce[i, v] = kap * S.t(S.col(Q[v][0]), S.col(Q[u][0]))
        # statuses
        nb = defaultdict(list)
        for i in cyc:
            u, v = links[i]
            nb[u].append((v, i)); nb[v].append((u, i))
        status, cnode = {}, {}
        for v in cnodes:
            (u1, i1), (u2, i2) = nb[v]
            bv, b1, b2 = Q[v][1], Q[u1][1], Q[u2][1]
            if bv < b1 and bv < b2:
                status[v] = "source"
            elif bv > b1 and bv > b2:
                status[v] = "sink"
            else:
                status[v] = "between"
            if status[v] != "between":
                if ce[i1, v] != ce[i2, v]:
                    self.stats["WARNING source/sink c_e differ"] += 1
                cnode[v] = ce[i1, v]
            else:
                if ce[i1, v] != -ce[i2, v]:
                    self.stats["WARNING in-between c_e not opposite"] += 1
                # e_x: the link to the neighbour with the larger b
                cnode[v] = ce[i1, v] if b1 > bv else ce[i2, v]
        out = defaultdict(lambda: S.KLRW.zero())
        hd, lab1 = self.head(I, k, j)
        tgt = L6.relabelled_state(S, J, tuple(sigma))
        word, spans, endstate = self.drawing(lab1, Q, I, k)
        assert tuple(endstate) == tgt, (endstate, tgt)
        lab0 = S.labels(I)
        # (1) dotted part
        sgn_dot = -1 if "dot" in OPT["flip"] else 1
        if OPT["dots_at"] == "kiss":
            for i in cyc:
                u, v = links[i]
                x, y = (u, v) if Q[u][1] < Q[v][1] else (v, u)
                both = {}
                for which, node in ((0, x), (1, y)):
                    if status[node] == "between":
                        continue
                    o1 = y if node == x else x
                    (o2,) = [w for w, ii in nb[node] if ii != i]
                    side = "R" if Q[o1][1] < Q[o2][1] else "L"
                    if side not in both:
                        both[side] = self.kiss(I, k, Q, links, links.index((u, v)), side)
                        if both[side] is None:
                            self.stats["unsupported: kiss not realisable"] += 1
                            return None
                    out[I, J] += sgn_dot * ce[i, node] * both[side][which]
        else:
            for v in cnodes:
                if status[v] == "between":
                    continue
                a, b = Q[v]
                for s in (a, b):
                    if OPT["dots_at"] == "s1":
                        el = hd * self.el_with_dot(lab1, word, 0, s)
                    else:
                        el = S.dot_of(lab0, s) * hd * S.word_el(lab1, word)[0]
                    out[I, J] += sgn_dot * cnode[v] * el
        # (2) in-between nodes: c_{e_x}(n) [ (x_a@after_L - x_a@before_L) + (x_b@before_R - x_b@after_R) ]
        if OPT["inbetween"]:
            sgn = -1 if "inb" in OPT["flip"] else 1
            for v in cnodes:
                if status[v] != "between":
                    continue
                a, b = Q[v]
                sL, eL = spans["L", Q[v]]
                sR, eR = spans["R", Q[v]]
                if OPT["inb_mode"] == "jplace":
                    # the dot of the link to the larger neighbour sits where the strand passes the place j
                    # of the arc: L strand (places increase): before the first passed place > j;
                    # R strand (places decrease): before the first passed place < j
                    pl = self._passed
                    eL = next((t for t in range(sL, eL) if pl[t] > j), eL)
                    sR = next((t for t in range(sR, eR) if pl[t] < j), eR)
                el = (self.el_with_dot(lab1, word, eL, a) - self.el_with_dot(lab1, word, sL, a)
                      + self.el_with_dot(lab1, word, sR, b) - self.el_with_dot(lab1, word, eR, b))
                out[I, J] += sgn * cnode[v] * hd * el
        # (3u) unified rule H: p = the arc (j,k); lower objects of colour c below j: pairs q of Q with b_q < j
        #      and unaffected left slots u < j (b_q := u); tau = (b_q j); coefficient
        #      c(arc) r_c (-1)^{#{y in J : b_q < y < j}}; target copy tau o sigma at I, source copy sigma o tau
        #      at I - {b_q} + {j}.
        if OPT["ruleH_mode"] == "uniform":
            sgn = -1 if "H" in OPT["flip"] else 1
            used = {x for p in Q for x in p}
            lows = [(Q[qv][1], "pair") for qv in range(1, len(Q)) if S.col(Q[qv][0]) == c and Q[qv][1] < j]
            lows += [(u, "free") for u in range(1, j) if S.col(u) == c and u not in I and u not in used]
            for bq, kind in lows:
                if kind == "pair" and not OPT["ruleH"]:
                    continue
                if kind == "free" and OPT["ruleHu"] == "off":
                    continue
                tau = {bq: j, j: bq}
                s_t = [tau.get(x, x) for x in sigma]
                Jt = frozenset(tau.get(x, x) for x in J)
                s_s = [sigma[tau.get(x, x) - 1] for x in range(1, S.m + 1)]
                Is = frozenset((I - {bq}) | {j})
                Js = frozenset(s_s[x - 1] for x in Is)
                eps0 = perm_sign([sigma[x - 1] for x in sorted(I)])
                if OPT["ruleH_sign"] == "nJ":
                    nJ = sum(1 for y in J if bq < y < j)
                    ct_ = cs_ = (-1) ** nJ
                else:      # "koszul": each copy with its own Koszul sign relative to that of sigma_Q
                    ct_ = perm_sign([s_t[x - 1] for x in sorted(I)]) * eps0
                    cs_ = perm_sign([s_s[x - 1] for x in sorted(Is)]) * eps0
                coef = cnode[0] * S.r(c)
                out[I, Jt] += sgn * ct_ * coef * self.transport_diagram(I, k, s_t, Jt)
                out[Is, Js] += sgn * cs_ * coef * self.transport_diagram(Is, k, s_s, Js)
                self.stats["ruleH copies (%s)" % kind] += 2
            self.stats["cyclic elements"] += 1
            return out
        # (3) rule-H copies: nodes q (source/sink), p of one colour, b_q < a_p
        if OPT["ruleH"]:
            sgn = -1 if "H" in OPT["flip"] else 1
            for qv in cnodes:
                if status[qv] == "between":
                    continue
                for pv in range(len(Q)):
                    if pv == qv or S.col(Q[pv][0]) != S.col(Q[qv][0]) or not Q[qv][1] < Q[pv][0]:
                        continue
                    bq, ap = Q[qv][1], Q[pv][0]
                    coef = -cnode[qv] * S.r(S.col(Q[qv][0]))
                    tau = {bq: ap, ap: bq}
                    # target copy (bq ap) o sigma at I
                    s_t = [tau.get(x, x) for x in sigma]
                    Jt = frozenset(tau.get(x, x) for x in J)
                    out[I, Jt] += sgn * coef * self.transport_diagram(I, k, s_t, Jt)
                    # source copy sigma o (bq ap) at (bq ap) I
                    s_s = [sigma[tau.get(x, x) - 1] for x in range(1, S.m + 1)]
                    Is = frozenset(tau.get(x, x) for x in I)
                    out[Is, J] += sgn * coef * self.transport_diagram(Is, k, s_s, J)
                    self.stats["ruleH copies"] += 2
        # (4) rule-H copies with an unaffected left slot u of the colour of p, u < a_p (u plays a
        #     degenerate lower node: tau = (u a_p); target copy tau o sigma at I, source copy sigma o tau
        #     at I + {a_p});  coefficient OPT['ruleHu_sign'] * c(p) * r.
        if OPT["ruleHu"] != "off":
            sgn = -1 if "Hu" in OPT["flip"] else 1
            used = {x for p in Q for x in p}
            for pv in cnodes:
                if status[pv] == "between" or (OPT["ruleHu"] == "arc" and pv != 0):
                    continue
                ap = Q[pv][0]
                cp = S.col(ap)
                for u in range(1, ap):
                    if S.col(u) != cp or u in I or u in used:
                        continue
                    coef = OPT["ruleHu_sign"] * cnode[pv] * S.r(cp)
                    tau = {u: ap, ap: u}
                    s_t = [tau.get(x, x) for x in sigma]
                    Jt = frozenset(tau.get(x, x) for x in J)
                    out[I, Jt] += sgn * coef * self.transport_diagram(I, k, s_t, Jt)
                    s_s = [sigma[tau.get(x, x) - 1] for x in range(1, S.m + 1)]
                    Is = frozenset(I | {ap})
                    Js = frozenset(s_s[x - 1] for x in Is)
                    out[Is, Js] += sgn * coef * self.transport_diagram(Is, k, s_s, Js)
                    self.stats["ruleHu copies"] += 2
        self.stats["cyclic elements"] += 1
        return out

    # ---- rows ------------------------------------------------------------------------------------
    def _collect(self, I, k):
        """cyclic elements of the configurations at I (the source), distributed to their sources."""
        if (I, k) in self._done_src:
            return
        self._done_src.add((I, k))
        if not OPT["cyclic"]:
            return
        for j, Q, links in self.configs(I, k):
            if len(links) == len(Q) - 1:
                continue
            E = self.cyclic_element(I, k, j, Q, links)
            if E is None:
                continue
            for (src, tgt), el in E.items():
                cur = self._extra[k, src][tgt]
                self._extra[k, src][tgt] = el if cur is None else cur + el

    def T_term(self, V, K, sigma, coeff, k):
        """11's term-by-term transport of the klrw term coeff * beta_sigma : V -> K of the prefix differential
        (W-crossing strand s of colour c(k)) to I = V - s + k:  (-r_c) * [coeff, dots by label (s's dots on s)]
        * Z_s LS_s W_s beta,  bijection sigma o (s k).  Returns (I, J, element) or None."""
        S = self.S
        c = S.col(k)
        movers = [x for x in V if sigma[x - 1] not in K]
        if len(movers) != 1:
            return None
        sv = movers[0]
        if S.col(sv) != c:
            return None
        I = frozenset((V - {sv}) | {k})
        sh = list(sigma)
        sh[k - 1] = sigma[sv - 1]
        sh[sv - 1] = k
        J = frozenset(sh[x - 1] for x in I)
        labV, labI = S.labels(V), S.labels(I)
        names = list(S.D.variable_names())
        poly = S.D.zero()
        for ex, cf in coeff.dict().items():
            mon = S.D(cf)
            for i, pw in enumerate(ex):
                if not pw:
                    continue
                nm = names[i]
                if nm.startswith("x_"):
                    cc, kk = int(nm.split("_")[1]), int(nm.split("_")[2])
                    strands = [x for x in labV if x != "W" and S.col(x) == cc]
                    mon *= S.dotvar(labI, list(labI).index(strands[kk - 1]) + 1) ** pw
                else:
                    mon *= S.D(nm) ** pw
            poly += mon
        el = (-S.r(c)) * poly * self.transport_diagram(I, k, sh, J)
        if OPT.get("T_sign", "plain") == "delta":
            el = self.T_delta(V, K, sigma, sv, I, sh) * el
        return I, J, el

    def T_delta(self, V, K, sigma, sv, I, sh):
        """delta = eps(I, sigma o (s k)) * koszul(V, sigma) * (-1)^{n_root}, n_root = number of right
        exchanges (sigma(b), b), b in V, linked to the mover s (a < s < b, adjacent colours)."""
        S = self.S
        eps = perm_sign([sh[x - 1] for x in sorted(I)])
        img = [sigma[x - 1] for x in sorted(V)]
        kk = sorted(V).index(sv)
        kos = (-1) ** (len(img) - 1 - kk) * perm_sign(img[:kk] + img[kk + 1:])
        nroot = sum(1 for b in V if b != sv and sigma[b - 1] != b and sigma[b - 1] < sv < b
                    and L6.adjacent(S, S.col(b), S.col(sv)))
        return eps * kos * (-1) ** nroot

    def T_other_row(self, I, k):
        """T applied to the non-tree terms of D(k-1, V), V = I - k + s (s in Same - I), whose W-crossing strand is s,
        in the components V -> K with s not in K, outside the components of the cyclic configurations (b1 = 1,
        OPT['max_b1']) of the prefix with mover s; with T_other='handover' only non-involution terms
        (13 Def. 2.5'' (ii))."""
        S = self.S
        out = defaultdict(lambda: S.KLRW.zero())
        c = S.col(k)
        for sv in range(1, k):
            if S.col(sv) != c or sv in I:
                continue
            V = frozenset((I - {k}) | {sv})
            cyc_comps = set()
            for j, Q, links in self.configs(I, k):
                if j == sv and len(links) > len(Q) - 1:
                    sig = list(range(1, S.m + 1))
                    for a, b in Q[1:]:
                        sig[a - 1], sig[b - 1] = b, a
                    cyc_comps.add(frozenset(sig[x - 1] for x in V if x != sv))
            tree = self.dtree(k - 1, V)
            for K, el in self.dprev(k - 1, V).items():
                # `k in K` cannot happen (k is a spectator outside V).  `sv in K` is the filter of 13 Def. 2.5''
                # (ii)(a) (stated in the text only after R13 B1): transport only from components V -> K that remove
                # the slot s; without it 11221122, 13221322, 22112211, 112211212, 132213221 fail (13 §3.7).
                if k in K or sv in K:
                    continue
                if K in cyc_comps:
                    continue
                extra = el - tree.get(K, S.KLRW.zero())
                if extra.is_zero():
                    continue
                for sigma, w, coeff in L6.terms_of(S, V, K, extra):
                    if [x for x in V if sigma[x - 1] not in K] != [sv]:
                        continue
                    if OPT["T_other"] == "handover" and all(sigma[sigma[x - 1] - 1] == x for x in range(1, S.m + 1)):
                        continue      # involution-shaped (configuration / pure pair cycle) terms are not transported
                    if OPT["T_other"] == "moverfixed" and all(sigma[sigma[x - 1] - 1] == x for x in range(1, S.m + 1)) \
                            and sigma[sv - 1] != sv:
                        continue      # involution-shaped terms whose crossing strand changes slot (pure pair cycles)
                    res = self.T_term(V, K, sigma, coeff, k)
                    if res is None:
                        continue
                    I2, J, e2 = res
                    assert I2 == I
                    out[J] += e2
                    self.stats["T_other terms"] += 1
                    self.T_log.append((k, V, K, tuple(sigma), str(coeff.factor()), I, J))
        return out

    def row(self, I, k):
        key = (I, k)
        if key in self._rows:
            return self._rows[key]
        S = self.S
        out = defaultdict(lambda: S.KLRW.zero())
        for J, el in TR.transport_row(S, I, k).items():
            out[J] += el
        if k in I and OPT["T_other"] != "off" and self.dprev is not None:
            for J, el in self.T_other_row(I, k).items():
                out[J] += el
        if k in I and OPT["cyclic"]:
            self._collect(I, k)
            c = S.col(k)
            # sources whose rule-H source copies land at I: I = (bq ap) I0 with ap in I, bq not in I, bq < ap
            if OPT["ruleH"] or OPT["ruleH_mode"] == "uniform":
                for ap in [x for x in I if x < k]:
                    for bq in range(1, ap):
                        if bq in I or S.col(bq) != S.col(ap):
                            continue
                        I0 = frozenset((I - {ap}) | {bq})
                        if k in I0:
                            self._collect(I0, k)
            if OPT["ruleHu"] != "off":
                for ap in [x for x in I if x < k]:
                    self._collect(frozenset(I - {ap}), k)
            for J, el in self._extra[k, I].items():
                if el is not None:
                    out[J] += el
        res = {J: el for J, el in out.items() if not el.is_zero()}
        self._rows[key] = res
        return res


class Rec:
    """the recursion on the cube of `word` (or on the part of it that is asked for)."""

    def __init__(self, ct, red, word, tree_steps=True, verbose=False):
        self.S = L6.Setup(ct, red, tuple(word))
        self.m = self.S.m
        self.gen = Gen(self.S, dprev=lambda k, V: self.D(k, V), dtree=lambda k, V: self.tree_D(k, V))
        self.tree_steps = tree_steps
        self.cyclic_prefix = []
        self._D = {}
        self.nondiv = defaultdict(list)       # k -> [(I, K)]
        self.verbose = verbose
        self._cyc = {}

    def is_cyclic(self, k):
        """is w_{<=k} cyclic?"""
        if k not in self._cyc:
            from cyclefree import find_cycle
            st = Stack(self.S.ct, self.S.word[:k])
            self._cyc[k] = find_cycle(st, max_pairs=4) is not None
        return self._cyc[k]

    def tree_D(self, k, I):
        S = self.S
        out = defaultdict(lambda: S.KLRW.zero())
        for term in S.stack.terms_from(I):
            J, sigma, mono, sign = term
            if any(sigma[s - 1] != s for s in range(k + 1, S.m + 1)):
                continue
            (j,) = [s for s in I if s not in J and sigma[s - 1] == s]
            if j > k:
                continue
            out[J] += L6.tree_element(S.cube, S.stack, I, term, S._mono)
        return {J: el for J, el in out.items() if not el.is_zero()}

    def H(self, k, I):
        return self.gen.row(I, k)

    def D(self, k, I):
        I = frozenset(I)
        key = (k, I)
        if key in self._D:
            return self._D[key]
        if k == 0:
            self._D[key] = {}
            return {}
        if self.tree_steps and not self.is_cyclic(k):
            res = self.tree_D(k, I)
            self._D[key] = res
            return res
        if k not in I:
            res = self.D(k - 1, I)
            self._D[key] = res
            return res
        res = dict(self.D(k - 1, I))
        F = self.division(k, I)
        for K, el in F.items():
            res[K] = el
        res = {K: el for K, el in res.items() if not el.is_zero()}
        self._D[key] = res
        return res

    def residual(self, k, I):
        """R(I -> K) for K not containing k (before division)."""
        S = self.S
        R = defaultdict(lambda: S.KLRW.zero())
        R[I - {k}] += S.sign0(I, k) * S.Phi(I, k)
        for J, a in self.D(k - 1, I).items():
            assert k in J
            for K, g in self.H(k, J).items():
                if k not in K:
                    R[K] += a * g
        for J, g in self.H(k, I).items():
            if J == I:
                continue
            for K, b in self.D(k - 1, J).items():
                R[K] -= g * b
        return R

    def division(self, k, I):
        S = self.S
        z = LOC.poly_of_diag(S, self.H(k, I)[I])
        R = self.residual(k, I)
        out = {}
        for K, el in R.items():
            if el.is_zero():
                continue
            q = LOC.divide_el(S, el, z)
            if q is None:
                self.nondiv[k].append((I, K))
                if self.verbose:
                    print("   NOT DIVISIBLE step {}: {} -> {}".format(k, L6.fmt_set(I), L6.fmt_set(K)), flush=True)
                continue
            out[K] = q
        return out

    def dsquare(self, k, verts):
        """vertices I in verts with (D(k)^2)_I != 0 (k = m: the differential of w)."""
        S = self.S
        bad = []
        for I in verts:
            acc = defaultdict(lambda: S.KLRW.zero())
            for J, a in self.D(k, I).items():
                for K, b in self.D(k, J).items():
                    acc[K] += a * b
            nz = [K for K, v in acc.items() if not v.is_zero()]
            if nz:
                bad.append((I, nz))
        return bad


# ---- reading 08's stored differentials ---------------------------------------------------------
def load_stored(S, path):
    data = json.load(open(path))
    assert tuple(data["word"]) == S.word, (data["word"], S.word)
    piece = defaultdict(lambda: defaultdict(lambda: S.KLRW.zero()))
    for src, tgt, sg, mono, c in data["terms"]:
        I, J = frozenset(src), frozenset(tgt)
        if not tgt and not sg:
            piece[I]
            continue
        e = S.D(int(c))
        for nm, p in mono.items():
            e *= S.D(nm) ** p
        piece[I][J] += e * S.term_element(I, J, tuple(sg))
    kernel = []
    for vec in data.get("kernel_terms", []) or []:
        kv = defaultdict(lambda: S.KLRW.zero())
        for src, tgt, sg, params, dots, c in vec:
            I, J = frozenset(src), frozenset(tgt)
            e = S.D(int(c))
            for nm, p in list(params.items()) + list(dots.items()):
                e *= S.D(nm) ** p
            kv[I, J] += e * S.term_element(I, J, tuple(sg))
        kernel.append(dict(kv))
    return data, piece, kernel


def compare(S, Dfun, piece, kernel, sources):
    """compare D(I -> K) with the stored differential on the given sources, modulo span(kernel).
    Returns (n_equal_components, n_diff_components, gauge_ok, diff dict)."""
    diff = {}
    neq = 0
    for I in sources:
        row = Dfun(I)
        for K in set(row) | set(piece[I]):
            d = row.get(K, S.KLRW.zero()) - piece[I].get(K, S.KLRW.zero())
            if d.is_zero():
                neq += 1
            else:
                diff[I, K] = d
    if not diff:
        return neq, 0, True, diff
    if not kernel:
        return neq, len(diff), False, diff
    # diff in span(kernel)?  coordinates
    from sage.all import matrix, QQ, vector
    keys = {}
    def coords(dct):
        out = {}
        for IK, el in dct.items():
            for cc, v in L6.coords(el).items():
                kk = keys.setdefault((IK, cc), len(keys))
                out[kk] = out.get(kk, 0) + int(v)
        return out
    dv = coords(diff)
    kvs = [coords({IK: el for IK, el in kv.items() if IK[0] in set(sources)}) for kv in kernel]
    n = len(keys)
    A = matrix(QQ, n, len(kvs), sparse=True)
    for i, kv in enumerate(kvs):
        for r_, v in kv.items():
            A[r_, i] = v
    b = vector(QQ, n, sparse=True)
    for r_, v in dv.items():
        b[r_] = v
    try:
        A.solve_right(b)
        ok = True
    except ValueError:
        ok = False
    return neq, len(diff), ok, diff


def cyclic_tops(S, k, maxpairs=3):
    """minimal sources I = {b : (a,b) in Q} of the cyclic pure pair configurations Q rooted at an arc (j,k)
    with at most `maxpairs` further pairs (b < k), and the minimal sources {j} u {b_p} of the cyclic
    configurations (mover j = k ... no: mover k is impossible) -- i.e. the vertices where cyclic elements of
    h_k start."""
    c = S.col(k)
    pairs = [(a, b) for a, b in L6.pairs_of(S) if b < k]
    out = set()
    for j in range(1, k):
        if S.col(j) != c:
            continue
        arc = (j, k)
        cand = [p for p in pairs if j not in p]
        for n in range(2, maxpairs + 1):
            for F in itertools.combinations(cand, n):
                used = [x for p in F for x in p]
                if len(set(used)) != len(used):
                    continue
                Q = (arc,) + F
                bs = {b for a, b in Q}
                if any(a in bs for a, b in Q):
                    continue
                links = 0
                ok = True
                adj = defaultdict(set)
                for u, v in itertools.combinations(range(len(Q)), 2):
                    if interlaced(Q[u], Q[v]):
                        cu, cv = S.col(Q[u][0]), S.col(Q[v][0])
                        if cu == cv:
                            ok = False; break
                        if L6.adjacent(S, cu, cv):
                            links += 1; adj[u].add(v); adj[v].add(u)
                if not ok or links <= len(Q) - 1:
                    continue
                seen = {0}; todo = [0]
                while todo:
                    for y in adj[todo.pop()]:
                        if y not in seen:
                            seen.add(y); todo.append(y)
                if len(seen) == len(Q):
                    out.add(frozenset(bs))
    return sorted(out, key=lambda I: (len(I), sorted(I)))


def cyclic_tops_deg1(S, k, maxpairs=3):
    """minimal sources {j} u {b_p} of the cyclic (connected, unblocked, more links than pairs) configurations
    (mover j < k, pairs F with b <= k) that contain a pair (a, k): the components C_R -> C_L of the step k
    with a cyclic configuration."""
    pairs = [(a, b) for a, b in L6.pairs_of(S) if b <= k]
    out = set()
    for j in range(1, k):
        cj = S.col(j)
        cand = [p for p in pairs if j not in p]
        for n in range(3, maxpairs + 1):
            for F in itertools.combinations(cand, n):
                if not any(b == k for a, b in F):
                    continue
                used = [x for p in F for x in p]
                if len(set(used)) != len(used):
                    continue
                bs = {b for a, b in F} | {j}
                if any(a in bs for a, b in F):
                    continue
                nodes = [("m", j)] + list(F)
                ok, links, adj = True, 0, defaultdict(set)
                for i, p in enumerate(F, 1):
                    a, b = p
                    if a < j < b:
                        if S.col(a) == cj:
                            ok = False; break
                        if L6.adjacent(S, S.col(a), cj):
                            links += 1; adj[0].add(i); adj[i].add(0)
                if not ok:
                    continue
                for (u, p), (v, q) in itertools.combinations(list(enumerate(F, 1)), 2):
                    if interlaced(p, q):
                        if S.col(p[0]) == S.col(q[0]):
                            ok = False; break
                        if L6.adjacent(S, S.col(p[0]), S.col(q[0])):
                            links += 1; adj[u].add(v); adj[v].add(u)
                if not ok or links <= len(F):
                    continue
                seen = {0}; todo = [0]
                while todo:
                    for y in adj[todo.pop()]:
                        if y not in seen:
                            seen.add(y); todo.append(y)
                if len(seen) == len(F) + 1:
                    out.add(frozenset(bs))
    return sorted(out, key=lambda I: (len(I), sorted(I)))


def nt_family_check(R, srcs):
    """is the computed differential in 08's normal-form family N_T^mon on these sources?  Returns
    (n_low: components with a non-tree term of r-degree <= 2 or a missing/changed tree term of r-degree <= 2,
     n_nonmon: components with a non-monotone term).  Together with d^2 = 0 this characterises N_T^mon."""
    S, m = R.S, R.m
    rnames = {i for i, nm in enumerate(S.D.variable_names()) if nm.startswith("r_")}
    n_low = n_nonmon = 0
    for I in srcs:
        row = R.D(m, I)
        tree = R.tree_D(m, I)
        for K in set(row) | set(tree):
            diff = row.get(K, S.KLRW.zero()) - tree.get(K, S.KLRW.zero())
            low = False
            for sigma, w, coeff in L6.terms_of(S, I, K, diff):
                for ex, cf in coeff.dict().items():
                    if sum(ex[i] for i in rnames) <= 2:
                        low = True
            nonmon = False
            for sigma, w, coeff in L6.terms_of(S, I, K, row.get(K, S.KLRW.zero())):
                if any(x not in I and sigma[x - 1] in K for x in range(1, S.m + 1)):
                    nonmon = True
            n_low += low
            n_nonmon += nonmon
    return n_low, n_nonmon
