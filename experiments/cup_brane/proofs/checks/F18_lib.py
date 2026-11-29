"""
F18 -- library for the post-referee repairs of proofs/18_gluing_mult2.md (fixer after R18).

Own implementation from the definitions in the text; only the algebra primitives of 06_lib (Setup: klrw cube,
labelled states, psi/phi, brackets D(s -> s'), tree differential, intertwiner moves) are used.  Nothing of 18_lib,
R18_lib is imported.

Conventions: a map is a function I -> dict K -> element of e_I A e_K; products are first-then; a polynomial is put
at the SOURCE by multiplying (poly * e_I) on the left.  u = u'.n (n = last slot), C_L = vertices without n,
C_R = vertices with n.

    import importlib; L = importlib.import_module("F18_lib")
    O = L.One(["D", 4], 4, (4, 2, 1, 3, 2, 4))
"""
import os, sys, importlib, itertools
from collections import defaultdict, Counter
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L6 = importlib.import_module("06_lib")


def log(*a):
    print(*a, flush=True)


def parse_word(s):
    return tuple(int(ch) for ch in s)


class One:
    def __init__(self, ct, red, word):
        from sage.rings.rational_field import QQ
        self.S = S = L6.Setup(ct, red, tuple(word), base=QQ)
        self.word, self.red = tuple(word), red
        self.m = m = S.m
        self.c = S.col(m)
        self.same = [a for a in range(1, m) if S.col(a) == self.c]
        self.a = self.same[0] if len(self.same) == 1 else None
        self.zero = S.KLRW.zero()
        self.V = list(L6.subsets(m))
        self.CL = [I for I in self.V if m not in I]
        self.CR = [I for I in self.V if m in I]
        cnt = Counter(self.word)
        self.M2 = max(cnt.values()) <= 2
        # prefix pairs (y, b), y < b < m, equal colour
        self.pp = [(y, b) for y in range(1, m) for b in range(y + 1, m) if S.col(y) == S.col(b)]

    # ------------------------------------------------------------ basic helpers
    def adj(self, c1, c2):
        return L6.adjacent(self.S, c1, c2)

    def col(self, s):
        return self.S.col(s)

    def xv(self, I, s):
        """dot variable of the strand labelled s at the (standard) state of I"""
        lab = self.S.labels(I)
        return self.S.dotvar(lab, list(lab).index(s) + 1)

    def at_source(self, I, poly, row):
        """poly (in the base ring, dots of std I) times every element of row, put at the source"""
        p = poly * self.S.eI(I)
        return {K: p * el for K, el in row.items()}

    def add(self, *terms):
        out = defaultdict(lambda: self.zero)
        for c, row in terms:
            for K, el in row.items():
                out[K] += c * el
        return {K: v for K, v in out.items() if not v.is_zero()}

    def comp(self, A, B, I):
        """(first A, then B) at the source I"""
        out = defaultdict(lambda: self.zero)
        for J, a in A(I).items():
            for K, b in B(J).items():
                out[K] += a * b
        return {K: v for K, v in out.items() if not v.is_zero()}

    def bracket(self, I, J, sigma):
        return L6.bracket(self.S, frozenset(I), frozenset(J), tuple(sigma))

    # ------------------------------------------------------------ the cube
    def d(self, I):
        return self.S.d(frozenset(I))

    def dL(self, I):
        assert self.m not in I
        return self.d(I)

    def dR(self, I):
        assert self.m in I
        return {K: v for K, v in self.d(I).items() if self.m in K}

    def F(self, I):
        assert self.m in I
        return {K: v for K, v in self.d(I).items() if self.m not in K}

    def Phin(self, I):
        I = frozenset(I)
        return {I - {self.m}: self.S.Phi(I, self.m)}

    def zeta(self, I):
        """zeta = x_a - x_n (labelled, at I)"""
        return self.xv(I, self.a) - self.xv(I, self.m)

    # ------------------------------------------------------------ 06 Def. 6.2
    def G_def62(self, pairs):
        """06 Def. 6.2 with the given set of pairs (all pairs of u, or the prefix pairs only = the extension of G')."""
        S = self.S

        def G(I):
            I = frozenset(I)
            avail = [(y, b) for (y, b) in pairs if y not in I and b in I]
            out = defaultdict(lambda: self.zero)
            for k in range(len(avail) + 1):
                for F in itertools.combinations(avail, k):
                    img = {b: y for (y, b) in F}
                    J = frozenset(img.get(x, x) for x in I)
                    sig = list(range(1, self.m + 1))
                    for (y, b) in F:
                        sig[y - 1], sig[b - 1] = b, y
                    coeff = S.D(L6.perm_sign([img.get(s, s) for s in sorted(I)]))
                    for (y, b) in F:
                        coeff *= -S.r(self.col(y))
                    for (y, b) in pairs:
                        if b in I and (y, b) not in F:
                            coeff *= self.xv(I, y) - self.xv(I, b)
                    for (y, b), (y2, b2) in itertools.combinations(sorted(F), 2):
                        if y < y2 < b < b2 and self.adj(self.col(y), self.col(y2)):
                            c1, c2 = self.col(y), self.col(y2)
                            coeff *= S.t(c1, c2) * self.xv(I, b) + S.t(c2, c1) * self.xv(I, y2)
                    out[J] += (coeff * S.eI(I)) * self.bracket(I, J, sig)
            return {K: v for K, v in out.items() if not v.is_zero()}
        return G

    # ------------------------------------------------------------ Conjecture H's h for (M2), N = 1
    def links_root_component(self, Fset):
        """for a set of prefix pairs: parents (BFS from the root = the pair (a, n)) and connectors, or None if
        root + Fset is not a tree (not connected, or a cycle)"""
        a, n, c = self.a, self.m, self.c
        nodes = list(Fset)
        nbr = defaultdict(list)
        nedges = 0
        for p in nodes:
            if p[0] < a < p[1] and self.adj(self.col(p[0]), c):
                nbr["root"].append(p); nbr[p].append("root"); nedges += 1
        for p, q in itertools.combinations(nodes, 2):
            lo, hi = sorted((p, q))
            if lo[0] < hi[0] < lo[1] < hi[1] and self.adj(self.col(lo[0]), self.col(hi[0])):
                nbr[p].append(q); nbr[q].append(p); nedges += 1
        if nedges != len(nodes):
            return None
        parent, seen, stack = {}, {"root"}, ["root"]
        while stack:
            x = stack.pop()
            for y in nbr[x]:
                if y not in seen:
                    seen.add(y); parent[y] = x; stack.append(y)
        if len(seen) != len(nodes) + 1:
            return None
        conn = {}
        for p, par in parent.items():
            if par == "root":
                conn[p] = a                      # a_p < a < b_p: the end a of the arc (a, n) lies in (a_p, b_p)
            else:
                lo, hi = sorted((p, par))
                # interlaced lo < hi: b_lo lies in (a_hi, b_hi), a_hi lies in (a_lo, b_lo)
                conn[p] = lo[1] if p == hi else hi[0]
        return conn

    def h_H(self):
        """h e_I = sum over hanging forests F'' (rooted trees on the arc (a, n)) of
           eps(I; (a), F'') (-r_c) prod_{p in F''} r_p t_{c_p, c(x_p)} eps_p [sigma_{F''} (a n)]_{I -> J}"""
        S, a, n = self.S, self.a, self.m

        def h(I):
            I = frozenset(I)
            if n not in I or a in I:
                return {}
            avail = [(y, b) for (y, b) in self.pp if y not in I and b in I]
            out = defaultdict(lambda: self.zero)
            for k in range(len(avail) + 1):
                for F in itertools.combinations(avail, k):
                    conn = self.links_root_component(F)
                    if conn is None:
                        continue
                    img = {n: a}
                    img.update({b: y for (y, b) in F})
                    J = frozenset(img.get(x, x) for x in I)
                    sig = list(range(1, self.m + 1))
                    sig[a - 1], sig[n - 1] = n, a
                    for (y, b) in F:
                        sig[y - 1], sig[b - 1] = b, y
                    coeff = S.D(L6.perm_sign([img.get(s, s) for s in sorted(I)])) * (-S.r(self.c))
                    for p in F:
                        coeff *= S.r(self.col(p[0])) * S.t(self.col(p[0]), self.col(conn[p]))
                        if conn[p] in I:
                            coeff *= -1
                    out[J] += (coeff * S.eI(I)) * self.bracket(I, J, sig)
            return {K: v for K, v in out.items() if not v.is_zero()}
        return h

    def h_F1(self):
        """-r_c E^ : E^(I) = eps_a(I \\ n) [(a n)]_{I -> I - n + a}"""
        S, a, n = self.S, self.a, self.m

        def h(I):
            I = frozenset(I)
            if n not in I or a in I:
                return {}
            J = (I - {n}) | {a}
            sig = list(range(1, self.m + 1))
            sig[a - 1], sig[n - 1] = n, a
            eps = -1 if sum(1 for i in I if a < i < n) % 2 else 1
            return {J: (S.D(-eps) * S.r(self.c) * S.eI(I)) * self.bracket(I, J, sig)}
        return h

    def star_defect(self, h):
        """(star): Phi_n = zeta F + h d_L - d_R h on C_R; returns the list of failing sources"""
        bad = []
        for I in self.CR:
            row = self.add((1, self.Phin(I)), (-1, self.at_source(I, self.zeta(I), self.F(I))),
                           (-1, self.comp(h, self.dL, I)), (1, self.comp(self.dR, h, I)))
            if row:
                bad.append(I)
        return bad

    # ------------------------------------------------------------ the bigon and its quotient
    def P_at(self, I):
        S = self.S
        lab = S.labels(I)
        P = S.D.one()
        for l in lab:
            if l != self.m:
                P *= L6.qfactor(S, lab, self.m, l)
        return P

    def Q_at(self, I):
        """Q = floor(P / zeta zeta')_{x_n}, zeta zeta' = -(x_n - x_a)^2; returns (Q, rho) with P = zeta zeta' Q + rho"""
        xn, xa = self.xv(I, self.m), self.xv(I, self.a)
        P = self.P_at(I)
        M = (xn - xa) ** 2
        Q0 = 0 * P
        rem = P
        while rem != 0 and rem.degree(xn) >= 2:
            k = rem.degree(xn)
            lc = rem.coefficient({xn: k})
            term = lc * xn ** (k - 2)
            Q0 += term
            rem -= term * M
        assert P == Q0 * M + rem
        return -Q0, rem

    def deltaQ_at(self, I):
        Q, _ = self.Q_at(I)
        xn, xa = self.xv(I, self.m), self.xv(I, self.a)
        Qt = Q.subs({xa: xn, xn: xa})
        q, r = (Q - Qt).quo_rem(xa - xn)
        assert r == 0
        return q

    def is_chain_endo(self, M):
        """D M - M D = 0 (M even); returns failing sources"""
        bad = []
        for I in self.V:
            row = self.add((1, self.comp(self.d, M, I)), (-1, self.comp(M, self.d, I)))
            if row:
                bad.append(I)
        return bad
