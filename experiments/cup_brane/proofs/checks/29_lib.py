#!/usr/bin/env python3
"""
29 -- library: root data, Kostant partitions, minuscule weights and paths, labels (lambda, lambda', pi) of the block,
and the "leading block" of a state.  Pure python3 (+ numpy); uses 26_whole.Case for the Cartan matrix and the reds.

Conventions (as 26_whole): a state is a tuple of ints, black colour c >= 1, red W_k = -k; the left red is W_k
(omega = omega_k), the right red W_{k*}.  Weights of V(omega) are written omega - gamma with gamma in Q+ (simple-root
coordinates, a tuple); the weight-0 block has black content nu = omega + omega* (in simple roots).
A LABEL is (gamma, gamma', pi): lambda = omega - gamma, lambda' = omega* - gamma', beta = nu - gamma - gamma' in Q+
(= lambda + lambda'), pi a Kostant partition of beta (multiset of positive roots).  #labels = Webster's number of simples.
"""
import os
import sys
import importlib
import itertools
from functools import lru_cache
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
W = importlib.import_module("26_whole")


def positive_roots(C):
    """positive roots in simple-root coordinates (simply laced), sorted by height then lexicographically"""
    n = len(C)
    simple = [tuple(1 if j == i else 0 for j in range(n)) for i in range(n)]
    roots = set(simple)
    fr = list(simple)
    while fr:
        new = []
        for r in fr:
            for i in range(n):
                # <r, alpha_i^vee> = sum_j r_j C[j][i]; for simply laced a root r + alpha_i is a root iff pairing = -1
                p = sum(r[j] * C[j][i] for j in range(n))
                if p == -1:
                    nr = tuple(r[j] + (1 if j == i else 0) for j in range(n))
                    if nr not in roots:
                        roots.add(nr)
                        new.append(nr)
        fr = new
    return sorted(roots, key=lambda r: (sum(r), r))


class Root:
    def __init__(self, case):
        self.case = case
        self.C = case.C
        self.n = len(case.C)
        self.roots = positive_roots(self.C)
        self.W1 = W.minuscule_weights(self.C, case.k)        # gammas of V(omega_k)
        self.W2 = W.minuscule_weights(self.C, case.ks)       # gammas of V(omega_k*)
        self.nu = tuple(case.content)

    # ------------------------------------------------------------------ Kostant partitions
    def kostant(self, beta):
        """all Kostant partitions of beta, as sorted tuples of root indices (into self.roots)"""
        beta = tuple(beta)
        out = []
        R = self.roots

        def rec(rem, start, acc):
            if not any(rem):
                out.append(tuple(acc))
                return
            for ri in range(start, len(R)):
                r = R[ri]
                if all(r[j] <= rem[j] for j in range(self.n)):
                    acc.append(ri)
                    rec(tuple(rem[j] - r[j] for j in range(self.n)), ri, acc)
                    acc.pop()
        rec(beta, 0, [])
        return out

    @lru_cache(maxsize=None)
    def P(self, beta):
        return len(self.kostant(beta))

    def blocks(self):
        """all (gamma, gamma') with beta = nu - gamma - gamma' in Q+, with P(beta)"""
        out = []
        for g1 in self.W1:
            for g2 in self.W2:
                beta = tuple(self.nu[j] - g1[j] - g2[j] for j in range(self.n))
                if min(beta) >= 0:
                    out.append((g1, g2, beta, self.P(beta)))
        return out

    # ------------------------------------------------------------------ minuscule paths
    def pair(self, k, gamma, i):
        """<omega_k - gamma, alpha_i^vee> (i 1-based colour)"""
        return (1 if i == k else 0) - sum(gamma[j] * self.C[j][i - 1] for j in range(self.n))

    def path_end(self, k, word):
        """apply F_word (left to right = first letter first) to v_{omega_k}; None if some step kills, else gamma"""
        g = [0] * self.n
        for i in word:
            if self.pair(k, g, i) != 1:
                return None
            g[i - 1] += 1
        return tuple(g)

    def paths(self, k, gamma):
        """all reduced paths (words) from omega_k to omega_k - gamma"""
        out = []

        def rec(g, w):
            if tuple(g) == tuple(gamma):
                out.append(tuple(w))
                return
            for i in range(1, self.n + 1):
                if g[i - 1] < gamma[i - 1] and self.pair(k, g, i) == 1:
                    g[i - 1] += 1
                    w.append(i)
                    rec(g, w)
                    w.pop()
                    g[i - 1] -= 1
        rec(list([0] * self.n), [])
        return out

    # ------------------------------------------------------------------ states
    def split(self, s):
        """s = a W b W c -> (a, b, c) as tuples of colours"""
        r = [p for p, x in enumerate(s) if x < 0]
        return tuple(s[:r[0]]), tuple(s[r[0] + 1:r[1]]), tuple(s[r[1] + 1:])

    def push_left(self, s):
        """move every black letter as far left as commutation allows (across reds too); returns the new state.
        (A letter x moves left past y iff x != y and d(x, y) = 0, reds never pass each other.)  Gives a representative of
        the commutation class in which the segments b, c are as short as possible."""
        s = list(s)
        changed = True
        while changed:
            changed = False
            for p in range(1, len(s)):
                x, y = s[p], s[p - 1]
                if x > 0 and y < 0 and self.case.d(x, y) == 0:
                    s[p - 1], s[p] = x, y
                    changed = True
        return tuple(s)

    def std_block(self, s):
        """(gamma, gamma') if, after push_left, the segment b is a reduced path from omega_k and c one from omega_k*;
        else None.  Then the leading pure tensor of m_s is F_a (x) v_lambda (x) v'_lambda' (non-zero)."""
        a, b, c = self.split(self.push_left(s))
        g1 = self.path_end(self.case.k, b)
        g2 = self.path_end(self.case.ks, c)
        if g1 is None or g2 is None:
            return None
        return g1, g2

    def fmt_g(self, g):
        return "".join(str(x) for x in g)

    # ------------------------------------------------------------------ good Lyndon words (Leclerc Prop. 25)
    def lyndon(self, order=None):
        """good Lyndon word l(beta) for every positive root; alphabet = colours 1..n ordered by `order` (a tuple listing
        the colours from smallest to largest; default natural order):
        l(alpha_i) = (i,);  l(beta) = max_lex { l(b1) + l(b2) : b1 + b2 = beta, l(b1) < l(b2) }   (Leclerc Prop. 25)"""
        if order is not None and tuple(order) != tuple(range(1, self.n + 1)):
            if not hasattr(self, "_lyn_o"):
                self._lyn_o = {}
            if tuple(order) not in self._lyn_o:
                rank = {c: i for i, c in enumerate(order)}
                inv = {i: c for c, i in rank.items()}
                # compute in ranked letters, translate back
                save = getattr(self, "_lyn", None)
                perm_roots = {}
                lynr = {}
                R = self.roots
                rset = set(R)
                for r in R:
                    if sum(r) == 1:
                        lynr[r] = (rank[r.index(1) + 1],)
                        continue
                    best = None
                    for b1 in R:
                        if sum(b1) >= sum(r):
                            break
                        b2 = tuple(r[j] - b1[j] for j in range(self.n))
                        if b2 in rset:
                            w1, w2 = lynr[b1], lynr[b2]
                            if w1 < w2:
                                w = w1 + w2
                                if best is None or w > best:
                                    best = w
                    lynr[r] = best
                self._lyn_o[tuple(order)] = ({r: tuple(inv[x] for x in w) for r, w in lynr.items()}, lynr, rank)
            return self._lyn_o[tuple(order)][0]
        if hasattr(self, "_lyn"):
            return self._lyn
        R = self.roots
        rset = set(R)
        lyn = {}
        for r in R:                                   # sorted by height
            if sum(r) == 1:
                lyn[r] = (r.index(1) + 1,)
                continue
            best = None
            for b1 in R:
                if sum(b1) >= sum(r):
                    break
                b2 = tuple(r[j] - b1[j] for j in range(self.n))
                if b2 in rset:
                    w1, w2 = lyn[b1], lyn[b2]
                    if w1 < w2:
                        w = w1 + w2
                        if best is None or w > best:
                            best = w
            lyn[r] = best
        self._lyn = lyn
        return lyn

    def kr_word(self, pi, order=None):
        """KR highest word of L(pi): good Lyndon words in non-increasing lexicographic order; pi = tuple of root indices.
        Returns (word, blocks) with blocks = [(l(beta), m_beta)] in that order (comparison in the alphabet `order`)"""
        lyn = self.lyndon(order)
        rank = {c: i for i, c in enumerate(order)} if order is not None else {c: c for c in range(1, self.n + 1)}
        cnt = Counter(pi)
        blocks = sorted(((lyn[self.roots[ri]], m) for ri, m in cnt.items()),
                        key=lambda wm: tuple(rank[x] for x in wm[0]), reverse=True)
        word = tuple(x for (w, m) in blocks for _ in range(m) for x in w)
        return word, blocks

    def kr_letterwise(self, pi, order=None):
        """V2: as kr_word, but a repeated root block l(beta)^m is replaced by l(beta)_1^m l(beta)_2^m ..."""
        _, blocks = self.kr_word(pi, order)
        return tuple(x for (w, m) in blocks for x in w for _ in range(m))

    def labels(self):
        """all labels (g1, g2, beta, pi), pi a sorted tuple of root indices"""
        out = []
        for g1, g2, beta, P in self.blocks():
            for pi in self.kostant(beta):
                out.append((g1, g2, beta, pi))
        return out

    def lead_state(self, lab, variant="V1", order=None):
        g1, g2, beta, pi = lab
        b = self.paths(self.case.k, g1)[0]
        c = self.paths(self.case.ks, g2)[0]
        a = self.kr_word(pi, order)[0] if variant == "V1" else self.kr_letterwise(pi, order)
        return tuple(a) + (self.case.reds[0],) + tuple(b) + (self.case.reds[1],) + tuple(c)

    def order_key(self, lab, order=None):
        """processing order: higher blocks first (small gamma', then small gamma), then KR word decreasing (in the
        alphabet `order`)"""
        g1, g2, beta, pi = lab
        w = self.kr_word(pi, order)[0]
        rank = {c: i for i, c in enumerate(order)} if order is not None else {c: c for c in range(1, self.n + 1)}
        return (sum(g2), g2, sum(g1), g1, tuple(-rank[x] for x in w) + (10 ** 6,))


if __name__ == "__main__":
    for name in sys.argv[1:]:
        case = W.Case(name)
        R = Root(case)
        bl = R.blocks()
        print(name, "roots", len(R.roots), "nu", R.nu, "|W1|", len(R.W1), "|W2|", len(R.W2), "blocks", len(bl),
              "sum P", sum(b[3] for b in bl), "predicted", W.PREDICTED_TYPES.get(name))
