"""
F16 (fixer of 16 after R16) -- primitives for an implementation of 16's Rule D *from the text of 16 section 3.1 alone*.
This module exposes only the cube, the labelled polynomial ring and the klrw basis braids; it contains no part of
Rule D.  (Used by F16_ruled.py, written from the text by a separate reader; compared with 16_rules.py by
F16_fresh_cmp.py.)

    W = Word(ct, red, word)          # e.g. Word(["A", 3], 2, [2, 1, 3, 2])
    W.m, W.word, W.red               # number of slots, the colours (tuple, slot s has colour W.word[s-1]), red colour k
    W.col(s)                         # colour of slot s (1-based)
    W.adj(c1, c2)                    # True iff the colours c1 != c2 are adjacent in the Dynkin diagram
    W.CL()                           # the vertices of C_L: frozensets I of slots with m not in I
    W.Rg                             # polynomial ring over QQ: labelled dots X1..Xm, parameters r_c, u_c, t_c_c2
    W.X[s], W.r(c), W.u(c), W.t(c1, c2)   # elements of W.Rg   (t(c1, c2) is t_{c1,c2}; only for adjacent colours)
    W.P(j)                           # labelled bigon of slot j: q_{jW} prod_{y<j} q_{jy} (q = r_c^2 equal colours,
                                     #   t_{c(j)c(y)} X_j + t_{c(y)c(j)} X_y adjacent, 1 otherwise; q_{jW} = u_c X_j if c(j) = red)
    W.Q(j)                           # floor(P_j / zeta_j zeta'_j) in X_j  (16 Def. 1.2 / 14 Lemma 4.1), labelled
    W.element(I, J, sigma, f)        # f(labelled dots read at the source I) * beta(I -> J; sigma), the klrw basis braid
                                     #   of the slot bijection sigma (tuple of length m, sigma[s-1] = image slot of s;
                                     #   identity tuple for a bare move); an element of the one-stack algebra
    W.zero                           # the zero element
"""
import os, sys, importlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
T = importlib.import_module("16_lib")


class Word:
    def __init__(self, ct, red, word):
        self.ct, self.red, self.word = list(ct), red, tuple(word)
        self.O = T.onestack(ct, red, list(word))
        self._S = self.O.S
        self.m = self.O.m
        self._B = T.Bigons(ct, red, list(word))
        self.Rg = self._B.Rg
        self.X = self._B.X
        self.zero = self.O.zero

    def col(self, s):
        return self.word[s - 1]

    def adj(self, c1, c2):
        return c1 != c2 and self._B.adj(c1, c2)

    def CL(self):
        return self.O.CL()

    def r(self, c):
        return self.Rg("r_%d" % c)

    def u(self, c):
        return self.Rg("u_%d" % c)

    def t(self, c1, c2):
        return self.Rg("t_%d_%d" % (c1, c2))

    def P(self, j):
        return self._B.P(j)

    def Q(self, j):
        return self._B.Q(j)[0]

    def element(self, I, J, sigma, f):
        S = self._S
        br = S.term_element(frozenset(I), frozenset(J), tuple(sigma))
        return self._B.to_dot(self.Rg(f), S, S.labels(frozenset(I))) * br
