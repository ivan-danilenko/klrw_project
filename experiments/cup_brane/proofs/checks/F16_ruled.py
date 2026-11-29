"""
F16_ruled -- Rule D of 16 section 3.1 (the division homotopy H_div on C_L, one twin), implemented from the text of
16 sections 0, Def. 1.2 and 3.1 (up to Computation 3.1) alone, on the primitives of F16_fresh_api.

    W = FreshRuleD(ct, red, word);  W.H(I) -> {frozenset J: element}

Readings chosen where the text is not explicit (see the report):
  * free linker y: no slot s < y (anywhere in the word) has colour c(y); z = smallest free linker, z' = the other.
  * e = x_m-coefficient of W.Q(m); lc_a = x_a-coefficient of W.P(a); e/lc_a, e/t_{c,c(z)} exact polynomial quotients.
  * kappa(I, s) is read at the source I.
  * outer member of a 2-cycle (p q) of sigma = max(p, q).
  * (A2) recursion read as sequences of attachments (option dedupe=True: as sets; duplicates are counted either way).
"""
import os, sys, importlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
API = importlib.import_module("F16_fresh_api")


def _sgn(n):
    return -1 if n % 2 else 1


class FreshRuleD:
    def __init__(self, ct, red, word, dedupe=False, free_in_arc=False):
        self.W = W = API.Word(ct, red, word)
        self.dedupe = dedupe
        self.ndup = 0
        m = self.m = W.m
        c = self.c = W.col(m)
        same = [s for s in range(1, m) if W.col(s) == c]
        if len(same) != 1:
            raise ValueError("Rule D needs N = 1, got Same = %s" % same)
        a = self.a = same[0]
        linkers = [y for y in range(a + 1, m) if W.adj(W.col(y), c)]
        if len(linkers) != 2:
            raise ValueError("expected two linkers of (a, m), got %s" % linkers)
        lo = (a + 1) if free_in_arc else 1
        free = [y for y in linkers if all(W.col(s) != W.col(y) for s in range(lo, y))]
        if not free:
            raise ValueError("no free linker: Rule D undefined")
        z = self.z = min(free)
        self.zp = [y for y in linkers if y != z][0]
        X = W.X
        self.e = W.Q(m).coefficient({X[m]: 1})
        self.lca = W.P(a).coefficient({X[a]: 1})
        self.e_lca = self._div(self.e, self.lca)
        self.e_tz = self._div(self.e, W.t(c, W.col(z)))
        # twin pairs (y, b), y < b < m, one colour, no slot of that colour strictly between
        self.pairs = []
        bycol = {}
        for s in range(1, m):
            bycol.setdefault(W.col(s), []).append(s)
        for col, ss in bycol.items():
            for y, b in zip(ss, ss[1:]):
                self.pairs.append((y, b))
        self.pairs.sort()
        # linkers of each twin pair
        self.plink = {(y, b): [xi for xi in range(y + 1, b) if W.adj(W.col(xi), W.col(b))] for (y, b) in self.pairs}
        self.ident = tuple(range(1, m + 1))
        self.sam = self._transp(self.ident, a, m)
        self._cache = {}

    def _div(self, p, q):
        qq, rr = p.quo_rem(q)
        if rr != 0:
            raise ValueError("inexact division %s / %s" % (p, q))
        return qq

    @staticmethod
    def _transp(sigma, y, b):
        # sigma o (y b)
        s = list(sigma)
        s[y - 1], s[b - 1] = sigma[b - 1], sigma[y - 1]
        return tuple(s)

    def q(self, s, y):
        W = self.W
        return W.t(W.col(s), W.col(y)) * W.X[s] + W.t(W.col(y), W.col(s)) * W.X[y]

    def primary(self, I):
        W, a, z, zp, m, c = self.W, self.a, self.z, self.zp, self.m, self.c
        kap = lambda s: _sgn(sum(1 for i in I if i > s))
        T = []   # (J, sigma, f, E, V)
        if a not in I:                                                       # D1
            T.append((I | {a}, self.ident, self.e_lca * kap(a), frozenset(), frozenset([a])))
        if z not in I and zp not in I:                                       # D2
            T.append((I | {z}, self.ident, self.e_tz * kap(z), frozenset(), frozenset([z])))
        if a not in I and z not in I:                                        # D3
            fac = W.Rg(1) if zp not in I else self.q(a, zp)
            T.append((I | {z}, self.sam, W.r(c) * self.lca * fac * kap(z), frozenset([a, m]), frozenset([z])))
        if a not in I and (z in I or zp in I):                               # D4
            if z in I and zp in I:
                q4 = W.t(c, W.col(zp)) * self.q(m, z) + W.t(c, W.col(z)) * self.q(a, zp)
            elif z in I:
                q4 = W.t(c, W.col(z))
            else:
                q4 = W.t(c, W.col(zp))
            T.append((I | {a}, self.sam, W.r(c) * q4 * kap(a), frozenset([a, m]), frozenset([a])))
        return T

    def _eligible(self, I, E, V):
        for (y, b) in self.pairs:
            if y not in I and b in I and y not in E and b not in E and y not in V and b not in V:
                yield (y, b)

    def _a2(self, I, child, out, seen):
        W = self.W
        J, sigma, f, E, V, swaps = child
        for (y, b) in self._eligible(I, E, V):
            xis = [xi for xi in self.plink[(y, b)] if xi in E]
            if len(xis) != 1:
                continue
            xi = xis[0]
            outer = xi > sigma[xi - 1]
            cnt = sum(1 for i in J if y < i < b)
            g = f * W.r(W.col(b)) * W.t(W.col(b), W.col(xi)) * _sgn(cnt) * (-1 if outer else 1)
            new = (J - {b} | {y}, self._transp(sigma, y, b), g, E | {y, b}, V, swaps | {(y, b)})
            key = (new[5],)
            if key in seen:
                self.ndup += 1
                if self.dedupe:
                    continue
            seen.add(key)
            out.append(new)
            self._a2(I, new, out, seen)

    def terms(self, I):
        I = frozenset(I)
        W = self.W
        out = []
        for (J, sigma, f, E, V) in self.primary(I):
            out.append((J, sigma, f, E, V, frozenset()))
            seen = set()
            for (y, b) in self._eligible(I, E, V):                            # (A1)
                df = f.derivative(W.X[b])
                if df == 0:
                    continue
                cnt = sum(1 for i in J if y < i < b)
                ch = (J - {b} | {y}, self._transp(sigma, y, b), W.r(W.col(b)) * _sgn(cnt) * df,
                      E | {y, b}, V, frozenset([(y, b)]))
                key = (ch[5],)
                if key in seen:
                    self.ndup += 1
                    if self.dedupe:
                        continue
                seen.add(key)
                out.append(ch)
                self._a2(I, ch, out, seen)                                   # (A2), children only
        return out

    def H(self, I):
        I = frozenset(I)
        if I in self._cache:
            return self._cache[I]
        W = self.W
        res = {}
        for (J, sigma, f, E, V, swaps) in self.terms(I):
            J = frozenset(J)
            el = W.element(I, J, sigma, f)
            res[J] = res[J] + el if J in res else el
        self._cache[I] = res
        return res
