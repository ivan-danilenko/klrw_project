"""
32 -- localized polynomial representation (01_foundations Def. A.2, right action), used to read elements of the KLRW algebra
as operators   f |-> sum_v c_v(y) * f o v   on V_s ⊗ Frac  (v a substitution of the position variables y_p, c_v rational).

Conventions (01 Def. A.2; colours ordered 1 < 2 < ... < W, red last), RIGHT action, f.(ab) = (f.a).b:
    f . x_p      = y_p f
    f . psi_i    = r_c (f - s_i f)/(y_i - y_{i+1})             if s_i = s_{i+1} = c black
                 = s_i f                                       if s_i < s_{i+1}
                 = Q_t(y_i, y_{i+1}) s_i f                     if s_i > s_{i+1},  t = s_i s the target state
    Q_t for t = (a, b): a ~ b black: t_ab y_i + t_ba y_{i+1};  (k, W_k): u_k y_i;  (W_k, k): u_k y_{i+1};  else 1.
An operator is a dict {sub: rational}, sub = tuple, the term means  f |-> c * f(y_{sub[0]}, ..., y_{sub[L-1]})  (variables
indexed by positions 0..L-1; red positions carry no variable, but a black variable may move onto a former red position).
Composition (first A then B):  {sigma o pi : (a_pi o sigma) * b_sigma},  (sigma o pi)(p) = sigma(pi(p)).

Elements of the stored files (klrw terms: dots of the LEFT state, then the braid word, first letter first) are converted by
`element_op`.  Parameters: either all kept (generic=True: a polynomial ring in r_c, t_cc', u_k) or set to 1.

    from importlib import import_module; LOC = import_module("32_loc")
"""
import itertools
from collections import defaultdict
from sage.all import QQ, PolynomialRing


class Loc:
    def __init__(self, case_obj, L, params=None, keep_params=False):
        """case_obj: 26_whole.Case; L: number of positions; params: list of parameter names (klrw order), kept as
        variables if keep_params"""
        self.C = case_obj
        self.L = L
        self.keep = keep_params
        names = ["y%d" % p for p in range(L)]
        self.pnames = list(params or [])
        if keep_params:
            names += self.pnames
        self.R = PolynomialRing(QQ, names)
        self.F = self.R.fraction_field()
        self.y = [self.F(self.R.gen(p)) for p in range(L)]
        self.P = {nm: (self.F(self.R(nm)) if keep_params else self.F(1)) for nm in self.pnames}
        self.ident = tuple(range(L))

    # ---------------------------------------------------------------- parameters
    def par(self, kind, a, b=None):
        if not self.keep:
            return self.F(1)
        if kind == "r":
            return self.P["r_%d" % a]
        if kind == "t":
            return self.P["t_%d_%d" % (a, b)]
        if kind == "u":
            return self.P["u_%d" % a]

    def Q(self, a, b, yi, yj):
        """bigon polynomial of the target state (a, b) at the variables yi (left), yj (right)"""
        C = self.C
        if a > 0 and b > 0:
            if a != b and frozenset((a, b)) in C.adj:
                return self.par("t", a, b) * yi + self.par("t", b, a) * yj
            return self.F(1)
        if a > 0 and b < 0 and a == -b:
            return self.par("u", a) * yi
        if a < 0 and b > 0 and b == -a:
            return self.par("u", b) * yj
        return self.F(1)

    # ---------------------------------------------------------------- operators
    def sub_apply(self, c, sigma):
        """c o sigma: substitute y_p -> y_{sigma(p)} in the rational function c"""
        if sigma == self.ident:
            return c
        imgs = [self.R.gen(sigma[p]) for p in range(self.L)] + list(self.R.gens()[self.L:])
        num, den = c.numerator(), c.denominator()
        return self.F(num(imgs)) / self.F(den(imgs))

    def compose(self, A, B):
        """first A then B"""
        out = defaultdict(lambda: self.F(0))
        for pi, a in A.items():
            for sg, b in B.items():
                comp = tuple(sg[pi[p]] for p in range(self.L))
                out[comp] += self.sub_apply(a, sg) * b
        return {k: v for k, v in out.items() if v}

    def add(self, A, B, s=1):
        out = defaultdict(lambda: self.F(0))
        for k, v in A.items():
            out[k] += v
        for k, v in B.items():
            out[k] += s * v
        return {k: v for k, v in out.items() if v}

    def scale(self, A, c):
        return {k: v * c for k, v in A.items() if v * c}

    def letter(self, s, i):
        """operator of psi_i (1-based) on the state s (tuple of ints, reds negative); returns (op, target state)"""
        i0 = i - 1
        a, b = s[i0], s[i0 + 1]
        t = list(s)
        t[i0], t[i0 + 1] = b, a
        t = tuple(t)
        sw = list(range(self.L))
        sw[i0], sw[i0 + 1] = i0 + 1, i0
        sw = tuple(sw)
        if a > 0 and a == b:
            d = self.y[i0] - self.y[i0 + 1]
            r = self.par("r", a)
            return {self.ident: r / d, sw: -r / d}, t
        if self._key(a) < self._key(b):
            return {sw: self.F(1)}, t
        return {sw: self.Q(b, a, self.y[i0], self.y[i0 + 1])}, t

    @staticmethod
    def _key(a):
        return 10 ** 6 if a < 0 else a

    def word_op(self, s, word):
        op = {self.ident: self.F(1)}
        for i in word:
            l, s = self.letter(s, i)
            op = self.compose(op, l)
        return op, s

    def dot_positions(self, s):
        """map dot-variable name x_c_n -> position (n-th strand of colour c from the left)"""
        cnt = defaultdict(int)
        out = {}
        for p, a in enumerate(s):
            if a > 0:
                cnt[a] += 1
                out["x_%d_%d" % (a, cnt[a])] = p
        return out

    def elem_from_json(self, s, jterms):
        dp = self.dot_positions(s)
        out = {}
        cache = {}
        for t in jterms:
            w = tuple(t["word"])
            if w not in cache:
                cache[w] = self.word_op(s, w)[0]
            c = self.F(QQ(t["coeff"]))
            for nm, e in t["dots"].items():
                c *= self.y[dp[nm]] ** int(e)
            for nm, e in t["laurent"].items():
                if self.keep:
                    c *= self.P[nm] ** int(e)
            out = self.add(out, self.compose({self.ident: c}, cache[w]))
        return out

    def elem_from_prod(self, s, prodterms, DN, PN):
        """stored product terms [((word, dexp), pexp, coeff)]"""
        dp = self.dot_positions(s)
        out = {}
        cache = {}
        for ((w, de), pe, cc) in prodterms:
            w = tuple(w)
            if w not in cache:
                cache[w] = self.word_op(s, w)[0]
            c = self.F(QQ(cc))
            for nm, e in zip(DN, de):
                if e:
                    c *= self.y[dp[nm]] ** int(e)
            if self.keep:
                for nm, e in zip(PN, pe):
                    if e:
                        c *= self.P[nm] ** int(e)
            out = self.add(out, self.compose({self.ident: c}, cache[w]))
        return out

    # ---------------------------------------------------------------- restriction to run-symmetric inputs
    def on_symmetric(self, op, s):
        """the operator restricted to inputs symmetric in the runs of s: components summed over right cosets
        {sigma o tau : tau in S_runs(s)} (f o (sigma o tau) = f o sigma ... for f run-symmetric); canonical representative
        = the lexicographically smallest substitution of the coset"""
        runs = []
        i = 0
        while i < len(s):
            if s[i] < 0:
                i += 1
                continue
            j = i
            while j + 1 < len(s) and s[j + 1] == s[i]:
                j += 1
            if j > i:
                runs.append(list(range(i, j + 1)))
            i = j + 1
        if not runs:
            return dict(op)
        out = defaultdict(lambda: self.F(0))
        for sg, c in op.items():
            # sigma o tau over tau in S_runs: (sigma o tau)(p) = sigma(tau(p)); canonical rep: within each run, the images
            # sigma(p) sorted increasingly
            rep = list(sg)
            for r in runs:
                ims = sorted(sg[p] for p in r)
                for p, q in zip(r, ims):
                    rep[p] = q
            out[tuple(rep)] += c
        return {k: v for k, v in out.items() if v}
