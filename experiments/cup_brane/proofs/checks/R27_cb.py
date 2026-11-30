"""
R27 -- the referee's own computation of Lusztig's canonical basis of  VV_0 = (f (x) V(omega) (x) V(omega*))_0  and of the
coefficients of the invariant vector in it.  Written from scratch (no import of 27_*.py, no input from front 26).

Conventions (Lusztig, Introduction to quantum groups): (theta_i, theta_i) = 1/(1 - v^-2); (theta_i y, z) =
(theta_i,theta_i)(y, _i r(z)), _i r(theta_j z) = delta_ij z + v^{(j,i)} theta_j _i r(z)  (1.2.13);
Delta(E_i) = E_i (x) 1 + K~_i (x) E_i,  Delta(F_i) = F_i (x) K~_{-i} + 1 (x) F_i  (3.1.4);
Theta = sum_nu Theta_nu,  Theta_nu = (-v)^{ht nu} sum_b b^- (x) (b^*)^+  (b any basis of f_nu, b^* the dual basis; 4.1.4,
simply laced);  Psi(y (x) m) = Theta(ybar (x) Psi_M(m)),  Psi_M(a (x) b) = Theta(a (x) b) on V(omega) (x) V(omega*)
(a, b weight vectors of the 0/1 bases, bar-invariant).  f acts on itself by left multiplication; K~ never acts on f.
These conventions are TESTED below, not assumed: Psi^2 = 1, Psi F_i = F_i Psi, Psi(m_s) = m_s for every state s.

Canonical basis of VV_0 (Lusztig 27.3): the unique Psi-invariant b_k in e_k + sum_j v^-1 Z[v^-1] e_j, where
e = b0 (x) v_a (x) v'_b, b0 in B(infinity)_beta.  B(infinity)_beta = the divided-power monomials of f_beta with
(x,x) in 1 + v^-1 Z[[v^-1]] (Lusztig 14.2.2; positivity gives the sign +), provided there are P(beta) independent ones
(checked; the script stops otherwise).

Output: for each canonical basis element: its label, E(t) = coefficient in [L] at v = -1/t, where [L] := the Delta(E)-
invariant vector of V (x) V* normalised by 1 at v_{w0 omega} (x) v'_{omega*}; coefficients in every pure tensor P_lambda;
and the expansion of the monomial vector m_s of every state s.

    sage -python R27_cb.py CASE          CASE in A1_w1, A3_w2, D4_w1, A4_w2
"""
import sys, os, json, itertools, random, time
from collections import defaultdict
from sage.all import ZZ, PolynomialRing, FractionField, matrix, vector, GF

Rpol = PolynomialRing(ZZ, 'v')
Fr = FractionField(Rpol)
v = Fr(Rpol.gen())
vi = 1 / v
HERE = os.path.dirname(os.path.abspath(__file__))
PR = 2147483629                      # only for the random-point independence test of monomials
F_p = GF(PR)


def bar(x):
    x = Fr(x)
    return Fr(x.numerator()(vi)) / Fr(x.denominator()(vi))


def laurent(x):
    """Fr element -> dict exponent -> int, or None if not a Laurent polynomial"""
    x = Fr(x)
    num, den = x.numerator(), x.denominator()
    dc = den.coefficients(sparse=False)
    nz = [i for i, c in enumerate(dc) if c]
    if len(nz) != 1 or abs(dc[nz[0]]) != 1:
        return None
    k, s = nz[0], dc[nz[0]]
    return {i - k: int(c) * int(s) for i, c in enumerate(num.coefficients(sparse=False)) if c}


def cartan(t, n):
    C = [[0] * n for _ in range(n)]
    for i in range(n):
        C[i][i] = 2
    if t == "A":
        edges = [(i, i + 1) for i in range(n - 1)]
    elif t == "D":
        edges = [(i, i + 1) for i in range(n - 2)] + [(n - 3, n - 1)]
    for a, b in edges:
        C[a][b] = C[b][a] = -1
    return C


class Minuscule:
    """V(omega_k): basis by BFS; lam = fundamental coordinates, d = omega - lam in root coordinates"""

    def __init__(self, C, k):
        n = len(C)
        top = tuple(1 if i == k else 0 for i in range(n))
        self.lam, self.d = [top], [tuple([0] * n)]
        idx = {top: 0}
        self.F = []
        q = [0]
        while q:
            j = q.pop(0)
            for i in range(n):
                if self.lam[j][i] == 1:
                    nl = tuple(self.lam[j][x] - C[i][x] for x in range(n))
                    if nl not in idx:
                        idx[nl] = len(self.lam)
                        self.lam.append(nl)
                        self.d.append(tuple(self.d[j][x] + (1 if x == i else 0) for x in range(n)))
                        q.append(idx[nl])
        self.idx = idx
        self.dim = len(self.lam)
        self.Fm = [[idx.get(tuple(self.lam[j][x] - C[i][x] for x in range(n))) if self.lam[j][i] == 1 else None
                    for i in range(n)] for j in range(self.dim)]
        self.Em = [[idx.get(tuple(self.lam[j][x] + C[i][x] for x in range(n))) if self.lam[j][i] == -1 else None
                    for i in range(n)] for j in range(self.dim)]
        self.low = max(range(self.dim), key=lambda j: sum(self.d[j]))


CASES = {"A1_w1": ("A", 1, 0), "A3_w2": ("A", 3, 1), "D4_w1": ("D", 4, 0), "A4_w2": ("A", 4, 1), "A5_w2": ("A", 5, 1)}


class Setup:
    def __init__(self, case):
        t, n, k = CASES[case]
        self.case, self.n = case, n
        self.C = C = cartan(t, n)
        self.V = Minuscule(C, k)
        lowlam = self.V.lam[self.V.low]
        ks = [i for i in range(n) if -lowlam[i] == 1]
        assert len(ks) == 1 and all(-lowlam[i] in (0, 1) for i in range(n))
        self.ks = ks[0]
        self.W = Minuscule(C, self.ks)          # V(omega*)
        self.nu = self.V.d[self.V.low]          # omega + omega* in root coordinates
        self.N = sum(self.nu)
        assert self.nu == self.W.d[self.W.low]
        self.c = 1 / (1 - vi ** 2)
        self.pos_roots = self._pos_roots()
        self.Bf = {}                            # beta -> list of (scalar, word)
        self.Ginv = {}
        self.pcache = {}

    # ---------------- root data, Kostant partition function
    def _pos_roots(self):
        n, C = self.n, self.C
        roots = [tuple(1 if j == i else 0 for j in range(n)) for i in range(n)]
        k = 0
        while k < len(roots):
            r = roots[k]
            for i in range(n):
                ip = sum(r[j] * C[j][i] for j in range(n))
                if ip == -1:
                    nr = tuple(r[j] + (1 if j == i else 0) for j in range(n))
                    if nr not in roots:
                        roots.append(nr)
            k += 1
        return roots

    def kostant(self, beta):
        roots = self.pos_roots
        memo = {}

        def rec(b, start):
            if all(x == 0 for x in b):
                return 1
            key = (b, start)
            if key in memo:
                return memo[key]
            tot = 0
            for i in range(start, len(roots)):
                r = roots[i]
                nb = tuple(b[j] - r[j] for j in range(len(b)))
                if all(x >= 0 for x in nb):
                    tot += rec(nb, i)
            memo[key] = tot
            return tot
        return rec(tuple(beta), 0)

    # ---------------- f: words, form
    @staticmethod
    def words(beta):
        letters = []
        for i, c in enumerate(beta):
            letters += [i] * c
        return sorted(set(itertools.permutations(letters)))

    def pair_words(self, w, u):
        """(theta_w, theta_u) as a dict exponent -> int, times c^len (returned separately implicit)"""
        key = (w, u)
        if key in self.pcache:
            return self.pcache[key]
        C = self.C
        L = len(u)
        cur = {0: {0: 1}}
        for x in w:
            nxt = defaultdict(lambda: defaultdict(int))
            for mask, pol in cur.items():
                e = 0
                for m in range(L):
                    if mask >> m & 1:
                        continue
                    if u[m] == x:
                        tgt = nxt[mask | (1 << m)]
                        for ee, cc in pol.items():
                            tgt[ee + e] += cc
                    e += C[u[m]][x]
            cur = {mk: {e2: c2 for e2, c2 in p.items() if c2} for mk, p in nxt.items()}
        res = cur.get((1 << L) - 1, {})
        self.pcache[key] = res
        return res

    def pairF(self, w, u):
        key = ("F", w, u)
        if key in self.pcache:
            return self.pcache[key]
        if sorted(w) != sorted(u):
            r = Fr(0)
        else:
            d = self.pair_words(w, u)
            r = sum((Fr(c) * v ** e for e, c in d.items()), Fr(0)) * self.c ** len(w)
        self.pcache[key] = r
        return r

    @staticmethod
    def qint(m):
        return (v ** m - vi ** m) / (v - vi)

    def qfact(self, a):
        r = Fr(1)
        for m in range(1, a + 1):
            r *= self.qint(m)
        return r

    def monomials(self, beta):
        """all divided-power monomials of content beta: list of (scalar, word, runs)"""
        out = []
        n = self.n

        def rec(rem, last, runs):
            if all(x == 0 for x in rem):
                word = tuple(x for (x, a) in runs for _ in range(a))
                s = Fr(1)
                for (x, a) in runs:
                    s /= self.qfact(a)
                out.append((s, word, tuple(runs)))
                return
            for i in range(n):
                if i == last or rem[i] == 0:
                    continue
                for a in range(1, rem[i] + 1):
                    nr = list(rem)
                    nr[i] -= a
                    rec(tuple(nr), i, runs + [(i, a)])
        rec(tuple(beta), None, [])
        return out

    def canonical_f(self, beta):
        """B(infinity)_beta from divided-power monomials with norm 1 + O(v^-1)"""
        beta = tuple(beta)
        if beta in self.Bf:
            return self.Bf[beta]
        need = self.kostant(beta)
        if need == 0:
            self.Bf[beta] = []
            return []
        W = self.words(beta)
        rnd = random.Random(hash(beta) % 1000)
        pt = F_p(rnd.randrange(2, PR - 1))
        cand = []
        for s, word, runs in self.monomials(beta):
            nrm = s ** 2 * self.pairF(word, word)
            d = nrm - 1
            if d.numerator().degree() < d.denominator().degree() if d != 0 else True:
                cand.append((s, word, runs))
        # independence at a random point: pairing vectors with all words
        rows = []
        chosen = []
        for s, word, runs in cand:
            row = []
            for u in W:
                pf = self.pairF(word, u) * s
                row.append(F_p(pf.numerator()(pt)) / F_p(pf.denominator()(pt)))
            M = matrix(F_p, rows + [row])
            if M.rank() > len(rows):
                rows.append(row)
                chosen.append((s, word, runs))
            if len(chosen) == need:
                break
        if len(chosen) != need:
            raise RuntimeError("beta %s: %d canonical monomials found, P(beta) = %d" % (beta, len(chosen), need))
        G = matrix(Fr, [[s1 * s2 * self.pairF(w1, w2) for (s2, w2, _) in chosen] for (s1, w1, _) in chosen])
        # almost orthonormality among the chosen (consistency)
        for i in range(need):
            for j in range(need):
                d = G[i, j] - (1 if i == j else 0)
                if d != 0:
                    assert d.numerator().degree() < d.denominator().degree(), (beta, i, j)
        self.Bf[beta] = chosen
        self.Ginv[beta] = G.inverse()
        return chosen

    def f_coords(self, beta, y):
        """y: dict word -> Fr (content beta) -> coordinates in B(infinity)_beta"""
        B = self.canonical_f(beta)
        t = [sum((c * s * self.pairF(w, wb) for w, c in y.items()), Fr(0)) for (s, wb, _) in B]
        return list(self.Ginv[tuple(beta)] * vector(Fr, t))

    def theta(self, nu):
        """list of (coef, word_minus, word_plus)"""
        B = self.canonical_f(nu)
        Gi = self.Ginv[tuple(nu)]
        pre = (-v) ** sum(nu)
        out = []
        for j, (sj, wj, _) in enumerate(B):
            for l, (sl, wl, _) in enumerate(B):
                cf = Gi[l, j]
                if cf != 0:
                    out.append((pre * cf * sj * sl, wj, wl))
        return out


def leq(a, b):
    return all(x <= y for x, y in zip(a, b))


def main():
    case = sys.argv[1]
    t0 = time.time()
    S = Setup(case)
    V, W, C, n = S.V, S.W, S.C, S.n
    nu = S.nu
    print("case %s: dim V = %d, N = %d, nu = %s" % (case, V.dim, S.N, nu), flush=True)
    betas = [b for b in itertools.product(*[range(x + 1) for x in nu])]
    for b in sorted(betas, key=sum):
        if sum(b):
            S.canonical_f(b)
    print("B(infinity) for all beta <= nu: %s (%.1f s)" % (
        {b: len(S.Bf[b]) for b in sorted(S.Bf, key=sum) if S.Bf[b]}, time.time() - t0), flush=True)
    thetas = {b: S.theta(b) for b in betas if sum(b) and S.Bf.get(b)}

    def Fword_V(M, w, a):
        for x in reversed(w):
            if a is None:
                return None
            a = M.Fm[a][x]
        return a

    def Eword_V(M, w, a):
        for x in reversed(w):
            if a is None:
                return None
            a = M.Em[a][x]
        return a

    def psi_M(m):
        out = defaultdict(lambda: Fr(0))
        for (a, b), cf in m.items():
            cb = bar(cf)
            out[(a, b)] += cb
            for nub, th in thetas.items():
                for (c, wm, wp) in th:
                    a2 = Fword_V(V, wm, a)
                    if a2 is None:
                        continue
                    b2 = Eword_V(W, wp, b)
                    if b2 is None:
                        continue
                    out[(a2, b2)] += c * cb
        return {k: x for k, x in out.items() if x != 0}

    def DeltaE_word(u, m):
        cur = dict(m)
        for x in reversed(u):
            nxt = defaultdict(lambda: Fr(0))
            for (a, b), cf in cur.items():
                a2 = V.Em[a][x]
                if a2 is not None:
                    nxt[(a2, b)] += cf
                b2 = W.Em[b][x]
                if b2 is not None:
                    nxt[(a, b2)] += cf * v ** V.lam[a][x]
            cur = {k: y for k, y in nxt.items() if y != 0}
        return cur

    def psi(z):
        """z: dict (word, a, b) -> Fr"""
        out = defaultdict(lambda: Fr(0))
        byword = defaultdict(dict)
        for (w, a, b), cf in z.items():
            byword[w][(a, b)] = cf
        for w, mm in byword.items():
            pm = psi_M(mm)                    # antilinear: bars the coefficients
            for k, x in pm.items():
                out[(w,) + k] += x
            for nub, th in thetas.items():
                for (c, wm, wp) in th:
                    em = DeltaE_word(wp, pm)
                    if not em:
                        continue
                    nw = wm + w
                    for (a, b), x in em.items():
                        out[(nw, a, b)] += c * x
        return {k: x for k, x in out.items() if x != 0}

    def F_on(i, z, stage):
        out = defaultdict(lambda: Fr(0))
        for key, cf in z.items():
            if stage == 0:
                (w,) = key
                out[((i,) + w,)] += cf
            elif stage == 1:
                w, a = key
                out[((i,) + w, a)] += cf * v ** (-V.lam[a][i])
                a2 = V.Fm[a][i]
                if a2 is not None:
                    out[(w, a2)] += cf
            else:
                w, a, b = key
                out[((i,) + w, a, b)] += cf * v ** (-V.lam[a][i] - W.lam[b][i])
                a2 = V.Fm[a][i]
                if a2 is not None:
                    out[(w, a2, b)] += cf * v ** (-W.lam[b][i])
                b2 = W.Fm[b][i]
                if b2 is not None:
                    out[(w, a, b2)] += cf
        return {k: x for k, x in out.items() if x != 0}

    def state_vector(s):
        toks = []
        for tk in s.split():
            if "^(" in tk:
                x, r = tk.split("^(")
                toks += [x] * int(r.rstrip(")"))
            else:
                toks.append(tk)
        z = {((),): Fr(1)}
        stage = 0
        run_letter, run_len = None, 0

        def close_run(z, a):
            if a > 1:
                f = 1 / S.qfact(a)
                z = {k: x * f for k, x in z.items()}
            return z
        for tk in toks:
            if tk.startswith("W"):
                z = close_run(z, run_len)
                run_letter, run_len = None, 0
                if stage == 0:
                    z = {(k[0], 0): x for k, x in z.items()}
                else:
                    z = {(k[0], k[1], 0): x for k, x in z.items()}
                stage += 1
                continue
            i = int(tk) - 1
            if i != run_letter:
                z = close_run(z, run_len)
                run_letter, run_len = i, 0
            z = F_on(i, z, stage)
            run_len += 1
        z = close_run(z, run_len)
        assert stage == 2
        return z

    # ---------------- the e-basis of VV_0
    blocks = []
    for a in range(V.dim):
        for b in range(W.dim):
            beta = tuple(nu[i] - V.d[a][i] - W.d[b][i] for i in range(n))
            if all(x >= 0 for x in beta):
                B = S.Bf.get(beta, None) if sum(beta) else [(Fr(1), (), ())]
                for j in range(len(B)):
                    blocks.append((beta, j, a, b))
    key = lambda e: (sum(e[0]), -sum(W.d[e[3]]))
    order = sorted(range(len(blocks)), key=lambda i: key(blocks[i]))
    ebasis = [blocks[i] for i in order]
    pos = {e: i for i, e in enumerate(ebasis)}
    dim = len(ebasis)
    expected = sum(S.kostant(tuple(nu[i] - V.d[a][i] - W.d[b][i] for i in range(n)))
                   for a in range(V.dim) for b in range(W.dim)
                   if all(nu[i] - V.d[a][i] - W.d[b][i] >= 0 for i in range(n)))
    print("dim VV_0 = %d (sum of Kostant partition numbers %d)" % (dim, expected), flush=True)

    def coords(z):
        """z: dict (word, a, b) -> Fr, weight 0 -> e-coordinates"""
        out = [Fr(0)] * dim
        byblock = defaultdict(dict)
        for (w, a, b), x in z.items():
            byblock[(a, b)][w] = byblock[(a, b)].get(w, Fr(0)) + x
        for (a, b), y in byblock.items():
            beta = tuple(nu[i] - V.d[a][i] - W.d[b][i] for i in range(n))
            if sum(beta) == 0:
                out[pos[(beta, 0, a, b)]] += y.get((), Fr(0))
                continue
            cs = S.f_coords(beta, y)
            for j, x in enumerate(cs):
                if x != 0:
                    out[pos[(beta, j, a, b)]] += x
        return out

    def evec(e):
        beta, j, a, b = e
        if sum(beta) == 0:
            return {((), a, b): Fr(1)}
        s, w, _ = S.Bf[beta][j]
        return {(w, a, b): s}

    # matrix of Psi in the e-basis
    A = matrix(Fr, dim, dim)
    for k, e in enumerate(ebasis):
        col = coords(psi(evec(e)))
        for j, x in enumerate(col):
            A[j, k] = x
    print("Psi matrix built (%.1f s)" % (time.time() - t0), flush=True)
    nonlaur = sum(1 for j in range(dim) for k in range(dim) if A[j, k] != 0 and laurent(A[j, k]) is None)
    tri = all(A[j, k] == 0 for j in range(dim) for k in range(dim) if key(ebasis[j]) < key(ebasis[k]))
    diag = all(A[k, k] == 1 for k in range(dim)) and all(
        A[j, k] == 0 for j in range(dim) for k in range(dim) if j != k and key(ebasis[j]) == key(ebasis[k]))
    Abar = A.apply_map(bar)
    invol = (A * Abar == matrix.identity(Fr, dim))
    print("checks on Psi: entries Laurent (non-Laurent %d); unitriangular w.r.t. (ht beta, height in V*): %s / %s; "
          "Psi^2 = 1: %s" % (nonlaur, tri, diag, invol), flush=True)
    # canonical basis: columns of Pm (b_k = sum_j Pm[j,k] e_j)
    Pm = matrix(Fr, dim, dim)
    bad_anti = 0
    for k in range(dim):
        Pm[k, k] = 1
        for j in range(k + 1, dim):
            if key(ebasis[j]) == key(ebasis[k]):
                continue
            r = sum((A[j, i] * bar(Pm[i, k]) for i in range(k, j) if A[j, i] != 0 and Pm[i, k] != 0), Fr(0))
            # p_jk - bar(p_jk) = r  (A[j,j] = 1)
            if r == 0:
                continue
            lr = laurent(r)
            assert lr is not None, (k, j, r)
            if any(lr.get(-e, 0) != -c for e, c in lr.items()):
                bad_anti += 1
            Pm[j, k] = sum((Fr(c) * v ** e for e, c in lr.items() if e < 0), Fr(0))
    # verify Psi-invariance of every b_k
    ok_inv = (A * Pm.apply_map(bar) == Pm)
    print("canonical basis: %d elements; anti-symmetry violations %d; Psi(b_k) = b_k for all k: %s (%.1f s)"
          % (dim, bad_anti, ok_inv, time.time() - t0), flush=True)
    Pinv = Pm.inverse()

    def cb_coeffs(z):
        return list(Pinv * vector(Fr, coords(z)))

    # ---------------- invariant vector of V (x) V*, by solving Delta(E_i) x = 0
    zp = [(a, b) for a in range(V.dim) for b in range(W.dim)
          if all(nu[i] - V.d[a][i] - W.d[b][i] == 0 for i in range(n))]
    eqs = defaultdict(lambda: [Fr(0)] * len(zp))
    for u, (a, b) in enumerate(zp):
        for i in range(n):
            a2 = V.Em[a][i]
            if a2 is not None:
                eqs[(i, a2, b)][u] += 1
            b2 = W.Em[b][i]
            if b2 is not None:
                eqs[(i, a, b2)][u] += v ** V.lam[a][i]
    Mq = matrix(Fr, list(eqs.values()))
    ker = Mq.right_kernel().basis()
    assert len(ker) == 1
    xv = ker[0]
    low = zp.index(next((a, b) for (a, b) in zp if a == V.low))
    xv = xv / xv[low]
    # pattern: coefficient at lambda vs (-q)^{ht(lambda - w0 omega)}, q = v^-1
    patt_ok = all(xv[u] == (-vi) ** (sum(V.d[V.low]) - sum(V.d[a])) for u, (a, b) in enumerate(zp))
    print("invariant vector normalised at v_{w0 omega} (x) v'_{omega*}: coefficient of P_lambda = (-q)^{ht(lambda - "
          "w0 omega)} with q = v^-1 for every lambda: %s" % patt_ok, flush=True)
    xz = {((), a, b): xv[u] for u, (a, b) in enumerate(zp)}
    aL = cb_coeffs(xz)

    def to_t(x):
        """Laurent in v -> polynomial in t via v = -1/t : list of coefficients, or None"""
        lr = laurent(x)
        if lr is None:
            return None
        out = defaultdict(int)
        for e, c in lr.items():
            # v^e = (-1)^e t^-e
            out[-e] += c * (-1) ** (e % 2)
        if not out:
            return []
        if min(out) < 0:
            return None
        m = max(out)
        return [out.get(h, 0) for h in range(m + 1)]

    Es = [to_t(x) for x in aL]
    bad = [k for k, E in enumerate(Es) if E is None or any(c < 0 for c in E)]
    tot = defaultdict(int)
    for E in Es:
        if E:
            for h, c in enumerate(E):
                tot[h] += c
    terms = [tot[h] for h in range(2 * S.N + 1)]
    print("E_k(t) := coefficient of b_k in [L] at v = -1/t: non-polynomial or negative: %d; zero: %d; terms by h %s, "
          "total %d" % (len(bad), sum(1 for E in Es if E == []), terms, sum(terms)), flush=True)
    pal = all(E == [] or (E + [0] * (2 * S.N + 1 - len(E)))[::-1] == E + [0] * (2 * S.N + 1 - len(E)) for E in Es)
    print("palindromic about t^N type by type: %s" % pal, flush=True)
    # per pure tensor
    env = {}
    for (a, b) in zp:
        dl = [to_t(x) for x in cb_coeffs({((), a, b): Fr(1)})]
        env[a] = dl
    badenv = sum(1 for a in env for d in env[a] if d is None or any(c < 0 for c in d))
    # BGG identity
    bgg = True
    for k in range(dim):
        acc = defaultdict(int)
        for (a, b) in zp:
            sh = sum(V.d[V.low]) - sum(V.d[a])
            for h, c in enumerate(env[a][k] or []):
                acc[h + sh] += c
        Ek = Es[k] or []
        if [acc[h] for h in range(2 * S.N + 1)] != Ek + [0] * (2 * S.N + 1 - len(Ek)):
            bgg = False
    print("pure tensors P_lambda: coefficients d_{lambda,k}(t) non-polynomial or negative: %d; "
          "E_k = sum_lambda t^{ht(lambda - w0 omega)} d_{lambda,k}: %s" % (badenv, bgg), flush=True)

    # ---------------- all states: Psi-invariance of m_s, expansion
    letters = []
    for i, c in enumerate(nu):
        letters += [str(i + 1)] * c
    wl, wr = "W%d" % (CASES[case][2] + 1), "W%d" % (S.ks + 1)
    states = set()
    for perm in set(itertools.permutations(letters)):
        m = len(perm)
        for p1 in range(m + 1):
            for p2 in range(p1, m + 1):
                states.add(" ".join(list(perm[:p1]) + [wl] + list(perm[p1:p2]) + [wr] + list(perm[p2:])))
    states = sorted(states)
    maxstates = int(os.environ.get("R27_MAXSTATES", "100000"))
    if len(states) > maxstates:
        rnd = random.Random(1)
        states = sorted(rnd.sample(states, maxstates))
    exp_states = {}
    npsi_bad = 0
    ntight = 0
    tight_cls = defaultdict(int)
    for si, s in enumerate(states):
        z = state_vector(s)
        cz = coords(z)
        if si < 400:            # Psi-invariance test on the first 400 states (all, for the small cases)
            if coords(psi(z)) != cz:
                npsi_bad += 1
        cf = list(Pinv * vector(Fr, cz))
        nz = {k: laurent(x) for k, x in enumerate(cf) if x != 0}
        exp_states[s] = {k: {str(e): c for e, c in d.items()} for k, d in nz.items()}
        if len(nz) == 1 and list(nz.values())[0] == {0: 1}:
            ntight += 1
            tight_cls[list(nz)[0]] += 1
    print("states: %d; Psi(m_s) = m_s violated at %d of the first %d; m_s non-Laurent in B: %d; tight (m_s in B): %d "
          "states in %d classes (%.1f s)" % (len(states), npsi_bad, min(400, len(states)),
                                             sum(1 for s in exp_states for d in exp_states[s].values() if d is None),
                                             ntight, len(tight_cls), time.time() - t0), flush=True)
    # F_i compatibility on a few vectors of weight alpha_i
    nFbad = 0
    rnd = random.Random(7)
    for s in states[:30]:
        toks = s.split()
        blk = [i for i, x in enumerate(toks) if not x.startswith("W")]
        if not blk:
            continue
        last = blk[-1]
        if last != len(toks) - 1:
            continue
        i = int(toks[last]) - 1
        z0 = state_vector(" ".join(toks[:-1]))
        lhs = psi(F_on(i, z0, 2))
        rhs = F_on(i, psi(z0), 2)
        if coords(lhs) != coords(rhs):
            nFbad += 1
    print("Psi(F_i z) = F_i Psi(z) on states ending with a black strand (first 30 states): failures %d" % nFbad,
          flush=True)
    out = {"case": case, "N": S.N, "dim": dim,
           "labels": [[list(e[0]), e[1], e[2], e[3], [list(r) for r in (S.Bf[e[0]][e[1]][2] if sum(e[0]) else ())]]
                      for e in ebasis],
           "V_lam": [list(x) for x in V.lam], "W_lam": [list(x) for x in W.lam],
           "E": Es, "env": {str(a): env[a] for a in env}, "terms": terms,
           "states": exp_states}
    fn = os.path.join(HERE, "R27_logs", "cb_%s.json" % case)
    json.dump(out, open(fn, "w"))
    print("written %s (%.1f s)" % (fn, time.time() - t0))


if __name__ == "__main__":
    main()
