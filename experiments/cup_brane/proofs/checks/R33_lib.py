#!/usr/bin/env python3
"""
R33 (referee of 33) -- independent library.  No import of 33_lib, 29_lib, 27_cb_lib or any other project code.

What it computes, and how (deliberately by a DIFFERENT method than 33_lib):
  * Cartan data (Bourbaki labels 1..n), positive roots, omega_k and nu = omega + omega* (exact fractions).
  * Good Lyndon words by Leclerc's recursion (math/0209133, Prop. 25):  l(b) = max{ l(b1) l(b2) : b1+b2 = b, l(b1) < l(b2) }.
  * UNGRADED cuspidal characters d(u) = dim e(u) L_gamma, WITHOUT Leclerc's algorithm and without quantum shuffles:
      the space  K = { E : words of content gamma -> Q | E satisfies the classical (q = 1) Serre relations and E(u) = 0
      for every word u > l(gamma) }  is computed as a null space modulo a large prime P (sparse Gaussian elimination,
      E constant on commutation classes).  ch L_gamma specialised at q = 1 lies in K (Serre relations specialise;
      max word l(gamma): KR Lemma 6.4/Thm 7.2).  If dim K = 1 (checked), d is proportional to the null vector v, and
      the scalar is fixed by an extremal word: for an irreducible M and eps = eps_i(M) (largest a with a word of M
      ending in i^a), the words ending in i^eps carry  (e~_i^eps M) [x] L(i^eps),  dim L(i^eps) = eps!  (Khovanov-Lauda;
      crystal operators); iterating from the right gives a word u with d(u) = prod of the eps! (and likewise from the
      left).  Both normalisations are computed and must agree.  Finally d is lifted to Z and re-checked EXACTLY over Z
      (all Serre relations, d >= 0, d(u)/u! integral).
    dim K = 1 together with d(l(gamma)) != 0 also re-proves, for that case, that l(gamma) is the smallest good word of
    content gamma (if another good word g < l(gamma) existed, the b*_g would give dim K >= 2).
  * Pattern vectors, the root-power count of 33 Lemma 33.7 (implemented from the formula), and a brute-force shuffle
    count (sum over ordered set partitions, KL shuffle lemma at q = 1) for small cases, to test the formula.
"""
import itertools
from fractions import Fraction
from math import factorial
from collections import defaultdict

PRIME = (1 << 61) - 1


# ----------------------------------------------------------------------------------------------------- root data
def cartan(t, n):
    """Bourbaki: A chain; D chain 1..n-1 with n attached to n-2; E 1-3-4-5-6-7-8 with 2 attached to 4."""
    if t == "A":
        E = [(i, i + 1) for i in range(1, n)]
    elif t == "D":
        E = [(i, i + 1) for i in range(1, n - 1)] + [(n - 2, n)]
    elif t == "E":
        E = [(1, 3), (3, 4), (4, 5), (2, 4)] + [(k, k + 1) for k in range(5, n)]
    else:
        raise ValueError(t)
    C = {(i, j): (2 if i == j else 0) for i in range(1, n + 1) for j in range(1, n + 1)}
    for a, b in E:
        C[a, b] = C[b, a] = -1
    return C


def positive_roots(C, n):
    """closure of simple roots under adding a simple root with (r, alpha_i) = -1 (simply laced)"""
    simple = [tuple(int(j == i) for j in range(1, n + 1)) for i in range(1, n + 1)]
    roots, fr = set(simple), list(simple)
    while fr:
        new = []
        for r in fr:
            for i in range(1, n + 1):
                if sum(r[j - 1] * C[j, i] for j in range(1, n + 1)) == -1:
                    s = tuple(r[j - 1] + int(j == i) for j in range(1, n + 1))
                    if s not in roots:
                        roots.add(s)
                        new.append(s)
        fr = new
    # sanity: every root has norm 2
    for r in roots:
        assert sum(r[i - 1] * C[i, j] * r[j - 1] for i in range(1, n + 1) for j in range(1, n + 1)) == 2
    return sorted(roots, key=lambda r: (sum(r), r))


def fundamental(C, n, k):
    """omega_k in simple-root coordinates (C symmetric): solve C x = e_k by Gauss-Jordan over Q"""
    M = [[Fraction(C[i, j]) for j in range(1, n + 1)] + [Fraction(int(i == k))] for i in range(1, n + 1)]
    for c in range(n):
        p = next(r for r in range(c, n) if M[r][c] != 0)
        M[c], M[p] = M[p], M[c]
        pv = M[c][c]
        M[c] = [x / pv for x in M[c]]
        for r in range(n):
            if r != c and M[r][c] != 0:
                f = M[r][c]
                M[r] = [x - f * y for x, y in zip(M[r], M[c])]
    return tuple(M[i][n] for i in range(n))


def dual_index(t, n, k):
    """omega_k^* = -w_0 omega_k"""
    if t == "A":
        return n + 1 - k
    if t == "D":
        if n % 2 == 1 and k in (n - 1, n):
            return 2 * n - 1 - k
        return k
    if t == "E":
        if n == 6:
            return {1: 6, 6: 1, 3: 5, 5: 3}.get(k, k)
        return k
    raise ValueError(t)


def minuscule(t, n):
    if t == "A":
        return list(range(1, n + 1))
    if t == "D":
        return [1, n - 1, n]
    if t == "E":
        return {6: [1, 6], 7: [7], 8: []}[n]
    raise ValueError(t)


def nu_of(t, n, k):
    C = cartan(t, n)
    a, b = fundamental(C, n, k), fundamental(C, n, dual_index(t, n, k))
    nu = [x + y for x, y in zip(a, b)]
    assert all(x.denominator == 1 for x in nu), nu
    return tuple(int(x) for x in nu)


def leq(a, b):
    return all(x <= y for x, y in zip(a, b))


# ----------------------------------------------------------------------------------------------------- words, Lyndon
class Order:
    def __init__(self, order):
        self.order = tuple(order)
        self.rk = {x: i for i, x in enumerate(order)}

    def key(self, w):
        return tuple(self.rk[x] for x in w)

    def lt(self, u, v):
        return self.key(u) < self.key(v)

    def is_lyndon(self, w):
        k = self.key(w)
        return len(k) > 0 and all(k < k[j:] for j in range(1, len(k)))


def good_lyndon(C, n, roots, O):
    """Leclerc Prop. 25 recursion; returns dict root -> word (tuple of letters)"""
    lyn = {}
    rs = set(roots)
    for r in sorted(roots, key=sum):
        if sum(r) == 1:
            lyn[r] = (r.index(1) + 1,)
            continue
        best = None
        for b1 in roots:
            if sum(b1) >= sum(r):
                continue
            b2 = tuple(x - y for x, y in zip(r, b1))
            if b2 not in rs:
                continue
            u, v = lyn[b1], lyn[b2]
            if O.lt(u, v):
                w = u + v
                if best is None or O.lt(best, w):
                    best = w
        assert best is not None and O.is_lyndon(best), (r, best)
        lyn[r] = best
    assert len(set(lyn.values())) == len(lyn)
    return lyn


def runs(w):
    out = []
    for x in w:
        if out and out[-1][0] == x:
            out[-1][1] += 1
        else:
            out.append([x, 1])
    return [(x, a) for x, a in out]


def fact_runs(w):
    p = 1
    for _, a in runs(w):
        p *= factorial(a)
    return p


def letterwise(w, m):
    return tuple(x for x in w for _ in range(m))


def content(w, n):
    c = [0] * n
    for x in w:
        c[x - 1] += 1
    return tuple(c)


# ----------------------------------------------------------------------------------------------------- linear algebra mod P
def nullspace_modp(rows, nvar, P=PRIME):
    """rows: list of dict var -> int.  Returns a basis of the null space (list of dict var -> int mod P)."""
    piv = {}            # pivot var -> row (dict), row normalised with coefficient 1 at pivot, reduced w.r.t. other pivots lazily
    order = []
    for r in rows:
        r = {v: c % P for v, c in r.items() if c % P}
        # reduce by existing pivots
        while r:
            pv = None
            for v in r:
                if v in piv:
                    pv = v
                    break
            if pv is None:
                break
            c = r[pv]
            for v, cc in piv[pv].items():
                r[v] = (r.get(v, 0) - c * cc) % P
                if r[v] == 0:
                    del r[v]
        if not r:
            continue
        v0 = min(r)
        inv = pow(r[v0], P - 2, P)
        r = {v: c * inv % P for v, c in r.items()}
        # eliminate v0 from existing pivot rows
        for pv, pr in piv.items():
            if v0 in pr:
                c = pr[v0]
                for v, cc in r.items():
                    pr[v] = (pr.get(v, 0) - c * cc) % P
                    if pr[v] == 0:
                        del pr[v]
        piv[v0] = r
        order.append(v0)
    free = [v for v in range(nvar) if v not in piv]
    basis = []
    for f in free:
        sol = {f: 1}
        for pv, pr in piv.items():
            c = pr.get(f, 0)
            if c:
                sol[pv] = (-c) % P
        # pivot rows are fully reduced w.r.t. other pivots, so this is exact
        basis.append(sol)
    return basis


def lift(x, P=PRIME):
    x %= P
    return x if x <= P // 2 else x - P


# ----------------------------------------------------------------------------------------------------- cuspidal characters
def words_of_content(c, letters):
    """all words with the given content (dict letter -> multiplicity)"""
    n = sum(c.values())
    out = []
    cur = []
    cnt = dict(c)

    def rec():
        if len(cur) == n:
            out.append(tuple(cur))
            return
        for x in letters:
            if cnt[x]:
                cnt[x] -= 1
                cur.append(x)
                rec()
                cur.pop()
                cnt[x] += 1
    rec()
    return out


def cusp_char_q1(C, n, O, gamma, l, check=True):
    """ungraded character of the cuspidal module L_gamma (alphabet order O, good Lyndon word l), by the null-space
    method described in the module docstring.  Returns dict word -> positive int (support only), and info dict."""
    letters = [i + 1 for i in range(n) if gamma[i]]
    cdict = {i + 1: gamma[i] for i in range(n) if gamma[i]}
    allw = words_of_content(cdict, sorted(letters, key=lambda x: O.rk[x]))
    lk = O.key(l)
    big = set(w for w in allw if O.key(w) > lk)
    # commutation classes (union-find over ALL words of the content)
    idx = {w: i for i, w in enumerate(allw)}
    parent = list(range(len(allw)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for w in allw:
        for p in range(len(w) - 1):
            a, b = w[p], w[p + 1]
            if a != b and C[a, b] == 0:
                w2 = w[:p] + (b, a) + w[p + 2:]
                ra, rb = find(idx[w]), find(idx[w2])
                if ra != rb:
                    parent[ra] = rb
    zero_cls = set(find(idx[w]) for w in big)
    cls_var = {}
    for w in allw:
        rc = find(idx[w])
        if rc not in zero_cls and rc not in cls_var:
            cls_var[rc] = len(cls_var)
    var = lambda w: cls_var.get(find(idx[w]))
    # three-term Serre relations (q = 1):  E(x iij y) - 2 E(x iji y) + E(x jii y) = 0 for (a_i, a_j) = -1
    rows = []
    seen = set()
    for w in allw:
        if var(w) is None:
            continue
        for p in range(len(w) - 2):
            t3 = w[p:p + 3]
            for i in set(t3):
                js = [x for x in t3 if x != i]
                if len(js) != 1 or t3.count(i) != 2:
                    continue
                j = js[0]
                if C[i, j] != -1:
                    continue
                key = (w[:p], w[p + 3:], i, j)
                if key in seen:
                    continue
                seen.add(key)
                r = defaultdict(int)
                for coef, mid in ((1, (i, i, j)), (-2, (i, j, i)), (1, (j, i, i))):
                    v = var(w[:p] + mid + w[p + 3:])
                    if v is not None:
                        r[v] += coef
                r = {v: c for v, c in r.items() if c}
                if r:
                    rows.append(r)
    basis = nullspace_modp(rows, len(cls_var))
    info = {"words": len(allw), "classes_nonzero": len(cls_var), "relations": len(rows), "nullity": len(basis)}
    if len(basis) != 1:
        return None, info
    vec = basis[0]
    vword = {}
    for w in allw:
        v = var(w)
        if v is not None and vec.get(v, 0):
            vword[w] = vec[v]
    # normalisation by extremal words (right-greedy and left-greedy)
    def greedy(vw, side):
        cur = dict(vw)
        u = ()
        tot_fact = 1
        while True:
            if not cur:
                break
            if all(len(w) == 0 for w in cur):
                break
            best = None
            for i in sorted(set(x for w in cur for x in w), key=lambda x: O.rk[x]):
                e = 0
                for w in cur:
                    k = 0
                    if side == "R":
                        while k < len(w) and w[len(w) - 1 - k] == i:
                            k += 1
                    else:
                        while k < len(w) and w[k] == i:
                            k += 1
                    e = max(e, k)
                if e > 0:
                    best = (i, e)
                    break
            i, e = best
            new = {}
            for w, c in cur.items():
                if side == "R":
                    if len(w) >= e and w[len(w) - e:] == (i,) * e:
                        new[w[:len(w) - e]] = c
                else:
                    if w[:e] == (i,) * e:
                        new[w[e:]] = c
            cur = new
            u = (((i,) * e) + u) if side == "R" else (u + (i,) * e)
            tot_fact *= factorial(e)
        assert u in vw, (u, side)
        return u, tot_fact
    uR, fR = greedy(vword, "R")
    uL, fL = greedy(vword, "L")
    assert fR == fact_runs(uR) and fL == fact_runs(uL)
    # scalar c with c * v(uR) = fR  (mod P)
    cR = fR * pow(vword[uR], PRIME - 2, PRIME) % PRIME
    cL = fL * pow(vword[uL], PRIME - 2, PRIME) % PRIME
    info["extremal_right"], info["extremal_left"] = uR, uL
    info["normalisations_agree"] = (cR == cL)
    d = {w: lift(c * cR) for w, c in vword.items()}
    info["kappa1"] = d.get(l, 0)
    if check:
        # exact checks over Z
        assert all(x > 0 for x in d.values()), "negative or zero value after lifting"
        assert max(d, key=O.key) == l, ("max word", max(d, key=O.key), l)
        for w in d:
            assert d[w] % fact_runs(w) == 0, ("integrality", w, d[w])
        g = lambda w: d.get(w, 0)
        for w in d:
            for p in range(len(w) - 1):
                a, b = w[p], w[p + 1]
                if a != b and C[a, b] == 0:
                    assert g(w) == g(w[:p] + (b, a) + w[p + 2:]), ("commutation", w)
            for p in range(len(w) - 2):
                t3 = w[p:p + 3]
                for i in set(t3):
                    if t3.count(i) == 2:
                        j = [x for x in t3 if x != i][0]
                        if C[i, j] == -1:
                            s = (g(w[:p] + (i, i, j) + w[p + 3:]) - 2 * g(w[:p] + (i, j, i) + w[p + 3:])
                                 + g(w[:p] + (j, i, i) + w[p + 3:]))
                            assert s == 0, ("Serre", w, p)
        info["exact_checks"] = True
    return d, info


# ----------------------------------------------------------------------------------------------------- pattern vectors / counts
def pattern_vectors(d, l):
    """all c in N^b (b = len l, since runs of l have length 1 when kappa = 1; handled generally) with x^c a word of d"""
    R = runs(l)
    xs = [x for x, _ in R]
    a = tuple(k for _, k in R)
    b = len(xs)
    pat = set()

    def parse(u, k, acc):
        if k == b:
            if not u:
                pat.add(tuple(acc))
            return
        j = 0
        while True:
            parse(u[j:], k + 1, acc + [j])
            if j < len(u) and u[j] == xs[k]:
                j += 1
            else:
                break
    for u in d:
        parse(u, 0, [])
    return a, xs, pat


def xword(xs, c):
    return tuple(x for x, k in zip(xs, c) for _ in range(k))


def root_power_count_formula(d, l, m):
    """33 Lemma 33.7:  dim e(l<m>) L^{o m} = sum over m-tuples in Pat with sum m*a of
       prod_k (m a_k)! / prod_{t,k} c_k^(t)!  *  prod_t d(x^{c^(t)})   (implemented independently)"""
    a, xs, pat = pattern_vectors(d, l)
    b = len(a)
    pat = sorted(pat)
    target = tuple(m * x for x in a)
    total = 0
    # multisets of size m from pat (ordered tuples counted via multinomial over the multiset)
    for combo in itertools.combinations_with_replacement(range(len(pat)), m):
        s = tuple(sum(pat[i][k] for i in combo) for k in range(b))
        if s != target:
            continue
        # number of ordered tuples giving this multiset
        mult = factorial(m)
        for i in set(combo):
            mult //= factorial(combo.count(i))
        term = 1
        for k in range(b):
            term *= factorial(m * a[k])
        den = 1
        for i in combo:
            for k in range(b):
                den *= factorial(pat[i][k])
        num = term
        for i in combo:
            num *= d[xword(xs, pat[i])]
        assert (num * mult) % den == 0
        total += num * mult // den
    return total


def shuffle_count_bruteforce(d, v, m):
    """dim e(v) L^{o m} at q = 1 by brute force: ordered set partitions of positions into m blocks of size h"""
    h = len(next(iter(d)))
    pos = list(range(len(v)))

    def rec(rem, k):
        if k == m - 1:
            return d.get(tuple(v[p] for p in rem), 0)
        tot = 0
        for S in itertools.combinations(rem, h):
            w = tuple(v[p] for p in S)
            x = d.get(w, 0)
            if x:
                rest = [p for p in rem if p not in S]
                tot += x * rec(rest, k + 1)
        return tot
    return rec(pos, 0)


def is_vertex_exact(pat, a):
    """a is an extreme point of conv(pat): a is not a convex combination of the other points.
    Exact test for small sets: search for a strictly separating integer functional by LP via fractions (simplex-free
    method: a is extreme iff for the cone of differences D = {c - a}, 0 is not in conv(D minus {0}); use Fourier-Motzkin
    free test by checking all subsets of size <= dim+1 (Caratheodory) for an exact convex combination)."""
    others = [tuple(Fraction(x) for x in c) for c in pat if tuple(c) != tuple(a)]
    if not others:
        return True
    dim = len(a)
    A = tuple(Fraction(x) for x in a)
    for k in range(1, min(len(others), dim + 1) + 1):
        for S in itertools.combinations(others, k):
            # solve sum lam_s s = A, sum lam_s = 1, lam >= 0 ; k unknowns, dim+1 equations (least squares exact via
            # Gaussian elimination on the augmented system)
            M = [[S[s][r] for s in range(k)] + [A[r]] for r in range(dim)] + [[Fraction(1)] * k + [Fraction(1)]]
            rowsM = len(M)
            piv_cols = []
            rr = 0
            for c in range(k):
                p = next((r for r in range(rr, rowsM) if M[r][c] != 0), None)
                if p is None:
                    continue
                M[rr], M[p] = M[p], M[rr]
                pv = M[rr][c]
                M[rr] = [x / pv for x in M[rr]]
                for r in range(rowsM):
                    if r != rr and M[r][c] != 0:
                        f = M[r][c]
                        M[r] = [x - f * y for x, y in zip(M[r], M[rr])]
                piv_cols.append(c)
                rr += 1
            # consistency
            if any(all(M[r][c] == 0 for c in range(k)) and M[r][k] != 0 for r in range(rowsM)):
                continue
            if len(piv_cols) < k:
                continue   # non-unique; a smaller subset will witness (Caratheodory with affinely independent points)
            lam = [Fraction(0)] * k
            for r, c in enumerate(piv_cols):
                lam[c] = M[r][k]
            if all(x >= 0 for x in lam):
                return False
    return True
