"""
38 -- helpers for the tests of front 38 (statements (a), (b)).  Imports R32_lib read-only (the referee's independent
polynomial representation, 01 Def. A.2, right action, validated against klrw in R32 §2.0).

Conventions (R32_lib): an operator is {pi: c}: f |-> sum_pi c * f^pi, f^pi(y) = f(y_{pi(0)}, ...); for a word, pi is
the bijection of the diagram (strand at position p ends at pi(p)).  Classes modulo S_s (inputs symmetric in the runs
of s): R32_lib.Rep.sym (representative: images sorted inside every run).
"""
import os
import sys
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R32_lib as L  # noqa: E402


def run_minimal(s, t, sigma):
    """run-minimal representative of the S_t x S_s double coset of the colour-preserving bijection sigma: s -> t"""
    rs, rt = L.runs(s), L.runs(t)
    rid_s, rid_t = L.run_id(s), L.run_id(t)
    n = len(s)
    m = defaultdict(int)
    for p in range(n):
        if s[p] > 0:
            m[(rid_s[p], rid_t[sigma[p]])] += 1
    d = [None] * n
    for p in range(n):
        if s[p] < 0:
            d[p] = sigma[p]
    for ks, (c, p0, ln) in enumerate(rs):
        k = 0
        for kt, (c2, q0, ln2) in enumerate(rt):
            if c2 != c:
                continue
            off = sum(m[(i2, kt)] for i2 in range(ks))
            for x in range(m[(ks, kt)]):
                d[p0 + k] = q0 + off + x
                k += 1
    return tuple(d)


def bruhat_leq(u, w):
    """u <= w in the Bruhat order of S_n (one-line notation u(p)); tableau criterion"""
    n = len(u)
    for i in range(n):
        for k in range(n):
            if sum(1 for j in range(i + 1) if u[j] >= k) > sum(1 for j in range(i + 1) if w[j] >= k):
                return False
    return True


def same_colour_inversions(s, d):
    n = len(s)
    return [(p, q) for p in range(n) for q in range(p + 1, n) if s[p] > 0 and s[p] == s[q] and d[p] > d[q]]


def components(pairs):
    par = {}

    def find(x):
        while par.get(x, x) != x:
            x = par[x]
        return x
    for p, q in pairs:
        a, b = find(p), find(q)
        if a != b:
            par[a] = b
    comps = defaultdict(list)
    for x in set(x for pq in pairs for x in pq):
        comps[find(x)].append(x)
    return [sorted(v) for v in comps.values()]


def top_coefficient(R, s, d):
    """coefficient of the substitution d in the operator of psi_d (any reduced word): product over the pairs inverted
    by d of the top coefficient of the letter, in final variables: +r_c/(y_{d(p)} - y_{d(q)}) for a same-colour pair
    p < q (p the left strand before the crossing; the letter's coefficient -r_c/(y_j - y_{j+1}) is transported by the
    later letters, which send position j -- now holding q -- to d(q)); for a different-colour pair: 1 if the crossing
    goes up in the colour order (key of the left strand < key of the right strand), else Q of the target pair (q, p)
    at the final variables (y_{d(q)}, y_{d(p)})."""
    y = R.y
    out = R.one
    n = len(s)
    for p in range(n):
        for q in range(p + 1, n):
            if d[p] > d[q]:
                a, b = s[p], s[q]
                if a > 0 and a == b:
                    out *= R.r(a) / (y[d[p]] - y[d[q]])
                elif R.key(a) > R.key(b):
                    # after the crossing: q on the left (ends at d[q]), p on the right (ends at d[p])
                    out *= R.Q(b, a, y[d[q]] if b > 0 else None, y[d[p]] if a > 0 else None)
    return out


def restrict(R, F, comps):
    """restriction of the rational function F to Lambda = {y constant on every component}: substitute y_x -> y_{min C}.
    Raises ZeroDivisionError if F is not regular at the generic point of Lambda."""
    from sage.all import ZZ  # noqa: F401
    rep = list(range(R.L))
    for C in comps:
        for x in C:
            rep[x] = C[0]
    imgs = [R.R.gen(rep[q]) for q in range(R.L)] + list(R.R.gens()[R.L:])
    num = F.numerator()(imgs)
    den = F.denominator()(imgs)
    if den == 0:
        raise ZeroDivisionError("not regular on Lambda")
    return R.F(num) / R.F(den)


def delta_Lambda(R, comps):
    out = R.one
    for C in comps:
        for i in range(len(C)):
            for j in range(i + 1, len(C)):
                out *= (R.y[C[i]] - R.y[C[j]])
    return out


def rho(R, F, comps):
    """rho_Lambda(F) = (Delta_Lambda F)|_Lambda"""
    return restrict(R, delta_Lambda(R, comps) * F, comps)


def sign_of(perm_on_positions, comps):
    """sign of the permutation of the component positions (product of the signs on each component)"""
    sg = 1
    for C in comps:
        img = [perm_on_positions[x] for x in C]
        idx = [C.index(v) for v in img]
        inv = sum(1 for i in range(len(idx)) for j in range(i + 1, len(idx)) if idx[i] > idx[j])
        sg *= (-1) ** inv
    return sg
