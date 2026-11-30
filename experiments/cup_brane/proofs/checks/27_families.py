"""
27 -- closed formulas for the terms in the three families with a combinatorial model:
   sl_{n+1} omega_1 (P^n), D_n omega_1 (quadric Q^{2n-2}), sl_n omega_2 (Gr(2,n)),
compared type by type (as multisets of Ext polynomials) and by totals with front 26's data (26_data/terms_CASE.json).

  * P^n:    types b in {0,1}^{n+1} \\ 0, Ext = t^{n+1-|b|} [|b|]_{t^2}                                (21 Prop. 2.2, proved)
            total (1+t)^n [n+1]_t                                                                   (proved here, 27 Prop. 27.2)
  * Q^{2n-2}: types (F, H, signs on H, pi) with pi a composition of P = [n] \\ (F u H) into consecutive runs of size >= 2,
            max F < min P;  Ext = t^{N - d} [h+p]_{t^2} prod_B (1 + t^{2(|B|-1)}),  d = h + 2p - m - 1, N = 2n-2
            (23 section 4 model + Lemma 4.2; the product form is Lemma 27.3, proved here)
            total T_n(t) = sum_{h,p} C(n,h) 2^h t^{2n-1-h-2p} [h+p]_{t^2} c_p(t),
            sum_p c_p(t) x^p = 1 / (1 - sum_{b>=2} t (1 + t^{2b-2}) x^b)
  * Gr(2,n): 23 section 3 model (aligned rank-2 matroid strata), IP by Lemma 3.3 (recursion) and by the closed product
            formula of Lemma 27.4 (tested here against the recursion).

    python3 27_families.py            (all checks; prints a table)
"""
import sys, os, json, itertools, importlib.util
from math import comb
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("lib27", os.path.join(HERE, "27_lib.py"))
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)

padd, pmul, trim = L.poly_add, L.poly_mul, L.trim


def qint(m):                 # [m]_s as list in s
    return [1] * m if m > 0 else []


def in_t2(p_s, shift):       # p(s) with s = t^2, times t^shift -> list in t
    out = [0] * (shift + 2 * max(len(p_s) - 1, 0) + 1)
    for i, a in enumerate(p_s):
        out[shift + 2 * i] += a
    return trim(out)


# ---------------------------------------------------------------- P^n
def types_Pn(n):
    res = []
    for k in range(1, n + 2):
        for _ in range(comb(n + 1, k)):
            res.append(in_t2(qint(k), n + 1 - k))
    return res


# ---------------------------------------------------------------- quadric
def compositions_ge2(p):
    if p == 0:
        yield []
        return
    for b in range(2, p + 1):
        for rest in compositions_ge2(p - b):
            yield [b] + rest


def ext_Q(n, h, blocks):
    p = sum(blocks)
    m = len(blocks)
    d = h + 2 * p - m - 1
    N = 2 * n - 2
    ip = qint(h + p)
    for b in blocks:
        f = [0] * b
        f[0] += 1
        f[b - 1] += 1
        ip = pmul(ip, f)
    assert trim(ip) == ip_Q_lemma42(h, blocks), (h, blocks)      # Lemma 27.3 (product form) = 23 Lemma 4.2
    return in_t2(trim(ip), N - d), d


def ip_Q_lemma42(h, blocks):
    """23 Lemma 4.2 verbatim: IP = sum_k l_k s^k [d - 2k + 1]"""
    p = sum(blocks); m = len(blocks); d = h + 2 * p - m - 1
    ell = [1]
    for b in blocks:
        f = [0] * b; f[0] += 1; f[b - 1] += 1
        ell = pmul(ell, f)
    ip = []
    for k, lk in enumerate(ell):
        if lk:
            ip = padd(ip, [0] * k + [lk * x for x in qint(d - 2 * k + 1)])
    return trim(ip)


def types_Q(n):
    res = []
    for h in range(0, n + 1):
        for p in range(0, n - h + 1):
            if h == 0 and p == 0:
                continue
            mult = comb(n, h) * 2 ** h      # positions of H (F before P is forced), signs on H
            for bl in compositions_ge2(p):
                e, d = ext_Q(n, h, bl)
                res.extend([e] * mult)
    return res


def total_Q_closed(n):
    """the double-sum closed formula for the total"""
    N = 2 * n - 2
    # c_p(t) = sum over compositions of p into parts >= 2 of prod t (1 + t^{2b-2})
    c = {0: [1]}
    for p in range(1, n + 1):
        acc = []
        for b in range(2, p + 1):
            f = [0] * (2 * b - 1 + 1)
            f[1] += 1
            f[2 * b - 1] += 1
            acc = padd(acc, pmul(f, c[p - b]))
        c[p] = trim(acc)
    tot = []
    for h in range(0, n + 1):
        for p in range(0, n - h + 1):
            if (h, p) == (0, 0) or not c[p]:
                continue
            # t^{2n-1-h-2p} [h+p]_{t^2} c_p(t); the exponent 2n-1-h-2p can be -1 (cover), c_p has t^m, m >= 1
            term = pmul(in_t2(qint(h + p), 0), c[p])
            sh = 2 * n - 1 - h - 2 * p
            if sh >= 0:
                term = [0] * sh + term
            else:
                assert all(x == 0 for x in term[:-sh])
                term = term[-sh:]
            tot = padd(tot, [comb(n, h) * 2 ** h * x for x in term])
    return trim(tot)


# ---------------------------------------------------------------- Gr(2,n)
def setparts(s):
    s = list(s)
    if not s:
        yield []
        return
    a = s[0]
    for p in setparts(s[1:]):
        for i in range(len(p)):
            yield p[:i] + [[a] + p[i]] + p[i + 1:]
        yield [[a]] + p


def aligned(blocks):
    big = [b for b in blocks if len(b) >= 2]
    return all(max(b) < min(c) or max(c) < min(b) for b, c in itertools.combinations(big, 2))


def gauss2(m):               # [m choose 2]_s
    out = [0] * (2 * (m - 2) + 1) if m >= 2 else []
    for i in range(m):
        for j in range(i + 1, m):
            out[i + j - 1] += 1
    return trim(out)


from functools import lru_cache


@lru_cache(maxsize=None)
def ip_gr2_rec(sizes):
    """23 Lemma 3.3: IP = [Gr(2,m)] prod [b_j] - sum_{J'} IP(pi \\ J') prod_{j in J'} s^2 [b_j - 2]"""
    sizes = tuple(sorted(sizes))
    m = len(sizes)
    base = gauss2(m)
    for b in sizes:
        base = pmul(base, qint(b))
    big = [j for j, b in enumerate(sizes) if b >= 3]
    corr = []
    for r in range(1, len(big) + 1):
        for Jp in itertools.combinations(big, r):
            if m - r < 2:
                continue
            rest = tuple(b for j, b in enumerate(sizes) if j not in Jp)
            term = list(ip_gr2_rec(rest))
            for j in Jp:
                term = pmul(term, [0, 0] + qint(sizes[j] - 2))
            corr = padd(corr, term)
    return tuple(trim(padd(base, [-x for x in corr])))


def types_gr2(n):
    res = []
    shapes = Counter()
    for r in range(0, n + 1):
        for Lp in itertools.combinations(range(1, n + 1), r):
            Nset = [i for i in range(1, n + 1) if i not in Lp]
            for pi in setparts(Nset):
                if len(pi) < 2 or not aligned(pi):
                    continue
                m = len(pi)
                d = len(Nset) + m - 4
                ip = list(ip_gr2_rec(tuple(len(b) for b in pi)))
                assert len(ip) == d + 1, (pi, ip, d)
                res.append(in_t2(ip, 2 * (n - 2) - d))
                shapes[tuple(sorted(len(b) for b in pi))] += 1
    return res, shapes


# ---------------------------------------------------------------- comparison with front 26
def observed(case):
    d, exts = L.load_terms(case)
    return [trim(e) for e in exts]


def totals(lst):
    tot = []
    for e in lst:
        tot = padd(tot, e)
    return trim(tot)


def cmp(name, model, case):
    obs = observed(case)
    cm = Counter(tuple(e) for e in model)
    co = Counter(tuple(e) for e in obs)
    ok = cm == co
    print("%-10s model types %5d summands %6d | 26 data types %5d summands %6d | multiset of Ext polynomials %s"
          % (name, len(model), sum(map(sum, model)), len(obs), sum(map(sum, obs)), "EQUAL" if ok else "DIFFERENT"))
    return ok


if __name__ == "__main__":
    print("== P^n: total (1+t)^n [n+1]_t")
    for n in range(1, 9):
        tl = totals(types_Pn(n))
        closed = trim(pmul([comb(n, i) for i in range(n + 1)], [1] * (n + 1)))
        print("  n=%d types %d total %d  closed form %s" % (n, len(types_Pn(n)), sum(tl), "EQUAL" if tl == closed else "DIFF"))
    print("== Q^{2n-2} (D_n omega_1)")
    for n, case in [(4, "D4_w1"), (5, "D5_w1"), (6, "D6_w1")]:
        mod = types_Q(n)
        cmp("D%d_w1" % n, mod, case)
        print("   closed-form total = model total:", total_Q_closed(n) == totals(mod), total_Q_closed(n))
    for n in range(3, 11):
        mod_tot = total_Q_closed(n)
        print("  D_%d omega_1: types %d, summands %d, terms %s" % (n, len(types_Q(n)) if n <= 8 else -1, sum(mod_tot), mod_tot))
    print("== Gr(2,n) (sl_n omega_2)")
    for n, case in [(4, "A3_w2"), (5, "A4_w2"), (6, "A5_w2")]:
        mod, sh = types_gr2(n)
        cmp("A%d_w2" % (n - 1), mod, case)
