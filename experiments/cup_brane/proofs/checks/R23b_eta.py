"""
R23b (referee of 23 round 2) -- INDEPENDENT recomputation of the hyperbolic stalks eta_{K,p} of 23 section 9.1,
by point counting over F_q, from the referee's own zero-fibre components (R23_data/zf_*.json, ideals computed by R23
with its own code), NOT from 23_hyp.py's local cone/blow-up formula.

    python3 R23b_eta.py A 4 | A 5 | D 4   [--maxJ M] [--only-2te] [--attracting] [--cmp 23_data/hyp_XX.json]

Definition used (23 section 9.1): cocharacter lambda, type A <lambda, eps_i> = i, type D <lambda, eps_i> = i - n - 1
(eps_{-i} = -eps_i).  R_p = repelling set of the fixed point p = {x : lim_{t -> oo} lambda(t) x = p}; it lies in the
T-stable chart at p and is computed here from the GLOBAL coordinates (Pluecker / quadric coordinates), see `cell_points`.
    eta_{K,p}(t) = sum_i dim H^i_c(K cap R_p ; IC(K)) t^i ,   IC(K) = C[dim K] on the smooth locus.
Point count (Grothendieck trace formula; IC(K) pointwise pure, hyperbolic localisation preserves purity (Braden
2003, Thm. 8), all classes even/Tate -- checked a posteriori: the counts are polynomials in q with non-negative integer
coefficients):  t^{dim K} eta(t) = C(t^2),  C(q) = sum_{x in (K cap R_p)(F_q)} ell_x(q),
ell_x = local IC stalk Poincare polynomial of K at x:  type A (rank-2 matroid variety K(L, pi)): (1+q)^{#blocks B,
|B| >= 2, with V|_B = 0};  type D (join K(F, H, pi)): prod over blocks B with y|_B = 0 of (1 + q^{|B|-1})
(standard: IC stalk of the cone over the Segre P^1 x P^{b-1} resp. over a smooth quadric of dim 2b-2, Kuenneth).
The block structure is read off R23's data: type A from the fixed set (a, b in one block iff e_a^e_b is not fixed),
type D from the quadratic generators of the ideal (atoms of their supports).  Membership in K: R23's ideal generators.
C(q) is interpolated from q = the first (dim K + 2) primes (odd primes in type D); the extra prime is a check.

--attracting: count over the attracting set instead (should give eta(1/t), Verdier duality + Braden).
Pure Python + numpy.
"""
import sys
import os
import json
import itertools
import re
from fractions import Fraction
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PRIMES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31]
ODD = [3, 5, 7, 11, 13, 17, 19, 23, 29, 31]
CHUNK = 1 << 21


def interp(xs, ys):
    """Lagrange interpolation over Q: coefficient list (low -> high)"""
    n = len(xs)
    coef = [Fraction(0)] * n
    for i in range(n):
        # basis polynomial
        num = [Fraction(1)]
        den = Fraction(1)
        for j in range(n):
            if j == i:
                continue
            num = [Fraction(0)] + num            # times x
            for k in range(len(num) - 1):
                num[k] -= xs[j] * num[k + 1]
            den *= (xs[i] - xs[j])
        for k in range(n):
            coef[k] += Fraction(ys[i]) * num[k] / den
    while len(coef) > 1 and coef[-1] == 0:
        coef.pop()
    return coef


def peval(coef, x):
    return sum(c * x ** k for k, c in enumerate(coef))


# ------------------------------------------------------------------ expressions of R23's ideals, evaluated on arrays
def compile_gens(gens):
    out = []
    for g in gens:
        e = g.replace("^", "**")
        out.append(compile(e, "<gen>", "eval"))
    return out


# ------------------------------------------------------------------ type A
def blocks_from_fixed_A(n, fixed):
    pairs = set(tuple(sorted(int(c) for c in p)) for p in fixed)
    nonloop = sorted(set(i for pr in pairs for i in pr))
    blk = []
    for i in nonloop:
        for B in blk:
            j = B[0]
            if tuple(sorted((i, j))) not in pairs:
                B.append(i)
                break
        else:
            blk.append([i])
    # consistency: i ~ j iff not fixed
    for B in blk:
        for i, j in itertools.combinations(B, 2):
            assert (i, j) not in pairs
    for B1, B2 in itertools.combinations(blk, 2):
        for i in B1:
            for j in B2:
                assert tuple(sorted((i, j))) in pairs, ("not an equivalence", fixed)
    return blk


def count_A(n, comp, p, q, attracting=False):
    a, b = sorted(int(c) for c in p)          # 1-based
    lam = {i: i for i in range(1, n + 1)}
    # chart coordinates: row a: e_a + sum x_i e_i, row b: e_b + sum y_i e_i (i not in {a, b}); weight of (r, i) = eps_i - eps_r
    coords = []
    for r in (a, b):
        for i in range(1, n + 1):
            if i in (a, b):
                continue
            w = lam[i] - lam[r]
            # repelling: <lambda, w> < 0 ; attracting: > 0
            if (w < 0) != attracting:
                coords.append((r, i))
    m = len(coords)
    blk = blocks_from_fixed_A(n, comp["fixed"])
    big = [B for B in blk if len(B) >= 2]
    gens = compile_gens(comp["ideal"])
    total = 0
    npts = q ** m
    for start in range(0, max(npts, 1), CHUNK):
        idx = np.arange(start, min(start + CHUNK, npts), dtype=np.int64)
        M = {}
        for r in (a, b):
            for i in range(1, n + 1):
                M[(r, i)] = np.zeros(len(idx), dtype=np.int64)
        M[(a, a)][:] = 1
        M[(b, b)][:] = 1
        rest = idx.copy()
        for c in coords:
            M[c] = rest % q
            rest //= q
        env = {}
        for i in range(1, n + 1):
            for j in range(i + 1, n + 1):
                env["p%d%d" % (i, j)] = (M[(a, i)] * M[(b, j)] - M[(a, j)] * M[(b, i)]) % q
        ok = np.ones(len(idx), dtype=bool)
        for g in gens:
            val = eval(g, {}, env)
            ok &= (np.asarray(val) % q == 0)
        # weight: product over blocks |B| >= 2 with V|_B = 0 of (1 + q)
        k = np.zeros(len(idx), dtype=np.int64)
        for B in big:
            z = np.ones(len(idx), dtype=bool)
            for i in B:
                z &= (M[(a, i)] % q == 0) & (M[(b, i)] % q == 0)
            k += z
        if not ok.any():
            continue
        kk = k[ok]
        cnt = Counter(kk.tolist())
        total += sum(c * (1 + q) ** e for e, c in cnt.items())
    return total, m


# ------------------------------------------------------------------ type D
def blocks_from_ideal_D(n, comp):
    quad = []
    lin = []
    for g in comp["ideal"]:
        vs = set(re.findall(r"y(m?)(\d+)", g))
        js = set(int(d) for _, d in vs)
        deg = max(len(re.findall(r"y", t)) for t in g.replace("-", "+").split("+") if t.strip())
        if deg >= 2:
            quad.append(js)
        else:
            lin.append(g)
    # atoms of the family of supports
    universe = set().union(*quad) if quad else set()
    atoms = {}
    for j in universe:
        sig = tuple(j in S for S in quad)
        atoms.setdefault(sig, []).append(j)
    blocks = [sorted(v) for v in atoms.values()]
    assert len(blocks) == len(quad), ("block parse", comp["ideal"])
    return blocks


def count_D(n, comp, p, q, attracting=False):
    k = int(p)
    lam = {}
    for i in range(1, n + 1):
        lam[i] = i - n - 1
        lam[-i] = -(i - n - 1)
    if not attracting:
        free = [l for l in lam if l not in (k, -k) and lam[l] < lam[k]]
        dep = (lam[-k] < lam[k])          # y_{-k} determined by the quadric, else 0
    else:
        free = [l for l in lam if l not in (k, -k) and lam[l] > lam[k]]
        dep = (lam[-k] > lam[k])
    m = len(free)
    blocks = blocks_from_ideal_D(n, comp)
    gens = compile_gens(comp["ideal"])
    total = 0
    npts = q ** m
    for start in range(0, max(npts, 1), CHUNK):
        idx = np.arange(start, min(start + CHUNK, npts), dtype=np.int64)
        Y = {l: np.zeros(len(idx), dtype=np.int64) for l in lam}
        Y[k][:] = 1
        rest = idx.copy()
        for l in free:
            Y[l] = rest % q
            rest //= q
        s = np.zeros(len(idx), dtype=np.int64)
        for j in range(1, n + 1):
            if j != abs(k):
                s += Y[j] * Y[-j]
        if dep:
            Y[-k] = (-s) % q          # y_k = 1
        quadric = (s + Y[k] * Y[-k]) % q
        ok = quadric == 0
        env = {}
        for j in range(1, n + 1):
            env["y%d" % j] = Y[j]
            env["ym%d" % j] = Y[-j]
        for g in gens:
            ok &= (np.asarray(eval(g, {}, env)) % q == 0)
        if not ok.any():
            continue
        w = np.ones(len(idx), dtype=object)
        wt = np.zeros(len(idx), dtype=np.int64)
        # weight as a polynomial in q: accumulate by pattern of vanishing blocks
        pat = np.zeros(len(idx), dtype=np.int64)
        for bi, B in enumerate(blocks):
            z = np.ones(len(idx), dtype=bool)
            for j in B:
                z &= (Y[j] % q == 0) & (Y[-j] % q == 0)
            pat |= (z.astype(np.int64) << bi)
        cnt = Counter(pat[ok].tolist())
        for pt, c in cnt.items():
            val = 1
            for bi, B in enumerate(blocks):
                if (pt >> bi) & 1:
                    val *= (1 + q ** (len(B) - 1))
            total += c * val
    return total, m


def eta_of(kind, n, comp, p, attracting=False):
    d = comp["dimK"]
    primes = (PRIMES if kind == "A" else ODD)[: d + 2]
    vals = []
    for q in primes:
        c, m = (count_A if kind == "A" else count_D)(n, comp, p, q, attracting)
        vals.append(c)
    coef = interp(primes[:-1], vals[:-1])
    check = peval(coef, primes[-1]) == vals[-1]
    integral = all(c.denominator == 1 and c >= 0 for c in coef)
    eta = Counter({2 * j - d: int(c) for j, c in enumerate(coef) if c})
    return eta, check, integral, m


def fmt(e):
    return " + ".join("%st^%d" % ("" if c == 1 else "%d" % c, k) for k, c in sorted(e.items())) or "0"


def main():
    kind, n = sys.argv[1], int(sys.argv[2])
    a = sys.argv
    maxJ = int(a[a.index("--maxJ") + 1]) if "--maxJ" in a else 99
    attracting = "--attracting" in a
    zfname = ("zf_A_2_%d.json" % n) if kind == "A" else ("zf_D_%d.json" % n)
    zf = json.load(open(os.path.join(HERE, "R23_data", zfname)))
    cmpf = a[a.index("--cmp") + 1] if "--cmp" in a else None
    author = None
    if cmpf:
        author = json.load(open(os.path.join(HERE, cmpf)))
    only2 = "--only-2te" in a
    N = 2 * (n - 2) if kind == "A" else 2 * n - 2
    # author's components keyed by (fixed set, dim)
    akey = {}
    if author:
        for c in author["comps"]:
            key = (tuple(sorted(c["per"])), c["dimK"])
            akey.setdefault(key, []).append(c)
    print("R23b_eta %s %d: %d components (R23 zero fibre); cocharacter as in 23 9.1; %s set" % (
        kind, n, len(zf), "ATTRACTING" if attracting else "repelling"))
    stats = Counter()
    bb_bad = 0
    for ci, comp in enumerate(zf):
        d = comp["dimK"]
        key = (tuple(sorted(comp["fixed"])), d)
        cands = akey.get(key, []) if author else []
        mine = {}
        for p in comp["fixed"]:
            # |J| of p
            if kind == "A":
                aa, bb = sorted(int(c) for c in p)
                Jp = (aa - 1) + (bb - 2)
            else:
                kk = int(p)
                Jp = (abs(kk) - 1) if kk > 0 else (2 * n - 1 - abs(kk))
            if Jp > maxJ:
                continue
            if only2 and author:
                if not any(len(c["per"][p][1]) == 1 and c["per"][p][1][0][1] == 2 for c in cands if p in c["per"]):
                    continue
            eta, check, integral, m = eta_of(kind, n, comp, p, attracting)
            assert m == (Jp if not attracting else N - Jp), (p, m, Jp)
            mine[p] = eta
            stats["pairs"] += 1
            stats["check_ok"] += check
            stats["integral_ok"] += integral
            auth = None
            if author:
                aut = [Counter({e: c for e, c in cc["per"][p][1]}) for cc in cands if p in cc["per"]]
                if attracting:
                    aut = [Counter({-e: c for e, c in x.items()}) for x in aut]
                if aut:
                    if any(x == eta for x in aut):
                        stats["agree"] += 1
                        auth = "agree"
                    else:
                        stats["DISAGREE"] += 1
                        auth = "DISAGREE author %s" % [fmt(x) for x in aut]
            if sum(eta.values()) > 1 or auth != "agree":
                print("  K#%-3d dim %d fixed %-40s p=%-4s |J|=%d  eta = %-22s  interp-check %s integral %s  %s" % (
                    ci, d, ",".join(comp["fixed"]), p, Jp, fmt(eta), check, integral, auth))
            if len(eta) == 1 and list(eta.values())[0] == 2:
                stats["2t^e"] += 1
        # BB: sum over all fixed points = t^{-d} IP(K)(t^2) must be palindromic of degree d (in s)
        if len(mine) == len(comp["fixed"]):
            tot = Counter()
            for e in mine.values():
                tot.update(e)
            ip = [tot.get(2 * j - d, 0) for j in range(d + 1)]
            pal = ip == ip[::-1] and all(x > 0 for x in ip) and set(tot) <= set(2 * j - d for j in range(d + 1))
            if author and cands:
                ok = any(list(c["ip"]) == ip for c in cands)
            else:
                ok = pal
            if not (pal and ok):
                bb_bad += 1
                print("  BB/IP problem K#%d: %s (author %s)" % (ci, ip, [c["ip"] for c in cands]))
            stats["bb_checked"] += 1
    print("summary: %s; BB/IP failures %d" % (dict(stats), bb_bad))


if __name__ == "__main__":
    main()
