"""
R35 -- self-test of the referee's own representation (R35_lib) before any use:
 (1) the relations of CONVENTIONS.md §3 (all parameters kept), on random polynomials, at states of sl_6 w3 / D_5 w5 type;
     negative control: the braid defect with the wrong sign must fail;
 (2) the run idempotents g_s of R35_lib (applied without r) equal the STORED idempotents of whole types (klrw elements,
     json, all parameters kept) on random NON-symmetric polynomials (so as elements, by faithfulness), sample of types;
 (3) the stored complement idempotents lie in g_x A g_x (f.g = (f.g_x).g = (f.g).g_x on non-symmetric f), and are
     idempotent on these test polynomials.

    sage -python R35_selftest.py
"""
import os
import sys
import random
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import R35_lib as L  # noqa: E402

T0 = time.time()


def log(*a):
    print("[%6.1fs]" % (time.time() - T0), *a, flush=True)


def randpoly(P, deg, rnd, nterms=5):
    f = P.R(0)
    for _ in range(nterms):
        m = P.R(rnd.randint(-4, 4))
        for _ in range(rnd.randint(0, deg)):
            m *= rnd.choice(P.y)
        f += m
    return f


def relations(ct, L_, rnd, n=60):
    P = L.Poly(ct, L_, keep=True)
    adj = P.adj
    ncol = ct[1]
    bad = Counter_()
    for it in range(n):
        # a random state with a few reds
        s = [rnd.randint(1, ncol) for _ in range(L_)]
        for _ in range(rnd.randint(0, 2)):
            s[rnd.randrange(L_)] = -rnd.randint(1, ncol)
        s = tuple(s)
        f = randpoly(P, 3, rnd)
        j = rnd.randrange(L_ - 2)
        i = j + 1
        a, b, c = s[j], s[j + 1], s[j + 2]
        # double crossing
        if not (a < 0 and b < 0):
            g, t = P.letter(f, s, i)
            g, t2 = P.letter(g, t, i)
            assert t2 == s
            if a > 0 and a == b:
                exp = P.R(0)
            else:
                exp = P.Q(a, b, j) * f
            bad["bigon"] += int(g != exp)
            bad["bigon tested"] += 1
        # dot slides
        if a > 0 and a == b:
            lhs = P.letter(P.y[j] * f, s, i)[0] - P.y[j + 1] * P.letter(f, s, i)[0]   # x_i psi - psi x_{i+1}
            bad["dot slide x_i psi - psi x_{i+1} = r"] += int(lhs != P.r(a) * f)
            lhs2 = P.y[j] * P.letter(f, s, i)[0] - P.letter(P.y[j + 1] * f, s, i)[0]  # psi x_i - x_{i+1} psi
            bad["dot slide psi x_i - x_{i+1} psi = r"] += int(lhs2 != P.r(a) * f)
            bad["dot slides tested"] += 1
        elif not (a < 0 and b < 0):
            pa = j if a > 0 else None
            if pa is not None:
                lhs = P.letter(P.y[j] * f, s, i)[0] - P.y[j + 1] * P.letter(f, s, i)[0]
                bad["dot passes (different colours)"] += int(lhs != 0)
        # braid
        if sum(1 for z in (a, b, c) if z < 0) <= 1 and not (a < 0 and c < 0):
            g1, _ = P.word(f, s, [i, i + 1, i])
            g2, _ = P.word(f, s, [i + 1, i, i + 1])
            if a > 0 and a == c and b > 0 and (a, b) in adj:
                C = P.r(a) * P.par["t_%d_%d" % (a, b)]
            elif a > 0 and a == c and b < 0 and -b == a:
                C = P.r(a) * P.par["u_%d" % a]
            else:
                C = 0
            key = "braid (c,c',c) adjacent" if (C != 0 and b > 0) else ("braid (k,W_k,k)" if C != 0 else "braid exact")
            bad[key + " FAIL"] += int(g1 - g2 != C * f)
            bad[key + " tested"] += 1
            if C != 0:
                bad[key + " control (wrong sign) detected"] += int(g1 - g2 != -C * f)
    return bad


class Counter_(dict):
    def __missing__(self, k):
        return 0


def main():
    rnd = random.Random(35)
    for ct, L_ in [(("A", 5), 9), (("D", 5), 10)]:
        bad = relations(ct, L_, rnd, n=400)
        for k in sorted(bad):
            log(ct, "%-50s %d" % (k, bad[k]))
    # forced cases: (c,c',c) and (k,W,k)
    for ct in [("A", 5), ("D", 5)]:
        P = L.Poly(ct, 5, keep=True)
        for s in [(2, 3, 2, 1, 4), (3, -3, 3, 1, 2), (3, 3, 2, 1, 4), (2, 3, 3, 1, 4), (3, -2, 3, 1, 1)]:
            f = randpoly(P, 3, rnd)
            g1, _ = P.word(f, s, [1, 2, 1])
            g2, _ = P.word(f, s, [2, 1, 2])
            log(ct, "state", L.fmt(s), "psi1psi2psi1 - psi2psi1psi2 =", (g1 - g2) / f if g1 != g2 else 0)
    # (2), (3) on stored data
    for case in ["A5_w3", "D5_w5"]:
        C = L.Case(case)
        P = L.Poly(C.ct, C.L, keep=True, frac=True)
        Wsample = rnd.sample(range(C.nW), 25)
        nbad = 0
        for T in Wsample:
            s = C.state[T]
            g = P.json_element(s, C.P0["g_json"][T])
            for _ in range(3):
                f = randpoly(P, 4, rnd)
                nbad += int(g(f) != P.gidem(f, s))
        log(case, "whole types: stored g_T == R35 run idempotent g_s on random non-symmetric polys: mismatches %d of %d"
            % (nbad, 3 * len(Wsample)))
        csample = rnd.sample(range(C.nW, C.nT), 12)
        stats = Counter_()
        for U in csample:
            x = C.state[U]
            g = P.json_element(x, C.P0["g_json"][U])
            for _ in range(2):
                f = randpoly(P, 4, rnd)
                gf = g(f)
                stats["g.f == g(g_x f)"] += int(gf == g(P.gidem(f, x)))
                stats["g.f == g_x(g f)"] += int(gf == P.gidem(gf, x))
                stats["idempotent on f"] += int(g(gf) == gf)
                stats["tested"] += 1
        log(case, "stored complement idempotents (12 random types):", dict(stats))


if __name__ == "__main__":
    main()
