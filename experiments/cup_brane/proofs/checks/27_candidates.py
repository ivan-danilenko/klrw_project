"""
27 -- quick tests of generating-function candidates for the totals sum_T E_T(t) (lead (a)); all of the form
   sum_{lambda in wt V(omega), lambda' in wt V(omega^*)} sum_{Kostant partitions pi of lambda+lambda'} f(pi; t),
which is forced to have the right number of types.  Candidates:
  C1: f = t^{N-m} [m+1]_{t^2}        (m = number of parts; exact for sl_{n+1} omega_1, 21 Prop. 2.2)
  C2: f = t^{N-m} [m+1]_{t}^2 / ...  (skipped)
  C3: coefficient of e^0 in ch_t V(omega) ch_t V(omega^*) prod_{alpha>0} (1 + t e^{-alpha}) / (1 - t^2 e^{-alpha}),
      ch_t V = sum_lambda t^{ht(omega - lambda)} e^lambda
    python3 27_candidates.py
"""
import os, importlib.util
from math import comb
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("lib27", os.path.join(HERE, "27_lib.py"))
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)


def partitions(beta, roots, i=0):
    if all(x == 0 for x in beta):
        yield []
        return
    if i == len(roots):
        return
    r = roots[i]
    b = beta
    m = 0
    while all(x >= 0 for x in b):
        for rest in partitions(b, roots, i + 1):
            yield [r] * m + rest
        b = tuple(x - y for x, y in zip(b, r))
        m += 1


def cand(case):
    t, n, k, ks, N = L.CASES[case]
    C = L.cartan(t, n)
    R = L.positive_roots(C)
    nu = L.nu_of(C, k, ks)
    B1 = L.minuscule_betas(C, k); B2 = L.minuscule_betas(C, ks)
    c1 = [0] * (2 * N + 1)
    c3 = [0] * (2 * N + 1)
    for b in B1:
        for b2 in B2:
            beta = tuple(nu[i] - b[i] - b2[i] for i in range(n))
            if any(x < 0 for x in beta):
                continue
            for pi in partitions(beta, R):
                m = len(pi)
                for j in range(m + 1):
                    if N - m + 2 * j <= 2 * N:
                        c1[N - m + 2 * j] += 1
                # C3: prod (1 + t x)/(1 - t^2 x) over roots: coefficient of the monomial prod x_alpha^{c_alpha}
                # = prod over distinct roots with multiplicity c: (t^{2c} + t * t^{2(c-1)}) = t^{2c-1}(1 + t) for c >= 1
                from collections import Counter
                cnt = Counter(pi)
                e = sum(1 for _ in [0])
                poly = [1]
                for r, c in cnt.items():
                    f = [0] * (2 * c + 1)
                    f[2 * c] += 1
                    f[2 * c - 1] += 1
                    poly = L.poly_mul(poly, f)
                sh = sum(b) + sum(b2)
                for j, a in enumerate(poly):
                    if sh + j <= 2 * N:
                        c3[sh + j] += a
    return L.trim(c1), L.trim(c3)


if __name__ == "__main__":
    for case in ["A1_w1", "A2_w1", "A3_w1", "A3_w2", "D4_w1", "A4_w2"]:
        c1, c3 = cand(case)
        try:
            d, ex = L.load_terms(case)
            tb = [sum(e[h] for e in ex) for h in range(2 * L.CASES[case][4] + 1)]
        except Exception:
            tb = None
        print(case, "C1", c1, sum(c1), "| C3", c3, sum(c3), "| actual", tb, sum(tb) if tb else "")
