"""
27 -- test: distribution of dim K_T (= N - lowest Ext degree of type T) against
       sum_{lambda in wt V(omega), lambda' in wt V(omega^*)} P_q(lambda + lambda'),
       P_q(beta) = sum over Kostant partitions of beta of q^{number of parts}  (Lusztig's q-analogue).

    python3 27_dimdist.py CASE [CASE ...]        (CASE keys in 27_lib.CASES; data from 26_data/terms_CASE.json if present)
    python3 27_dimdist.py --predict CASE ...     (formula only)
"""
import sys, importlib.util, os
spec = importlib.util.spec_from_file_location("lib27", os.path.join(os.path.dirname(os.path.abspath(__file__)), "27_lib.py"))
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)


def formula(case):
    t, n, k, ks, N = L.CASES[case]
    C = L.cartan(t, n)
    R = L.positive_roots(C)
    P = L.make_qkostant(R)
    nu = L.nu_of(C, k, ks)
    B1 = L.minuscule_betas(C, k)     # lambda = omega - b
    B2 = L.minuscule_betas(C, ks)    # lambda' = omega^* - b'
    tot = []
    for b in B1:
        for b2 in B2:
            beta = tuple(nu[i] - b[i] - b2[i] for i in range(n))   # lambda + lambda' = nu - b - b'
            tot = L.poly_add(tot, P(beta))
    return L.trim(tot)


def observed(case):
    d, exts = L.load_terms(case)
    N = L.CASES[case][4]
    dist = [0] * (N + 1)
    for e in exts:
        lo = next(h for h, x in enumerate(e) if x)
        dist[N - lo] += 1
    return dist


if __name__ == "__main__":
    args = sys.argv[1:]
    pred_only = False
    if args and args[0] == "--predict":
        pred_only = True
        args = args[1:]
    for case in args:
        f = formula(case)
        print(case, "formula  sum_q P_q:", f, "total", sum(f))
        if not pred_only:
            o = observed(case)
            print(case, "observed dim K dist :", o, "total", sum(o), "EQUAL" if L.trim(o) == f else "DIFFERENT")
