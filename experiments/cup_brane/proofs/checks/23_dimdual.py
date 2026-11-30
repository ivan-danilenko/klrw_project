"""
23 -- total dimension of the Koszul dual algebra B^! = Ext^*(sum of simples) predicted by the sheaf model through torus
localisation:   dim Ext^*(IC_K, IC_K') = sum_p a_K(p) a_K'(p),   dim B^! = sum_p A(p)^2,   A(p) = sum_K a_K(p),
a_K(p) = total local IH of K at the T-fixed point p (0 if p not in K).  Consistency: sum_p A(p) = sum_K dim IH(K) = number of
summands of the cup's minimal resolution.
  type A (Gr(2,n)), p = e_a ^ e_b in K(L, pi):  a = 2^{#blocks of size >= 2 containing neither a nor b};
  type D (Q^{2n-2}), p = e_sigma in K(F, H, pi): a = 2^{#blocks not containing |sigma|}.
Compared with 21 section 4.2 (sl_4 omega_2: Koszul spaces of all endpoints, total 34 + 180 + 425 + 452 + 353 + 156 + 55 +
12 + 1 = 1668).  Pure Python.
"""
import os
import itertools
import importlib.util
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fn))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


R2 = load("rank2", "23_rank2.py")
MD = load("modelD", "23_modelD.py")


def A_typeA(n):
    A = defaultdict(int)
    tot_ip = 0
    for t in R2.model(n):
        blk = {i: j for j, b in enumerate(t["blocks"]) for i in b}
        loc_sum = 0
        for a, b in itertools.combinations(sorted(blk), 2):
            if blk[a] == blk[b]:
                continue
            k = sum(1 for j, B in enumerate(t["blocks"]) if len(B) >= 2 and j not in (blk[a], blk[b]))
            A[(a, b)] += 2 ** k
            loc_sum += 2 ** k
        assert loc_sum == sum(t["ip"]), (t, loc_sum)     # localisation of IH(K) itself
        tot_ip += sum(t["ip"])
    return A, tot_ip


def A_typeD(n):
    A = defaultdict(int)
    tot_ip = 0
    for t in MD.model(n):
        loc_sum = 0
        for p in t["fixed"]:
            j = int(p[1:])
            k = sum(1 for B in t["blocks"] if j not in B)
            A[p] += 2 ** k
            loc_sum += 2 ** k
        assert loc_sum == sum(t["ip"]), (t, loc_sum)
        tot_ip += sum(t["ip"])
    return A, tot_ip


def main():
    for lab, (A, tot) in [("sl_4 omega_2", A_typeA(4)), ("sl_5 omega_2", A_typeA(5)), ("sl_6 omega_2", A_typeA(6)),
                          ("D_4 omega_1", A_typeD(4)), ("D_5 omega_1", A_typeD(5))]:
        print("%s: sum_p A(p) = %d (= summands %d), A(p) values %s, predicted dim B^! = sum_p A(p)^2 = %d" % (
            lab, sum(A.values()), tot, sorted(set(A.values())), sum(v * v for v in A.values())))
    print("21 section 4.2, sl_4 omega_2, Koszul spaces of all endpoints: %d" % (34 + 180 + 425 + 452 + 353 + 156 + 55 + 12 + 1))


if __name__ == "__main__":
    main()
