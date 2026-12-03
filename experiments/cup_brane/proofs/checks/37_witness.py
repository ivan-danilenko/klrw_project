"""
37 -- the squares of R31's minimal SQ- witnesses (R31_data/signs_CASE.json, 'SQ-' 'min_witness': faces
[T, U, V, U', bit]; read-only) seen through the local description: for each square, whether the pair (T, V) is an (I2)
pair with inversion-free moves on both paths (then its sign is given by the closed formula of §4), and per path the
number of Mackey terms at D (1 = no excursion; 2, 4, 8 = 2-strand excursions; 3, 6, 12 = excursions from runs of length
3) and whether the identity term has a temporary merge; the square's sign sigma = x(U) x(U') from 37_data/rule_CASE.
Also the same statistics over ALL squares (P blocks with k = 2) of the case, for comparison.

    sage -python 37_witness.py CASE
"""
import os
import sys
import json
import gzip
import random
import importlib
from collections import Counter, defaultdict
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("37_lib")
RL = L.RL


def path_info(C, T, U, V, D, fD, cos, rnd):
    s, v = C.st[T], C.st[V]
    M1, M2 = C.move(T, U), C.move(U, V)
    if M1.ncc or M2.ncc:
        return "inversion move"
    m1 = L.FastMove(C.adj, s, C.st[U], M1.d)
    m2 = L.FastMove(C.adj, C.st[U], v, M2.d)
    kk = tuple(D["d"])
    nt = 0
    for (k1, n1, e1) in m1.terms:
        for (k2, n2, e2) in m2.terms:
            if L.norm_key(tuple(k2[k1[p]] for p in range(len(k1))), s) == kk:
                nt += 1
    e0 = [L._relabel(f, m2.d) for f in m1.den] + m2.den
    rid = RL.run_id(s)
    sig0 = [m2.d[m1.d[p]] for p in range(len(s))]
    inv = {q: p for p, q in enumerate(sig0)}
    eD = Counter(tuple(sorted(f[1:])) for f in fD.id_term[2])
    temp = 0
    c0 = Counter()
    for f in e0:
        k = tuple(sorted(f[1:]))
        c0[k] += 1
        if c0[k] > eD.get(k, 0) and rid[inv[k[0]]] != rid[inv[k[1]]]:
            temp += 1
    return "%d term(s)%s" % (nt, ", temporary merge" if temp else "")


def main():
    case = sys.argv[1]
    C = L.Case(case, need_rel=False)
    W = json.load(open(os.path.join(HERE, "R31_data", "signs_%s.json" % case)))["SQ-"]["min_witness"]
    rec = json.load(gzip.open(os.path.join(HERE, "37_data", "rule_%s.json.gz" % case), "rt"))["rec"]
    rnd = random.Random(1)

    def square(T, U, V, U2):
        r = rec.get("%d,%d" % (T, V))
        if r is None:
            return "pair with a complement type", None
        X = {u: [Fraction(x) for x in row] for u, row in zip(r["U"], r["X"])}
        if len(r["U"]) != 2 or not r["X"] or len(r["X"][0]) != 1:
            return "not a (P) k=2 block", None
        sigma = X[U][0] * X[U2][0]
        cos = L.Cosets(C.adj, C.st[T], C.st[V])
        D = cos.delta2()[0]
        fD = L.FastMove(C.adj, C.st[T], C.st[V], D["d"])
        if fD.ncc:
            return "delta2 coset with inversion", sigma
        a = path_info(C, T, U, V, D, fD, cos, rnd)
        b = path_info(C, T, U2, V, D, fD, cos, rnd)
        return " | ".join(sorted([a, b])), sigma
    st = Counter()
    parity = 0
    for T, U, V, U2, bit in W:
        kind, sigma = square(T, U, V, U2)
        st["witness: %s; sigma %s; R31 bit %d" % (kind, sigma, bit)] += 1
        parity += bit
    print("%s: SQ- witness of R31: %d squares, sum of bits %d" % (case, len(W), parity))
    for k, v in sorted(st.items()):
        print("   %s: %d" % (k, v))
    # all squares of the case
    st2 = Counter()
    for key, r in rec.items():
        if len(r["U"]) == 2 and r["X"] and len(r["X"][0]) == 1:
            T, V = map(int, key.split(","))
            kind, sigma = square(T, r["U"][0], V, r["U"][1])
            st2["all squares: %s; sigma %s" % (kind, sigma)] += 1
    for k, v in sorted(st2.items()):
        print("   %s: %d" % (k, v))


if __name__ == "__main__":
    main()
