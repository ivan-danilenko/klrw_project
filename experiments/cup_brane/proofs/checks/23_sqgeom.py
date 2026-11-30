#!/usr/bin/env python3
"""
23, round 5 -- geometric commutation sign eps_geom of the commuting squares with the canonically normalised maps
(23_data/ihcanon_CASE.json): composite along path 1 = eps_geom * composite along path 2, degree by degree (reduced maps,
mod p); compared with the identity hol(lambda) = -sigma * eps_geom forced by d^2 = 0 (23_scalars.py).  Pure python3.
    python3 23_sqgeom.py CASE
"""
import json, sys, os
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))


def mm(A, B, p):
    return [[sum(A[i][k] * B[k][j] for k in range(len(B))) % p for j in range(len(B[0]))] for i in range(len(A))]


def main():
    case = sys.argv[1]
    G = json.load(open(os.path.join(HERE, "23_data", "ihcanon_%s.json" % case)))
    d = json.load(open(os.path.join(HERE, "23_data", "closedD_%s_ihcanon.json" % case)))
    S = json.load(open(os.path.join(HERE, "23_data", "scalars_%s.json" % case)))
    p = G["p"]
    maps = {}
    for k, M in G["maps"].items():
        st, h = k.split("@")
        s, t = st.split("->")
        maps[(s, t, int(h))] = M
    eps = S["eps"]
    out = Counter()
    ex = []
    for qd in d["squares"]:
        T1, (A, B), T3 = qd["T1"], qd["via"], qd["T3"]
        ks = ["%s->%s" % (A, T1), "%s->%s" % (T3, A), "%s->%s" % (B, T1), "%s->%s" % (T3, B)]
        if not all(k in eps for k in ks):
            continue
        ratios = set()
        for (s, t, h), M1 in maps.items():
            if (s, t) != (T3, A):
                continue
            M2 = maps.get((A, T1, h + 1))
            N1 = maps.get((T3, B, h))
            N2 = maps.get((B, T1, h + 1))
            C1 = mm(M2, M1, p) if M2 is not None else None
            C2 = mm(N2, N1, p) if (N1 is not None and N2 is not None) else None
            if C1 is None and C2 is None:
                continue
            if C1 is None:
                C1 = [[0] * len(C2[0]) for _ in C2]
            if C2 is None:
                C2 = [[0] * len(C1[0]) for _ in C1]
            for i in range(len(C1)):
                for j in range(len(C1[0])):
                    a, b = C1[i][j], C2[i][j]
                    if a or b:
                        ratios.add((a * pow(b, p - 2, p)) % p if b else "inf")
        r = list(ratios)
        eg = (1 if r == [1] else (-1 if r == [p - 1] else str(r[:3])))
        hol = eps[ks[0]] * eps[ks[1]] * eps[ks[2]] * eps[ks[3]]
        sig = int(qd["sigma"])
        out[(eg, hol == -sig * eg if isinstance(eg, int) else None)] += 1
        if eg != 1 and len(ex) < 12:
            ex.append((T1, A, B, T3, eg))
    print("%s: squares with canonical arrows: (eps_geom, hol = -sigma eps_geom): %s" % (case, dict(out)))
    for e in ex:
        print("   eps_geom != 1:", e)


if __name__ == "__main__":
    main()
