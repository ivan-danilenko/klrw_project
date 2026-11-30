#!/usr/bin/env python3
"""
24 (round 2, section 7) -- number of "chamber types" for every minuscule pair (g, omega).

Prediction recorded in 24 section 7 BEFORE this script was run (2026-11-30): for sl_4 w2, D_4 w1, sl_5 w2 the count equals
the number of types in the union of the |W| chamber quotients found by R24 (R24_chambers.py): 33, 113, 131.

Definition.  X = G/P_omega, Schubert varieties X_v = closure(B v P/P), v in W/W_P <-> mu = v(omega) in W.omega.
The W-translates w X_v (w in W) are the Schubert varieties of the T-fixed Borels w B w^{-1}.
  * Stab_W(X_v) = W_{J(mu)} with J(mu) = {i : <mu, alpha_i^vee> <= 0}  (X_v is P_i-stable iff s_i v <= v in W/W_P; for a
    minimal coset representative v with weight mu = v omega this is <mu, alpha_i^vee> <= 0, with X_e = point = highest
    weight omega);
  * distinct Schubert varieties are never W-translates of each other (24 section 7, Lemma 24.17);
so the number of distinct W-translates of Schubert varieties is
        C(g, omega) = sum_{mu in W.omega} |W| / |W_{J(mu)}|.
Also printed: |W|, |W/W_P| = |W.omega|, 2|W/W_P| - 1 (Prop. 24.6), #types (R24_counts.count), and #types - C ("extra").
Plain python3; reuses R24_counts.py (cartan, orbit, count).  Memory << 1 GB (E_7: the Kostant count takes ~1 min).
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R24_counts as RC  # noqa: E402

KNOWN_ORDER = {("E", 7): 2903040, ("E", 8): 696729600}


def comps(C, J):
    """connected components of the Dynkin subdiagram on J"""
    J = set(J)
    out = []
    while J:
        a = J.pop()
        comp, fr = {a}, [a]
        while fr:
            x = fr.pop()
            for y in list(J):
                if C[x][y] != 0:
                    J.remove(y)
                    comp.add(y)
                    fr.append(y)
        out.append(sorted(comp))
    return out


def weyl_order_connected(C, comp):
    """|W| of a connected ADE subdiagram: identify the type from its shape, cross-check small ones by an orbit count"""
    k = len(comp)
    deg = {x: sum(1 for y in comp if y != x and C[x][y] != 0) for x in comp}
    branch = [x for x in comp if deg[x] == 3]
    if not branch:
        typ, order = "A", 1
        for m in range(2, k + 2):
            order *= m
    else:
        b = branch[0]
        # arm lengths from the branch node
        arms = []
        for y in comp:
            if y != b and C[b][y] != 0:
                L, prev, cur = 1, b, y
                while True:
                    nxt = [z for z in comp if z not in (prev, cur) and C[cur][z] != 0]
                    if not nxt:
                        break
                    prev, cur = cur, nxt[0]
                    L += 1
                arms.append(L)
        arms.sort()
        if arms[0] == 1 and arms[1] == 1:
            typ = "D"
            order = 2 ** (k - 1)
            for m in range(2, k + 1):
                order *= m
        else:
            typ = "E"
            order = {6: 51840, 7: 2903040, 8: 696729600}[k]
    if k <= 6 and not (typ == "E" and k == 6 and False):
        # cross-check: orbit of rho_comp under W_comp has |W_comp| elements
        Cs = [[C[a][b] for b in comp] for a in comp]
        o = RC.orbit(Cs, [1] * k)
        assert len(o) == order, (typ, k, len(o), order)
    return order


def weyl_order(C, J):
    o = 1
    for comp in comps(C, J):
        o *= weyl_order_connected(C, comp)
    return o


def chamber_count(t, n, k):
    C = RC.cartan(t, n)
    w = [0] * n
    w[k - 1] = 1
    O = RC.orbit(C, w)
    Wfull = KNOWN_ORDER.get((t, n)) or weyl_order(C, range(n))
    tot = 0
    for mu in O:
        J = [i for i in range(n) if mu[i] <= 0]
        tot += Wfull // weyl_order(C, J)
    return Wfull, len(O), tot


CASES = [("sl_3 w1", "A", 2, 1, 2), ("sl_4 w1", "A", 3, 1, 3),
         ("sl_4 w2", "A", 3, 2, 2), ("sl_5 w2", "A", 4, 2, 3), ("sl_6 w2", "A", 5, 2, 4),
         ("D_4 w1", "D", 4, 1, 1), ("D_5 w1", "D", 5, 1, 1), ("sl_6 w3", "A", 5, 3, 3),
         ("D_5 w5", "D", 5, 5, 4), ("sl_8 w4", "A", 7, 4, 4), ("D_6 w6", "D", 6, 6, 6),
         ("E_6 w1", "E", 6, 1, 6), ("E_7 w7", "E", 7, 7, 7)]
PRED = {"sl_4 w2": 33, "D_4 w1": 113, "sl_5 w2": 131}

if __name__ == "__main__":
    print("%-8s %9s %7s %9s %10s %10s %10s  %s" % ("case", "|W|", "|W/W_P|", "2|W/WP|-1", "C(chamber)", "#types",
                                                  "extra", "prediction"))
    for name, t, n, k, ks in CASES:
        t0 = time.time()
        Wo, dimV, Cc = chamber_count(t, n, k)
        _, ntypes = RC.count(t, n, k, ks)
        pr = PRED.get(name)
        print("%-8s %9d %7d %9d %10d %10d %10d  %s   [%.1fs]" % (
            name, Wo, dimV, 2 * dimV - 1, Cc, ntypes, ntypes - Cc,
            "" if pr is None else ("pred %d: %s" % (pr, "OK" if pr == Cc else "MISMATCH")), time.time() - t0))
        sys.stdout.flush()
