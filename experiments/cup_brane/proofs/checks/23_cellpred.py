"""
23, round 7 -- per-cell prediction of the number of components of Lambda with Bruhat-maximal fixed point p_J.

Prediction (P2 of 23 section 9.2 + "every simple of the block occurs" + Webster's count for one red strand):
    #{components K of Lambda with p_max(K) = p_J} = dim (U(n^-) (x) V(omega))_{mu_J} = sum_{nu in wt V(omega)} P(nu - mu_J),
P the Kostant partition function, mu_J the weight of p_J (p_emptyset = highest weight = the 0-dimensional repelling cell of
the antidominant cocharacter of 23_hyp.py).  Reason: K has p_max(K) = p_J iff K is inside the Schubert variety X_J and
passes through p_J; by P2 these are the types of the one-stack cube of the left word of J, whose number is the number of
simples of the one-red-strand algebra in weight mu_J if all of them occur.  Summed over J this is the count formula of
23 section 10 (sum over mu of sum_nu P(nu - mu) = sum_{nu, nu'} P(nu + nu'), nu' = -mu in wt V(omega^*)).

    python3 23_cellpred.py CASE...      CASE in A_2_4 A_2_5 A_3_6 A_3_7 A_4_8 Dspin_5 Dspin_6 Dq_5 Dq_6 E6_1

Cells are labelled as in 23_gtstrat2.py / 23_cells7.py: type A by the subset S (1-based digits), spinor by the sign vector
(+/-, even number of minus signs = the family of +++..+), quadric by the index s in +-1..+-n, E_6 by the weight index of
23_e6.py.  Pure Python (imports 23_count.py).
"""
import sys
import os
import itertools
import importlib.util
from fractions import Fraction
from functools import lru_cache

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("cnt", os.path.join(HERE, "23_count.py"))
CNT = importlib.util.module_from_spec(spec)
spec.loader.exec_module(CNT)


def solve_rational(M, v):
    """solve M x = v (M square, list of lists, Fractions)"""
    n = len(M)
    A = [[Fraction(x) for x in row] + [Fraction(y)] for row, y in zip(M, v)]
    for c in range(n):
        p = next(r for r in range(c, n) if A[r][c] != 0)
        A[c], A[p] = A[p], A[c]
        for r in range(n):
            if r != c and A[r][c] != 0:
                f = A[r][c] / A[c][c]
                A[r] = [x - f * y for x, y in zip(A[r], A[c])]
    return [A[i][n] / A[i][i] for i in range(n)]


def partition_function(C):
    R = CNT.positive_roots(C)

    @lru_cache(maxsize=None)
    def P(beta, i=0):
        if all(x == 0 for x in beta):
            return 1
        if i >= len(R):
            return 0
        r = R[i]
        tot = 0
        b = list(beta)
        while all(x >= 0 for x in b):
            tot += P(tuple(b), i + 1)
            b = [x - y for x, y in zip(b, r)]
        return tot
    return P


def cells(case):
    """list of (label, b_J) with b_J = omega - mu_J in simple-root coordinates (23_count.py node order), and the
    Cartan type (t, n, k)"""
    parts = case.split("_")
    out = []
    if parts[0] == "A":
        k, n = int(parts[1]), int(parts[2])
        for S in itertools.combinations(range(1, n + 1), k):
            # omega_k - eps_S = sum_i b_i alpha_i, alpha_i = eps_i - eps_{i+1}: b_i = min(i, k) - |S cap [1..i]|
            b = tuple(min(i, k) - sum(1 for s in S if s <= i) for i in range(1, n))
            out.append(("".join(str(s) for s in S), b))
        return out, ("A", n - 1, k - 1)
    if parts[0] == "Dspin":
        n = int(parts[1])
        # alpha_i = eps_i - eps_{i+1} (node i-1, i < n), node n-2 = eps_{n-1} - eps_n, node n-1 = eps_{n-1} + eps_n
        M = []
        for j in range(n):          # rows: eps_j coordinate; columns: nodes
            row = []
            for node in range(n):
                if node < n - 1:
                    v = [0] * n
                    v[node] += 1
                    v[node + 1] -= 1
                else:
                    v = [0] * n
                    v[n - 2] += 1
                    v[n - 1] += 1
                row.append(v[j])
            M.append(row)
        for s in itertools.product((1, -1), repeat=n):
            if sum(1 for x in s if x < 0) % 2:
                continue
            diff = [Fraction(1 - x, 2) for x in s]          # omega_n - mu_s in eps coordinates
            b = solve_rational(M, diff)
            assert all(x.denominator == 1 and x >= 0 for x in b)
            out.append(("".join("+" if x > 0 else "-" for x in s), tuple(int(x) for x in b)))
        return out, ("D", n, n - 1)
    if parts[0] == "Dq":
        n = int(parts[1])
        M = []
        for j in range(n):
            row = []
            for node in range(n):
                if node < n - 1:
                    v = [0] * n
                    v[node] += 1
                    v[node + 1] -= 1
                else:
                    v = [0] * n
                    v[n - 2] += 1
                    v[n - 1] += 1
                row.append(v[j])
            M.append(row)
        for s in list(range(1, n + 1)) + [-i for i in range(n, 0, -1)]:
            mu = [0] * n
            mu[abs(s) - 1] = 1 if s > 0 else -1
            diff = [(1 if j == 0 else 0) - mu[j] for j in range(n)]       # omega_1 = eps_1
            b = solve_rational(M, diff)
            assert all(x.denominator == 1 and x >= 0 for x in b)
            out.append(("%+d" % s, tuple(int(x) for x in b)))
        return out, ("D", n, 0)
    if parts[0] == "E6":
        spec2 = importlib.util.spec_from_file_location("e6", os.path.join(HERE, "23_e6.py"))
        E6 = importlib.util.module_from_spec(spec2)
        spec2.loader.exec_module(E6)
        for lab, b in E6.cell_contents():
            out.append((lab, tuple(b)))
        return out, ("E", 6, 0)
    raise SystemExit("unknown case %s" % case)


def main():
    for case in sys.argv[1:]:
        cl, (t, n, k) = cells(case)
        C = CNT.cartan(t, n)
        P = partition_function(C)
        W = CNT.weights_minuscule(C, k)        # omega - nu, nu in wt V(omega)
        Wset = set(W)
        assert all(b in Wset for _, b in cl), "cell contents are not the weights of V(omega)"
        rows = []
        for lab, b in cl:
            tot = 0
            for b2 in W:
                beta = tuple(x - y for x, y in zip(b, b2))
                if all(x >= 0 for x in beta):
                    tot += P(beta)
            rows.append((sum(b), lab, tot))
        rows.sort()
        total = sum(r[2] for r in rows)
        print("%s: %d cells, predicted components per cell (|J|, cell, count), total %d" % (case, len(rows), total))
        for r in rows:
            print("   %2d  %-10s %7d" % r)


if __name__ == "__main__":
    main()
