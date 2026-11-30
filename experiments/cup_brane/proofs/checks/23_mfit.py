#!/usr/bin/env python3
"""
23, round 5 (extended in round 6 after R23e E2) -- the Laurent monomials m_alpha of the arrows (forced by homogeneity,
23_closedD.py / 23_closedA3.py) as "local" quantities.  Three tests, exactly over Q, per parameter:

 (1) free fit  m_alpha = const + sum_{crossing types tau} n_tau(w_alpha) v_tau + mu_{source} - mu_{target}
     (n_tau = number of crossings of type tau in the canonical braid w_alpha read from the KLRW source state; crossing types =
     unordered pairs of strand labels).  Lemma 18.3 says such a fit always exists.
 (2) FIXED weights, Lemma 18.3's sign:  m_alpha + sum_{crossings x of w_alpha} pi(deg x) = const + mu_s - mu_t, with
     (a) the round-5 "natural" weights  pi(psi_{c W_c}) = u_c/2, pi(psi_{c c'}) = t_{cc'}/2 or t_{c'c}/2 (both orientations
         of every edge tried), pi(psi_{cc}) = r_c, 0 otherwise  [round 5 claimed these; R23e E2: wrong in general];
     (b) the corrected weights of R23e (derived from klrw's grading with the complement spanned by the q-direction and
         x_{c_0}):  pi(x_{c_0}) = 0, pi(x_c) - pi(x_c') = t_{c'c} - t_{cc'} (adjacent),
         pi(psi_cc) = r_c - pi(x_c),  pi(psi_{c W_c}) = (u_c + pi(x_c))/2,  pi(psi_{cc'}) = (t_{cc'} + pi(x_c))/2,
         0 for the other crossings; tested for EVERY choice of the reference colour c_0.
 (Round 6: own implementation of (2); the round-5 version of this script did only (1), although its docstring announced the
 natural ansatz -- R23e E2.)  Pure python3 + sympy.  Additive notation: a monomial = its exponent vector.

    python3 23_mfit.py FILE [FILE ...] [--free]   (23_data/closed_A3_w2.json, 23_data/closedD_CASE.json; --free: also (1))
"""
import json
import sys
import itertools
from fractions import Fraction
from collections import Counter
import sympy


def adjacency(case):
    if case.startswith("D"):
        return lambda c, e: c != e and (c == 2 or e == 2)
    return lambda c, e: abs(c - e) == 1


def load(f):
    d = json.load(open(f))
    case = d.get("case", "A3_w2")
    A, types = d["arrows"], d["types"]
    rows = []
    for a in A.values():
        st = types[a["klrw_from"]]["state"].replace("V", "").split()
        cross = []
        for i in a["basis_braid"]:
            x, y = st[i - 1], st[i]
            cross.append((x, y))               # (left strand, right strand) at the crossing, read from the source
            st[i - 1], st[i] = y, x
        mono = a["laurent_of_lambda"] if "laurent_of_lambda" in a else a.get("laurent", {})
        rows.append((a["klrw_from"], a["klrw_to"], cross, {p: Fraction(v) for p, v in mono.items()}))
    params = sorted(set(p for r in rows for p in r[3]))
    return case, types, rows, params


def solvable(rows, types, rhs):
    """is rhs_alpha = const + mu_s - mu_t solvable over Q?  Spanning forest of the arrow graph: every potential is affine in
    the constant, mu_v = P_v + Q_v c; each non-tree arrow gives one linear equation for c (exact Fractions)."""
    adjl = {}
    for i, (fr, to, cr, m) in enumerate(rows):
        adjl.setdefault(fr, []).append(i)
        adjl.setdefault(to, []).append(i)
    pot = {}
    eqs = []                                  # (a, r): a c = r
    used = set()
    for root in adjl:
        if root in pot:
            continue
        pot[root] = (Fraction(0), Fraction(0))
        stack = [root]
        while stack:
            v = stack.pop()
            for i in adjl[v]:
                if i in used:
                    continue
                fr, to = rows[i][0], rows[i][1]
                b = rhs[i]
                if fr in pot and to in pot:
                    used.add(i)
                    (Ps, Qs), (Pt, Qt) = pot[fr], pot[to]
                    eqs.append((1 + Qs - Qt, b - (Ps - Pt)))
                    continue
                used.add(i)
                if fr in pot:                 # mu_t = mu_s + c - b
                    Ps, Qs = pot[fr]
                    pot[to] = (Ps - b, Qs + 1)
                    stack.append(to)
                else:                          # mu_s = mu_t - c + b
                    Pt, Qt = pot[to]
                    pot[fr] = (Pt + b, Qt - 1)
                    stack.append(fr)
    c = None
    for a_, r_ in eqs:
        if a_ == 0:
            if r_ != 0:
                return False
        elif c is None:
            c = r_ / a_
        elif a_ * c != r_:
            return False
    return True


def free_fit(rows, types, params):
    ctypes = sorted(set(tuple(sorted(c)) for r in rows for c in r[2]))
    nodes = sorted(types)
    ni = {nm: i for i, nm in enumerate(nodes)}
    M = sympy.zeros(len(rows), len(ctypes) + len(nodes) + 1)
    for r, (f, t, cr, m) in enumerate(rows):
        cnt = Counter(tuple(sorted(c)) for c in cr)
        for j, c in enumerate(ctypes):
            M[r, j] = cnt.get(c, 0)
        M[r, len(ctypes) + ni[f]] += 1
        M[r, len(ctypes) + ni[t]] -= 1
        M[r, -1] = 1
    ok = {}
    for p in params:
        try:
            M.gauss_jordan_solve(sympy.Matrix([sympy.Rational(r[3].get(p, 0).numerator, r[3].get(p, 0).denominator)
                                               for r in rows]))
            ok[p] = True
        except ValueError:
            ok[p] = False
    return ctypes, M.rank(), ok


def weight(x, y, p, adj, xi, orient=None):
    """pi(deg of the crossing of strands x, y), coefficient of the parameter p; xi = pi(x_c) (None: natural weights)"""
    if x[0] == "W" or y[0] == "W":
        bl, rd = (y, x) if x[0] == "W" else (x, y)
        if bl[0] == "W" or int(bl) != int(rd[1:]):
            return Fraction(0)
        c = int(bl)
        base = Fraction(1, 2) if p == "u_%d" % c else Fraction(0)
        return base if xi is None else base + xi[c].get(p, Fraction(0)) / 2
    c, e = int(x), int(y)
    if c == e:
        base = Fraction(1) if p == "r_%d" % c else Fraction(0)
        return base if xi is None else base - xi[c].get(p, Fraction(0))
    if not adj(c, e):
        return Fraction(0)
    if xi is None:
        lo, hi = min(c, e), max(c, e)          # one fixed reading t_{lo hi} or t_{hi lo} per edge (both tried)
        a_, b_ = (lo, hi) if orient[(lo, hi)] == 0 else (hi, lo)
        return Fraction(1, 2) if p == "t_%d_%d" % (a_, b_) else Fraction(0)
    # (t_{ce} + pi(x_c))/2, equal to (t_{ec} + pi(x_e))/2 by the defining relation of pi(x)
    return (Fraction(1) if p == "t_%d_%d" % (c, e) else Fraction(0)) / 2 + xi[c].get(p, Fraction(0)) / 2


def xi_from(c0, cols, adj):
    xi = {c0: Counter()}
    todo = [c0]
    while todo:
        c = todo.pop()
        for e in cols:
            if e not in xi and adj(c, e):
                v = Counter(xi[c])
                v["t_%d_%d" % (c, e)] += 1          # pi(x_e) = pi(x_c) + t_{ce} - t_{ec}
                v["t_%d_%d" % (e, c)] -= 1
                xi[e] = v
                todo.append(e)
    return {c: {p: Fraction(v) for p, v in d.items()} for c, d in xi.items()}


def fixed_test(rows, types, params, adj, xi, orient=None):
    for p in params:
        rhs = []
        for (fr, to, cr, m) in rows:
            v = m.get(p, Fraction(0))
            for (x, y) in cr:
                v += weight(x, y, p, adj, xi, orient)
            rhs.append(v)
        if not solvable(rows, types, rhs):
            return False, p
    return True, None


def main():
    for f in [x for x in sys.argv[1:] if not x.startswith('--')]:
        case, types, rows, params = load(f)
        adj = adjacency(case)
        print("%s (%s): %d arrows, parameters %s" % (f, case, len(rows), params))
        if "--free" in sys.argv:          # (1) is slow with sympy (round 5's test); off by default since round 6
            ctypes, rk, ok = free_fit(rows, types, params)
            print("  (1) free local fit (crossing counts + potential + constant): rank %d; exact for all parameters: %s" % (
                rk, all(ok.values())))
        else:
            ok = {}
        cols = sorted(set(int(x) for r in rows for c in r[2] for x in c if x[0] != "W"))
        edges = sorted(set((min(int(x), int(y)), max(int(x), int(y))) for r in rows for (x, y) in r[2]
                           if x[0] != "W" and y[0] != "W" and x != y and adj(int(x), int(y))))
        nat = []
        for o in itertools.product([0, 1], repeat=len(edges)):
            good, _ = fixed_test(rows, types, params, adj, None, dict(zip(edges, o)))
            if good:
                nat.append(o)
        print("  (2a) round-5 natural weights (u_c/2, t/2, r_c): orientations fitting all monomials: %d of %d %s" % (
            len(nat), 2 ** len(edges), [dict(zip(["t_%d_%d" % e for e in edges], o)) for o in nat]))
        res = {}
        for c0 in cols:
            good, badp = fixed_test(rows, types, params, adj, xi_from(c0, cols, adj))
            res[c0] = good if good else "fails at %s" % badp
        print("  (2b) corrected weights (R23e), reference colour c_0 -> exact fit: %s" % res)
        print("RESULT %s: free fit %s; natural weights %s; corrected weights %s" % (
            case, all(ok.values()) if ok else "not run", "fit" if nat else "NO fit", "fit for every c_0" if all(v is True for v in res.values())
            else res))


if __name__ == "__main__":
    main()
