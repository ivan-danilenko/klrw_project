#!/usr/bin/env python3
"""
R23e (referee of 23, round 5) -- Lemma 18.3 and its "natural complement" weights.

    python3 R23e_mono.py FILE [FILE ...]        (23_data/closed_A3_w2.json, 23_data/closedD_CASE.json)

23 section 18.4 claims: with the natural complement the crossing weights are  pi(psi_{c,W_c}) = u_c^{1/2},
pi(psi_{c,c'}) = t_{cc'}^{1/2} (adjacent), pi(psi_{cc}) = r_c, 1 otherwise, pi(Q) = u_k^{1/2}, so that in a suitable gauge
m_alpha = u_k^{1/2} prod_{x in w} pi(x)^{-1}.  Test, per data file: is
        m_alpha - const - sum_tau n_tau(w_alpha) v_tau   a coboundary  mu_source - mu_target   (exactly, over Q)
with v_tau FIXED to the natural weights (additive notation, exponent vectors), const free, potential free?  For an adjacent
pair c, c' both readings t_{cc'} and t_{c'c} are tried (all 2^{#edges} combinations).  Pure python3 + sympy.
(The general lemma -- free weights per crossing type -- is 23_mfit.py; that fit is exact by construction.)
"""
import json
import sys
import itertools
from collections import Counter
import sympy


def main():
    for f in sys.argv[1:]:
        d = json.load(open(f))
        A, types = d["arrows"], d["types"]
        params = sorted(set(p for a in A.values() for p in (a.get("laurent_of_lambda") or a.get("laurent") or {})))
        rows, edges = [], set()
        for k, a in A.items():
            st = types[a["klrw_from"]]["state"].replace("V", "").split()
            cr = Counter()
            for i in a["basis_braid"]:
                x, y = st[i - 1], st[i]
                cr[tuple(sorted([x, y]))] += 1
                st[i - 1], st[i] = y, x
            mono = a.get("laurent_of_lambda") if "laurent_of_lambda" in a else a.get("laurent", {})
            rows.append((a["klrw_from"], a["klrw_to"], cr, mono))
            for (x, y) in cr:
                if x[0] != "W" and y[0] != "W" and x != y and abs(int(x) - int(y)) == 1 and d["case"][0] == "A" if "case" in d else True:
                    pass
        # adjacency: type A: |c - c'| = 1; type D_4: 2 adjacent to 1, 3, 4
        case = d.get("case", "A3_w2")
        if case.startswith("D"):
            adj = lambda c, e: (c == 2) != (e == 2)
        else:
            adj = lambda c, e: abs(c - e) == 1
        ctypes = sorted(set(c for r in rows for c in r[2]))
        adj_edges = [c for c in ctypes if c[0][0] != "W" and c[1][0] != "W" and c[0] != c[1] and adj(int(c[0]), int(c[1]))]
        nodes = sorted(types)
        ni = {nm: i for i, nm in enumerate(nodes)}
        # unknowns: potential (len(nodes)) + const (1); per parameter separately
        M = sympy.zeros(len(rows), len(nodes) + 1)
        for r, (fr, to, cr, m) in enumerate(rows):
            M[r, ni[fr]] += 1
            M[r, ni[to]] -= 1
            M[r, -1] = 1
        found = []
        for orient in itertools.product([0, 1], repeat=len(adj_edges)):
            ok_all = True
            for p in params:
                b = []
                for (fr, to, cr, m) in rows:
                    v = sympy.Rational(m.get(p, 0))
                    for (x, y), n in cr.items():
                        w = 0
                        if x[0] == "W" or y[0] == "W":
                            bl, rd = (y, x) if x[0] == "W" else (x, y)
                            if bl[0] != "W" and int(bl) == int(rd[1:]) and p == "u_%s" % bl:
                                w = -sympy.Rational(1, 2)
                        elif x == y:
                            if p == "r_%s" % x:
                                w = -1
                        elif (x, y) in adj_edges:
                            o = orient[adj_edges.index((x, y))]
                            cc = (x, y) if o == 0 else (y, x)
                            if p == "t_%s_%s" % cc:
                                w = -sympy.Rational(1, 2)
                        v -= n * w
                    b.append(v)
                try:
                    M.gauss_jordan_solve(sympy.Matrix(b))
                except ValueError:
                    ok_all = False
                    break
            if ok_all:
                found.append(orient)
        print("%s: %d arrows; parameters %s; adjacent crossing types %s; orientations (t_{cc'} vs t_{c'c}) for which the "
              "natural weights + const + potential fit ALL monomials exactly: %d of %d %s" % (
                  f, len(rows), params, adj_edges, len(found), 2 ** len(adj_edges), found[:4]))
        # corrected weights from klrw's grading (complement: q-direction and x_{c0}): pi(x_c) - pi(x_c') = t_{c'c} - t_{cc'}
        # for adjacent c, c'; pi(psi_cc) = r_c - pi(x_c), pi(psi_{c W_c}) = (u_c + pi(x_c))/2,
        # pi(psi_{cc'}) = (t_{cc'} + pi(x_c))/2 (adjacent), 0 otherwise.
        cols = sorted(set(int(x) for r in rows for c in r[2] for x in c if x[0] != "W"))
        c0 = cols[0]
        pix = {c0: Counter()}
        todo = [c0]
        while todo:
            c = todo.pop()
            for e in cols:
                if e not in pix and adj(c, e):
                    v = Counter(pix[c])
                    v["t_%d_%d" % (c, e)] += 1      # pi(x_e) = pi(x_c) + t_{c e} - t_{e c}
                    v["t_%d_%d" % (e, c)] -= 1
                    pix[e] = v
                    todo.append(e)
        ok_all = True
        bad_p = []
        for p in params:
            b = []
            for (fr, to, cr, m) in rows:
                v = sympy.Rational(m.get(p, 0))
                for (x, y), n in cr.items():
                    w = sympy.Rational(0)
                    if x[0] == "W" or y[0] == "W":
                        bl, rd = (y, x) if x[0] == "W" else (x, y)
                        if bl[0] != "W" and int(bl) == int(rd[1:]):
                            w = (sympy.Rational(1 if p == "u_%s" % bl else 0) + pix[int(bl)].get(p, 0)) / 2
                    elif x == y:
                        w = sympy.Rational(1 if p == "r_%s" % x else 0) - pix[int(x)].get(p, 0)
                    elif adj(int(x), int(y)):
                        w = (sympy.Rational(1 if p == "t_%s_%s" % (x, y) else 0) + pix[int(x)].get(p, 0)) / 2
                    v += n * w          # m = const - sum pi(x) + potential  <=>  m + sum pi(x) = const + potential
                b.append(v)
            try:
                M.gauss_jordan_solve(sympy.Matrix(b))
            except ValueError:
                ok_all = False
                bad_p.append(p)
        print("   corrected weights (pi(x_c) from the klrw grading, reference colour %d): fit exact for all parameters: %s %s"
              % (c0, ok_all, bad_p))


if __name__ == "__main__":
    main()
