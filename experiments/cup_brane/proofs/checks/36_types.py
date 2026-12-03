"""
36 -- step 1 of the pipeline: the type list, its states and idempotents, from combinatorics only (no KLRW product).

Input: 26_data/terms_CASE.json (26's enumeration of whole states by the H_loc normal forms and the exact criterion of
26 Lemma 26.4 / Prop. 26.2, isomorphism classes by Prop. 26.3; all of it combinatorics of bijections).
Checks made here (exact):
  (F2) count: |types| = dim (U(n^-) (x) V(omega) (x) V(omega*))_0 = sum over weights lambda of V(omega), mu of V(omega*)
       of the Kostant partition number K(lambda + mu)  (Webster; 23 §10) -- computed here from the root system alone;
  every type is whole (a single state) -- otherwise the case needs the complement idempotents of 35 (not implemented);
  the cover type's state is the heap state W_omega w W_omega* and is run-free (so g_c = e_{s_c}: (F3) in its old form).
Output 36_data/types_CASE.json.gz: states (text), g_json (divided-power idempotents), offsets o_T = N_{s_T}, cover, ext
(26's Ext polynomials = coefficients of the invariant vector, 26.6 / 30 Cor. 30.10, used only as the PREDICTED counts).

    python3 36_types.py CASE
"""
import os
import sys
import itertools
from fractions import Fraction
from functools import lru_cache

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import importlib  # noqa: E402
X = importlib.import_module("36_lib")
log = X.log


def root_system(ct):
    """positive roots and simple roots in epsilon coordinates; weights of V(omega), V(omega*) for the cases used"""
    typ, n = ct
    if typ == "D":
        dim = n
        e = lambda i: tuple(1 if k == i else 0 for k in range(dim))  # noqa: E731
        add = lambda a, b, s=1: tuple(x + s * y for x, y in zip(a, b))  # noqa: E731
        pos = []
        for i in range(n):
            for j in range(i + 1, n):
                pos.append(add(e(i), e(j), -1))
                pos.append(add(e(i), e(j)))
        simple = [add(e(k), e(k + 1), -1) for k in range(n - 1)] + [add(e(n - 2), e(n - 1))]
        return dim, pos, simple
    if typ == "A":
        dim = n + 1
        e = lambda i: tuple(1 if k == i else 0 for k in range(dim))  # noqa: E731
        pos = [tuple((1 if k == i else 0) - (1 if k == j else 0) for k in range(dim)) for i in range(dim)
               for j in range(i + 1, dim)]
        simple = [tuple((1 if k == i else 0) - (1 if k == i + 1 else 0) for k in range(dim)) for i in range(n)]
        return dim, pos, simple
    raise ValueError(ct)


def weights(case):
    typ, n = X.CASES[case]
    k = int(case.split("_w")[1])
    if typ == "D" and k == 1:
        W = []
        for i in range(n):
            for s in (1, -1):
                W.append(tuple(s if j == i else 0 for j in range(n)))
        return W, W          # V(omega_1) is self-dual for D_n
    if typ == "A":
        dim = n + 1

        def lam(kk):
            out = []
            for S in itertools.combinations(range(dim), kk):
                out.append(tuple(Fraction(1 if j in S else 0) - Fraction(kk, dim) for j in range(dim)))
            return out
        return lam(k), lam(dim - k)
    raise NotImplementedError(case)


def count_simples(case):
    ct = X.CASES[case]
    dim, pos, simple = root_system(ct)
    Wl, Wm = weights(case)
    # simple-root coordinates: solve gamma = sum c_k alpha_k (exact, Fractions)
    from fractions import Fraction as F
    n = len(simple)
    # least squares-free: Gaussian elimination on the dim x n system
    M = [[F(simple[k][i]) for k in range(n)] for i in range(dim)]

    def coords(g):
        A = [row[:] + [F(g[i])] for i, row in enumerate(M)]
        r = 0
        piv = []
        for c in range(n):
            pr = next((i for i in range(r, dim) if A[i][c] != 0), None)
            if pr is None:
                continue
            A[r], A[pr] = A[pr], A[r]
            iv = 1 / A[r][c]
            A[r] = [x * iv for x in A[r]]
            for i in range(dim):
                if i != r and A[i][c] != 0:
                    f = A[i][c]
                    A[i] = [x - f * y for x, y in zip(A[i], A[r])]
            piv.append(c)
            r += 1
        for i in range(r, dim):
            if A[i][n] != 0:
                return None
        out = [F(0)] * n
        for i, c in enumerate(piv):
            out[c] = A[i][n]
        return tuple(out)
    posc = [coords(b) for b in pos]
    assert all(all(x >= 0 and x.denominator == 1 for x in c) for c in posc)
    posc = [tuple(int(x) for x in c) for c in posc]

    @lru_cache(maxsize=None)
    def K(g, i):
        if all(x == 0 for x in g):
            return 1
        if i == len(posc) or any(x < 0 for x in g):
            return 0
        tot = K(g, i + 1)
        g2 = tuple(a - b for a, b in zip(g, posc[i]))
        if all(x >= 0 for x in g2):
            tot += K(g2, i)
        return tot
    total = 0
    for la in Wl:
        for mu in Wm:
            g = coords(tuple(a + b for a, b in zip(la, mu)))
            if g is None or any(x < 0 or x.denominator != 1 for x in g):
                continue
            total += K(tuple(int(x) for x in g), 0)
    return total


def main():
    case = sys.argv[1]
    ty = X.load_types(case)
    n = ty["n"]
    nw = sum(ty["whole"])
    log("%s: 26's type list: %d types, %d whole (single state), %d complements" % (case, n, nw, n - nw))
    ns = count_simples(case)
    log("(F2) number of simples = sum_{lambda, mu} K(lambda + mu) from the root system: %d; equal to |types|: %s" % (
        ns, ns == n))
    assert ns == n
    if nw != n:
        log("NOT ALL TYPES WHOLE: %d complement types need the idempotents of 35 (not implemented in this script)" % (n - nw))
    sc = ty["states"][ty["cover"]]
    runfree = all(ln == 1 for (_, _, ln) in X.runs(sc))
    log("cover type %d, state %s: red strands at the two ends: %s; run-free: %s" % (
        ty["cover"], X.state_text(sc), sc[0] < 0 and sc[-1] < 0, runfree))
    gj, off, lens = [], [], {}
    for T in range(n):
        s = ty["states"][T]
        if s is None:
            gj.append(None)
            off.append(None)
            continue
        gj.append(X.gjson_whole(s))
        off.append(X.Nruns(s))
        for (_, _, ln) in X.runs(s):
            lens[ln] = lens.get(ln, 0) + 1
    log("idempotents: divided powers of the runs; run lengths over all types %s; offsets o_T = N_s: %s" % (
        dict(sorted(lens.items())), dict(sorted((o, off.count(o)) for o in set(off) if o is not None))))
    tot = sum(sum(e) for e in ty["ext"])
    byh = [sum(e[h] for e in ty["ext"] if h < len(e)) for h in range(max(len(e) for e in ty["ext"]))]
    log("predicted terms (26's Ext polynomials, (26.6)): %d summands, by h %s; cover Ext %s" % (
        tot, byh, ty["ext"][ty["cover"]]))
    X.jdump(dict(case=case, n=n, states=[X.state_text(s) if s else None for s in ty["states"]], whole=ty["whole"],
                 g_json=gj, offsets=off, cover=ty["cover"], ext=ty["ext"], nsimples=ns),
            os.path.join(X.DATA, "types_%s.json.gz" % case))
    log("written 36_data/types_%s.json.gz" % case)


if __name__ == "__main__":
    main()
