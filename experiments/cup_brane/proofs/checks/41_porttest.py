"""
41 -- test of the port: the exact engine (41_lib.XEng, Python integers at integer points) against front 39's modular
engine (39_lib.Eng, unchanged, imported read-only) run AT THE SAME INTEGER POINTS (its value sets overwritten by ours,
reduced mod P = 2^31 - 1).  For every operator compared, the exact rational values reduced mod P must equal 39's values
at every class and every point.  Compared: random whole arrows (with and without same-colour inversions), arrows with a
complement end (Rule SHORT's coset from 39's table), the complement idempotents (exact formula with the recorded
scalars vs 39_idem.build, which determines the scalars itself), and 2-path products at the base point (comp_base).
Control: one exact value changed by P (still equal mod P -- the reason a single prime proves nothing) and one changed
by 1 (must be detected).

    python3 41_porttest.py CASE [--narrows N] [--ncompl K] [--seed S]
"""
import os
import sys
import random
import importlib
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L41 = importlib.import_module("41_lib")
X39 = importlib.import_module("39_lib")
I39 = importlib.import_module("39_idem")
P = X39.P


def set_points_39(E39, V):
    """overwrite the value sets of a 39 engine by the integer points V (reduced mod P), as its constructor would"""
    E39.V = [{c: [x % P for x in vc[c]] for c in vc} for vc in V]
    Q = E39.Q
    assert Q == len(V)
    for c in E39.cols:
        for k in range(E39.nc[c]):
            arr = np.zeros((Q, E39.nG), dtype=np.int64)
            for gi, g in enumerate(E39.G):
                v = g[E39.ci[c]][k]
                for q in range(Q):
                    arr[q, gi] = E39.V[q][c][v]
            E39.vals[(c, k)] = arr
    for c in E39.cols:
        for k1 in range(E39.nc[c]):
            for k2 in range(E39.nc[c]):
                if k1 != k2:
                    E39.invdiff[(c, k1, k2)] = X39.inv_mod_arr(E39.vals[(c, k1)] - E39.vals[(c, k2)])


def residues(A):
    """exact Op -> {key: int64 array mod P}"""
    dinv = pow(A.den % P, P - 2, P)
    return {k: (L41.mod_array(v, P) * dinv) % P for k, v in A.d.items()}


def same(Ares, B39):
    ks = set(Ares) | set(B39)
    for k in ks:
        a = Ares.get(k)
        b = B39.get(k)
        if a is None:
            a = np.zeros_like(b)
        if b is None:
            b = np.zeros_like(a)
        if not ((a % P) == (b % P)).all():
            return False
    return True


def main():
    a = sys.argv[1:]
    case = a[0]
    narrows = int(a[a.index("--narrows") + 1]) if "--narrows" in a else 60
    ncompl = int(a[a.index("--ncompl") + 1]) if "--ncompl" in a else 10
    seed = int(a[a.index("--seed") + 1]) if "--seed" in a else 41
    rnd = random.Random(seed)
    C = L41.CaseData(case)
    V = L41.make_points(sorted(C.cc), C.cc, 2, "A")
    L41.log("%s: points %s" % (case, V))
    XE = L41.XEng(case, C.cc, V)
    C39 = X39.Case(case, Q=2, seed=1)
    E39 = C39.E
    set_points_39(E39, V)
    assert C39.st == C.st and C39.whole == C.whole and sorted(C39.arrows) == C.arrows
    arr = L41.load_arrow_table(case)
    st = Counter()
    # complement idempotents
    idem = {r["T"]: r for r in L41.jload(os.path.join(L41.DATA39, "idem_%s.json.gz" % case))["rows"]} if C.n > C.nW else {}
    G41, G39 = {}, {}

    def g41(W):
        if W not in G41:
            dec = L41.decompose(C, W)
            G, chk = L41.build_G(XE, C, W, g41, dec, idem[W]["info"])
            for k, v in chk.items():
                st["idempotent check %s: %s" % (k.split()[0] if k.startswith("lam") else k, v)] += 1
            G41[W] = G
        return G41[W]

    def g39(W):
        if W not in G39:
            dec = I39.decompose(C39, W)
            G, _ = I39.build(E39, C39, W, g39, dec)
            G39[W] = G
        return G39[W]
    comps = [T for T in range(C.n) if not C.whole[T]]
    for T in rnd.sample(comps, min(ncompl, len(comps))):
        eq = same(residues(g41(T)), g39(T))
        st["complement idempotent: exact = 39 engine mod P: %s" % eq] += 1
    # arrows
    wi = [ar for ar in C.arrows if C.whole[ar[0]] and C.whole[ar[1]] and arr[ar][1] > 0]
    wn = [ar for ar in C.arrows if C.whole[ar[0]] and C.whole[ar[1]] and arr[ar][1] == 0]
    cc = [ar for ar in C.arrows if not (C.whole[ar[0]] and C.whole[ar[1]])]
    k3 = narrows // 3
    sample = rnd.sample(wi, min(k3, len(wi))) + rnd.sample(wn, min(k3, len(wn))) + \
        rnd.sample(cc, min(narrows - 2 * k3, len(cc)))
    ctl_done = False
    for (T, U) in sample:
        d = arr[(T, U)][0]
        Z = L41.arrow_op(XE, C, T, U, d, g41)
        Z39 = X39.arrow_op(C39, T, U, d, g39)
        kind = ("C" if not C.whole[T] else "W") + ("C" if not C.whole[U] else "W") + (" inv" if arr[(T, U)][1] else "")
        st["arrow %s: exact = 39 engine mod P: %s" % (kind, same(residues(Z), Z39))] += 1
        st["arrow non-zero (exact): %s" % bool(Z)] += 1
        if not ctl_done and Z:
            k0 = next(iter(Z.d))
            Zp = L41.Op({k: v.copy() for k, v in Z.d.items()}, Z.den)
            Zp.d[k0][0, 0] = Zp.d[k0][0, 0] + P * Z.den
            Z1 = L41.Op({k: v.copy() for k, v in Z.d.items()}, Z.den)
            Z1.d[k0][0, 0] = Z1.d[k0][0, 0] + Z.den
            st["control: value + P (exactly different, equal mod P): detected mod P: %s; detected exactly: %s" % (
                not same(residues(Zp), Z39), not XE.equal(Zp, Z))] += 1
            st["control: value + 1: detected mod P: %s" % (not same(residues(Z1), Z39))] += 1
            ctl_done = True
        # a 2-path at the base point
        for V_ in C.out[U][:2]:
            d2 = arr[(U, V_)][0]
            B = XE.base(L41.arrow_op(XE, C, U, V_, d2, g41))
            cb = XE.comp_base(Z, B, C.st[T])
            B39 = E39.base(X39.arrow_op(C39, U, V_, d2, g39))
            cb39 = E39.comp_base(Z39, B39, C.st[T], None)
            dinv = pow(cb.den % P, P - 2, P)
            r = {k: np.array([int(x) % P for x in v], dtype=np.int64) * dinv % P for k, v in cb.d.items()}
            ok = all(((r.get(k, np.zeros(2, dtype=np.int64)) - cb39.get(k, np.zeros(2, dtype=np.int64))) % P == 0).all()
                     for k in set(r) | set(cb39))
            st["2-path at the base point: exact = 39 engine mod P: %s" % ok] += 1
    L41.log("RESULT %s port test (seed %d):" % (case, seed))
    for k, v in sorted(st.items()):
        L41.log("   %6d  %s" % (v, k))
    bad = [k for k in st if k.endswith("False") and "control" not in k]
    L41.log("ALL PORT CHECKS PASSED: %s" % (not bad))


if __name__ == "__main__":
    main()
