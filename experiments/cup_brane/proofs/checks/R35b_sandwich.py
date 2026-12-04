"""
R35b (referee of 35 §2', Lemma 35.2'') -- independent test of the sandwiches at complement summands.

Imports nothing from 35_*.  Uses the referee libraries R35_lib (own polynomial representation: elements applied to
explicit polynomials letter by letter, own double cosets, right-insertion reduced words -- read before use) and
R35_klrw (its klrw element builder KB / LE, read before use), and klrw through alg.py (read-only).  The complement
idempotent g_V is the STORED klrw element of 26 (g_json), not 35's formula idempotent.

For a complement summand V of the 26 source state x of a complement U (s_V the source state of V):
    alpha_i = Phi_{D_i} g_V   (D_i : x -> s_V, delta 0),     beta_j = g_V Phi_{D'_j}   (D'_j : s_V -> x, delta 0)
  (A) polynomial representation, parameters 1, test polynomials of M_x, M_{s_V} (R35_lib.run_symmetric_tests):
      which alpha_i, beta_j vanish on the tests; the non-zero alpha's (beta's) are proportional with constant ratios;
      beta_j alpha_i = lambda_ij g_V with lambda_ij a non-zero constant for every pair of non-zero ones; the idempotents
      eps_ij = alpha_i beta_j / lambda_ij agree on all tests for all pairs, and are idempotent on the tests.
  (K) the referee's proposed criterion (k = 0 analogue of 38 Prop. 38.9): the kernel of phi -> phi g_V on
      Hom(P'_x, P'_{s_V})_0 is spanned by the products Phi_{x->t_W} Phi_{t_W->s_V} (W a common whole summand of x and s_V,
      W != V; for a complement W: Phi_{x->s_W} g_W Phi_{s_W->s_V} with non-zero sandwiches); writing them in the basis
      {Phi_{D_i}} (by exact linear algebra on the test evaluations, which must have full rank n), alpha_i != 0 iff the
      i-th coordinate of a generator of ker P is non-zero.  Same for the beta side.
  (P) with --keep: lambda_ij with all parameters kept (fraction field), as a coefficient times a Laurent monomial.
  (E) with --klrw (needs --keep): EXACT element-level checks in klrw over Q[params] (Laurent monomials carried as
      exponent vectors): alpha_i == 0 / != 0, beta_j == 0 / != 0, beta_j alpha_i == lambda_ij g_V, eps_ij == eps_i'j',
      eps_ij^2 == eps_ij; and, when every summand of x can be split this way, the full element
      g_x - sum_W a_W b_W / lambda_W - sum_V eps_V(choice) == stored g_U for EVERY choice of pair at every complement summand.
  --cosets: cheap combinatorial checks over ALL complement summands of the case (no algebra): no delta < 0 coset;
      n = #delta-0 cosets = sum over the summands W of P'_x of their multiplicities in P'_{s_V} (Lemma 35.2''(iv));
      D_0 (the colour-increasing bijection) is the lexicographically first colour-preserving bijection, and is the first
      delta-0 coset in 35's order (delta, d) and in R35's order (delta, length, d) whenever delta(D_0) = 0.

    sage -python R35b_sandwich.py CASE --cosets
    sage -python R35b_sandwich.py CASE U:V [U:V ...] [--deg D] [--nrand N] [--keep] [--klrw]
"""
import os
import sys
import json
import time
import itertools
from collections import Counter

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R35_lib as L  # noqa: E402

T0 = time.time()


def log(*a):
    import resource
    print("[%7.1fs]" % (time.time() - T0), *a,
          "{%.2f GB}" % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30), flush=True)


def colour_increasing(s, t):
    """d_0: the k-th strand of colour c of s goes to the k-th position of colour c of t (reds in order)"""
    pos = {}
    for q, a in enumerate(t):
        pos.setdefault(a, []).append(q)
    used = Counter()
    d = []
    for p, a in enumerate(s):
        d.append(pos[a][used[a]])
        used[a] += 1
    return tuple(d)


def summands(rows, C, U):
    """{W: multiplicity} of P'_{s_U} for a complement U (U itself and its source summands; degree 0 asserted)"""
    out = {U: 1}
    for e in rows[U]["source_summands"]:
        assert set(e["mult"]) == {"0"}, e
        out[e["V"]] = out.get(e["V"], 0) + int(e["mult"]["0"])
    return out


def cosets_mode(case):
    C = L.Case(case, parts=False)
    rows = {r["U"]: r for r in L.jload(os.path.join(HERE, "35_data", "decomp_%s.json" % case))["rows"]}
    st = Counter()
    for U in range(C.nW, C.nT):
        x = C.state[U]
        SU = summands(rows, C, U)
        for V in SU:
            if V == U or C.whole[V]:
                continue
            sV = C.state[V]
            cos = L.double_cosets(C.adj, x, sV)
            neg = [c for c in cos if c["delta"] < 0]
            st["no delta < 0 coset x -> s_V: %s" % (not neg)] += 1
            z = [c for c in cos if c["delta"] == 0]
            n = len(z)
            SV = summands(rows, C, V)
            npred = sum(SV.get(W, 0) * m for W, m in SU.items())
            st["(iv) n == sum_W c'_W: %s" % (n == npred)] += 1
            st["U itself a summand of P'_{s_V}: %s" % (U in SV)] += 1
            common = [W for W in SU if W in SV and W != V]
            st["all common summands W != V whole: %s" % all(C.whole[W] for W in common)] += 1
            d0 = colour_increasing(x, sV)
            # lexicographic minimality among ALL colour-preserving bijections: every coset representative is >= d0, and
            # d0 is run-minimal (it is the representative of its coset)
            reps = [c["d"] for c in cos]
            st["d_0 is the run-minimal representative of a coset: %s" % (d0 in reps)] += 1
            st["d_0 lexicographically <= every representative: %s" % all(d0 <= r for r in reps)] += 1
            c0 = [c for c in cos if c["d"] == d0][0]
            st["ncc(d_0) == 0 and d_0 the only representative with ncc 0: %s" % (
                c0["ncc"] == 0 and sum(1 for c in cos if c["ncc"] == 0) == 1)] += 1
            if c0["delta"] == 0:
                first35 = sorted(z, key=lambda c: c["d"])[0]["d"]
                firstR35 = sorted(z, key=lambda c: (c["len"], c["d"]))[0]["d"]
                st["delta(D_0) == 0: D_0 first in 35's order %s, in R35's order %s" % (first35 == d0, firstR35 == d0)] += 1
            else:
                st["delta(D_0) == 0: False (delta(D_0) = %d)" % c0["delta"]] += 1
            st["n = %d" % n] += 1
    log("%s: complement summands of 26 source states: %d" % (case, sum(v for k, v in st.items() if k.startswith("n = "))))
    for k, v in sorted(st.items()):
        log("  %5d  %s" % (v, k))


# ------------------------------------------------------------------------------------------------ algebra helpers
def ratio_const(P, p, q):
    """p = c q with c a constant (in P.B)?  return c, else None.  q != 0."""
    if p == 0:
        return P.B(0)
    if p.lm() != q.lm():
        return None
    c = p.lc() / q.lc()
    return c if p == c * q else None


def vec(P, outs):
    """flatten a list of output polynomials (one per test) into a dict {(k, exponent): coeff}"""
    v = {}
    for k, f in enumerate(outs):
        for e, c in f.dict().items():
            v[(k, e)] = c
    return v


def solve_rows(rowsv, basisv):
    """coordinates P (rows x n) with row_w = sum_i P[w][i] basis_i, exactly over QQ; requires rank(basis) = n"""
    from sage.all import matrix, QQ
    keys = sorted(set(k for v in basisv + rowsv for k in v))
    idx = {k: i for i, k in enumerate(keys)}
    M = matrix(QQ, len(basisv), len(keys), sparse=True)
    for i, v in enumerate(basisv):
        for k, c in v.items():
            M[i, idx[k]] = c
    rk = M.rank()
    if rk < len(basisv):
        return None, rk
    R = matrix(QQ, len(rowsv), len(keys), sparse=True)
    for i, v in enumerate(rowsv):
        for k, c in v.items():
            R[i, idx[k]] = c
    if not rowsv:
        return matrix(QQ, 0, len(basisv)), rk
    Pm = M.solve_left(R)
    assert Pm * M == R
    return Pm, rk


class Case1:
    """one case at parameters 1 (and optionally kept), with the stored data"""

    def __init__(self, case, keep):
        self.case = case
        self.C = L.Case(case)
        self.rows = {r["U"]: r for r in L.jload(os.path.join(HERE, "35_data", "decomp_%s.json" % case))["rows"]}
        self.P = L.Poly(self.C.ct, self.C.L, keep=False)
        self.Pk = L.Poly(self.C.ct, self.C.L, keep=True, frac=True) if keep else None
        self._g = {}

    def gstored(self, P, V):
        key = (id(P), V)
        if key not in self._g:
            self._g[key] = P.json_element(self.C.state[V], self.C.P0["g_json"][V])
        return self._g[key]

    def zero_cosets(self, s, t):
        cos = L.double_cosets(self.C.adj, s, t)
        assert all(c["delta"] >= 0 for c in cos), "a coset with delta < 0"
        z = [c for c in cos if c["delta"] == 0]
        z.sort(key=lambda c: c["d"])           # 35's order (delta, d lexicographic): indices comparable with 35's log
        return z


def sandwich_ops(CC, P, x, V):
    """the functions alpha_i, beta_j (R35_lib application to polynomials) and the cosets"""
    C = CC.C
    sV = C.state[V]
    gV = CC.gstored(P, V)
    ca = CC.zero_cosets(x, sV)
    cb = CC.zero_cosets(sV, x)
    assert sorted(L.inverse(c["d"]) for c in ca) == sorted(c["d"] for c in cb)
    al = []
    for c in ca:
        ph = P.pushpull(x, sV, c["d"])
        al.append((lambda ph: (lambda f: gV(ph(f))))(ph))
    be = []
    for c in cb:
        ph = P.pushpull(sV, x, c["d"])
        be.append((lambda ph: (lambda h: ph(gV(h))))(ph))
    return ca, cb, al, be, gV


def part_A(CC, U, V, deg, nrand, stat):
    """parameters 1: zero pattern, lines, lambda_ij, eps_ij equal and idempotent on the tests; criterion (K)"""
    C, P = CC.C, CC.P
    x, sV = C.state[U], C.state[V]
    ca, cb, al, be, gV = sandwich_ops(CC, P, x, V)
    n = len(ca)
    Fx = L.run_symmetric_tests(P, x, nrand=nrand, deg=deg, seed=35)
    Fs = L.run_symmetric_tests(P, sV, nrand=nrand, deg=deg, seed=36)
    A = [[a(f) for f in Fx] for a in al]
    B = [[b(h) for h in Fs] for b in be]
    za = [i for i in range(n) if all(v == 0 for v in A[i])]
    zb = [j for j in range(n) if all(v == 0 for v in B[j])]
    I = [i for i in range(n) if i not in za]
    J = [j for j in range(n) if j not in zb]
    res = dict(U=U, V=V, n=n, ncc_a=[c["ncc"] for c in ca], ncc_b=[c["ncc"] for c in cb], zero_a=za, zero_b=zb,
               d_a=[c["d"] for c in ca], d_b=[c["d"] for c in cb])
    stat["(A) some alpha and some beta non-zero on the tests: %s" % (bool(I) and bool(J))] += 1

    # lines: non-zero alpha's proportional with constant ratios
    def prop(vecs, idxs):
        if len(idxs) < 2:
            return True, []
        i0 = idxs[0]
        k0 = next(k for k, v in enumerate(vecs[i0]) if v != 0)
        cs = []
        for i in idxs[1:]:
            c = ratio_const(P, vecs[i][k0], vecs[i0][k0])
            if c is None or c == 0 or any(vecs[i][k] != c * vecs[i0][k] for k in range(len(vecs[i0]))):
                return False, cs
            cs.append(c)
        return True, cs
    pa, ca_r = prop(A, I)
    pb, cb_r = prop(B, J)
    res["ratios_a"], res["ratios_b"] = [str(c) for c in ca_r], [str(c) for c in cb_r]
    stat["(A) non-zero alphas on one line (constant ratios): %s" % pa] += 1
    stat["(A) non-zero betas on one line (constant ratios): %s" % pb] += 1
    # lambda_ij: beta_j alpha_i = lambda g_V on the tests of M_{s_V}
    gvals = [gV(h) for h in Fs]
    kg = next(k for k, v in enumerate(gvals) if v != 0)
    lam = {}
    for i in I:
        for j in J:
            outs = [al[i](B[j][k]) for k in range(len(Fs))]       # f . (beta_j alpha_i): first beta_j, then alpha_i
            c = ratio_const(P, outs[kg], gvals[kg])
            ok = c is not None and c != 0 and all(outs[k] == c * gvals[k] for k in range(len(Fs)))
            stat["(A) pair of non-zero sandwiches: beta alpha = lambda g_V, lambda != 0 on the tests: %s" % ok] += 1
            lam[(i, j)] = c
    res["lambda"] = {"%d,%d" % k: str(v) for k, v in lam.items()}
    # eps_ij = alpha_i beta_j / lambda_ij on the tests of M_x: all equal, idempotent, V-coordinate seen
    eps = {}
    for (i, j), c in lam.items():
        eps[(i, j)] = [be[j](A[i][k]) / c for k in range(len(Fx))]
    keys = sorted(eps)
    if keys:
        e0 = eps[keys[0]]
        same = all(eps[k] == e0 for k in keys)
        seen = any(v != 0 for v in e0)
        idem = all(be[keys[0][1]](al[keys[0][0]](e0[k])) / lam[keys[0]] == e0[k] for k in range(len(Fx)))
        stat["(A) eps_ij equal for all %d pairs on the tests: %s" % (len(keys), same)] += 1
        stat["(A) eps seen by the tests (non-zero on some test): %s" % seen] += 1
        stat["(A) eps idempotent on the tests: %s" % idem] += 1
        res["eps_same"], res["eps_seen"], res["eps_idem"] = same, seen, idem
    # (K) criterion: rows from the common summands
    SU = summands(CC.rows, C, U)
    SV = summands(CC.rows, C, V)
    common = [W for W in SU if W in SV and W != V]
    res["common"] = common

    def first_nonzero_sandwich(s, sW, W, tests, side):
        """a delta-0 push-pull s -> sW (side 'a': Phi g_W) or sW -> s (side 'b': g_W Phi) with non-zero sandwich"""
        gW = CC.gstored(P, W)
        for c in CC.zero_cosets(s, sW) if side == "a" else CC.zero_cosets(sW, s):
            if side == "a":
                ph = P.pushpull(s, sW, c["d"])
                fn = (lambda ph: (lambda f: gW(ph(f))))(ph)
            else:
                ph = P.pushpull(sW, s, c["d"])
                fn = (lambda ph: (lambda f: ph(gW(f))))(ph)
            if any(fn(f) != 0 for f in tests):
                return fn
        return None
    rows_a, rows_b, okK = [], [], True
    for W in common:
        if C.whole[W]:
            t = C.state[W]
            d1 = CC.zero_cosets(x, t)
            d2 = CC.zero_cosets(t, sV)
            assert len(d1) == 1 and len(d2) == 1
            f1, f2 = P.pushpull(x, t, d1[0]["d"]), P.pushpull(t, sV, d2[0]["d"])
            rows_a.append([f2(f1(f)) for f in Fx])
            g1, g2 = P.pushpull(sV, t, L.inverse(d2[0]["d"])), P.pushpull(t, x, L.inverse(d1[0]["d"]))
            rows_b.append([g2(g1(h)) for h in Fs])
        else:
            sW = C.state[W]
            FW = L.run_symmetric_tests(P, sW, nrand=nrand, deg=deg, seed=37)
            a1 = first_nonzero_sandwich(x, sW, W, Fx, "a")           # x -> s_W, Phi g_W
            b1 = first_nonzero_sandwich(sV, sW, W, FW, "b")          # s_W -> s_V, g_W Phi
            a2 = first_nonzero_sandwich(sV, sW, W, Fs, "a")          # s_V -> s_W
            b2 = first_nonzero_sandwich(x, sW, W, FW, "b")           # s_W -> x
            if None in (a1, b1, a2, b2):
                okK = False
                break
            rows_a.append([b1(a1(f)) for f in Fx])
            rows_b.append([b2(a2(h)) for h in Fs])
    if okK:
        pred = {}
        for side, rws, vecs, F in (("a", rows_a, A, Fx), ("b", rows_b, B, Fs)):
            basis = []
            for i, c in enumerate(ca if side == "a" else cb):
                if side == "a":
                    ph = P.pushpull(x, sV, c["d"])
                    basis.append(vec(P, [ph(f) for f in F]))
                else:
                    ph = P.pushpull(sV, x, c["d"])
                    basis.append(vec(P, [ph(h) for h in F]))
            Pm, rk = solve_rows([vec(P, r) for r in rws], basis)
            if Pm is None:
                stat["(K) side %s: push-pull evaluations not of full rank on the tests (rank %d < %d): undecided" % (
                    side, rk, n)] += 1
                continue
            stat["(K) side %s: number of rows == n - 1: %s" % (side, Pm.nrows() == n - 1)] += 1
            ker = Pm.right_kernel()
            stat["(K) side %s: ker P one-dimensional: %s" % (side, ker.dimension() == 1)] += 1
            if ker.dimension() == 1:
                kv = ker.basis()[0]
                nz = [i for i in range(n) if kv[i] != 0]
                actual = I if side == "a" else J
                stat["(K) side %s: predicted non-zero sandwiches == observed: %s" % (side, nz == actual)] += 1
                pred[side] = (str(list(kv)), str([list(r) for r in Pm.rows()]))
        res["criterion"] = pred
    else:
        stat["(K) a complement common summand without a non-zero sandwich on the tests: undecided"] += 1
    log("U=%d V=%d n=%d: zero alpha %s, zero beta %s (35's index order; ncc a %s); ratios a %s b %s; lambdas %s; "
        "eps equal %s idempotent %s seen %s; common summands %s; criterion %s" % (
            U, V, n, za, zb, res["ncc_a"], res["ratios_a"], res["ratios_b"], sorted(set(res["lambda"].values())),
            res.get("eps_same"), res.get("eps_idem"), res.get("eps_seen"),
            [(W, "w" if C.whole[W] else "c") for W in common], res.get("criterion")))
    return res


# ------------------------------------------------------------------------------------------------ parameters kept
def lam_split(Pk, lam):
    """lam in Frac(QQ[params]) = c * monomial (possibly negative exponents) -> (c in QQ, exponent dict)"""
    from sage.all import QQ
    num, den = lam.numerator(), lam.denominator()
    assert len(num.monomials()) == 1 and len(den.monomials()) == 1, lam
    c = QQ(num.coefficients()[0]) / QQ(den.coefficients()[0])
    ex = {}
    names = num.parent().variable_names()
    for nm, a, b in zip(names, num.monomials()[0].exponents()[0], den.monomials()[0].exponents()[0]):
        if a - b:
            ex[nm] = int(a - b)
    return c, ex


def lambdas_kept(CC, U, V, I, J, ca, cb):
    """lambda_ij with all parameters kept: (c, exponent dict) for (i, j) in I x J"""
    C, Pk = CC.C, CC.Pk
    x, sV = C.state[U], C.state[V]
    gV = CC.gstored(Pk, V)
    Fs = L.run_symmetric_tests(Pk, sV, nrand=2, deg=3, seed=38)
    gv = [gV(h) for h in Fs]
    k = next(k for k, v in enumerate(gv) if v != 0)
    out = {}
    for i in I:
        pa = Pk.pushpull(x, sV, ca[i]["d"])
        for j in J:
            pb = Pk.pushpull(sV, x, cb[j]["d"])
            o = [gV(pa(pb(gV(h)))) for h in Fs]
            c = ratio_const(Pk, o[k], gv[k])
            assert c is not None and c != 0 and all(o[m] == c * gv[m] for m in range(len(Fs))), (U, V, i, j)
            out[(i, j)] = lam_split(Pk, c)
    return out


def lambda_whole_kept(CC, x, t):
    C, Pk = CC.C, CC.Pk
    z = CC.zero_cosets(x, t)
    assert len(z) == 1
    d = z[0]["d"]
    ap, bp = Pk.pushpull(x, t, d), Pk.pushpull(t, x, L.inverse(d))
    lam = ap(bp(Pk.R(1)))
    c = Pk.is_const(lam)
    assert c is not None and c != 0
    return d, lam_split(Pk, c)


# ------------------------------------------------------------------------------------------------ klrw, exact
def part_E(CC, U, info, stat):
    """exact checks in klrw for every complement summand of U in `info` ({V: (resA, lam_kept)}); the full g_U for every
    choice of pair at each complement summand (others at their first pair) when all complement summands are in info"""
    import R35_klrw as RK
    C = CC.C
    x = C.state[U]
    K = RK.KB(C.ct, x)
    LE = RK.LE

    def shifted(le, ex, sign=1):
        return LE(le.el, {k: le.ex.get(k, 0) + sign * ex.get(k, 0) for k in set(le.ex) | set(ex)})

    def is_zero(terms):
        z, _ = K.combine(terms)
        return z == 0
    epsV = {}
    for V, (rA, lamk) in info.items():
        sV = C.state[V]
        gV = LE(*K.combine(K.stored(sV, C.P0["g_json"][V])))
        al = [K.pushpull(x, sV, d) * gV for d in rA["d_a"]]
        be = [gV * K.pushpull(sV, x, d) for d in rA["d_b"]]
        za = [i for i, a in enumerate(al) if a.el == 0]
        zb = [j for j, b in enumerate(be) if b.el == 0]
        stat["(E) zero alphas in klrw == zero on the tests (A): %s" % (za == rA["zero_a"])] += 1
        stat["(E) zero betas in klrw == zero on the tests (A): %s" % (zb == rA["zero_b"])] += 1
        I = [i for i in range(len(al)) if i not in za]
        J = [j for j in range(len(be)) if j not in zb]
        eps = {}
        for i in I:
            for j in J:
                c, ex = lamk[(i, j)]
                ba = be[j] * al[i]
                ok = is_zero([(1, ba), (-c, shifted(gV, ex))])
                stat["(E) beta_j alpha_i == lambda_ij g_V exactly: %s" % ok] += 1
                ab = al[i] * be[j]
                eps[(i, j)] = (1 / c, shifted(ab, ex, -1))          # eps = (1/c) * ab * params^-ex
        keys = sorted(eps)
        c0, e0 = eps[keys[0]]
        for k in keys[1:]:
            c1, e1 = eps[k]
            ok = is_zero([(c1, e1), (-c0, e0)])
            stat["(E) eps_ij == eps_first exactly (V=%d, pair %s vs %s): %s" % (V, k, keys[0], ok)] += 1
        for k in keys:
            c1, e1 = eps[k]
            sq = e1 * e1
            ok = is_zero([(c1 * c1, sq), (-c1, e1)])
            stat["(E) eps_ij idempotent exactly: %s" % ok] += 1
        epsV[V] = eps
        log("  (E) U=%d V=%d: zero alpha %s, zero beta %s in klrw; pairs %s" % (U, V, za, zb, keys))
    # full g_U for every choice
    SU = [e["V"] for e in CC.rows[U]["source_summands"]]
    comps = [W for W in SU if not C.whole[W]]
    if any(W not in epsV for W in comps):
        stat["(E) full g_U not built (a complement summand not in the run)"] += 1
        return
    gx = K.gidem(x)
    whole_terms = []
    for W in SU:
        if not C.whole[W]:
            continue
        t = C.state[W]
        d, (c, ex) = lambda_whole_kept(CC, x, t)
        ab = K.pushpull(x, t, d) * K.pushpull(t, x, L.inverse(d))
        whole_terms.append((-1 / c, shifted(ab, ex, -1)))
    stored = [(-1, t_) for _, t_ in K.stored(x, C.P0["g_json"][U])]
    first = {W: sorted(epsV[W])[0] for W in comps}
    nb = 0
    for W in comps:
        for k in sorted(epsV[W]):
            choice = dict(first)
            choice[W] = k
            terms = [(1, gx)] + whole_terms
            for W2 in comps:
                c, e = epsV[W2][choice[W2]]
                terms.append((-c, e))
            ok = is_zero(terms + stored)
            nb += 1
            stat["(E) full g_U(choice) == stored g_U exactly: %s" % ok] += 1
            if W == comps[0] and k == first[W]:
                # controls: drop one complement summand's eps; negate it
                c, e = epsV[W][k]
                bad1 = [tm for tm in terms if tm[1] is not e]
                stat["(E) control: complement eps omitted -> difference non-zero: %s" % (not is_zero(bad1 + stored))] += 1
                bad2 = bad1 + [(c, e)]
                stat["(E) control: complement eps sign flipped -> difference non-zero: %s" % (not is_zero(bad2 + stored))] += 1
    log("  (E) U=%d: full g_U built for %d choices of pairs (complement summands %s)" % (U, nb, comps))


def main():
    a = sys.argv[1:]
    case = a[0]
    if "--cosets" in a:
        cosets_mode(case)
        log("done")
        return
    deg = int(a[a.index("--deg") + 1]) if "--deg" in a else 5
    nrand = int(a[a.index("--nrand") + 1]) if "--nrand" in a else 4
    keep = "--keep" in a
    kl = "--klrw" in a
    assert not kl or keep, "--klrw needs --keep (lambda with parameters)"
    pairs = [tuple(int(z) for z in s.split(":")) for s in a[1:] if ":" in s]
    CC = Case1(case, keep)
    log("%s: summands %s; tests deg <= %d, %d random; parameters kept for lambda: %s; klrw: %s" % (
        case, pairs, deg, nrand, keep, kl))
    stat = Counter()
    byU = {}
    for U, V in pairs:
        r = part_A(CC, U, V, deg, nrand, stat)
        lamk = None
        if keep:
            I = [i for i in range(r["n"]) if i not in r["zero_a"]]
            J = [j for j in range(r["n"]) if j not in r["zero_b"]]
            lamk = lambdas_kept(CC, U, V, I, J, [dict(d=d) for d in r["d_a"]], [dict(d=d) for d in r["d_b"]])
            log("  (P) U=%d V=%d: lambda_ij with parameters %s" % (U, V, {k: (str(c), ex) for k, (c, ex) in lamk.items()}))
        byU.setdefault(U, {})[V] = (r, lamk)
    if kl:
        for U, info in byU.items():
            part_E(CC, U, info, stat)
    for k, v in sorted(stat.items()):
        log("  %5d  %s" % (v, k))
    log("done")


if __name__ == "__main__":
    main()
