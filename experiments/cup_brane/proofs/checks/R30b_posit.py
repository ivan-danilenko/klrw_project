"""
R30b (referee of 30's Prop. 30.7') -- numerical test of the positivity conclusion of Prop. 30.7' in type D_4, including a
factor whose canonical basis is NOT a weight basis.

    python3 R30b_posit.py [--big 2,0,1,1] [--tail 0,0]      (plain python3; imports R30_cyclo.py read-only)

Prop. 30.7' (Step 4) concludes, for V(l_1) (x) ... (x) V(l_k) (dominant labels, finite simply-laced type):

  (P)  every element of Lusztig's canonical basis of a weight space lies in  e + v^-1 Z_{>=0}[v^-1] . S,
       S = pure tensors of the factors' canonical bases, e in S (coefficient exactly 1 at e).

The fixer's check 30_posit.py tested (P) only in type A and only with minuscule factors (factor bases = weight bases).
Here, type D_4 (nodes 0 - 1 - {2,3}, node 1 trivalent; omega_1 = node 0, omega_3, omega_4 = nodes 2, 3 minuscule):

  T   := V(om_1) (x) V(om_1) (x) V(om_3) (x) V(om_4)      (minuscule factors; default --big 2,0,1,1)
  BIG := 2 om_1 + om_3 + om_4  (NOT minuscule);  V(BIG) = U^- . (top vector) inside T  (multiplicity one)
  W   := T (x) V(om_1) (x) V(om_1)                        (the D_4 omega_1 cup's red labels after the big one)
  weight space: total lowering nu = (2,2,1,1) = lowering of the lowest weight of V(om_1)  (the cup's nu)

Facts used to read B(BIG) and B(V(BIG) (x) V (x) V) off the computation (Lusztig 27.1.7, 27.3.6; Bao-Wang Prop. 2.11):
B(T) cap V(BIG) is a basis of V(BIG) and equals B(BIG); B(W) cap (V(BIG) (x) V (x) V) is the canonical basis of
V(BIG) (x) V (x) V.  Both are TESTED, not assumed: (C1) #(B(T)_beta cap V(BIG)) == dim V(BIG)_beta for every beta;
(C2) #(B(W)_nu cap (V(BIG) (x) V (x) V)) == dim (V(BIG) (x) V (x) V)_nu.

Tests:
  (P_T)  (P) for B(T) at every lowering beta <= nu (minuscule factors, type D)            -- conventions, type D
  (P_W)  (P) for B(W)_nu on the 6-fold minuscule pure tensors                               -- conventions, type D
  (P_B)  (P) for the canonical basis of V(BIG) (x) V(om_1) (x) V(om_1) on B(BIG) (x) B (x) B  -- the case with a
         non-trivial factor basis: each element expanded in B(BIG) (x) B (x) B must have exactly one coefficient 1 and
         all other coefficients in v^-1 Z_{>=0}[v^-1]
  (N)    control: the inverse expansion (pure tensors b' (x) w (x) w' in the canonical basis of V(BIG) (x) V (x) V) must
         contain negative coefficients somewhere (otherwise the sign test would be vacuous)

Prediction (written here before the first run): (C1), (C2) hold; (P_T), (P_W), (P_B) hold; (N) finds negative
coefficients.  A failure of (P_B) with (C1), (C2), (P_W) holding would contradict Prop. 30.7' (or Bao-Wang 2.12(3) /
WebCB Cor. 8.8), not just a convention.

Membership in V(BIG) is decided by ranks of exact Laurent-polynomial vectors evaluated at two random points mod
p = 2^31 - 1 (both must agree); all canonical-basis arithmetic is exact (R30_cyclo's Laurent polynomials).
"""
import sys
import os
import random
import importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("R30_cyclo", os.path.join(HERE, "R30_cyclo.py"))
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)

P = R.P_MOD


def cartan_D4():
    C = [[2, -1, 0, 0], [-1, 2, -1, -1], [0, -1, 2, 0], [0, -1, 0, 2]]
    return C


def vec_eval(x, cols, t):
    row = [0] * len(cols)
    for tt, c in x.items():
        row[cols[tt]] = R.eval_mod(c, t)
    return row


def positivity_report(expansions):
    """expansions: dict lead -> dict term -> Laurent poly.  Checks (P)."""
    n_coef = n_neg = n_badexp = n_lead = 0
    for e, b in expansions.items():
        if b.get(e) != R.ONE:
            n_lead += 1
        for t, c in b.items():
            for d, a in c.items():
                n_coef += 1
                if a < 0:
                    n_neg += 1
                if t != e and d >= 0:
                    n_badexp += 1
    return n_coef, n_neg, n_badexp, n_lead


def main():
    args = sys.argv[1:]
    big = (2, 0, 1, 1)
    if "--big" in args:
        big = tuple(int(x) for x in args[args.index("--big") + 1].split(","))
    C = cartan_D4()
    V = {k: R.Minu(C, k) for k in (0, 2, 3)}
    for k, m in V.items():
        assert m.dim == 8, (k, m.dim)
    V1 = V[0]
    nu = V1.d[V1.low]
    R.log("D_4: dims of V(om_1), V(om_3), V(om_4) = 8, 8, 8; nu (lowering of lowest weight of V(om_1)) = %s" % (nu,))
    assert big[1] == 0, "the trivalent node's fundamental module is not minuscule"
    mods_T = []
    for i, m in enumerate(big):
        if m:
            mods_T += [V[i]] * m
    mods_W = mods_T + [V1, V1]
    KT = len(mods_T)
    TS_T = R.Tensor(C, mods_T, nu)
    TS_W = R.Tensor(C, mods_W, nu)

    # ---------------------------------------------------------------- B(W)_nu on 6-fold minuscule pure tensors
    basis_W = TS_W.basis_at(nu)
    R.log("W = T (x) V(om_1) (x) V(om_1), BIG = %s: %d factors, weight space (lowering nu) of dim %d"
          % (big, len(mods_W), len(basis_W)))
    cbW, keyW, AW, badW = R.canonical_basis(TS_W, basis_W)
    nbarW = sum(1 for b in cbW.values() if not R.veq(TS_W.psi(b), b))
    nc, nn, nb, nl = positivity_report(cbW)
    R.log("(P_W) B(W)_nu: %d elements, triangularity violations %d, Psi(b) != b: %d; coefficients %d, negative %d, "
          "off-diagonal exponent >= 0: %d, leading != 1: %d" % (len(cbW), badW, nbarW, nc, nn, nb, nl))
    PW_ok = badW == 0 and nbarW == 0 and nn == 0 and nb == 0 and nl == 0

    # ---------------------------------------------------------------- B(T)_beta and V(BIG)_beta for beta <= nu
    betas = set()
    for t in basis_W:
        betas.add(TS_T.lowering(t[:KT]))
    betas = sorted(betas)
    top = tuple([0] * KT)
    # V(BIG)_beta spanned by F_i V(BIG)_{beta - alpha_i}; keep exact spanning vectors, prune by rank mod p
    pts = [random.randrange(2, P - 1) for _ in range(2)]
    span = {tuple([0] * 4): [{top: dict(R.ONE)}]}
    allbetas_needed = set()
    for b in betas:
        # all beta' <= b
        def rec(i, cur):
            if i == 4:
                allbetas_needed.add(tuple(cur))
                return
            for a in range(b[i] + 1):
                rec(i + 1, cur + [a])
        rec(0, [])
    order_b = sorted(allbetas_needed, key=lambda x: sum(x))
    cbT = {}
    keyT = None
    PT = [0, 0, 0, 0]
    C1_fail = 0
    inV = {}   # beta -> set of B(T) leads lying in V(BIG)
    for b in order_b:
        if sum(b) > 0:
            vecs = []
            for i in range(4):
                if b[i] == 0:
                    continue
                prev = tuple(b[x] - (1 if x == i else 0) for x in range(4))
                for v in span.get(prev, []):
                    w = TS_T.F(i, v)
                    if w:
                        vecs.append(w)
            # prune to an independent set (mod p at two points)
            keep = []
            if vecs:
                basis_b = TS_T.basis_at(b)
                cols = {t: k for k, t in enumerate(basis_b)}
                rk_prev = 0
                for v in vecs:
                    rows = [vec_eval(u, cols, pts[0]) for u in keep + [v]]
                    rk = R.rank_mod(rows)
                    if rk > rk_prev:
                        keep.append(v)
                        rk_prev = rk
            span[b] = keep
        if b not in betas:
            continue
        basis_b = TS_T.basis_at(b)
        cols = {t: k for k, t in enumerate(basis_b)}
        cb, keyT, A, bad = R.canonical_basis(TS_T, basis_b)
        nbar = sum(1 for x in cb.values() if not R.veq(TS_T.psi(x), x))
        nc, nn, nbx, nl = positivity_report(cb)
        PT[0] += nc
        PT[1] += nn + bad + nbar
        PT[2] += nbx
        PT[3] += nl
        cbT[b] = cb
        dimV = len(span[b])
        inside = set()
        for e, x in cb.items():
            ok_pts = []
            for pt in pts:
                rows = [vec_eval(u, cols, pt) for u in span[b]]
                r0 = R.rank_mod(rows) if rows else 0
                r1 = R.rank_mod(rows + [vec_eval(x, cols, pt)])
                ok_pts.append(r1 == r0)
            assert ok_pts[0] == ok_pts[1], ("random points disagree", b, e)
            if ok_pts[0]:
                inside.add(e)
        inV[b] = inside
        if len(inside) != dimV:
            C1_fail += 1
        R.log("  beta %s: dim T_beta %d, dim V(BIG)_beta %d, #B(T)_beta in V(BIG) %d" % (b, len(basis_b), dimV,
                                                                                        len(inside)))
    R.log("(C1) #(B(T)_beta cap V(BIG)) == dim V(BIG)_beta: failures %d of %d weights" % (C1_fail, len(betas)))
    R.log("(P_T) B(T) at %d weights: coefficients %d, negative/triangularity/bar failures %d, off-diagonal exponent "
          ">= 0: %d, leading != 1: %d" % (len(betas), PT[0], PT[1], PT[2], PT[3]))
    PT_ok = PT[1] == 0 and PT[2] == 0 and PT[3] == 0

    # ---------------------------------------------------------------- canonical basis of V(BIG) (x) V (x) V
    expected = 0
    for j in range(8):
        for k in range(8):
            lw = tuple(V1.d[j][i] + V1.d[k][i] for i in range(4))
            b = tuple(nu[i] - lw[i] for i in range(4))
            if min(b) < 0:
                continue
            expected += len(span.get(b, [])) if sum(b) > 0 else 1
    inside_W = {}
    for e, x in cbW.items():
        parts = {}
        for t, c in x.items():
            parts.setdefault(t[KT:], {})[t[:KT]] = c
        ok = True
        exp = {}
        for jk, cT in parts.items():
            b = TS_T.lowering(next(iter(cT)))
            if sum(b) == 0:
                coeffs = {top: cT[top]}
            else:
                coeffs = R.expand_in_cb(cT, cbT[b], keyT)
                if not set(coeffs) <= inV[b]:
                    ok = False
                    break
            for bt, c in coeffs.items():
                exp[(bt, jk)] = c
        if ok:
            inside_W[e] = exp
    R.log("(C2) #(B(W)_nu cap (V(BIG) (x) V (x) V)) = %d, dim (V(BIG) (x) V (x) V)_nu = %d" % (len(inside_W), expected))
    C2_ok = len(inside_W) == expected
    # (P_B): each expansion must have coefficient 1 at its key-maximal term and others in v^-1 Z>=0[v^-1]
    def key3(term):
        bt, jk = term
        return (sum(V1.d[jk[1]]), sum(V1.d[jk[0]]), sum(TS_T.lowering(bt)))

    n_coef = n_neg = n_badexp = n_lead_bad = 0
    leads = []
    nontriv_factor = 0
    lead_of = {}
    for e, exp in inside_W.items():
        lead = max(exp, key=key3)
        if exp[lead] != R.ONE or sum(1 for k in exp if key3(k) == key3(lead)) != 1:
            n_lead_bad += 1
            continue
        leads.append(lead)
        lead_of[lead] = e
        if sum(TS_T.lowering(lead[0])) > 0:
            # leading factor element of B(BIG) that is not the top vector
            if len(cbT[TS_T.lowering(lead[0])][lead[0]]) > 1:
                nontriv_factor += 1
        for k, c in exp.items():
            for d, a in c.items():
                n_coef += 1
                if a < 0:
                    n_neg += 1
                if k != lead and d >= 0:
                    n_badexp += 1
    distinct = len(set(leads)) == len(leads)
    R.log("(P_B) %d elements: coefficients %d, negative %d, off-diagonal exponent >= 0: %d, not exactly one leading 1: "
          "%d; leads distinct: %s; elements whose leading B(BIG)-factor is not a pure tensor of T: %d"
          % (len(inside_W), n_coef, n_neg, n_badexp, n_lead_bad, distinct, nontriv_factor))
    PB_ok = n_neg == 0 and n_badexp == 0 and n_lead_bad == 0 and distinct and len(inside_W) > 0
    # (N) control: inverse expansion of the leads (pure tensors of B(BIG) (x) B (x) B) in the canonical basis
    # triangular inverse: peel off the key3-maximal term each time
    inv_neg = inv_tot = 0
    for lead, e in lead_of.items():
        x = {lead: dict(R.ONE)}
        out = {}
        guard = 0
        while x:
            guard += 1
            assert guard < 10000
            k = max(x, key=key3)
            if k not in lead_of:
                R.log("(N) pure tensor %s is not the lead of any canonical element: (C2)/(P_B) fails" % (k,))
                break
            c = x[k]
            out[k] = c
            x = R.vadd(x, inside_W[lead_of[k]], {d: -a for d, a in c.items()})
        for k, c in out.items():
            for d, a in c.items():
                inv_tot += 1
                if a < 0:
                    inv_neg += 1
    R.log("(N) inverse expansion (B(BIG) (x) B (x) B pure tensors in the canonical basis): %d coefficients, %d negative"
          % (inv_tot, inv_neg))
    R.log("RESULT {'(C1)': %s, '(C2)': %s, '(P_T)': %s, '(P_W)': %s, '(P_B)': %s, '(N) control detects signs': %s}"
          % (C1_fail == 0, C2_ok, PT_ok, PW_ok, PB_ok, inv_neg > 0))


if __name__ == "__main__":
    main()
