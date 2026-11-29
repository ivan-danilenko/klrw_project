"""
16 -- the division part H_div of the Y homotopy, read off from the test set.

On C_L = 1 (x) C(w') of a stack word w = w'.m (Y side):  mu0 R F + [d_L, Ht] = b x_m (data, b = mu0 e),
R F + [d_L, H_div] = Q = e x_m + c0 (renormalised bigon),  hence  Ht = mu0 H_div - K,  [d_L, K] = mu0 c0.
For a multiplicity-free prefix w' the dot-lemma homotopy is the Koszul one: K = sum_j mu0 gamma_j h_j,
h_j(I) = (-1)^{#{i in I : i > j}} Psi_j(I -> I + j)  (reverse elementary move, 09 Prop. 8.2 / 12 Thm. 2.3).

    python3 16_hdiv.py 16_data/onestack_<..>.json [component-substring]     # prints H_div = (Ht + K)/mu0 by shape
"""
import os
import sys
import json
import importlib
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
T = importlib.import_module("16_lib")
SH = importlib.import_module("16_show")
L6 = importlib.import_module("06_lib")
log = T.log


def koszul_h(O, j):
    """h_j on C_L: I -> I + j (j not in I), reverse elementary move with Koszul sign"""
    S = O.S

    def h(I):
        if j in I or O.m in I:
            return {}
        J = I | {j}
        el = L6.Dlab(S, S.labels(I), S.labels(J))
        return {J: (-1) ** sum(1 for i in I if i > j) * el}
    return h


def multiplicity_free(word):
    return len(set(word)) == len(word)


def dot_part(O, B, f, upto):
    """K with [d_L, K] = f on C_L for a multiplicity-free prefix (Koszul): returns (map, gamma)"""
    gam = B.expand(f, upto)
    K = defaultdict(dict)
    for I in O.CL():
        acc = {}
        for j, g in gam.items():
            if g == 0:
                continue
            assert g.denominator() == 1, ("non-polynomial gamma", j, g)
            gD = B.to_dot(B.Rg(g.numerator()), O.S, O.S.labels(I))
            for J, el in koszul_h(O, j)(I).items():
                acc[J] = acc[J] + gD * el if J in acc else gD * el
        K[I] = {J: x for J, x in acc.items() if not x.is_zero()}
    return dict(K), gam


def check_dot(O, B, K, f):
    bad = 0
    for I in O.CL():
        lhs = T.addrows(T.compose(O.dL, T.as_fn(K), I, O.zero), T.compose(T.as_fn(K), O.dL, I, O.zero))
        rhs = {I: B.to_dot(f, O.S, O.S.labels(I)) * O.eI(I)}
        if T.addrows(lhs, rhs, coeffs=[1, -1]):
            bad += 1
    return bad


def hdiv_from_record(rec, s, O, R, H, verbose=True):
    word = [int(ch) for ch in s["word"]]
    m = len(word)
    B = T.Bigons(O.S.ct if hasattr(O.S, "ct") else None, s["red"], word) if False else T.Bigons(O.S.ct, s["red"], word)
    e, c0 = B.e_c0(m)
    mu0 = B.Rg(s["mu0"])
    if not multiplicity_free(word[:-1]):
        return None
    K, gam = dot_part(O, B, mu0 * c0, m - 1)
    bad = check_dot(O, B, K, mu0 * c0)
    # Ht = mu0 H_div - K  =>  mu0 H_div = Ht + K
    muH = {I: T.addrows(H.get(I, {}), K.get(I, {})) for I in O.CL()}
    if verbose:
        log("%s: word %s red %s: e = %s, c0 = %s, mu0 = %s, gamma(mu0 c0) = %s, Koszul dot part exact: %s" % (
            rec["tag"], s["word"], s["red"], e, c0, mu0, {j: g for j, g in gam.items() if g}, bad == 0))
    return dict(e=e, c0=c0, mu0=mu0, K=K, muHdiv=muH, gam=gam, B=B)


if __name__ == "__main__":
    path = sys.argv[1]
    comp = sys.argv[2] if len(sys.argv) > 2 else None
    for rec, s, O, R, H in SH.load_side(path, comp, "Y"):
        if s["N"] != 1:
            continue
        out = hdiv_from_record(rec, s, O, R, H)
        if out is None:
            log("%s: prefix not multiplicity-free, skipped" % rec["tag"])
            continue
        log(" mu0 * H_div:")
        SH.describe_map(O, {I: r for I, r in out["muHdiv"].items() if r})


# ------------------------------------------------------------------------------------------ X side
def koszul_hR(O, j):
    """h_j on C_R: I -> I + j (j not in I, m in I), reverse elementary move with Koszul sign"""
    S = O.S

    def h(I):
        if j in I or O.m not in I:
            return {}
        J = I | {j}
        el = L6.Dlab(S, S.labels(I), S.labels(J))
        return {J: (-1) ** sum(1 for i in I if i > j) * el}
    return h


def dot_part_R(O, B, f, upto):
    gam = B.expand(f, upto)
    K = defaultdict(dict)
    for I in O.CR():
        acc = {}
        for j, g in gam.items():
            if g == 0:
                continue
            assert g.denominator() == 1, ("non-polynomial gamma", j, g)
            gD = B.to_dot(B.Rg(g.numerator()), O.S, O.S.labels(I))
            for J, el in koszul_hR(O, j)(I).items():
                acc[J] = acc[J] + gD * el if J in acc else gD * el
        K[I] = {J: x for J, x in acc.items() if not x.is_zero()}
    return dict(K), gam


def check_dot_R(O, B, K, f):
    """returns the sign s with [d_R, K] = s f on C_R (0 if neither)"""
    res = set()
    for I in O.CR():
        lhs = T.addrows(T.compose(O.dR, T.as_fn(K), I, O.zero), T.compose(T.as_fn(K), O.dR, I, O.zero))
        rhs = {I: B.to_dot(f, O.S, O.S.labels(I)) * O.eI(I)}
        if not T.addrows(lhs, rhs, coeffs=[1, -1]):
            res.add(1)
        elif not T.addrows(lhs, rhs, coeffs=[1, 1]):
            res.add(-1)
        else:
            res.add(0)
    return res


def hdivX_from_record(rec, s, O, R, H, verbose=True):
    word = [int(ch) for ch in s["word"]]
    m = len(word)
    B = T.Bigons(O.S.ct, s["red"], word)
    e, c0 = B.e_c0(m)
    mu0 = B.Rg(s["mu0"])
    if not multiplicity_free(word[:-1]):
        return None
    K, gam = dot_part_R(O, B, mu0 * c0, m - 1)
    sg = check_dot_R(O, B, K, mu0 * c0)
    if verbose:
        log("%s X: word %s red %s: e = %s, c0 = %s, mu0 = %s, b = %s, [d_R, K] = s mu0 c0 with s in %s" % (
            rec["tag"], s["word"], s["red"], e, c0, mu0, s.get("b"), sg))
    return dict(e=e, c0=c0, mu0=mu0, K=K, sign=sg, B=B)
