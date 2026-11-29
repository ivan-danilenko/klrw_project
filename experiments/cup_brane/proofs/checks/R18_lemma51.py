"""
R18: the even case of 18 Lemma 5.1.  Two-stack cube (Prop. 6 convention), left word 2132 (red 2), right word 3 (red 2);
T = an even map of the left factor that is not a chain map: T(U_L) = x_4 (dot on the strand labelled 4) e.
Compare d(T x 1) - (T x 1) d  with  (d_1 T - T d_1) x 1  and with  (-1)^{|U_Y|} (d_1 T - T d_1) x 1.
Also the odd case: T = Y_2 (raise slot 2) of the left factor, T~ = (-1)^{|U_Y|} T x 1:  [d, T~] = [d_1, T] x 1 ?

    sage -python R18_lemma51.py
"""
import sys, os
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from R18_assembly import Env  # noqa
from R18_lib import One, log  # noqa
from cupbrane import make_algebra  # noqa
from sage.rings.rational_field import QQ  # noqa

ct = ["A", 3]
wl, wr = (2, 1, 3, 2), (3,)
KL = make_algebra(ct, [(2, wl), (2, wr)], base=QQ)
E = Env(ct, KL, 2, wl, 2, wr)
OL = E.OL


def Tl_even(UL):
    return {UL: OL.xv(UL, 4) * OL.S.eI(UL)}


def Tl_odd(UL):
    z = 2
    if z in UL:
        return {}
    J = frozenset(UL) | {z}
    return {J: OL.eps(UL, z) * OL.br(UL, J, OL.sig())}


def ext(Tl, signed):
    def T(V):
        UL, UR = V
        s = (-1 if len(UR) % 2 else 1) if signed else 1
        return {(J, UR): s * E.conv(OL, el, (J, UR), "L") for J, el in Tl(UL).items()}
    return T


def mul(A, B, V):
    acc = defaultdict(lambda: KL.zero())
    for u, a in A(V).items():
        for w, b in B(u).items():
            acc[w] += a * b
    return acc


def d1T(Tl, sgn):
    """(d_1 T + sgn T d_1) of the left factor, extended by 1 with optional (-1)^{|U_Y|}"""
    def f(UL):
        acc = defaultdict(lambda: OL.zero)
        for J, a in OL.d(UL).items():
            for K, b in Tl(J).items():
                acc[K] += a * b
        for J, a in Tl(UL).items():
            for K, b in OL.d(J).items():
                acc[K] += sgn * a * b
        return {K: v for K, v in acc.items() if not v.is_zero()}
    return f


for name, Tl, signedT, sgn in (("even, T x 1 unsigned", Tl_even, False, -1), ("odd, (-1)^|U_Y| T x 1", Tl_odd, True, 1)):
    T = ext(Tl, signedT)
    lhs_fail_plain = lhs_fail_signed = nonzero = 0
    C1 = d1T(Tl, sgn)
    for V in E.verts:
        a1 = mul(E.d, T, V)
        a2 = mul(T, E.d, V)
        lhs = defaultdict(lambda: KL.zero())
        for w, x in a1.items():
            lhs[w] += x
        for w, x in a2.items():
            lhs[w] += sgn * x
        lhs = {w: x for w, x in lhs.items() if not x.is_zero()}
        nonzero += bool(lhs)
        UL, UR = V
        for signed, cnt in ((False, "plain"), (True, "signed")):
            s = (-1 if len(UR) % 2 else 1) if signed else 1
            rhs = {(J, UR): s * E.conv(OL, el, (J, UR), "L") for J, el in C1(UL).items()}
            diff = {w: lhs.get(w, KL.zero()) - rhs.get(w, KL.zero()) for w in set(lhs) | set(rhs)}
            if any(not x.is_zero() for x in diff.values()):
                if cnt == "plain":
                    lhs_fail_plain += 1
                else:
                    lhs_fail_signed += 1
    log("%s: commutator non-zero at %d/%d sources; = [d_1,T] x 1 fails at %d; = (-1)^{|U_Y|}[d_1,T] x 1 fails at %d"
        % (name, nonzero, len(E.verts), lhs_fail_plain, lhs_fail_signed))
