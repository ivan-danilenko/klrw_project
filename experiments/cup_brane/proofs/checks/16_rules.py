"""
16 -- Task C: solver-free one-stack data for one twin (N = 1).

Stack word w = w'.m, Same = {a}, z = the innermost free linker of the arc (a, m) (14 Def. 3.2), z' = the other
linker (the second slot of colour adjacent to c = c(m) strictly between a and m).  R = the division edge of 14
(checks/14_rdiv.py).  Rule D (the division homotopy, R F + [d_L, H_div] = Q on C_L):

  D1  a not in I:                 (e / lc_a)            k(I, a) * Psi_a(I -> I + a)                  (raise of the twin)
  D2  z, z' not in I:             (e / t_{c,c(z)})      k(I, z) * Psi_z(I -> I + z)                  (raise of z)
  D3  a, z not in I:              r lc_a q_D3           k(I, z) * beta(I -> I + z; a <-> m)          (exchange, z raised)
                                  q_D3 = 1 (z' not in I),  q(a, z') (z' in I)
  D4  a not in I, z or z' in I:   r q_D4                k(I, a) * beta(I -> I + a; a <-> m)          (m's strand up into a's slot)
                                  q_D4 = t_{c,c(z)} (only z in I), t_{c,c(z')} (only z' in I),
                                         t_{c,c(z')} q(m, z) + t_{c,c(z)} q(a, z')  (both)
  with e = the x_m-coefficient of Q = floor(P / zeta zeta') (16_lib.Bigons), lc_a = the x_a-coefficient of the bigon
  P_a of a (one factor: u_c x_a or t_{c,c(y)} x_a + ..., by the pairing identity), k(I, s) = (-1)^{#{i in I : i > s}},
  q(s, y) = t_{c(s),c(y)} x_s + t_{c(y),c(s)} x_y (labelled dots at the source), beta = klrw basis braid of the bijection.

    python3 16_rules.py hdiv TYPE RANK RED WORD [--negctrl]
    python3 16_rules.py hdiv-testset          # every N = 1 Y word of the test set
"""
import os
import sys
import json
import glob
import time
import importlib
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
T = importlib.import_module("16_lib")
L6 = importlib.import_module("06_lib")
RD = importlib.import_module("14_rdiv")
log = T.log


def kos(I, s):
    return (-1) ** sum(1 for i in I if i > s)


class OneTwin:
    def __init__(self, ct, red, word, z=None):
        self.O = T.onestack(ct, red, word)
        O = self.O
        S = O.S
        assert len(O.same) == 1
        self.a = O.same[0]
        self.m = O.m
        self.c = O.c
        zs = RD.linkers(O)
        assert zs, "no free linker"
        self.z = zs[0] if z is None else z
        lk = [y for y in range(self.a + 1, self.m) if L6.adjacent(S, S.col(y), self.c)]
        others = [y for y in lk if y != self.z]
        assert len(others) == 1, ("linkers", lk)
        self.zp = others[0]
        self.B = T.Bigons(ct, red, word)
        tw = [y for y in range(1, self.zp) if S.col(y) == S.col(self.zp)]
        self.y = tw[-1] if tw and tw[-1] < self.a else None      # interlaced spectator pair (y, z')
        self.completion = True
        self.attach = True
        self.attach_sign = 1
        self.attach_outer = 1
        e, c0 = self.B.e_c0(self.m)
        self.e, self.c0 = e, c0
        Pa = self.B.P(self.a)
        self.lca = Pa.coefficient({self.B.X[self.a]: 1}) if Pa.degree(self.B.X[self.a]) == 1 else None
        assert self.lca is not None, ("bigon of the twin not linear", Pa)
        self.Rd = RD.Rdiv(O, self.z)
        self._H = {}
        self.flip = None

    def D(self, f, I):
        """labelled polynomial -> dot ring element at the source I"""
        return self.B.to_dot(self.B.Rg(f), self.O.S, self.O.S.labels(I))

    def t(self, c1, c2):
        return self.B.Rg("t_%d_%d" % (c1, c2))

    def q(self, s, y):
        B = self.B
        return self.t(B.col(s), B.col(y)) * B.X[s] + self.t(B.col(y), B.col(s)) * B.X[y]

    def R(self, I):
        q, bad = self.Rd.R(I)
        assert not bad
        return q

    def Q(self, I):
        Qm, _ = self.B.Q(self.m)
        return self.D(Qm, I)

    def twin(self, b):
        tw = [y for y in range(1, b) if self.B.col(y) == self.B.col(b)]
        return tw[-1] if tw else None

    def primary(self, I):
        """the terms D1-D4 at the source I: list of (name, target, bijection tuple or None (bare move), labelled coeff, E, moved)"""
        B = self.B
        a, m, z, zp, c = self.a, self.m, self.z, self.zp, self.c
        Rg = B.Rg
        r = Rg("r_%d" % c)
        sig_am = list(range(1, m + 1))
        sig_am[a - 1], sig_am[m - 1] = m, a
        sig_am = tuple(sig_am)
        out = []
        if a not in I:
            out.append(("D1", I | {a}, None, Rg(self.e / self.lca) * kos(I, a), set(), {a}))
        if z not in I and zp not in I:
            out.append(("D2", I | {z}, None, Rg(self.e / self.t(c, B.col(z))) * kos(I, z), set(), {z}))
        if a not in I and z not in I:
            qd = Rg.one() if zp not in I else self.q(a, zp)
            out.append(("D3", I | {z}, sig_am, r * self.lca * qd * kos(I, z), {a, m}, {z}))
        if a not in I and (z in I or zp in I):
            if z in I and zp in I:
                qd = self.t(c, B.col(zp)) * self.q(m, z) + self.t(c, B.col(z)) * self.q(a, zp)
            elif z in I:
                qd = self.t(c, B.col(z))
            else:
                qd = self.t(c, B.col(zp))
            out.append(("D4", I | {a}, sig_am, r * qd * kos(I, a), {a, m}, {a}))
        return out

    def completions(self, I, name, J, sig, f, E, moved, level=1):
        """dot completion (level 1: the dot x_b on the outer member b of a twin pair (y, b) in the tree state is replaced
        by x_b + r_{c(b)} (-1)^{#{i in J : y < i < b}} swap(y, b)) and attached swaps (levels >= 2: a twin pair (y', b')
        in the tree state with exactly one linker z in the exchange set: factor r t_{c(b'), c(z)} (-1)^{#{i in J: y'<i<b'}})"""
        B, m = self.B, self.m
        Rg = B.Rg
        out = []
        fl = self.flip or ()
        if level == 1:
            if not self.completion:
                return out
            for b in range(1, m):
                y = self.twin(b)
                if y is None or y in I or b not in I or y in E | moved or b in E | moved:
                    continue
                fb = f.derivative(B.X[b]) if f.degree(B.X[b]) >= 1 else Rg.zero()
                if fb == 0:
                    continue
                J2 = (J - {b}) | {y}
                sig0 = list(sig) if sig is not None else list(range(1, m + 1))
                sig0[y - 1], sig0[b - 1] = sig0[b - 1], sig0[y - 1]
                sgn = (-1) ** sum(1 for i in J if y < i < b) * (-1 if "A1" in fl else 1)
                g = fb * Rg("r_%d" % B.col(b)) * sgn
                out.append((name + "+A(%d,%d)" % (y, b), J2, tuple(sig0), g, E | {y, b}, moved))
                out += self.completions(I, name + "+A(%d,%d)" % (y, b), J2, tuple(sig0), g, E | {y, b}, moved, level + 1)
            return out
        if not self.attach:
            return out
        for b in range(1, m):
            y = self.twin(b)
            if y is None or y in I or b not in I or y in E | moved or b in E | moved:
                continue
            col = B.col(b)
            conn = [x for x in E if y < x < b and B.adj(B.col(x), col)]
            if len(conn) != 1:
                continue
            zc = conn[0]
            J2 = (J - {b}) | {y}
            sig0 = list(sig)
            sig0[y - 1], sig0[b - 1] = sig0[b - 1], sig0[y - 1]
            outer = 1 if self.twin(zc) is not None and self.twin(zc) in E else 0
            sgn = (-1) ** sum(1 for i in J if y < i < b) * self.attach_sign * (-1) ** (outer * self.attach_outer) * (-1 if "A2" in fl else 1)
            g = f * Rg("r_%d" % col) * self.t(col, B.col(zc)) * sgn
            out.append((name + "+A(%d,%d)" % (y, b), J2, tuple(sig0), g, E | {y, b}, moved))
            out += self.completions(I, name + "+A(%d,%d)" % (y, b), J2, tuple(sig0), g, E | {y, b}, moved, level + 1)
        return out

    def terms(self, I):
        if self.O.m in I:
            return []
        fl = self.flip or ()
        out = []
        for (name, J, sig, f, E, moved) in self.primary(I):
            if name in fl:
                f = -f
            out.append((name, J, sig, f, E, moved))
            out += self.completions(I, name, J, sig, f, E, moved)
        return out

    def Hdiv(self, I):
        if I in self._H:
            return self._H[I]
        O, S = self.O, self.O.S
        acc = defaultdict(lambda: O.zero)
        for (name, J, sig, f, E, moved) in self.terms(I):
            br = L6.Dlab(S, S.labels(I), S.labels(J)) if sig is None else S.term_element(I, J, sig)
            acc[J] += self.D(f, I) * br
        self._H[I] = {J: x for J, x in acc.items() if not x.is_zero()}
        return self._H[I]

    def check_hdiv(self, sources=None):
        """sources of C_L where R F + [d_L, H_div] != Q"""
        O = self.O
        bad = []
        for I in (sources or O.CL()):
            lhs = T.addrows(T.compose(self.R, O.F, I, O.zero), T.compose(O.dL, self.Hdiv, I, O.zero),
                            T.compose(self.Hdiv, O.dL, I, O.zero))
            rhs = {I: self.Q(I) * O.eI(I)}
            if T.addrows(lhs, rhs, coeffs=[1, -1]):
                bad.append(I)
        return bad


def hdiv_word(ct, red, word, negctrl=False, verbose=True, side="Y"):
    t0 = time.time()
    try:
        W = OneTwin(ct, red, word) if side == "Y" else OneTwinX(ct, red, word)
    except AssertionError as e:
        log("  %s red %d: not covered (%s)" % ("".join(map(str, word)), red, str(e)[:80]))
        return None
    bad = W.check_hdiv()
    res = dict(word="".join(map(str, word)), red=red, a=W.a, z=W.z, zp=W.zp, y=W.y, nsrc=len(W.O.CL()), bad=len(bad), side=side)
    if verbose:
        log("  %s red %d: a=%d z=%d z'=%d y=%s  R F + [d_L, H_div] = Q fails at %d of %d sources%s [%.1fs]" % (
            res["word"], red, W.a, W.z, W.zp, W.y, len(bad), len(W.O.CL()),
            (" (first: %s)" % sorted(bad[0])) if bad else "", time.time() - t0))
    if negctrl:
        for sh in ("D1", "D2", "D3", "D4", "A1", "A2"):
            W._H = {}
            W.flip = (sh,)
            nb = len(W.check_hdiv())
            log("     negative control (sign of %s flipped): fails at %d sources" % (sh, nb))
            res["neg_" + sh] = nb
        W.flip = None
        W._H = {}
    return res


def testset_words(side="Y", N=1):
    out = {}
    for f in sorted(glob.glob(os.path.join(HERE, "16_data", "onestack_*.json"))):
        raw = json.load(open(f))
        for r in raw["results"]:
            if "record" not in r:
                continue
            s = r["record"][side]
            if s.get("N") == N:
                out[(s["word"], s["red"])] = (raw["ct"], r["record"]["tag"])
    return out


# ------------------------------------------------------------------------------------------ the X side (C_R)
class OneTwinX(OneTwin):
    """Rule X (the division homotopy on C_R, F R + [d_R, H^X_div] = Q):
      X1  a not in I, [z in I] = [z' in I]:      (e / lc_a)        k(I, a) Psi_a                              (raise of the twin)
      X2  z not in I, [a in I] != [z' in I]:     (e / t_{c,c(z)})  k(I, z) Psi_z                              (raise of z)
      X3  a not in I, not both z, z' in I:       r q_X3            k(I, a) beta(I -> I + a; a <-> m)          (a's strand up into m's slot)
          q_X3 = t_{c,c(z')} q(m, z) + t_{c,c(z)} q(a, z') (both linkers down),  t_{c,c(y)} (y the unique linker down)
      X4  a in I, z not in I:                    r lc_a q_X4       k(I, z) beta(I -> I + z; a <-> m)          (exchange, z raised)
          q_X4 = q(m, z') (z' not in I),  1 (z' in I)
    times the signs SX (fitted), then the same dot completion and attached swaps as on C_L."""
    SX = (1, 1, -1, -1)       # fitted on 2132 (X side of sl_4 omega_2 S_5 -> S_4), confirmed on 12342

    def primary(self, I):
        B = self.B
        a, m, z, zp, c = self.a, self.m, self.z, self.zp, self.c
        Rg = B.Rg
        r = Rg("r_%d" % c)
        s1, s2, s3, s4 = self.SX
        sig_am = list(range(1, m + 1))
        sig_am[a - 1], sig_am[m - 1] = m, a
        sig_am = tuple(sig_am)
        out = []
        inz, inzp, ina = z in I, zp in I, a in I
        if not ina and inz == inzp:
            out.append(("D1", I | {a}, None, s1 * Rg(self.e / self.lca) * kos(I, a), set(), {a}))
        if not inz and ina != inzp:
            out.append(("D2", I | {z}, None, s2 * Rg(self.e / self.t(c, B.col(z))) * kos(I, z), set(), {z}))
        if not ina and not (inz and inzp):
            if not inz and not inzp:
                qd = self.t(c, B.col(zp)) * self.q(m, z) + self.t(c, B.col(z)) * self.q(a, zp)
            elif not inz:
                qd = self.t(c, B.col(z))
            else:
                qd = self.t(c, B.col(zp))
            out.append(("D4", I | {a}, sig_am, s3 * r * qd * kos(I, a), {a, m}, {a}))
        if ina and not inz:
            qd = self.q(m, zp) if not inzp else Rg.one()
            out.append(("D3", I | {z}, sig_am, s4 * r * self.lca * qd * kos(I, z), {a, m}, {z}))
        return out

    def terms(self, I):
        if self.O.m not in I:
            return []
        fl = self.flip or ()
        out = []
        for (name, J, sig, f, E, moved) in self.primary(I):
            if name in fl:
                f = -f
            out.append((name, J, sig, f, E, moved))
            out += self.completions(I, name, J, sig, f, E, moved)
        return out

    def check_hdiv(self, sources=None):
        """sources of C_R where F R + [d_R, H^X_div] != Q"""
        O = self.O
        bad = []
        for I in (sources or O.CR()):
            lhs = T.addrows(T.compose(O.F, self.R, I, O.zero), T.compose(O.dR, self.Hdiv, I, O.zero),
                            T.compose(self.Hdiv, O.dR, I, O.zero))
            rhs = {I: self.Q(I) * O.eI(I)}
            if T.addrows(lhs, rhs, coeffs=[1, -1]):
                bad.append(I)
        return bad



# ------------------------------------------------------------------------------------------ the full Y- / X-datum
def least_monomial(B, f, upto):
    """least monomial M with M * gamma_j polynomial for the expansion of f (Prop. 1.4: M f is null-homotopic)"""
    from sage.arith.functions import lcm
    gam = B.expand(f, upto)
    dens = [B.Rg(g.denominator()) for g in gam.values() if g != 0]
    return lcm(dens) if dens else B.Rg.one()


class Datum:
    """solver-free one-stack datum for a word whose prefix w' is multiplicity-free (dot lemma = Koszul):
       N = 0:  R = Psi (bare reverse move),            H = - K
       N = 1:  R = 14's division edge, H_div = Rule D / X,  H = M H_div - K
       K = sum_j M gamma_j h_j  (Koszul reverse moves, 16_hdiv.dot_part / dot_part_R),  [d, K] = M c0.
       Y:  M R F + [d_L, H] = M e x_m;   X:  M F R + [d_R, H] = M e x_m (up to the sign of K, checked)."""

    def __init__(self, ct, red, word, side="Y", M=None):
        HD = importlib.import_module("16_hdiv")
        self.side = side
        self.O = T.onestack(ct, red, word)
        O = self.O
        self.B = T.Bigons(ct, red, word)
        B = self.B
        m = O.m
        self.e, self.c0 = B.e_c0(m)
        self.M = B.Rg(M) if M is not None else least_monomial(B, self.c0, m - 1)
        self.N = len(O.same)
        if len(set(word[:-1])) != len(word) - 1:
            raise AssertionError("prefix with twins: the dot lemma needs the 2-cells (not covered)")
        if self.N == 0:
            self.W = None
        elif self.N == 1:
            self.W = OneTwin(ct, red, word) if side == "Y" else OneTwinX(ct, red, word)
        else:
            raise AssertionError("N >= 2 not covered")
        if side == "Y":
            self.K, _ = HD.dot_part(O, B, self.M * self.c0, m - 1)
        else:
            self.K, _ = HD.dot_part_R(O, B, self.M * self.c0, m - 1)
        self._H = {}

    def R(self, I):
        O = self.O
        if self.W is None:
            return O.Psi(I) if O.m not in I else {}
        return self.W.R(I)

    def H(self, I):
        if I not in self._H:
            O = self.O
            Md = self.B.to_dot(self.M, O.S, O.S.labels(I))
            hd = self.W.Hdiv(I) if self.W is not None else {}
            sgnK = -1 if self.side == "Y" else -1
            self._H[I] = T.addrows({J: Md * x for J, x in hd.items()}, self.K.get(I, {}), coeffs=[1, sgnK])
        return self._H[I]

    def check(self):
        O = self.O
        bad = []
        srcs = O.CL() if self.side == "Y" else O.CR()
        dV = O.dL if self.side == "Y" else O.dR
        for I in srcs:
            RF = T.compose(self.R, O.F, I, O.zero) if self.side == "Y" else T.compose(O.F, self.R, I, O.zero)
            Md = self.B.to_dot(self.M, O.S, O.S.labels(I))
            lhs = T.addrows({J: Md * x for J, x in RF.items()}, T.compose(dV, self.H, I, O.zero), T.compose(self.H, dV, I, O.zero))
            rhs = {I: self.B.to_dot(self.M * self.e, O.S, O.S.labels(I)) * O.xm(I) * O.eI(I)}
            if T.addrows(lhs, rhs, coeffs=[1, -1]):
                bad.append(I)
        return bad


def datum_testset():
    """every test-set word (both sides) with N <= 1 and multiplicity-free prefix: the full datum, checked"""
    out = []
    for side in ("Y", "X"):
        for N in (0, 1):
            words = testset_words(side, N)
            for (w, red), (ct, tag) in sorted(words.items(), key=lambda kv: (len(kv[0][0]), kv[0][0])):
                if len(set(w[:-1])) != len(w) - 1:
                    continue
                t0 = time.time()
                D = Datum(ct, red, [int(ch) for ch in w], side)
                bad = D.check()
                log("  %s %-10s red %d N=%d M=%s: M R F + [d, H] = M e x_m fails at %d sources [%.1fs]" % (
                    side, w, red, N, D.M, len(bad), time.time() - t0))
                out.append((side, w, N, len(bad)))
    log("SUMMARY datum: %d words, exact %d" % (len(out), sum(1 for o in out if o[3] == 0)))
    return out


if __name__ == "__main__":
    if sys.argv[1] in ("hdiv", "hdivX"):
        ct = [sys.argv[2], int(sys.argv[3])]
        hdiv_word(ct, int(sys.argv[4]), [int(ch) for ch in sys.argv[5]], negctrl="--negctrl" in sys.argv,
                  side="Y" if sys.argv[1] == "hdiv" else "X")
    elif sys.argv[1] == "datum-testset":
        datum_testset()
    elif sys.argv[1] in ("hdiv-testset", "hdivX-testset"):
        side = "Y" if sys.argv[1] == "hdiv-testset" else "X"
        words = testset_words(side, 1)
        summ = []
        for (w, red), (ct, tag) in sorted(words.items(), key=lambda kv: len(kv[0][0])):
            mf = len(set(w[:-1])) == len(w) - 1
            log("%s (%s), prefix %s:" % (w, tag, "multiplicity-free" if mf else "with twins"))
            res = hdiv_word(ct, red, [int(ch) for ch in w], negctrl=("--negctrl" in sys.argv and len(w) <= 6), side=side)
            summ.append((w, mf, res))
        log("SUMMARY: %d words; exact: %d; covered: %d" % (len(summ), sum(1 for _, _, r in summ if r and r["bad"] == 0),
                                                             sum(1 for _, _, r in summ if r)))
        for w, mf, r in summ:
            log("   %-12s %-6s %s" % (w, "mf" if mf else "twins", "not covered" if r is None else ("EXACT" if r["bad"] == 0 else "fails %d/%d" % (r["bad"], r["nsrc"]))))
