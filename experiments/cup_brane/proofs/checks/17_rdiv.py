"""
17 -- the rightward edge by division with a normalisation nu (solver-free), for any candidate homotopy k:

    R := (nu Psi - d_L k + k d_R) / zeta'        (zeta' = prod_{a in Same} (x_m - x_a) at the source; exact division
                                                    coefficientwise in the klrw basis with dots at the source)

Candidates for k (all components I -> I + {z, m} or similar, |K| = |I| + 2):
  * "free":   14 Def. 3.2  (one twin a, free linker z):     k(I) = - r_c (-1)^{#{i in I: i > z}} beta(I -> I+z+m; a <-> m)
  * "nf":     one twin a, a linker z WITH inner twins:      k(I) = - r_c (-1)^{#{i in I: i > z}} [a <-> m]_phi(I -> I+z+m)
              ([.]_phi = the same diagram with phi at every crossing of two strands of one colour, 06_lib.bracket), and
              nu = e_z / t_{c(z), c}  (e_z = leading coefficient of the bigon P_z; 1 for a free linker).

    python3 17_rdiv.py TYPE RANK RED WORD [shape=nf] [z=..] [nu=..] [--negctrl]
"""
import os
import sys
import time
import importlib
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("17_lib")
T = importlib.import_module("16_lib")
L6 = importlib.import_module("06_lib")
log = L.log


def kos(I, s):
    return (-1) ** sum(1 for i in I if i > s)


def linkers_of_arc(S, a, m):
    c = S.col(m)
    return [z for z in range(a + 1, m) if L6.adjacent(S, S.col(z), c)]


def is_free(S, z):
    return not any(S.col(y) == S.col(z) for y in range(1, z))


class Division:
    def __init__(self, st, k, nu, perturb=None):
        """st: 17_lib.Stack; k: function I -> dict K -> element (I in C_L); nu: monomial (string)"""
        self.st = st
        self.k = k
        self.nu = nu
        self._R = {}

    def R(self, I):
        if I not in self._R:
            st = self.st
            O, S = st.O, st.S
            nuD = S.D(self.nu)
            num = T.addrows({K: nuD * x for K, x in O.Psi(I).items()}, T.compose(O.dL, self.k, I, O.zero),
                            T.compose(self.k, O.dR, I, O.zero), coeffs=[1, -1, 1])
            zp = (-1) ** st.N * O.zeta(I)
            q, bad = {}, []
            for K, el in num.items():
                terms = []
                for b, f in el:
                    qq, rr = f.quo_rem(zp)
                    if not rr.is_zero():
                        bad.append((K, b, f))
                        continue
                    terms.append(S.KLRW.term(b, qq))
                if terms:
                    q[K] = sum(terms[1:], terms[0])
            self._R[I] = (q, bad)
        return self._R[I]

    def check(self, sources=None, verbose=0):
        st = self.st
        srcs = sources or st.CL()
        nondiv = [I for I in srcs if self.R(I)[1]]
        Rq = lambda I: self.R(I)[0]
        anti = [I for I in srcs if T.addrows(T.compose(st.O.dL, Rq, I, st.O.zero), T.compose(Rq, st.O.dR, I, st.O.zero))]
        if verbose and nondiv:
            for I in nondiv[:verbose]:
                for K, b, f in self.R(I)[1][:3]:
                    log("     non-divisible at %s -> %s: %s * %s" % (sorted(I), sorted(K), f.factor(), tuple(b.word())))
        return nondiv, anti


def k_free(st, a, z, sign=1):
    S, m, c = st.S, st.m, st.c
    sig = list(range(1, m + 1))
    sig[a - 1], sig[m - 1] = m, a
    sig = tuple(sig)
    cache = {}

    def k(I):
        if I not in cache:
            out = {}
            if z not in I and m not in I:
                K = I | {z, m}
                out[K] = sign * -kos(I, z) * S.r(c) * S.term_element(I, K, sig)
            cache[I] = out
        return cache[I]
    return k


def k_nf(st, a, z, sign=1, extra=None):
    """hand-over (a m) with the linker z raised by its natural (intertwiner) move"""
    S, m, c = st.S, st.m, st.c
    sig = list(range(1, m + 1))
    sig[a - 1], sig[m - 1] = m, a
    sig = tuple(sig)
    cache = {}

    def k(I):
        if I not in cache:
            out = {}
            if z not in I and m not in I:
                K = I | {z, m}
                out[K] = sign * -kos(I, z) * S.r(c) * L6.bracket(S, I, K, sig)
            cache[I] = out
        return cache[I]
    return k


def e_of(st, j):
    B = st.B
    P = B.P(j)
    return P.coefficient({B.X[j]: P.degree(B.X[j])})


def nu_nf(st, z):
    B = st.B
    e = e_of(st, z)
    t = B.Rg("t_%d_%d" % (st.S.col(z), st.c))
    q, r = e.quo_rem(t)
    assert r == 0
    return str(q)


def run(ct, red, word, shape="nf", z=None, nu=None, negctrl=False):
    t0 = time.time()
    st = L.Stack(ct, red, word)
    S = st.S
    assert st.N == 1, "N = %d" % st.N
    a = st.same[0]
    lk = linkers_of_arc(S, a, st.m)
    zs = [z] if z is not None else lk
    out = []
    for zz in zs:
        free = is_free(S, zz)
        nn = nu if nu is not None else ("1" if free else nu_nf(st, zz))
        k = k_free(st, a, zz) if (shape == "free" or (shape == "auto" and free)) else k_nf(st, a, zz)
        Dv = Division(st, k, nn)
        nd, an = Dv.check(verbose=1)
        log("  %s red %d: a=%d linker z=%d (%s) nu=%s shape=%s: non-divisible at %d of %d sources, anti-chain defects %d [%.1fs]" % (
            L.wstr(word), red, a, zz, "free" if free else "inner twin", nn, shape, len(nd), len(st.CL()), len(an), time.time() - t0))
        out.append((zz, nn, len(nd), len(an)))
        if negctrl:
            k2 = k_nf(st, a, zz, sign=-1)
            nd2, an2 = Division(st, k2, nn).check()
            log("     negative control (sign of k flipped): non-divisible at %d sources" % len(nd2))
            if nn != "1":
                D3 = Division(st, k, "1")
                nd3, _ = D3.check()
                log("     negative control (nu = 1): non-divisible at %d sources" % len(nd3))
    return out


if __name__ == "__main__":
    ct = [sys.argv[1], int(sys.argv[2])]
    red = int(sys.argv[3])
    word = [int(ch) for ch in sys.argv[4]]
    kw = dict(x.split("=", 1) for x in sys.argv[5:] if "=" in x)
    run(ct, red, word, kw.get("shape", "nf"), int(kw["z"]) if "z" in kw else None, kw.get("nu"), "--negctrl" in sys.argv)


# ------------------------------------------------------------------------------------------ Rule K (one twin, no free linker)
def k_ruleK(st, a, z, z0, zp, flips=(), only=None):
    """one twin a, linker z with twin z0 (consecutive, c(z0) = c(z) = d), other linker zp; for I in C_L:
      K1 (z not in I):          + r_c k(I,z) (x_z - x_z0)        beta(I -> I+z+m; (a m))
      K2 (z not in I):          - r_c r_d k(I,z)                 beta(I -> I+z+m; (a m)(z0 z))          [z0's strand into slot z]
      K3 (z0 not in I):         + r_c r_d k(I,z) s(I; z0, z)     beta(I -> I+z0+m; (a m)(z0 z))
      K5 (z, z0 not in I, zp in I): + r_c r_d k(I,z) s(J; z0, zp) beta(I -> J = I+z+m-zp+z0; (a m)(z0 zp))
    k(I, s) = (-1)^{#{i in I : i > s}},  s(X; y, b) = (-1)^{#{i in X : y < i < b}}.
    flips: names whose sign is flipped (negative controls); only: restrict to these names."""
    S, m, c = st.S, st.m, st.c
    d = S.col(z)
    r_c, r_d = S.r(c), S.r(d)
    cache = {}

    def sig_of(*cyc):
        sig = list(range(1, m + 1))
        for (x, y) in cyc:
            sig[x - 1], sig[y - 1] = sig[y - 1], sig[x - 1]
        return tuple(sig)

    def sgn(X, y, b):
        return (-1) ** sum(1 for i in X if y < i < b)

    def use(name):
        return (only is None or name in only)

    def fl(name):
        return -1 if name in flips else 1

    def k(I):
        if I in cache:
            return cache[I]
        out = defaultdict(lambda: S.KLRW.zero())
        if m not in I:
            lab = S.labels(I)
            if z not in I:
                K = I | {z, m}
                if use("K1"):
                    f = S.dotvar(lab, lab.index(z) + 1) - S.dotvar(lab, lab.index(z0) + 1)
                    out[K] += fl("K1") * kos(I, z) * r_c * f * S.term_element(I, K, sig_of((a, m)))
                if use("K2"):
                    out[K] += fl("K2") * -kos(I, z) * r_c * r_d * S.term_element(I, K, sig_of((a, m), (z0, z)))
            if z0 not in I and use("K3"):
                K = I | {z0, m}
                out[K] += fl("K3") * kos(I, z) * sgn(I, z0, z) * r_c * r_d * S.term_element(I, K, sig_of((a, m), (z0, z)))
            if z not in I and z0 not in I and zp is not None and zp in I and use("K5"):
                J = (I | {z, m, z0}) - {zp}
                out[J] += fl("K5") * kos(I, z) * sgn(J, z0, zp) * r_c * r_d * S.term_element(I, J, sig_of((a, m), (z0, zp)))
        cache[I] = {K: x for K, x in out.items() if not x.is_zero()}
        return cache[I]
    return k


def twin_of(S, s):
    tw = [y for y in range(1, s) if S.col(y) == S.col(s)]
    return tw[-1] if tw else None


def run_ruleK(ct, red, word, negctrl=False, verbose=1):
    t0 = time.time()
    st = L.Stack(ct, red, word)
    S = st.S
    assert st.N == 1
    a = st.same[0]
    lk = linkers_of_arc(S, a, st.m)
    z = lk[0]
    z0 = twin_of(S, z)
    zp = lk[1] if len(lk) > 1 else None
    nu = nu_nf(st, z)
    k = k_ruleK(st, a, z, z0, zp)
    nd, an = Division(st, k, nu).check(verbose=verbose)
    log("  Rule K %s red %d: a=%d z=%d z0=%d z'=%s nu=%s: non-divisible at %d of %d sources, anti-chain defects %d [%.1fs]" % (
        L.wstr(word), red, a, z, z0, zp, nu, len(nd), len(st.CL()), len(an), time.time() - t0))
    res = dict(word=L.wstr(word), red=red, nd=len(nd), an=len(an), n=len(st.CL()))
    if negctrl:
        for nm in ("K1", "K2", "K3", "K5"):
            nd2, _ = Division(st, k_ruleK(st, a, z, z0, zp, flips=(nm,)), nu).check()
            log("     negative control (sign of %s flipped): non-divisible at %d sources" % (nm, len(nd2)))
            res["neg_" + nm] = len(nd2)
    return res


# ------------------------------------------------------------------------------------------ Rule NF (lift of the edge of the deleted word)
class Lift:
    """terms of a map of the cube of a sub-word u = w restricted to the slots `slots` (original numbering, increasing),
    lifted to the cube of w: a term J -> K' (u-vertices) with bijection sigma_u and coefficient f (dots at the source)
    becomes, at the w-source I with I & slots = J (renumbered), the klrw basis braid of the bijection
    sigma = sigma_u on `slots`, `extra` (dict s -> t) on the given extra slots, identity elsewhere, from I to
    K = K' u extra_targets u (I minus slots minus extra sources), times f transported to the source I."""

    def __init__(self, st, slots, Su):
        self.st, self.slots, self.Su = st, list(slots), Su
        self.pos = {s: i + 1 for i, s in enumerate(self.slots)}       # original -> u-slot

    def dot_map(self, J, I):
        """u-dot variable at the u-source J -> w-dot variable at the w-source I"""
        Su, S = self.Su, self.st.S
        labu = Su.labels(J)
        st_u = Su.state(labu)
        lab = S.labels(I)
        out = {}
        for p, x in enumerate(labu):
            if x == "W":
                continue
            idx = st_u.index_among_same_color(p)
            v = Su.D.dot_variable(st_u[p], idx).monomial
            s = self.slots[x - 1]
            out[str(v)] = S.dotvar(lab, lab.index(s) + 1)
        return out

    def coeff(self, f, dm):
        S = self.st.S
        names = f.parent().variable_names()
        out = S.D.zero()
        for exps, c in f.dict().items():
            mon = S.D(c)
            for nm, e in zip(names, exps):
                if e:
                    mon *= (dm[nm] if nm.startswith("x_") else S.D(nm)) ** e
            out += mon
        return out

    def lift(self, I, J, Kp, el, extra, extra_up):
        """el in e_J A_u e_{K'};  extra: dict s -> sigma(s) for slots outside `slots` that move;
        extra_up: slots outside `slots` that are up in the target.  Returns dict K -> element."""
        S, m = self.st.S, self.st.m
        dm = self.dot_map(J, I)
        out = defaultdict(lambda: S.KLRW.zero())
        outside = [s for s in range(1, m + 1) if s not in self.pos]
        for sigma_u, word, f in L6.terms_of(self.Su, J, Kp, el):
            sig = list(range(1, m + 1))
            for i, t in enumerate(sigma_u):
                sig[self.slots[i] - 1] = self.slots[t - 1]
            for s, t in extra.items():
                sig[s - 1] = t
            K = frozenset([self.slots[t - 1] for t in Kp] + list(extra_up) +
                          [s for s in outside if s in I and s not in extra and s not in extra_up])
            out[K] += self.coeff(f, dm) * S.term_element(I, K, tuple(sig))
        return out


def edge_of_subword(ct, red, sub, z_index):
    """division edge (14 Def. 3.2, innermost free linker) or bare move of the last slot of the sub-word"""
    O14 = importlib.import_module("14_onestack")
    Ou = O14.OneStack(ct, red, list(sub))
    if not Ou.same:
        return Ou, (lambda J: Ou.Psi(J) if Ou.m not in J else {}), None
    assert len(Ou.same) == 1, "sub-word with %d twins" % len(Ou.same)
    RDv = importlib.import_module("14_rdiv")
    zs = RDv.linkers(Ou)
    assert zs, "sub-word without free linker (recursion not implemented)"
    Rd = RDv.Rdiv(Ou, zs[0])

    def R(J):
        q, bad = Rd.R(J)
        assert not bad, ("sub-word division not exact", J)
        return q
    return Ou, R, zs[0]


def k_ruleNF(st, a, z, ct, red, sign=1):
    """k(I) = - r_c (-1)^{#{i in I: i > z}} * lift_{(a m)}( R_z^{(u - a)} )(I),  z not in I,
    u = w_{<= z},  R_z^{(u - a)} = the edge of the last slot z of the word u with the slot a deleted."""
    S, m, c = st.S, st.m, st.c
    slots = [s for s in range(1, z + 1) if s != a]
    sub = [S.col(s) for s in slots]
    Ou, Ru, yu = edge_of_subword(ct, red, sub, len(sub))
    Lf = Lift(st, slots, Ou.S)
    cache = {}

    def k(I):
        if I in cache:
            return cache[I]
        out = defaultdict(lambda: S.KLRW.zero())
        if m not in I and z not in I:
            J = frozenset(Lf.pos[s] for s in I if s in Lf.pos)
            up = [m] + ([a] if a in I else [])
            for Kp, el in Ru(J).items():
                for K, x in Lf.lift(I, J, Kp, el, {a: m, m: a}, up).items():
                    out[K] += sign * -kos(I, z) * S.r(c) * x
        cache[I] = {K: x for K, x in out.items() if not x.is_zero()}
        return cache[I]
    return k, (Ou, Ru, yu, sub)


def run_ruleNF(ct, red, word, z=None, negctrl=False, verbose=1, sources=None):
    t0 = time.time()
    st = L.Stack(ct, red, word)
    S = st.S
    a = st.same[-1]
    lk = linkers_of_arc(S, a, st.m)
    z = lk[0] if z is None else z
    k, info = k_ruleNF(st, a, z, ct, red)
    nu = nu_nf(st, z)
    out = {}
    for sg in (1, -1):
        nn = nu if sg == 1 else "-" + nu
        nd, an = Division(st, k, nn).check(sources=sources, verbose=verbose if sg == 1 else 0)
        log("  Rule NF %s red %d: a=%d z=%d sub-word %s (linker %s) nu=%s: non-divisible at %d of %d sources, anti-chain defects %d [%.1fs]" % (
            L.wstr(word), red, a, z, L.wstr(info[3]), info[2], nn, len(nd), len(sources or st.CL()), len(an), time.time() - t0))
        out[sg] = (len(nd), len(an))
    return out
