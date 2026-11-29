"""
14 -- the rightward edge of one stack BY DIVISION (solver-free), multiplicity N = 1 (14 section 3).

Stack word w = w'.m (m outermost), red colour `red`, a = the unique earlier slot of colour c(m).
    k(I) = - r_c (-1)^{#{i in I : i > z}} * B(I)       for I in C_L with z not in I,
B(I) = klrw basis braid from I to K = I + {z, m} of the bijection (a m) (the strand of a ends at slot m,
the strand of m at slot a; the state of slot a unchanged), z = a linker of the arc (a, m): a < z < m,
c(z) adjacent to c(m), no slot of colour c(z) inner to z.  Then
    R := (Psi - d_L k + k d_R) / zeta'        (zeta' = x_m - x_a at the source; exact division coefficientwise
                                               in the klrw basis with dots at the source)
is checked: exactness at every source of C_L, and d_L R + R d_R = 0.

    python3 14_rdiv.py TYPE RANK RED WORD [--negctrl]
    python3 14_rdiv.py case TYPE RANK NODE          # all left / right stack words of all steps, N <= 1
"""
import os, sys, time, importlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
O14 = importlib.import_module("14_onestack")
KH = importlib.import_module("14_khom")
WD = importlib.import_module("14_words")
log = O14.log


def linkers(O):
    S, m = O.S, O.m
    (a,) = O.same
    import importlib as _il
    L6 = _il.import_module("06_lib")
    out = []
    for z in range(a + 1, m):
        if not L6.adjacent(S, S.col(z), O.c):
            continue
        if any(S.col(y) == S.col(z) for y in range(1, z)):
            continue
        out.append(z)
    return out


class Rdiv:
    def __init__(self, O, z=None, perturb=None):
        self.O = O
        S = O.S
        (self.a,) = O.same
        zs = linkers(O)
        self.z = zs[0] if z is None else z
        self.zs = zs
        self.perturb = perturb
        self._k, self._R = {}, {}

    def k(self, I):
        if I not in self._k:
            O, S, m, a, z = self.O, self.O.S, self.O.m, self.a, self.z
            out = {}
            if z not in I:
                K = I | {z, m}
                sig = list(range(1, m + 1))
                sig[a - 1], sig[m - 1] = m, a
                sgn = -(-1) ** sum(1 for i in I if i > z)
                if self.perturb == "sign" and len(I) == 0:
                    sgn = -sgn
                out[K] = sgn * S.r(O.c) * S.term_element(I, K, tuple(sig))
            self._k[I] = out
        return self._k[I]

    def R(self, I):
        """returns (quotient row, list of non-divisible components)"""
        if I not in self._R:
            O = self.O
            num = O.add(O.Psi(I), O.compose(O.dL, self.k, I), O.compose(self.k, O.dR, I), coeffs=[1, -1, 1])
            zp = -O.zeta(I)          # x_m - x_a
            q, bad = {}, []
            for K, el in num.items():
                terms = []
                for b, f in el:
                    qq, rr = f.quo_rem(zp)
                    if not rr.is_zero():
                        # quo_rem in a multivariate ring is a normal-form division; check exact divisibility
                        bad.append((K, b))
                        continue
                    terms.append(O.S.KLRW.term(b, qq))
                if terms:
                    q[K] = sum(terms[1:], terms[0])
            self._R[I] = (q, bad)
        return self._R[I]


def check(ct, red, word, perturb=None, verbose=True):
    t0 = time.time()
    O = O14.OneStack(ct, red, word)
    if len(O.same) != 1:
        return None
    zs = linkers(O)
    if not zs:
        log("  word %s red %d: no linker with N_z = 0" % ("".join(map(str, word)), red))
        return dict(word=word, red=red, status="no linker")
    res = []
    for z in zs:
        Rd = Rdiv(O, z, perturb)
        nondiv = sum(1 for I in O.CL() if Rd.R(I)[1])
        Rq = lambda I: Rd.R(I)[0]
        anti = sum(1 for I in O.CL() if O.add(O.compose(O.dL, Rq, I), O.compose(Rq, O.dR, I)))
        res.append((z, nondiv, anti))
    ok = all(nd == 0 and an == 0 for _, nd, an in res)
    if verbose:
        log("  word %s red %d: a=%d linkers(N_z=0)=%s  [z: non-divisible sources, anti-chain defects] %s  %s [%.1fs]"
            % ("".join(map(str, word)), red, O.same[0], zs, res, "EXACT" if ok else "FAIL", time.time() - t0))
    return dict(word=word, red=red, res=res, ok=ok)


def run_case(t, rank, node):
    P, steps = WD.step_words(t, rank, node)
    seen = set()
    summary = {"exact": 0, "fail": 0, "N0": 0, "N>=2": 0}
    for r in steps:
        for side, wd, red in (("R", r["rword"], r["kR"]), ("L", r["lword"], r["kL"])):
            key = (wd, red)
            if key in seen:
                continue
            seen.add(key)
            word = [int(ch) for ch in wd]
            N = sum(1 for c in word[:-1] if c == word[-1])
            if N == 0:
                summary["N0"] += 1
                continue
            if N >= 2:
                summary["N>=2"] += 1
                log("  word %s red %d (step %d side %s): N = %d, not covered" % (wd, red, r["step"], side, N))
                continue
            out = check([t, rank], red, word)
            summary["exact" if out and out.get("ok") else "fail"] += 1
    log("SUMMARY %s%d w%d: %s" % (t, rank, node, summary))


if __name__ == "__main__":
    if sys.argv[1] == "case":
        run_case(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    else:
        ct = [sys.argv[1], int(sys.argv[2])]
        red, word = int(sys.argv[3]), [int(ch) for ch in sys.argv[4]]
        check(ct, red, word)
        if "--negctrl" in sys.argv:
            log(" negative control (sign of k flipped at the empty vertex):")
            check(ct, red, word, perturb="sign")
