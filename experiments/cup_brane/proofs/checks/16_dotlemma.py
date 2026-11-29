"""
16 -- Task A, the dot lemma intrinsically: for a stack word u (red k) and a central linear form f (symmetric in the dots
of each colour), is f * id_{C(u)} null-homotopic over the polynomial ring?  Complete homogeneous ansatz for the homotopy
K (components I -> K, |K| = |I| + 1, all vertices of C(u)), equation [d, K] = f * id.  Compared with the criterion

    (EXP)   f = sum_j gamma_j Q_j  (triangular expansion in the renormalised bigons of the slots of u, 14 Lemma 4.1)
            has all gamma_j in the polynomial ring Z[r, t, u].

    python3 16_dotlemma.py TYPE RANK RED WORD   [tests: M * c0(next slot) for several M, and the colour sums times monomials]
"""
import os
import sys
import time
import itertools
import importlib
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L6 = importlib.import_module("06_lib")
O14 = importlib.import_module("14_onestack")
T = importlib.import_module("16_lib")
DM = importlib.import_module("16_dims")
log = O14.log


class DotLemma:
    def __init__(self, ct, red, word):
        self.ct, self.red, self.word = ct, red, list(word)
        self.S = L6.Setup(ct, red, tuple(word), base=__import__("sage.rings.rational_field", fromlist=["QQ"]).QQ)
        self.B = T.Bigons(ct, red, word)
        self.verts = list(L6.subsets(len(word)))
        self._ops = {}

    def f_element(self, f, I):
        S = self.S
        lab = S.labels(I)
        return self.B.to_dot(f, S, lab) * S.eI(I)

    def degree_of(self, f):
        S = self.S
        I0 = frozenset()
        return self.f_element(f, I0).degree(check_if_homogeneous=True)

    def operator(self, offset):
        key = str(offset)
        if key in self._ops:
            return self._ops[key]
        S = self.S

        class _O:
            pass
        O = _O()
        O.S = S
        O.zero = S.KLRW.zero()
        O.CL = lambda: self.verts
        O.CR = lambda: []
        H = DM.HomSpace(O, self.verts, self.verts, 1, offset)
        M, rows = DM.operator_matrix(O, H, S.d, S.d, 1)
        self._ops[key] = (H, M, rows)
        return self._ops[key]

    def nullhomotopic(self, f):
        """True / False: f * id = [d, K] solvable in the complete ansatz"""
        from sage.modules.free_module_element import vector
        from sage.rings.rational_field import QQ
        if f == 0:
            return True, 0
        off = self.degree_of(f)
        H, M, rows = self.operator(off)
        rhs = {}
        for I in self.verts:
            el = self.f_element(f, I)
            for key, c in DM.coords(el).items():
                kk = ((I, I), key)
                if kk not in rows:
                    return False, H.n        # a coordinate no homotopy can reach
                rhs[rows[kk]] = c
        b = vector(QQ, M.nrows(), sparse=True)
        for i, c in rhs.items():
            b[i] = c
        try:
            M.solve_right(b)
            return True, H.n
        except ValueError:
            return False, H.n

    def criterion(self, f):
        gam = self.B.expand(f, len(self.word))
        bad = {j: g for j, g in gam.items() if g != 0 and g.denominator() != 1}
        return len(bad) == 0, gam


def central_c0(ct, red, word_next):
    """c0 of the last slot of word_next (as a labelled linear form in the prefix dots)"""
    B = T.Bigons(ct, red, word_next)
    e, c0 = B.e_c0(len(word_next))
    return e, c0


def run(ct, red, word, nxt=None, monos=None):
    t0 = time.time()
    DL = DotLemma(ct, red, word)
    Bw = DL.B
    results = []
    tests = []
    # (1) M * c0 of the next slot (if given: the gluing case)
    if nxt is not None:
        Bn = T.Bigons(ct, red, list(word) + [nxt])
        e, c0 = Bn.e_c0(len(word) + 1)
        # move c0 into the ring of the prefix calculus (same variable names)
        c0p = Bw.Rg(str(c0))
        gam = Bw.expand(c0p, len(word))
        dens = [g.denominator() for g in gam.values() if g != 0]
        from sage.arith.functions import lcm
        Mpred = lcm([Bw.Rg(d) for d in dens]) if dens else Bw.Rg.one()
        log("word %s red %d, next letter %d: c0 = %s; predicted M = %s" % ("".join(map(str, word)), red, nxt, c0p, Mpred))
        mons = [Bw.Rg.one(), Mpred]
        # Mpred divided by each of its variables (should all fail)
        for v in Mpred.variables():
            mons.append(Bw.Rg(Mpred / v))
        for M in mons:
            tests.append(("M*c0 M=%s" % M, M * c0p))
    # (2) colour sums s_c times the predicted least monomial M_c, and M_c / v for every variable v of M_c
    from sage.arith.functions import lcm
    cols = sorted(set(word))
    for c in cols:
        s = sum(Bw.X[j] for j in range(1, len(word) + 1) if word[j - 1] == c)
        gam = Bw.expand(s, len(word))
        dens = [Bw.Rg(g.denominator()) for g in gam.values() if g != 0]
        Mc = lcm(dens) if dens else Bw.Rg.one()
        tests.append(("s_%d * %s" % (c, Mc), Mc * s))
        for v in Mc.variables():
            tests.append(("s_%d * %s" % (c, Bw.Rg(Mc / v)), Bw.Rg(Mc / v) * s))
    for name, f in tests:
        t1 = time.time()
        ok_exp, gam = DL.criterion(f)
        nh, n = DL.nullhomotopic(f)
        results.append((name, ok_exp, nh))
        log("  %-60s  EXP polynomial: %-5s  null-homotopic (complete ansatz, %d unknowns): %-5s %s [%.1fs]" % (
            name[:60], ok_exp, n, nh, "AGREE" if ok_exp == nh else "DISAGREE", time.time() - t1))
    log("  summary %s: %d tests, %d agree [%.1fs]" % ("".join(map(str, word)), len(results), sum(1 for _, a, b in results if a == b), time.time() - t0))
    return results


if __name__ == "__main__":
    ct = [sys.argv[1], int(sys.argv[2])]
    red = int(sys.argv[3])
    word = [int(ch) for ch in sys.argv[4]]
    nxt = int(sys.argv[5]) if len(sys.argv) > 5 else None
    run(ct, red, word, nxt)
