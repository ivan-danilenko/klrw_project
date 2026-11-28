"""
Second step beyond a threshold, on a local piece (11 §4.8):  w = w'.c with w' = (threshold word) or longer,
m = last slot.  The prefix differential d' of w' is computed ON DEMAND by our own division at the step
m-1 with the transport formula (prefix of w' cycle-free, so d'' = tree formula of w'):

    d'(V -> K) = tree formula of w'                         if  m-1 not in V, or m-1 in K,
    d'(V -> K) = zeta_{m-1}^{-1}( Phi_{m-1}(V)[K = V - (m-1)]
                 + sum_{J in C_R'} d_T(V -> J) h(J -> K) - sum_{J in C_L'} h(V -> J) d_T(J -> K) )   otherwise,

h = 11_transport.transport_row (step m-1).  d' is extended to the cube of w by -iota_R, iota_L.  Then at the
step m: (a) the division with the transport formula (tree terms of the prefix) on every component of the
piece (exactness, F); (b) where it fails, the local joint solve (correction dh on the cone components out of
the failing sources, complete ansatz; eps of r-degree >= 3; equations on the components out of those
sources), as in 11_repair.py.

    sage -python 11_second.py TYPE RANK RED WORD "I0;I0;..." [solve] [near=0|1]
"""
import sys, os, time, json, importlib, itertools
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L6 = importlib.import_module("06_lib")
TR = importlib.import_module("11_transport")
LOC = importlib.import_module("11_local")
RP = importlib.import_module("11_repair")
C8 = importlib.import_module("08_comb")


class Prefix:
    """the differential of w' (one cyclic step at its last slot) on demand, as klrw elements of w'."""
    def __init__(self, ct, red, word1):
        self.S = L6.Setup(ct, red, word1)
        self.k = len(word1)
        self._d, self._h, self.nondiv = {}, {}, []

    def h(self, V):
        if V not in self._h:
            self._h[V] = TR.transport_row(self.S, V, self.k)
        return self._h[V]

    def d(self, V):
        V = frozenset(V)
        if V in self._d:
            return self._d[V]
        S, k = self.S, self.k
        tree = S.d(V)
        if k not in V:
            self._d[V] = tree
            return tree
        out = {K: el for K, el in tree.items() if k in K}
        z = LOC.poly_of_diag(S, self.h(V)[V])
        R = defaultdict(lambda: S.KLRW.zero())
        R[V - {k}] += S.Phi(V, k)
        for J, a in tree.items():
            if k in J:
                for K, g in self.h(J).items():
                    if k not in K:
                        R[K] += a * g
        for J, g in self.h(V).items():
            if J == V:
                continue
            for K, b in S.d(J).items():
                R[K] -= g * b
        for K, el in R.items():
            if el.is_zero():
                continue
            F = LOC.divide_el(S, el, z)
            if F is None:
                self.nondiv.append((V, K))
                continue
            out[K] = F
        self._d[V] = {K: el for K, el in out.items() if not el.is_zero()}
        return self._d[V]


def extend(Sp, S, V, K, el, side):
    """element of the prefix cube (V -> K) -> the cube of w: side 'R' (-iota_R) or 'L' (iota_L)."""
    m = S.m
    cm = S.word[-1]
    out = S.KLRW.zero()
    for sigma, word, coeff in L6.terms_of(Sp, V, K, el):
        sig = tuple(sigma) + (m,)
        I2, J2 = (V | {m}, K | {m}) if side == "R" else (V, K)
        e = S.D.zero()
        names = list(Sp.D.variable_names())
        for ex, cf in coeff.dict().items():
            mon = S.D(int(cf) * (-1 if side == "R" else 1))
            for i, p in enumerate(ex):
                if not p:
                    continue
                nm = names[i]
                if side == "L" and nm.startswith("x_%d_" % cm):
                    nm = "x_%d_%d" % (cm, int(nm.split("_")[2]) + 1)
                mon *= S.D(nm) ** p
            e += mon
        out += e * S.term_element(I2, J2, sig)
    return out


class Second(RP.Repair):
    def __init__(self, ct, red, word, rmin=3):
        RP.Repair.__init__(self, ct, red, word, plus=True, rmin=rmin)
        self.P = Prefix(ct, red, word[:-1])
        self._dw = {}
        self._hh = {}

    def d(self, I):
        I = frozenset(I)
        if I not in self._dw:
            m = self.m
            if m in I:
                V = I - {m}
                self._dw[I] = {K | {m}: extend(self.P.S, self.S, V, K, el, "R") for K, el in self.P.d(V).items()}
            else:
                self._dw[I] = {K: extend(self.P.S, self.S, I, K, el, "L") for K, el in self.P.d(I).items()}
            self._dw[I] = {K: el for K, el in self._dw[I].items() if not el.is_zero()}
        return self._dw[I]

    def h(self, I):
        if I not in self._hh:
            self._hh[I] = TR.transport_row(self.S, I)
        return self._hh[I]


def closure(W, tops):
    seen = set(tops)
    front = list(tops)
    while front:
        new = []
        for I in front:
            for c in W.candidates(-1, sources=[I], dots=True):
                if c[1] not in seen:
                    seen.add(c[1]); new.append(c[1])
        front = new
    return seen


def main(ct, red, word, tops, solve=False, near="0"):
    t0 = time.time()
    R = Second(ct, red, word)
    S, m = R.S, R.m
    P = closure(R.W, [frozenset(t) for t in tops])
    srcs = sorted([I for I in P if m in I], key=lambda I: (-len(I), sorted(I)))
    print("{}{} red {} {} ({} slots): piece {} vertices, {} sources with m  [{:.0f}s]".format(
        ct[0], ct[1], red, "".join(map(str, word)), m, len(P), len(srcs), time.time() - t0), flush=True)
    failing = []
    ok = 0
    for I in srcs:
        z = LOC.poly_of_diag(S, R.h(I)[I])
        targets = set()
        for J, a in R.d(I).items():
            if m in J:
                for K in R.h(J):
                    if m not in K:
                        targets.add(K)
        for J in R.h(I):
            if J != I:
                targets |= {K for K in R.d(J)}
        targets.add(I - {m})
        for K in targets:
            if m in K or len(K) != len(I) - 1:
                continue
            E = R.E0(I, K)
            if E.is_zero():
                continue
            if LOC.divide_el(S, E, z) is None:
                failing.append((I, K))
            else:
                ok += 1
    print("  prefix: {} components of the step m-1 not divisible (should be 0)".format(len(R.P.nondiv)), flush=True)
    print("  step m with the transport of the tree terms: divisible {}, NOT divisible {}  [{:.0f}s]".format(
        ok, len(failing), time.time() - t0), flush=True)
    for I, K in failing:
        print("     not divisible: {} -> {}".format(L6.fmt_set(I), L6.fmt_set(K)), flush=True)
    if solve and failing:
        if near == "1":
            sset = set()
            for I0, K0 in failing:
                sset.add(I0)
                for x in range(1, m):
                    sset.add(I0 ^ {x})
            ss = sorted(sset & set(P) if False else sset, key=sorted)
        else:
            ss = sorted({I0 for I0, K0 in failing}, key=sorted)
        res = R.run(failing, srcs=[I for I in ss if m in I])
        return failing, res
    return failing, None


if __name__ == "__main__":
    args = sys.argv[1:]
    opts = {a.split("=")[0]: a.split("=")[1] for a in args if "=" in a}
    pos = [a for a in args if "=" not in a and a != "solve"]
    ct = [pos[0], int(pos[1])]
    tops = [[int(x) for x in t.split(",")] for t in pos[4].split(";")]
    main(ct, int(pos[2]), tuple(int(c) for c in pos[3]), tops, solve="solve" in args, near=opts.get("near", "0"))
