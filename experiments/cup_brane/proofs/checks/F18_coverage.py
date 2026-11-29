"""
F18 -- the coverage table of 18 section 3.6 item 3 after R18 (point R4), recomputed with an own classifier, and the
dot-lemma expansion of every class-C word carried out explicitly (symbolic, sympy).

Steps and default chains: 12_lib.Poset (12 section 0): left stack word of S_{J'} = J in linear-extension order + p,
red kL; right stack word of S_J = K' maximal first + p, red kR.

Classes of a stack word w = w'.p:
  A : p has no twin, w' multiplicity-free
  B : p has exactly one twin, w' otherwise multiplicity-free (F1)
  C : p has no twin, w' has exactly one twin pair (y, b), otherwise multiplicity-free
  B2: p has one twin and w' one more twin pair;  X: anything else.
For every word: the pairing identity at every slot.  For B: (H) of 19 (two linkers, both free, one inner neighbour
l0 of a).  For C: the triangular expansion of c_0 = Q_p - e_p x_p on C(w') from the top slot down,
f = sum_j gamma_j P_j (P_j the linear bigon of a slot without twin; at the twin slot b the coefficient gamma_b of Q_b is
the x_b-coefficient of the remainder over e_b) -- we print gamma_b and check that the remainder at level b contains
neither x_b nor x_y, and that the expansion terminates with remainder 0.

Counts per case: both A; both in {A, C} (proved by 18 after R4: Cor. 4.6'); both in {A, B, C} (needs (Div)_X for a
B word on the left, (Div)_Y for a B word on the right: 19 Thm 19.1 (b), (c)).

    python3 F18_coverage.py TYPE,RANK,NODE ...      (no argument: the 7 cases of 18's table)
"""
import sys, os, importlib
from collections import Counter
import sympy as sp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
L12 = importlib.import_module("12_lib")


def classify(w):
    cnt = Counter(w)
    if max(cnt.values()) > 2:
        return "X"
    p = w[-1]
    N = cnt[p] - 1
    pp = sum(1 for c, v in cnt.items() if v == 2 and c != p)
    if N == 0:
        return {0: "A", 1: "C"}.get(pp, "X")
    return {0: "B", 1: "B2"}.get(pp, "X")


class Word:
    def __init__(self, w, red, E):
        self.w, self.red, self.E = tuple(w), red, E
        self.m = len(w)

    def col(self, s):
        return self.w[s - 1]

    def adj(self, c1, c2):
        return frozenset((c1, c2)) in self.E

    def pairing_failures(self):
        out = []
        for j in range(1, self.m + 1):
            cj = self.col(j)
            A = sum(1 for y in range(1, j) if self.adj(self.col(y), cj))
            N = sum(1 for y in range(1, j) if self.col(y) == cj)
            if (1 if cj == self.red else 0) + A - 2 * N != 1:
                out.append(j)
        return out

    def x(self, s):
        return sp.Symbol("x%d" % s)

    def t(self, c1, c2):
        return sp.Symbol("t_%d_%d" % (c1, c2))

    def bigon_linear(self, j):
        """P_j of a slot j with N_j = 0 under the pairing identity: the unique factor q_{j l}; returns (e_j, P_j)"""
        cj = self.col(j)
        inner = [y for y in range(1, j) if self.adj(self.col(y), cj)]
        W = cj == self.red
        assert len(inner) + (1 if W else 0) == 1, "pairing identity fails at %d" % j
        if W:
            e = sp.Symbol("u_%d" % cj)
            return e, e * self.x(j)
        (l,) = inner
        e = self.t(cj, self.col(l))
        return e, e * self.x(j) + self.t(self.col(l), cj) * self.x(l)

    def c0(self):
        e, P = self.bigon_linear(self.m)
        return sp.expand(P - e * self.x(self.m))

    def H_holds(self):
        """(H) of 19 for an F1 word (twin pair (a, m))"""
        m, c = self.m, self.col(self.m)
        a = [s for s in range(1, m) if self.col(s) == c][0]
        lk = [y for y in range(a + 1, m) if self.adj(self.col(y), c)]
        if len(lk) != 2:
            return False
        for z in lk:
            if self.col(z) == self.red:
                return False
            if any(y != a and (self.col(y) == self.col(z) or self.adj(self.col(y), self.col(z))) for y in range(1, z)):
                return False
        inner = [y for y in range(1, a) if self.adj(self.col(y), c)] + (["W"] if c == self.red else [])
        return len(inner) == 1

    def classC_expansion(self):
        """expansion of c_0 on C(w'); returns (gamma_b, ok, mu-denominators, gammas)"""
        m = self.m
        cnt = Counter(self.w[:-1])
        (cb,) = [c for c, v in cnt.items() if v == 2]
        y, b = [j for j in range(1, m) if self.col(j) == cb]
        f = self.c0()
        gammas = {}
        gamma_b = None
        for j in range(m - 1, 0, -1):
            if j == b:
                cx_b = f.coeff(self.x(b))
                cx_y = f.coeff(self.x(y))
                gamma_b = cx_b
                ok_b = (cx_b == 0 and cx_y == 0)
                continue
            e, P = self.bigon_linear(j)
            g = sp.simplify(f.coeff(self.x(j)) / e)
            gammas[j] = g
            f = sp.expand(f - g * P)
        return gamma_b, ok_b and f == 0, gammas, (y, b)


def main(t, n, k, verbose=True):
    P = L12.Poset.minuscule(t, n, k)
    E = P.E
    tally = Counter()
    lists = {"AA": [], "AC": [], "ABC": []}
    issues = []
    nC = 0
    for i, (J, p) in enumerate(P.adjacent_steps()):
        Kp = frozenset(P.elems) - frozenset(J) - {p}
        lw = [P.colour[q] for q in P.linext(J)] + [P.colour[p]]
        rw = [P.colour[q] for q in reversed(P.linext(Kp))] + [P.colour[p]]
        cls = []
        notes = []
        for side, w, red in (("L", lw, P.kL), ("R", rw, P.kR)):
            W = Word(w, red, E)
            cl = classify(w)
            cls.append(cl)
            pf = W.pairing_failures()
            if pf:
                issues.append("step %d %s %s: pairing fails at %s" % (i, side, "".join(map(str, w)), pf))
            if cl == "B" and not W.H_holds():
                issues.append("step %d %s %s: (H) fails" % (i, side, "".join(map(str, w))))
            if cl == "C":
                nC += 1
                gb, ok, gam, yb = W.classC_expansion()
                notes.append("%s C %s: pair %s, gamma_b = %s, expansion ok %s" % (side, "".join(map(str, w)), yb, gb, ok))
                if not ok or gb != 0:
                    issues.append("step %d %s %s: gamma_b = %s ok %s" % (i, side, "".join(map(str, w)), gb, ok))
        cL, cR = cls
        tally[(cL, cR)] += 1
        if cL == "A" and cR == "A":
            lists["AA"].append(i)
        if cL in ("A", "C") and cR in ("A", "C"):
            lists["AC"].append(i)
        if cL in ("A", "B", "C") and cR in ("A", "B", "C"):
            lists["ABC"].append(i)
        if verbose:
            print("step %3d: left %-12s %-2s | right %-14s %-2s %s" % (i, "".join(map(str, lw)), cL, "".join(map(str, rw)),
                                                                   cR, "; ".join(notes)))
    nst = sum(tally.values())
    print("SUMMARY %s%d w%d (kL %d, kR %d): %d steps | both A: %d %s | both in {A,C}: %d %s | both in {A,B,C}: %d %s | "
          "class-C words: %d | issues: %s" % (t, n, k, P.kL, P.kR, nst, len(lists["AA"]), lists["AA"], len(lists["AC"]),
                                             lists["AC"], len(lists["ABC"]), lists["ABC"], nC, issues or "none"))


if __name__ == "__main__":
    specs = sys.argv[1:] or ["A,3,2", "A,4,2", "A,5,2", "A,6,2", "D,4,1", "D,4,3", "D,5,1"]
    verbose = not any(s == "-q" for s in specs)
    for spec in specs:
        if spec == "-q":
            continue
        t, rk, nd = spec.split(",")
        main(t, int(rk), int(nd), verbose)
