"""
R18: the coverage table of 18 section 3.6 item 3, recomputed with an own classifier, and the hypotheses of every cited
result checked step by step (combinatorics only; the steps and default chains are those of 12_lib.Poset /
12 section 0: left word of S_{J'} = J in linear-extension order + p, right word of S_J = K' maximal first + p).

Classes of a stack word u = u'.p:
  A  : p no twin, u' multiplicity-free            (Thm 2.8(a), Prop. 4.1)
  B  : p one twin, u' multiplicity-free  (F1)      (Thm 2.8(b), (Div)_X or (Div)_Y in F1, Prop. 4.1)
  C  : p no twin, u' exactly one twin pair (y,b)  (Cor. 4.6 at b; we check gamma_b = 0 combinatorially)
  B2 : p one twin, u' one twin pair
  X  : otherwise
Hypotheses checked: (M2); pairing identity at every slot (with the red colour of the side); for twins: exactly two
linkers and a free one; for C: w_{<=b} in F1 (w_{<b} multiplicity-free) and no slot j > b (p included) of colour
adjacent to c(b) (=> gamma_b = 0 in the expansion of c_0).

    sage -python R18_coverage.py
"""
import sys, os
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib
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


def hyps(w, red, E):
    adj = lambda c1, c2: frozenset((c1, c2)) in E
    issues = []
    for j in range(1, len(w) + 1):
        cj = w[j - 1]
        A = sum(1 for y in range(1, j) if adj(w[y - 1], cj))
        N = sum(1 for y in range(1, j) if w[y - 1] == cj)
        if (1 if cj == red else 0) + A - 2 * N != 1:
            issues.append("pairing fails at %d" % j)
    cl = classify(w)
    m = len(w)
    if cl in ("B", "B2"):
        (a,) = [y for y in range(1, m) if w[y - 1] == w[-1]]
        lk = [z for z in range(a + 1, m) if adj(w[z - 1], w[-1])]
        free = [z for z in lk if w[z - 1] != red and not any(w[y - 1] == w[z - 1] or adj(w[y - 1], w[z - 1])
                                                            for y in range(1, z) if y != a)]
        if len(lk) != 2 or not free:
            issues.append("linkers %s free %s" % (lk, free))
    if cl == "C":
        cnt = Counter(w[:-1])
        (cb,) = [c for c, v in cnt.items() if v == 2]
        y, b = [j for j in range(1, m) if w[j - 1] == cb]
        if max(Counter(w[:b - 1]).values() or [1]) > 1:
            issues.append("w_<b not multiplicity-free")
        if any(adj(w[j - 1], cb) for j in range(b + 1, m + 1)):
            issues.append("a slot > b adjacent to c(b): gamma_b may be non-zero")
    return cl, issues


def main():
    cases = [("A", 3, 2), ("A", 4, 2), ("A", 5, 2), ("A", 6, 2), ("D", 4, 1), ("D", 4, 3), ("D", 5, 1)]
    for (t, n, k) in cases:
        P = L12.Poset.minuscule(t, n, k)
        E = P.E
        tally = Counter()
        lines = []
        for i, (J, p) in enumerate(P.adjacent_steps()):
            Kp = frozenset(P.elems) - frozenset(J) - {p}
            lw = [P.colour[q] for q in P.linext(J)] + [P.colour[p]]
            rw = [P.colour[q] for q in reversed(P.linext(Kp))] + [P.colour[p]]
            cL, iL = hyps(lw, P.kL, E)
            cR, iR = hyps(rw, P.kR, E)
            tally[(cL, cR)] += 1
            flag = ""
            if iL or iR:
                flag = "  ISSUES L:%s R:%s" % (iL, iR)
            lines.append("step %2d: left %-10s %-2s | right %-12s %-2s%s" % (i, "".join(map(str, lw)), cL,
                                                                              "".join(map(str, rw)), cR, flag))
        for l in lines:
            print(l)
        nst = sum(tally.values())
        pA = sum(v for (l, r), v in tally.items() if l == "A" and r == "A")
        pAC = sum(v for (l, r), v in tally.items() if l in ("A", "C") and r in ("A", "C"))
        pABC = sum(v for (l, r), v in tally.items() if l in ("A", "B", "C") and r in ("A", "B", "C"))
        print("SUMMARY %s%d w%d (kL %d, kR %d): %d steps; both A: %d; both in {A,C} (proved, see report): %d; "
              "both in {A,B,C} (modulo (Div)_X/(Div)_Y in F1): %d" % (t, n, k, P.kL, P.kR, nst, pA, pAC, pABC))


if __name__ == "__main__":
    main()
