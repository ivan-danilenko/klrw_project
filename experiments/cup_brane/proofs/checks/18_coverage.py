"""
18 round 3 -- coverage: for every adjacent step (12's default chains) classify each stack word u = u'.p:
  A : p has no twin, u' multiplicity-free                      -> one-stack datum proved (Prop. 4.1)
  B : p has one twin, u' otherwise multiplicity-free (family F1) -> needs (Div*) in F1
  C : p has no twin, u' has exactly one twin pair (y, b)      -> needs (Div*) in F1 at b (Cor. 4.6)
  B2: p has one twin and u' has one more twin pair            -> needs (Div*) at p (prefix with a pair) and in F1 at b
  X : anything else (more twin pairs, or multiplicity > 2)
    sage -python 18_coverage.py TYPE RANK NODE
"""
import sys, os, importlib
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
WD = importlib.import_module("14_words")


def classify(word):
    w = [int(ch) for ch in word]
    cnt = Counter(w)
    if max(cnt.values()) > 2:
        return "X"
    p = w[-1]
    N = cnt[p] - 1
    pairs_prefix = sum(1 for c, v in cnt.items() if v == 2 and c != p)
    if N == 0:
        return {0: "A", 1: "C"}.get(pairs_prefix, "X")
    return {0: "B", 1: "B2"}.get(pairs_prefix, "X")


def main(t, rank, node):
    P, steps = WD.step_words(t, rank, node)
    tally = Counter()
    lines = []
    for r in steps:
        L, Rr = classify(r["lword"]), classify(r["rword"])
        key = "".join(sorted([L, Rr]))
        tally[(L, Rr)] += 1
        lines.append("step %2d: left %-10s %-2s | right %-12s %-2s" % (r["step"], r["lword"], L, r["rword"], Rr))
    for l in lines:
        print(l)
    proved = sum(v for (l, rr), v in tally.items() if l == "A" and rr == "A")
    f1 = sum(v for (l, rr), v in tally.items() if l in "ABC" and rr in "ABC" and len(l) == 1 and len(rr) == 1)
    print("SUMMARY %s%d w%d: %d steps; both sides A (fully proved): %d; both sides in A/B/C (proved modulo (Div*) in F1): %d"
          % (t, rank, node, len(steps), proved, f1))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
