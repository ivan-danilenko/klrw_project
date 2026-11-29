"""
19 -- coverage of Theorem 19.3 (proofs/19_div_star_F1.md section 7): for every adjacent step (12's default chains) of a
minuscule case, classify both stack words (18_coverage.classify: A / B = F1 / C / B2 / X) and check the hypotheses
(H) of Theorem 19.1 for every word to which it is applied:
  * a class-B word u itself (u = u'.n, the twin pair (a, n));
  * for a class-C word w = w'.p (p without twin, w' with one twin pair (y, b)): the prefix w_{<=b}, an F1 word with
    last slot b;
(H): exactly two linkers z < z' in (a, n), both free (colour != k, no earlier slot other than a of equal or adjacent
colour), and exactly one strand l0 among the slots < a and W with q_{a l0} != 1.
Also the pairing identity at every slot of each stack word (used by 18 Prop. 4.1 for the prefixes).
    sage -python 19_coverage.py TYPE,RANK,NODE ...
"""
import sys, os, importlib
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
WD = importlib.import_module("14_words")
CV = importlib.import_module("18_coverage")
from degree_model import edges as dynkin_edges        # noqa


def H_holds(word, red, E):
    """hypotheses (H1)-(H3) of 19 for the F1 word `word` (tuple of colours) with red colour `red`"""
    adj = lambda c1, c2: frozenset((c1, c2)) in E
    n = len(word)
    c = word[-1]
    cnt = Counter(word)
    if not (cnt[c] == 2 and all(v == 1 for k, v in cnt.items() if k != c)):
        return False, "not F1"
    a = [s for s in range(1, n) if word[s - 1] == c][0]
    lk = [y for y in range(a + 1, n) if adj(word[y - 1], c)]
    if len(lk) != 2:
        return False, "linkers %s" % lk
    for z in lk:
        if word[z - 1] == red:
            return False, "linker of red colour"
        for y in range(1, z):
            if y != a and (word[y - 1] == word[z - 1] or adj(word[y - 1], word[z - 1])):
                return False, "linker %d not free" % z
    inner = [y for y in range(1, a) if adj(word[y - 1], c)] + (["W"] if c == red else [])
    if len(inner) != 1:
        return False, "inner neighbours of a: %s" % inner
    return True, "a=%d z=%d z'=%d l0=%s" % (a, lk[0], lk[1], inner[0])


def pairing_ok(word, red, E):
    adj = lambda c1, c2: frozenset((c1, c2)) in E
    for j in range(1, len(word) + 1):
        cj = word[j - 1]
        A = sum(1 for y in range(1, j) if adj(word[y - 1], cj))
        N = sum(1 for y in range(1, j) if word[y - 1] == cj)
        if (1 if cj == red else 0) + A - 2 * N != 1:
            return False
    return True


def main(t, rank, node):
    ct = [t, rank]
    E = dynkin_edges(ct)
    P, steps = WD.step_words(t, rank, node)
    proved = []
    lines = []
    allH = True
    for r in steps:
        info = []
        ok = True
        for side, wd, red in (("left", r["lword"], r["kL"]), ("right", r["rword"], r["kR"])):
            w = tuple(int(ch) for ch in wd)
            cl = CV.classify(wd)
            if not pairing_ok(w, red, E):
                info.append("%s %s: pairing identity FAILS" % (side, wd))
            if cl == "B":
                hh, msg = H_holds(w, red, E)
                info.append("%s %s B (%s)" % (side, wd, msg))
                allH &= hh
                ok &= hh
            elif cl == "C":
                cnt = Counter(w[:-1])
                col = [cc for cc, v in cnt.items() if v == 2][0]
                b = max(s for s in range(1, len(w)) if w[s - 1] == col)
                hh, msg = H_holds(w[:b], red, E)
                info.append("%s %s C (w_<=b = %s: %s)" % (side, wd, "".join(map(str, w[:b])), msg))
                allH &= hh
                ok &= hh
            elif cl == "A":
                info.append("%s %s A" % (side, wd))
            else:
                info.append("%s %s %s" % (side, wd, cl))
                ok = False
        if ok:
            proved.append(r["step"])
        lines.append("step %3d: %s%s" % (r["step"], " | ".join(info), "   => PROVED" if ok else ""))
    for l in lines:
        print(l)
    print("SUMMARY %s%d w%d: %d steps; Theorem 19.3 applies to %d: %s; (H) holds wherever needed: %s"
          % (t, rank, node, len(steps), len(proved), proved, allH))


if __name__ == "__main__":
    for spec in sys.argv[1:]:
        t, rk, nd = spec.split(",")
        main(t, int(rk), int(nd))
