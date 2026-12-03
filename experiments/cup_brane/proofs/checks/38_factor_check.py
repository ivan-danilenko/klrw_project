"""
38 -- check of the claim behind the route to (HI) for run-free states (38 §1.3, after Remark 38.4''):
"every non-involution d of W_s (colour-preserving permutations of the positions of a word s) has some
w in W_s, w != e, w != d, with Inv(w) subset of Inv(d)" (i.e. a length-additive factorisation d = (d w^-1) w in W_s).
Random words over k colours, exhaustive over W_s.  Pure python3; colour adjacency plays no role.

    python3 38_factor_check.py NWORDS MAXLEN SEED
"""
import sys
import random
import itertools


def inv(w):
    n = len(w)
    return frozenset((p, q) for p in range(n) for q in range(p + 1, n) if w[p] > w[q])


def W(s):
    cols = sorted(set(s))
    pos = {c: [p for p, a in enumerate(s) if a == c] for c in cols}
    for combo in itertools.product(*[itertools.permutations(pos[c]) for c in cols]):
        w = [None] * len(s)
        for c, img in zip(cols, combo):
            for p, q in zip(pos[c], img):
                w[p] = q
        yield tuple(w)


def main():
    nw, ml, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    rnd = random.Random(seed)
    tested = bad = 0
    for _ in range(nw):
        n = rnd.randint(4, ml)
        s = [rnd.randint(1, 3) for _ in range(n)]
        els = list(W(s))
        invs = {w: inv(w) for w in els}
        e = tuple(range(n))
        for d in els:
            if all(d[d[p]] == p for p in range(n)):
                continue
            tested += 1
            if not any(w != e and w != d and invs[w] <= invs[d] for w in els):
                bad += 1
                if bad <= 5:
                    print("INDECOMPOSABLE NON-INVOLUTION:", s, d)
    print("non-involutions tested: %d; without a length-additive factorisation in W_s: %d" % (tested, bad))


if __name__ == "__main__":
    main()
