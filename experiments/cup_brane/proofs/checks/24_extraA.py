#!/usr/bin/env python3
"""
24 (round 2, section 8) -- the "extra" types of sl_n w2 in 23's geometric model, and the check that the chamber types of
section 7 are exactly the model components with at most one parallel class of size >= 2.

23 section 3.2 (computed for n <= 6): the components of Lambda in T^*Gr(2,n) are the closures K(L, pi) of rank-2 matroid
strata: L = loops, pi = partition of N = [n] \\ L into m >= 2 parallel classes, such that the classes of size >= 2 are
pairwise ALIGNED (max B < min B' or max B' < min B).  23: the W-translates of Schubert varieties are the cases with at most
one class of size >= 2.

Predictions recorded in 24 section 8 BEFORE running: total = 34, 143, 561, 2122 (23_rank2.py's numbers) for n = 4..7;
"at most one big class" = C(sl_n, w2) of 24_chambercount.py = 33, 131, 473 for n = 4, 5, 6; extra = 1, 12, 88.
Also prints, for n = 4, 5, the extra types with dim K and the Ext polynomial t^codim IP(K) of 23 Lemma 3.3 (two big classes
of sizes b1, b2 and singletons: K = join-type variety, here only the counts and dims are printed; for n = 4 the single
extra type is {12|34} = P^1 x P^1).
Plain python3.
"""
import itertools


def set_partitions(s):
    s = list(s)
    if not s:
        yield []
        return
    first, rest = s[0], s[1:]
    for p in set_partitions(rest):
        for i in range(len(p)):
            yield p[:i] + [[first] + p[i]] + p[i + 1:]
        yield [[first]] + p


def aligned(B, Bp):
    return max(B) < min(Bp) or max(Bp) < min(B)


def model(n):
    out = []
    for r in range(0, n - 1):
        for L in itertools.combinations(range(1, n + 1), r):
            N = [x for x in range(1, n + 1) if x not in L]
            for pi in set_partitions(N):
                if len(pi) < 2:
                    continue
                big = [sorted(B) for B in pi if len(B) >= 2]
                if all(aligned(a, b) for a, b in itertools.combinations(big, 2)):
                    out.append((L, sorted(sorted(B) for B in pi), big))
    return out


if __name__ == "__main__":
    PRED_TOT = {4: 34, 5: 143, 6: 561, 7: 2122}
    PRED_C = {4: 33, 5: 131, 6: 473}
    for n in (4, 5, 6, 7):
        M = model(n)
        sch = [x for x in M if len(x[2]) <= 1]
        ext = [x for x in M if len(x[2]) >= 2]
        print("n = %d: model components %d (pred %d %s); <= 1 big class %d (pred C = %s %s); extra %d" % (
            n, len(M), PRED_TOT[n], "OK" if len(M) == PRED_TOT[n] else "MISMATCH", len(sch), PRED_C.get(n),
            "" if n not in PRED_C else ("OK" if PRED_C[n] == len(sch) else "MISMATCH"), len(ext)))
        if n <= 5:
            for L, pi, big in ext:
                m = len(pi)
                dim = (n - len(L)) + m - 4
                print("    extra: loops %s classes %s  dim K = %d  codim = %d" % (
                    list(L), "|".join("".join(map(str, B)) for B in pi), dim, 2 * (n - 2) - dim))
