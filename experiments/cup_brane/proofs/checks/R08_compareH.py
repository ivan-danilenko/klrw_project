"""
R08 referee: compare, vertex by vertex at the last step, the transport row (own implementation of
11 Def. 4.5, R08_transport.Setup.h_row) with the rows of Conjecture H and of H+ (06_lib.step_formula_row,
SHARED False / True), as elements of the klrw algebra.  Tests 11 Prop. 5.1 (rows equal where every
forest set is {empty}), Prop. 4.6 / 5.3 (transport = H + hand-overs at the excluded slots; excluded
slots of the first kind need c four times) and the referee's Lemma R.1 (excluded slots of either kind
need a colour in {c} u N(c) at least four times; so for multiplicities <= 3 the transport row is H).

    sage -python R08_compareH.py TYPE RANK RED WORD [RED WORD ...]
"""
import sys, os, itertools, importlib.util
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R08_transport as T   # noqa: E402

spec = importlib.util.spec_from_file_location("lib06", os.path.join(HERE, "06_lib.py"))
L6 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(L6)


def excluded(S, I, j, F):
    m, c = S.m, S.col(S.m)
    Same = [a for a in range(1, m) if S.col(a) == c]
    Lam = [y for y in Same if y not in I and j < y < m]
    slotsF = {x for p in F for x in p}
    first = [y for y in Lam if y in slotsF]
    second = [y for y in Lam if y not in slotsF and any(
        (S.col(q[0]) == c or S.adj(S.col(q[0]), c)) and q[0] > j and q[0] < y < q[1] for q in F)]
    return first, second


def compare(ct, red, word):
    S = T.Setup(ct, red, word)
    S6 = L6.Setup(ct, red, word)
    assert S6.KLRW is S.K
    m = S.m
    stats = Counter()
    exc_words = Counter()
    for R in itertools.chain.from_iterable(itertools.combinations(range(1, m), k) for k in range(m)):
        I = frozenset(R) | {m}
        tr = S.h_row(I)
        L6.SHARED = False
        H = {J: v for J, v in L6.step_formula_row(S6, I).items() if J != I}
        L6.SHARED = True
        Hp = {J: v for J, v in L6.step_formula_row(S6, I).items() if J != I}
        L6.SHARED = False
        # classify the vertex
        c = S.col(m)
        Same = [a for a in range(1, m) if S.col(a) == c]
        trivial = all(len(S.forests(I, j)) == 1 for j in Same if j not in I)
        k1 = k2 = 0
        for j in Same:
            if j in I:
                continue
            for F, conn in S.forests(I, j):
                f, s = excluded(S, I, j, F)
                k1 += bool(f); k2 += bool(s)
        keys = set(tr) | set(H) | set(Hp)
        dH = sum(1 for J in keys if not (tr.get(J, S.K.zero()) - H.get(J, S.K.zero())).is_zero())
        dHp = sum(1 for J in keys if not (tr.get(J, S.K.zero()) - Hp.get(J, S.K.zero())).is_zero())
        cls = "trivial-forests" if trivial else ("no-excluded" if not (k1 or k2) else
                                                   ("only-1st" if not k2 else ("only-2nd" if not k1 else "both")))
        stats[(cls, "T=H" if dH == 0 else "T!=H", "T=H+" if dHp == 0 else "T!=H+")] += 1
    mult = Counter(word)
    print("%s%d red %d %s (mult %s):" % (ct[0], ct[1], red, "".join(map(str, word)), max(mult.values())), flush=True)
    for k, v in sorted(stats.items()):
        print("     %-16s %-5s %-6s : %d vertices" % (k[0], k[1], k[2], v), flush=True)
    return stats


if __name__ == "__main__":
    ct = [sys.argv[1], int(sys.argv[2])]
    rest = sys.argv[3:]
    for red, w in zip(rest[0::2], rest[1::2]):
        compare(ct, int(red), [int(x) for x in w])
