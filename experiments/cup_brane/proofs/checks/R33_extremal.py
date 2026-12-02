#!/usr/bin/env python3
"""
R33 -- recount of 33's statistics "non-homogeneous cuspidal" and "l(gamma) extremal from neither side" (33 §5, §7.2,
P33.3) with R33_lib's own ungraded characters (no 33 code).  Definitions as in 33 §P: with l = x_1^{a_1}..x_b^{a_b},
right-extremal: no word of L ends with x_k^{a_k+1} x_{k+1}^{a_{k+1}} ... x_b^{a_b} (any k) and d(l) = prod a_k!;
left-extremal: symmetric with prefixes.  Homogeneous: every word has multiplicity 1 and no two equal adjacent letters.
    python3 R33_extremal.py TYPE N [--maxht H]
"""
import sys, os, time, itertools, importlib, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
R = importlib.import_module("R33_lib")


def ext_right(d, l):
    Rn = R.runs(l)
    for k in range(len(Rn)):
        x, a = Rn[k]
        bad = (x,) * (a + 1) + tuple(y for y, b in Rn[k + 1:] for _ in range(b))
        if any(len(u) >= len(bad) and u[len(u) - len(bad):] == bad for u in d):
            return False
    return d[l] == R.fact_runs(l)


def ext_left(d, l):
    Rn = R.runs(l)
    for k in range(len(Rn)):
        x, a = Rn[k]
        bad = tuple(y for y, b in Rn[:k] for _ in range(b)) + (x,) * (a + 1)
        if any(u[:len(bad)] == bad for u in d):
            return False
    return d[l] == R.fact_runs(l)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("t")
    ap.add_argument("n", type=int)
    ap.add_argument("--maxht", type=int, default=99)
    a = ap.parse_args()
    t, n = a.t, a.n
    C = R.cartan(t, n)
    roots = [r for r in R.positive_roots(C, n) if 1 < sum(r) <= a.maxht]
    T0 = time.time()
    st = dict(pairs=0, nonhom=0, neither=0, orders_nonhom=0, orders_neither=0)
    ex = []
    for o in itertools.permutations(range(1, n + 1)):
        O = R.Order(o)
        lyn = R.good_lyndon(C, n, R.positive_roots(C, n), O)
        nh = ne = 0
        for r in roots:
            l = lyn[r]
            d, info = R.cusp_char_q1(C, n, O, r, l, check=False)
            st["pairs"] += 1
            hom = all(v == 1 for v in d.values()) and not any(w[p] == w[p + 1] for w in d for p in range(len(w) - 1))
            nh += not hom
            if not (ext_right(d, l) or ext_left(d, l)):
                ne += 1
                if len(ex) < 5:
                    ex.append((o, r, l))
        st["nonhom"] += nh
        st["neither"] += ne
        st["orders_nonhom"] += nh > 0
        st["orders_neither"] += ne > 0
    print("examples of neither-side extremal:", ex)
    print("SUMMARY %s%d roots with 2<=ht<=%d (%d per order), all orders: %s; %.1fs" % (
        t, n, a.maxht, len(roots), st, time.time() - T0))


if __name__ == "__main__":
    main()
