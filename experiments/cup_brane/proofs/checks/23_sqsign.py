#!/usr/bin/env python3
"""
23, round 5 -- can the KLRW signs sigma of the commuting squares (a a' = sigma b b', 23_closedD.py, canonical arrows) be made
+1 by a sign convention on the arrows alpha -> (-1)^{x_alpha} alpha?  GF(2) linear system: one equation per square,
sum of x over its four arrows = [sigma = -1].  Also: the same for 'sigma = -1 exactly at squares with two divided-power
corners'.  Pure python3.     python3 23_sqsign.py CASE
"""
import json, sys, os
HERE = os.path.dirname(os.path.abspath(__file__))


def solve_gf2(rows, rhs, n):
    """rows: list of sets of column indices; returns (consistent, rank)"""
    piv = {}
    rank = 0
    for r, b in zip(rows, rhs):
        v = 0
        for c in r:
            v ^= 1 << c
        v |= b << n
        for c in range(n):
            if not (v >> c) & 1:
                continue
            if c in piv:
                v ^= piv[c]
            else:
                piv[c] = v
                rank += 1
                break
        else:
            if (v >> n) & 1:
                return False, rank
    return True, rank


def main():
    case = sys.argv[1]
    d = json.load(open(os.path.join(HERE, "23_data", "closedD_%s_ihcanon.json" % case)))
    arrows = sorted(d["arrows"])
    aid = {a: i for i, a in enumerate(arrows)}
    rows, rhs = [], []
    for q in d["squares"]:
        T1, (A, B), T3 = q["T1"], q["via"], q["T3"]
        # KLRW letters (T1, A), (A, T3), (T1, B), (B, T3); arrow keys are 'rep source->rep target' = 'to->from'
        ks = ["%s->%s" % (A, T1), "%s->%s" % (T3, A), "%s->%s" % (B, T1), "%s->%s" % (T3, B)]
        cols = set()
        for k in ks:
            cols ^= {aid[k]}
        rows.append(cols)
        rhs.append(1 if q["sigma"] == "-1" else 0)
    ok, rk = solve_gf2(rows, rhs, len(arrows))
    print("%s: %d squares (%d with sigma = -1), %d arrows; GF(2) rank of the square system %d; a sign convention on the "
          "arrows making every sigma = +1 exists: %s" % (case, len(rows), sum(rhs), len(arrows), rk, ok))


if __name__ == "__main__":
    main()


def stats(d, case):
    """per arrow: GF(2) statistics of the canonical braid (crossing-type counts from the KLRW source state, divided runs)"""
    ct = {"A3_w2": ("A", 3), "D4_w1": ("D", 4), "A4_w2": ("A", 4)}[case]
    t, n = ct
    adj = ({frozenset((i, i + 1)) for i in range(1, n)} if t == "A" else
           {frozenset((i, i + 1)) for i in range(1, n - 1)} | {frozenset((n - 2, n))})
    out = {}
    for k, a in d["arrows"].items():
        src = d["types"][a["klrw_from"]]["state"].split()
        tgt = d["types"][a["klrw_to"]]["state"].split()
        s = list(src)
        c = {}
        for i in a["basis_braid"]:
            x, y = s[i - 1], s[i]
            if x[0] == "W" or y[0] == "W":
                r, b = (x, y) if x[0] == "W" else (y, x)
                rpos = i - 1 if x[0] == "W" else i
                first = rpos == [j for j, z in enumerate(s) if z[0] == "W"][0]
                typ = ("rb_same_" if r[1:] == b else "rb_other_") + ("L" if first else "R")
            elif x == y:
                typ = "bb_same"
            elif frozenset((int(x), int(y))) in adj:
                typ = "bb_adj"
            else:
                typ = "bb_far"
            c[typ] = c.get(typ, 0) + 1
            s[i - 1], s[i] = y, x
        def nruns(st):
            return sum(1 for j in range(len(st) - 1) if st[j][0] != "W" and st[j] == st[j + 1])
        c["runs_src"] = nruns(src)
        c["runs_tgt"] = nruns(tgt)
        c["len"] = len(a["basis_braid"])
        c["deg"] = a["degree"]
        out[k] = c
    return out


def fit(case):
    import itertools
    d = json.load(open(os.path.join(HERE, "23_data", "closedD_%s_ihcanon.json" % case)))
    st = stats(d, case)
    keys = sorted(set(k for c in st.values() for k in c))
    sq = []
    for q in d["squares"]:
        T1, (A, B), T3 = q["T1"], q["via"], q["T3"]
        ks = ["%s->%s" % (A, T1), "%s->%s" % (T3, A), "%s->%s" % (B, T1), "%s->%s" % (T3, B)]
        vec = [sum(st[k_].get(f, 0) for k_ in ks) % 2 for f in keys]
        sq.append((vec, 1 if q["sigma"] == "-1" else 0))
    best = []
    for r in range(0, 4):
        for comb in itertools.combinations(range(len(keys)), r):
            ok = all(sum(v[j] for j in comb) % 2 == b for v, b in sq)
            if ok:
                best.append([keys[j] for j in comb])
        if best:
            break
    print("%s: statistics %s; smallest uniform sign rules (sigma(square) = (-1)^{sum over its 4 arrows of the chosen "
          "statistics}): %s" % (case, keys, best[:6] if best else "none with <= 3 statistics"))


if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[2] == "--fit":
    fit(sys.argv[1])
