#!/usr/bin/env python3
"""
23, round 5 -- search for a rule for the gauge-invariant 2-cycle signs kappa = eps(K->K') eps(K'->K) of the canonical
divisor pairs (23_scalars.py), in terms of GF(2) statistics of the two canonical braids (23_sqsign.stats) and of the
geometry (restriction direction, codimension, dimension, smoothness of the IH = ip all ones).  Pure python3.
    python3 23_kapparule.py CASE [CASE ...]    (pools the cases)
"""
import json, sys, os, itertools, importlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
SQ = importlib.import_module("23_sqsign")


def rows_for(case):
    d = json.load(open(os.path.join(HERE, "23_data", "closedD_%s_ihcanon.json" % case)))
    S = json.load(open(os.path.join(HERE, "23_data", "scalars_%s.json" % case)))
    ch = json.load(open(os.path.join(HERE, "23_data", "chars_%s.json" % case)))["components"]
    st = SQ.stats(d, case)
    out = []
    for k, v in S["kappa"].items():
        i_ = k.index("]|K[")
        a, b = k[:i_ + 1], k[i_ + 2:]
        # big = the one with smaller codim
        big, small = (a, b) if ch[a]["codim"] < ch[b]["codim"] else (b, a)
        f = {}
        for key in ("%s->%s" % (big, small), "%s->%s" % (small, big)):
            for x, y in st[key].items():
                f[x] = f.get(x, 0) + y
        f["dim_small"] = ch[small]["dim"]
        f["codim_big"] = ch[big]["codim"]
        f["sing_big"] = int(any(c != 1 for c in ch[big]["ip"][:1]) or ch[big]["ip"] != [1] * len(ch[big]["ip"]))
        f["one"] = 1
        out.append((f, 1 if v == -1 else 0))
    return out


def main():
    rows = []
    for c in sys.argv[1:]:
        rows += rows_for(c)
    keys = sorted(set(k for f, _ in rows for k in f))
    found = []
    for r in range(1, 5):
        for comb in itertools.combinations(keys, r):
            if all(sum(f.get(k, 0) for k in comb) % 2 == b for f, b in rows):
                found.append(comb)
        if found:
            break
    print("%s: %d divisor pairs (kappa = -1 at %d); statistics %s; rules kappa = (-1)^{sum of <= 4 statistics}: %s" % (
        ",".join(sys.argv[1:]), len(rows), sum(b for _, b in rows), keys, found[:5] if found else "none"))


if __name__ == "__main__":
    main()
