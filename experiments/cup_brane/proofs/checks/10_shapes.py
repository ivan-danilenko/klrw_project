"""
10 -- read off the shape of a stored gluing map (10_data/batch_<CASE>_<choice>.json).

    python3 10_shapes.py CASE CHOICE STEP [TARGET_ENV]

Terms are grouped by (target envelope, moves, dot monomial); for each group the spectator states
(elements not moving) of every source vertex where the term occurs, with its coefficient.
A group is summarised as 'all' if it occurs at every combination of the spectator states allowed
by the source envelope.  Pure Python.
"""
import sys
import os
import json
import itertools
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))


def mono(d):
    return " ".join(k if v == 1 else "%s^%d" % (k, v) for k, v in sorted(d.items())) or "1"


def load(case, choice):
    return json.load(open(os.path.join(HERE, "10_data", "batch_%s_%s.json" % (case, choice))))


def groups(rec, tgt=None):
    G = defaultdict(dict)
    for t in rec["rep_terms"]:
        if tgt is not None and t["tgt_env"] != tgt:
            continue
        src = dict(kv.split("=") for kv in t["source"].split())
        involved = set(m.split(":")[0] for m in t["moves"].split())
        for m in t["moves"].split():
            if "(" in m:
                involved.add(m[m.index("(") + 1:-1])
        spect = tuple(sorted(((p, s) for p, s in src.items() if p not in involved), key=lambda x: int(x[0][1:])))
        key = (t["tgt_env"], t["moves"], mono(t["dots"]))
        fixed = tuple(sorted(((p, s) for p, s in src.items() if p in involved), key=lambda x: int(x[0][1:])))
        G[key][spect] = (t["coeff"], mono(t["params"]), fixed)
    return G


def show(rec, tgt=None, out=print):
    G = groups(rec, tgt)
    for key in sorted(G, key=lambda k: (k[0], k[1], k[2])):
        rows = G[key]
        coeffs = set((c, m) for c, m, _ in rows.values())
        spects = list(rows)
        names = [p for p, _ in spects[0]] if spects and spects[0] else []
        out("->S%d [%s] dots %s : %d sources; coefficients %s" % (key[0], key[1], key[2], len(rows),
                                                                   sorted(coeffs)))
        if len(rows) <= 16:
            for sp, (c, m, fx) in sorted(rows.items()):
                out("      %-40s %s %s" % (" ".join("%s=%s" % x for x in sp) or "-", c, m))


if __name__ == "__main__":
    case, choice, step = sys.argv[1], sys.argv[2], int(sys.argv[3])
    tgt = int(sys.argv[4]) if len(sys.argv) > 4 else None
    D = load(case, choice)
    rec = [r for r in D["steps"] if r["step"] == step][0]
    print("case %s, normal form %s, step %d (chosen: %s), %d terms" % (case, choice, step, rec["chosen"],
                                                                     len(rec["rep_terms"])))
    show(rec, tgt)
