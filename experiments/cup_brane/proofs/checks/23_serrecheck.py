#!/usr/bin/env python3
"""23, round 5 -- for the types smooth at p_min: is 'tangent state whole' equivalent to 'no Serre pattern (x y x, y adjacent
black colour or the red of colour x) in any state of its invertible-swap class'?  Pure python3.
    python3 23_serrecheck.py CASE"""
import json, sys, os, importlib
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ST = importlib.import_module("23_straighten") if False else None


def main():
    case = sys.argv[1]
    tg = json.load(open(os.path.join(HERE, "23_data", "tangent_%s.json" % case)))
    ch = json.load(open(os.path.join(HERE, "23_data", "chars_%s.json" % case)))
    t, n = ch["ct"]
    adj = ({frozenset((i, i + 1)) for i in range(1, n)} if t == "A" else
           {frozenset((i, i + 1)) for i in range(1, n - 1)} | {frozenset((n - 2, n))})

    def invsw(x, y):
        if x[0] == "W" and y[0] == "W":
            return False
        if x[0] == "W" or y[0] == "W":
            r, b = (x, y) if x[0] == "W" else (y, x)
            return int(r[1:]) != int(b)
        return x != y and frozenset((int(x), int(y))) not in adj

    def linked(x, y):
        if x[0] == "W":
            return False
        if y[0] == "W":
            return int(y[1:]) == int(x)
        return frozenset((int(x), int(y))) in adj

    def cls(s):
        t0 = tuple(s.split())
        seen, st = {t0}, [t0]
        while st:
            u = st.pop()
            for i in range(len(u) - 1):
                if invsw(u[i], u[i + 1]):
                    v = u[:i] + (u[i + 1], u[i]) + u[i + 2:]
                    if v not in seen:
                        seen.add(v)
                        st.append(v)
        return seen
    c = Counter()
    for nm, o in tg.items():
        if not o["smooth"]:
            continue
        serre = any(u[i] == u[i + 2] and linked(u[i], u[i + 1]) for u in cls(o["state"]) for i in range(len(u) - 2))
        c[(o["whole"], serre)] += 1
    print("%s: smooth types by (tangent state whole, Serre pattern in its swap class): %s" % (case, dict(c)))


if __name__ == "__main__":
    main()
