"""
15 -- analysis of the higher components of a brane record (15_brane): the omega_1-type part (no label exchange)
against 10's Rule 8.3 / 12 section 7 item 6, and the exchange terms by type.  Pure Python.

    python3 15_higher_an.py 15_data/brane_A3_w2.json [--order 2] [--show]

omega_1 types for movers a < b (a lower) of a second-order component (10 Rule 8.3):
  (i)_2   a: A>C,  b: A>BR, nothing else
  (ii)_2  a: BL>C, b: A>C,  nothing else
  (iii)_2 a: BL>C, b: A>BR and exactly one more element one region to the right (A>BL or BR>C)
Exchange terms: classified by their exchanged pairs, each written as (role, role) with roles relative to the movers:
  'mover', 'partner' (same colour as a mover, comparable, consecutive), 'other'; and whether every exchanged pair
  is a swap (regions kept) in the tree state of its stack.
"""
import sys
import json
from collections import Counter, defaultdict

NEXT = {"A": "BL", "BR": "C"}
REG = {"A": 0, "BL": 1, "BR": 1, "C": 2}


def parse(raw):
    colour = {q: c for q, c in raw["elements"]}
    less = {tuple(x) for x in raw["less"]}
    return colour, less


def partners(colour, less, q):
    out = []
    for z in colour:
        if z == q or colour[z] != colour[q]:
            continue
        a, b = (q, z) if (q, z) in less else (z, q)
        if (a, b) not in less:
            continue
        if not any(colour[w] == colour[q] and (a, w) in less and (w, b) in less for w in colour):
            out.append(z)
    return out


def classify(t, movers, colour, less):
    src, tgt = t["source"], t["target"]
    sig = t["sigma"]
    s = lambda q: sig.get(q, q)
    mv = sorted(movers, key=lambda z: [x for x in colour].index(z))
    if len(mv) == 2:
        a, b = mv if (mv[0], mv[1]) in less else (mv[1], mv[0])
    else:
        a = b = None
    moved = {q: (src[q], tgt[s(q)]) for q in src if src[q] != tgt[s(q)] or s(q) != q}
    if not sig and a is not None:
        others = [q for q in moved if q not in (a, b)]
        if moved.get(a) == ("A", "C") and moved.get(b) == ("A", "BR") and not others:
            return "(i)_2"
        if moved.get(a) == ("BL", "C") and moved.get(b) == ("A", "C") and not others:
            return "(ii)_2"
        if moved.get(a) == ("BL", "C") and moved.get(b) == ("A", "BR") and len(others) == 1 and \
                NEXT.get(moved[others[0]][0]) == moved[others[0]][1]:
            return "(iii)_2"
        return "no-exchange, other: " + " ".join("%s:%s>%s" % (q, x, y) for q, (x, y) in sorted(moved.items()))
    if not sig:
        return "no-exchange (order %d)" % len(movers)
    prt = set()
    for m in movers:
        prt |= set(partners(colour, less, m))
    role = lambda q: "mover" if q in movers else "partner" if q in prt else "other"
    cyc = []
    for x, y in sig.items():
        if sig.get(y) == x and x < y:
            cyc.append("(%s,%s)" % tuple(sorted([role(x), role(y)])))
    long = any(sig.get(y) != x for x, y in sig.items())
    return "exch " + " ".join(sorted(cyc)) + (" +longcycle" if long else "")


def main():
    path = sys.argv[1]
    raw = json.load(open(path))
    colour, less = parse(raw)
    order = int(sys.argv[sys.argv.index("--order") + 1]) if "--order" in sys.argv else None
    tot = Counter()
    for key, rec in sorted(raw["components"].items(), key=lambda kv: (kv[1]["order"], kv[0])):
        if rec["order"] < 2 or (order and rec["order"] != order):
            continue
        terms = rec.get("terms_list") or []
        movers = rec["movers"]
        cnt = Counter(classify(t, movers, colour, less) for t in terms)
        w1 = sum(v for k, v in cnt.items() if k.startswith("("))
        ex = sum(v for k, v in cnt.items() if k.startswith("exch"))
        oth = sum(v for k, v in cnt.items() if k.startswith("no-exchange"))
        print("S_%s movers %s root %s: %d terms = omega_1 part %d + exchange %d + other no-exchange %d  conv %s kernel %s" % (
            key, movers, rec.get("root"), len(terms), w1, ex, oth, rec.get("convention", "Xin5"), rec.get("kernel")))
        for k, v in sorted(cnt.items()):
            print("      %4d  %s" % (v, k))
            tot[(rec["order"], k)] += v
    print("\nTOTAL by order and type:")
    for k, v in sorted(tot.items()):
        print("   %s: %d" % (k, v))


if __name__ == "__main__":
    main()
