"""
R21b (referee of 21 section 7.4) -- bookkeeping checks on the stored decomposition data (pure Python).

    python3 R21b_types.py

Input: 21_data/top_{A3_w2,D4_w1,A4_w2}.json (vertex summands (type, position) and minimal multiplicities; these numbers
were reproduced exactly and independently by R21), 21_data/brane_A3_w2_vertices.json (vertex states),
21_data/minres_A3_w2.json (which summands survive in the stored minimal complex).

  1. per block (T, a): summands by homological degree and by normalised offset o = a - s_T - h; which offsets can cancel
     against which (cancellation pairs are always one homological degree apart);
  2. sl_4 omega_2: is the choice of the cancelled diagonal summand forced by the counts?
  3. sl_4 omega_2: realisations of every type (whole projective / Serre summand / divided power);
  4. the survival table of 21 section 7.4.
"""
import json
import os
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "21_data")


def load(case):
    d = json.load(open(os.path.join(D, "top_%s.json" % case)))
    shift = {}
    for t in d["table"]:
        offs = set(a - h for h, a, m in t["rows"])
        assert len(offs) == 1
        shift[t["type"]] = offs.pop()
    return d, shift


def main():
    for case in ["A3_w2", "D4_w1", "A4_w2"]:
        d, shift = load(case)
        mult = defaultdict(Counter)
        for t in d["table"]:
            for h, a, m in t["rows"]:
                mult[(t["type"], a)][h] += m
        blocks = defaultdict(Counter)       # (T, a) -> h -> count
        for v in d["vertex_summands"]:
            for (T, a) in v["summands"]:
                blocks[(T, a)][v["h"]] += 1
        offc = Counter()
        pat = Counter()
        cross = 0
        for (T, a), byh in blocks.items():
            hd = a - shift[T]           # the diagonal degree of this block
            for h, n in byh.items():
                offc[hd - h] += n
            o = tuple(sorted((hd - h, n) for h, n in byh.items()))
            pat[o] += 1
            # +-2 summands: they sit at degree hd -+ 2 and can only cancel against degree hd -+ 1 or hd -+ 3
            for sgn in (1, -1):
                n2 = byh.get(hd - 2 * sgn, 0)
                if n2:
                    n1 = byh.get(hd - sgn, 0)
                    n3 = byh.get(hd - 3 * sgn, 0)
                    cross += n2
                    assert n3 == 0 and n1 >= n2, (T, a, dict(byh))
        tot = sum(offc.values())
        mins = sum(sum(c.values()) for c in mult.values())
        print("== %s: %d summands, %d minimal, %d cancelled; normalised offsets of the summands %s" % (
            case, tot, mins, tot - mins, dict(sorted(offc.items()))))
        print("   summands at offset +-2 (they can cancel only against offset +-1 summands, one degree closer to the diagonal): %d" % cross)
        off = sum(n for o, n in offc.items() if o)
        print("   off-diagonal summands %d; if each cancelled against a DIAGONAL one, cancelled would be %d (actual %d)" % (
            off, 2 * off, tot - mins))
        # Euler check and linearity
        bad = 0
        for (T, a), byh in blocks.items():
            hd = a - shift[T]
            alt = sum((-1) ** (hd - h) * n for h, n in byh.items())
            m = mult.get((T, a), Counter())
            if any(h != hd for h in m) or m.get(hd, 0) != alt:
                bad += 1
        print("   blocks (T, a): %d; minimal multiplicity concentrated on the diagonal and = alternating sum: %s" % (
            len(blocks), bad == 0))
        print("   block shapes (offset, count) with more than one degree: %s" % dict(
            (k, v) for k, v in sorted(pat.items(), key=lambda x: -x[1]) if len(k) > 1))
        # survival table
        sv = Counter()
        for v in d["vertex_summands"]:
            sv[tuple(sorted(a - shift[T] - v["h"] for (T, a) in v["summands"]))] += 1
        print("   vertices by the offsets of their summands: %s" % dict(sorted(sv.items(), key=lambda x: (len(x[0]), x[0]))))
    # ---- sl_4: forced?  realisations
    d, shift = load("A3_w2")
    vs = json.load(open(os.path.join(D, "brane_A3_w2_vertices.json")))
    st = {(v["k"], tuple(v["U"])): v["state"] for v in vs["vertices"]}
    kind_of_vertex = {}
    for v in d["vertex_summands"]:
        s = st[(v["k"], tuple(v["U"]))]
        toks = s.split()
        adj = any(toks[i] == toks[i + 1] and toks[i][0] != "W" for i in range(len(toks) - 1))
        kind_of_vertex[(v["k"], tuple(v["U"]))] = "whole" if len(v["summands"]) == 1 else ("twin" if adj else "Serre")
    blocks = defaultdict(lambda: defaultdict(list))
    for v in d["vertex_summands"]:
        key = (v["k"], tuple(v["U"]))
        for i, (T, a) in enumerate(v["summands"]):
            blocks[(T, a)][v["h"]].append((key, i, kind_of_vertex[key]))
    print("== A3_w2: blocks with cancellation")
    unforced = 0
    for (T, a), byh in sorted(blocks.items()):
        if len(byh) < 2:
            continue
        hd = a - shift[T]
        desc = {h - hd: Counter(k for (_, _, k) in L) for h, L in sorted(byh.items())}
        ntw = sum(1 for L in byh.values() for x in L if x[2] == "twin")
        ndiag = len(byh.get(hd, []))
        # diagonal summands that must be cancelled = number of twin summands; forced (by counts) iff equal
        if ndiag != ntw:
            unforced += 1
        print("   type %2d pos %d: by offset %s  (twin summands %d, diagonal summands %d)" % (
            T, a, {o: dict(c) for o, c in desc.items()}, ntw, ndiag))
    print("   blocks where the counts do not force which diagonal summand cancels: %d" % unforced)
    # survivors in the stored minimal complex, per vertex
    mr = json.load(open(os.path.join(D, "minres_A3_w2.json")))
    surv = Counter((s["envelope"], tuple(s["vertex"])) for s in mr["summands"])
    lost = Counter()
    for v in d["vertex_summands"]:
        key = (v["k"], tuple(v["U"]))
        lost[(kind_of_vertex[key], len(v["summands"]) - surv.get(key, 0))] += 1
    print("   vertices by (kind, number of summands NOT in the stored minimal complex): %s" % dict(sorted(lost.items())))
    # realisations
    real = defaultdict(Counter)
    for v in d["vertex_summands"]:
        key = (v["k"], tuple(v["U"]))
        for (T, a) in v["summands"]:
            real[T][kind_of_vertex[key]] += 1
    shapes = Counter(tuple(sorted(c)) for c in real.values())
    print("   types by the kinds of vertex summands realising them in the brane: %s" % dict(shapes))
    dp = [T for T, c in real.items() if "twin" in c and "whole" not in c]
    print("   types realised at twin vertices and never as a whole projective: %d; of these also realised as a Serre "
          "summand: %d" % (len(dp), sum(1 for T in dp if "Serre" in real[T])))


if __name__ == "__main__":
    main()
