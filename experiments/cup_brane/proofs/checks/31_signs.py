"""
31 -- Stage 3: sign normalisations of the off-diagonal quadratic relations (GF(2) linear algebra; pure python3).

Input: 31_data/rel_CASE.json (31_rel.py): for every pair T != V the binomial ratios sigma (p_b = sigma p_a, all +-1 with the
canonical arrows) and the single relation of every circuit block (coefficients +-1).  Unknowns: one sign eps_alpha in GF(2)
per arrow (alpha -> (-1)^eps alpha; a path changes by the sum over its two arrows).  Hypotheses tested (each a GF(2) system):
  SQ-  : every 2-path block of B with two parallel paths ANTIcommutes (p_b = -p_a)
  SQ+  : every such block commutes (p_b = +p_a)
  PAR+ : every parallel block (k >= 2 paths, dim B_2 = 1) has all ratios +1
  CIR+ : every circuit block (k >= 3 paths, one relation) has the relation  sum_i p_i = 0  (all coefficients equal)
  CIR- : every circuit block has coefficients alternating ... (not used; see the log)
  KOS  : SQ- and CIR+ together  (= "B^! commutative": in the quadratic dual every block with one-dimensional B^!_2 has all
         ratios +1, i.e. the Yoneda composites of the dual arrows agree)
For a solvable system: the signs of the parallel blocks with k >= 3 paths in one solution, and whether they are fixed by the
residual gauge (the kernel of the homogeneous system).

    python3 31_signs.py CASE
"""
import os
import sys
import json
from collections import defaultdict, Counter
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))


class GF2:
    """incremental GF(2) row reduction with python ints as bit sets (bit i = variable i, bit NV = right-hand side)"""

    def __init__(self, nv):
        self.nv = nv
        self.piv = {}          # pivot bit -> row
        self.bad = 0

    def reduce(self, row):
        while True:
            m = row & ((1 << self.nv) - 1)
            if not m:
                return row
            b = m.bit_length() - 1
            if b in self.piv:
                row ^= self.piv[b]
            else:
                return row

    def add(self, vars_, rhs):
        row = 0
        for v in vars_:
            row ^= (1 << v)
        if rhs:
            row ^= (1 << self.nv)
        row = self.reduce(row)
        m = row & ((1 << self.nv) - 1)
        if not m:
            if row:
                self.bad += 1
                return False
            return True
        self.piv[m.bit_length() - 1] = row
        return True

    def solve(self):
        """one solution (free variables 0)"""
        x = [0] * self.nv
        for b in sorted(self.piv):
            row = self.piv[b]
            s = (row >> self.nv) & 1
            r = row & ((1 << b) - 1)
            while r:
                lb = r & (-r)
                i = lb.bit_length() - 1
                s ^= x[i]
                r ^= lb
            x[b] = s
        return x

    def determined(self, vars_):
        """is the GF(2) sum of these variables fixed by the system?"""
        row = 0
        for v in vars_:
            row ^= (1 << v)
        return (self.reduce(row) & ((1 << self.nv) - 1)) == 0


def main():
    case = sys.argv[1]
    d = json.load(open(os.path.join(HERE, "31_data", "rel_%s.json" % case)))
    arrows = set()
    blocks = defaultdict(list)           # (T1, T3) -> [(Ua, Ub, sigma)]
    for (T1, T3, Ua, Ub, s, _) in d["binomials"]:
        blocks[(T1, T3)].append((Ua, Ub, int(Fraction(s))))
        arrows |= {(T1, Ua), (Ua, T3), (T1, Ub), (Ub, T3)}
    circ = []
    for x in d["longer"]:
        assert len(x["kernel"]) == 1, "a block with more than one longer relation"
        co = [int(Fraction(c)) for c in x["kernel"][0]]
        circ.append((x["T1"], x["T3"], x["mids"], co))
        for U in x["mids"]:
            arrows |= {(x["T1"], U), (U, x["T3"])}
    aidx = {a: i for i, a in enumerate(sorted(arrows))}
    nv = len(aidx)

    def pv(T1, U, T3):
        return [aidx[(T1, U)], aidx[(U, T3)]]
    sq = {k: v for k, v in blocks.items() if len(v) == 1}
    par = {k: v for k, v in blocks.items() if len(v) >= 2}
    print("%s: arrows involved %d; 2-path squares %d (sigma +1: %d), parallel blocks with k >= 3: %d (%s), circuits %d (sizes %s)"
          % (case, nv, len(sq), sum(1 for v in sq.values() if v[0][2] == 1), len(par),
             dict(Counter(len(v) + 1 for v in par.values())), len(circ), dict(Counter(len(c[2]) for c in circ))))

    def system(parts):
        S = GF2(nv)
        for (T1, T3), v in blocks.items():
            if len(v) == 1 and ("SQ-" in parts or "SQ+" in parts):
                Ua, Ub, s = v[0]
                want = -1 if "SQ-" in parts else 1
                S.add(pv(T1, Ua, T3) + pv(T1, Ub, T3), 0 if s == want else 1)
            if "PAR+" in parts and len(v) >= 1 and not (len(v) == 1 and ("SQ-" in parts)):
                for (Ua, Ub, s) in v:
                    S.add(pv(T1, Ua, T3) + pv(T1, Ub, T3), 0 if s == 1 else 1)
        if "CIR+" in parts:
            for (T1, T3, mids, co) in circ:
                for U, c in zip(mids[1:], co[1:]):
                    S.add(pv(T1, mids[0], T3) + pv(T1, U, T3), 0 if c == co[0] else 1)
        return S
    res = {}
    for name, parts in [("SQ-", ["SQ-"]), ("SQ+", ["SQ+"]), ("PAR+", ["PAR+"]), ("CIR+", ["CIR+"]),
                        ("KOS = SQ- & CIR+", ["SQ-", "CIR+"]), ("PAR+ & CIR+", ["PAR+", "CIR+"])]:
        S = system(parts)
        ok = S.bad == 0
        line = "  %-18s solvable: %s (inconsistent equations: %d; rank %d of %d variables)" % (name, ok, S.bad, len(S.piv), nv)
        info = {}
        if ok:
            x = S.solve()
            # parallel blocks with k >= 3 in this gauge: signs and whether fixed by the residual gauge
            st = Counter()
            for (T1, T3), v in par.items():
                sg = []
                fixed = True
                for (Ua, Ub, s) in v:
                    e = sum(x[i] for i in pv(T1, Ua, T3) + pv(T1, Ub, T3)) % 2
                    sg.append(s * (-1) ** e)
                    if not S.determined(pv(T1, Ua, T3) + pv(T1, Ub, T3)):
                        fixed = False
                st[(len(v) + 1, tuple(sorted(sg)), fixed)] += 1
            info = {"parallel_k>=3 (k, ratios, fixed)": [[list(k_), n_] for k_, n_ in sorted(st.items())]}
            if name.startswith("KOS"):
                line += "\n      parallel blocks k >= 3 in this gauge (k, sorted ratios, fixed by the gauge): %s" % sorted(st.items())
        print(line)
        res[name] = dict(solvable=ok, bad=S.bad, rank=len(S.piv), nv=nv, **info)
    json.dump(res, open(os.path.join(HERE, "31_data", "signs_%s.json" % case), "w"))


if __name__ == "__main__":
    main()
