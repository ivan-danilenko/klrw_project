#!/usr/bin/env python3
"""
23, round 6 -- candidate rules K_T -> s_T (a whole state of the type of the component K_T), type A Grassmannians.

Heap of omega_k for sl_n: boxes (r, c), 1 <= r <= k, 1 <= c <= n-k, colour k + c - r, order (r,c) <= (r',c') iff r <= r' and
c <= c'; an order ideal J <-> the fixed point p_J of weight omega_k - sum_{b in J} alpha_{col b} (123.. = empty, the last
k indices = everything).  For a component K: M = its fixed points (= generic matroid), d = dim K, p_min / p_max the Bruhat
minimum / maximum of M.  Directions at p_J: a box b of the filter F = complement of J <-> the attracting T-curve
p_J -> s_beta(p_J), beta = s_{c_1}...s_{c_{t-1}}(alpha_{c_t}) along a linear extension b_1..b_m of F (b = b_t); a box b of J
<-> the repelling T-curve, the same along a reverse linear extension of J.  A box is a TANGENT box of K at p_J if the other
end of its T-curve is in M (exact at smooth points, where the T-curves through p_J in K span the tangent space).

Candidate states (reds W_k left, W_{n-k} right; ext / rev = forward / reverse linear extension):
  T1  tangent state at p_min:  rev(J_min) W ext(S_min) W rev(F_min - S_min)          (round 5)
  T2  tangent state at p_max:  rev(J_max - S_max) W ext(S_max) W rev(F_max)           (S_max = repelling tangent boxes)
  T4  chain:                   rev(J_min) W ext(J_max - J_min) W rev(F_max)
  T3  T1 if it is whole, else T2;   T5 = T1 if whole, else T2 if whole, else T4.
Test: is the candidate a whole state OF THE TYPE OF K?
  * sl_4 / sl_5 / sl_6 omega_2: against 23_data/wholebig_CASE.json (all whole and divided-whole states per component label;
    the label K[B1|B2|...] gives the fixed points {a, b}, a and b in different blocks);
  * sl_6 omega_3: whole = front 26's criterion (26_whole.whole_flags, imported read-only; equivalent to round 5's on six
    blocks), type = front 26's isomorphism class of the state (26_data/whole_A5_w3.json, by commutation normal form) mapped to
    front 21's type (23_data/map26_A5_w3.json) and to its component (23_data/gr36_match.json).

    python3 23_staterule3.py CASE        (CASE in A3_w2, A4_w2, A5_w2, A5_w3)
"""
import sys
import os
import json
import itertools
import importlib
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

CASES = {"A3_w2": (2, 4), "A4_w2": (2, 5), "A5_w2": (2, 6), "A5_w3": (3, 6)}


class Heap:
    def __init__(self, k, n):
        self.k, self.n = k, n
        self.boxes = [(r, c) for r in range(1, k + 1) for c in range(1, n - k + 1)]
        self.col = {b: k + b[1] - b[0] for b in self.boxes}

    def le(self, a, b):
        return a[0] <= b[0] and a[1] <= b[1]

    def ext(self, S):
        """a forward linear extension of the subposet S"""
        return sorted(S, key=lambda b: (b[0] + b[1], b[0]))

    def rev(self, S):
        return list(reversed(self.ext(S)))

    def ideal_of_point(self, p):
        """p = sorted tuple of k indices (1-based) -> the order ideal J (Young diagram)"""
        p = sorted(p)
        lam = [p[self.k - r] - (self.k - r + 1) for r in range(1, self.k + 1)]     # row r has lam[r-1] boxes
        J = set((r, c) for r in range(1, self.k + 1) for c in range(1, lam[r - 1] + 1))
        assert self.point_of_ideal(J) == tuple(p), (p, J)
        return J

    def point_of_ideal(self, J):
        w = [1] * self.k + [0] * (self.n - self.k)
        for b in J:
            c = self.col[b]
            w[c - 1] -= 1
            w[c] += 1
        assert all(x in (0, 1) for x in w)
        return tuple(i + 1 for i in range(self.n) if w[i])

    @staticmethod
    def refl(c, v):
        v = list(v)
        v[c - 1], v[c] = v[c], v[c - 1]
        return v

    def directions(self, J, attracting):
        """box -> the other fixed point of its T-curve at p_J"""
        out = {}
        mu = [0] * self.n
        for i in self.point_of_ideal(J):
            mu[i - 1] = 1
        if attracting:
            F = [b for b in self.boxes if b not in J]
            seq = self.ext(F)
        else:
            seq = self.rev(list(J))
        for t, b in enumerate(seq):
            # beta = s_{c_1} ... s_{c_{t-1}} (alpha_{c_t}) as a vector
            a = [0] * self.n
            c = self.col[b]
            a[c - 1], a[c] = 1, -1
            for b2 in reversed(seq[:t]):
                a = self.refl(self.col[b2], a)
            i = a.index(1) + 1
            j = a.index(-1) + 1
            if attracting:          # remove i, add j
                assert mu[i - 1] == 1 and mu[j - 1] == 0
                q = tuple(sorted(set(self.point_of_ideal(J)) - {i} | {j}))
            else:                   # repelling: remove j, add i (beta = eps_i - eps_j, i < j)
                assert mu[j - 1] == 1 and mu[i - 1] == 0, (J, b, a)
                q = tuple(sorted(set(self.point_of_ideal(J)) - {j} | {i}))
            out[b] = q
        return out


def bruhat_le(p, q):
    return all(a <= b for a, b in zip(sorted(p), sorted(q)))


def word(H, boxes):
    return [str(H.col[b]) for b in boxes]


def candidates(H, M, d):
    M = set(M)
    pmin = [p for p in M if all(bruhat_le(p, q) for q in M)][0]
    pmax = [p for p in M if all(bruhat_le(q, p) for q in M)][0]
    WL, WR = "W%d" % H.k, "W%d" % (H.n - H.k)
    Jmin, Jmax = H.ideal_of_point(pmin), H.ideal_of_point(pmax)
    Fmin = [b for b in H.boxes if b not in Jmin]
    Fmax = [b for b in H.boxes if b not in Jmax]
    dmin = H.directions(Jmin, True)
    Smin = [b for b in Fmin if dmin[b] in M]
    dmax = H.directions(Jmax, False)
    Smax = [b for b in Jmax if dmax[b] in M]
    T1 = word(H, H.rev(Jmin)) + [WL] + word(H, H.ext(Smin)) + [WR] + word(H, H.rev([b for b in Fmin if b not in Smin]))
    T2 = word(H, H.rev([b for b in Jmax if b not in Smax])) + [WL] + word(H, H.ext(Smax)) + [WR] + word(H, H.rev(Fmax))
    T4 = word(H, H.rev(Jmin)) + [WL] + word(H, H.ext([b for b in Jmax if b not in Jmin])) + [WR] + word(H, H.rev(Fmax))
    return dict(T1=" ".join(T1), T2=" ".join(T2), T4=" ".join(T4)), dict(smin=len(Smin) == d, smax=len(Smax) == d)


def label_fixed(lab):
    blocks = [list(map(int, b)) for b in lab[2:-1].split("|")]
    return sorted(tuple(sorted((a, b))) for B1, B2 in itertools.combinations(blocks, 2) for a in B1 for b in B2)


def main():
    case = sys.argv[1]
    k, n = CASES[case]
    H = Heap(k, n)
    items = []          # (name, M, d, set of whole states of this type or a test function)
    if case != "A5_w3":
        W = json.load(open(os.path.join(HERE, "23_data", "wholebig_%s.json" % case)))
        wholeset = {}
        for kind in ("ordinary", "divided"):
            for lab, sts in W[kind].items():
                wholeset.setdefault(lab, set()).update(sts)
        allwhole = {s: lab for lab, sts in wholeset.items() for s in sts}
        for lab in wholeset:
            M = label_fixed(lab)
            blocks = lab[2:-1].split("|")
            d = sum(len(b) for b in blocks) + len(blocks) - 4
            items.append((lab, M, d))

        def judge(lab, s):
            if s not in allwhole:
                return "not whole"
            return "ok" if allwhole[s] == lab else "whole, other type"
    else:
        W26 = importlib.import_module("26_whole")
        C = W26.Case("A5_w3")
        G = json.load(open(os.path.join(HERE, "23_data", "gr36_components.json")))["comps"]
        mt = json.load(open(os.path.join(HERE, "23_data", "gr36_match.json")))
        mp = json.load(open(os.path.join(HERE, "23_data", "map26_A5_w3.json")))
        wh = json.load(open(os.path.join(HERE, "26_data", "whole_A5_w3.json")))
        # 26's whole classes are its first 1003 types (same order as terms_A5_w3.json: members agree)
        for U, cl in enumerate(wh["classes"]):
            assert mp["members"][U] == cl["member"]
        nf2U = {}
        for U, cl in enumerate(wh["classes"]):
            for r in cl["reps"]:
                nf2U[W26.lexnf(C, C.parse(r))] = U
        t2c = {int(t): c for t, c in mt["match"].items()}
        U2c = {int(u): t2c[t] for u, t in mp["U_to_tid"].items()}
        c2U = {c: u for u, c in U2c.items()}
        haswhole = {c: (mp["members"][u] is not None) for c, u in c2U.items()}
        for ci, c in enumerate(G):
            M = [tuple(int(x) for x in p) for p in c["fixed"]]
            items.append((ci, M, c["dimK"]))
        cache = {}

        def judge(ci, s):
            st = C.parse(s)
            nf = W26.lexnf(C, st)
            if nf not in cache:
                fl = W26.whole_flags(C, [st])[0]
                cache[nf] = fl[0] == 1
            if not cache[nf]:
                return "not whole"
            U = nf2U.get(nf)
            assert U is not None, "whole state outside 26's classes: %s" % s
            return "ok" if U2c[U] == ci else "whole, other type"
    res = {r: Counter() for r in ("T1", "T2", "T4", "T3", "T5")}
    bysm = Counter()
    for (name, M, d) in items:
        cands, sm = candidates(H, M, d)
        v = {r: judge(name, s) for r, s in cands.items()}
        v["T3"] = v["T1"] if v["T1"] != "not whole" else v["T2"]
        v["T5"] = v["T1"] if v["T1"] != "not whole" else (v["T2"] if v["T2"] != "not whole" else v["T4"])
        for r in res:
            res[r][v[r]] += 1
        bysm[(sm["smin"], sm["smax"], v["T1"] == "ok", v["T2"] == "ok")] += 1
    extra = ""
    if case == "A5_w3":
        extra = " (types with a whole state at all: %d)" % sum(haswhole.values())
    print("%s: %d components%s" % (case, len(items), extra))
    for r in ("T1", "T2", "T4", "T3", "T5"):
        print("  %s: %s" % (r, dict(res[r])))
    print("  (smooth at p_min, smooth at p_max, T1 ok, T2 ok): %s" % sorted(bysm.items()))


if __name__ == "__main__":
    main()
