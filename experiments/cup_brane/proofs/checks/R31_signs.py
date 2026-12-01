#!/usr/bin/env python3
"""
R31 -- referee's recomputation of 31 §3.2 (sign normalisations of the off-diagonal relations by arrow signs) from
R31_data/rel_CASE.json.gz (R26b's products; canonical normalisation), with EXPLICIT WITNESSES for the failures.

Faces: a "face" is a pair of 2-paths p_a = (T,Ua,V), p_b = (T,Ub,V) of one off-diagonal block, with a wanted relation
between their coefficients after arrow flips eps (GF(2)):
  SQ-  : (P) blocks with k = 2: p_b = -p_a              rhs = [sigma != -1]
  SQ+  : (P) blocks with k = 2: p_b = +p_a              rhs = [sigma != +1]
  CIR+ : (C) blocks: all coefficients equal              faces (U_0, U_i), rhs = [c_i != c_0]
  KOS  : SQ- and CIR+
Equation of a face: eps(T,Ua) + eps(Ua,V) + eps(T,Ub) + eps(Ub,V) = rhs.  The system is solvable iff no set of faces
covers every arrow an even number of times with an odd sum of rhs (a WITNESS).  Rescaling arrows by arbitrary non-zero
scalars changes a sign exactly as the flip of the signs of the scalars, so "solvable" is equivalent to "achievable by
some rescaling of the arrows" -- a statement independent of the normalisation.

Witness search: (1) cubes  T -> U_i -> V_ij -> W  (i < j in {1,2,3}) all six of whose faces are faces of the system: the
six equations add up to 0 on the arrows, so a cube with odd rhs sum is a witness of 6 faces; (2) otherwise a minimal
inconsistent subsystem by greedy deletion from an inconsistent combination found by elimination with history.

    python3 R31_signs.py CASE [--whole-only NWHOLE]
"""
import os
import sys
import json
import gzip
from fractions import Fraction
from itertools import combinations
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from R31_lib import log  # noqa: E402


def load(case):
    with gzip.open(os.path.join(HERE, "R31_data", "rel_%s.json.gz" % case), "rt") as f:
        d = json.load(f)
    arrows = [tuple(a) for a in d["arrows"]]
    mids = {tuple(int(x) for x in k.split(",")): v for k, v in d["mids"].items()}
    rel = {tuple(int(x) for x in k.split(",")): [{int(U): Fraction(a) for U, a in r} for r in v]
           for k, v in d["rel"].items()}
    return d, arrows, mids, rel


def blocks(mids, rel):
    """squares {(T,V): (Ua, Ub, sigma)} (p_Ub = sigma p_Ua), circuits {(T,V): {U: c}}"""
    sq, circ, par = {}, {}, {}
    for (T, V), Us in mids.items():
        if T == V:
            continue
        k = len(Us)
        R = rel[(T, V)]
        b = k - len(R)
        if b == 1 and k >= 2:
            # coefficients: p_U = coef_U * p_last (up to a common factor)
            coef = {}
            for r in R:
                piv = min(r)
                other = [U for U in r if U != piv][0]
                coef[piv] = -r[other] / r[piv]
            coef[Us[-1]] = Fraction(1)
            if k == 2:
                sq[(T, V)] = (Us[0], Us[1], coef[Us[1]] / coef[Us[0]])
            else:
                par[(T, V)] = coef
        elif b == k - 1 and k >= 3:
            circ[(T, V)] = R[0]
    return sq, circ, par


def main():
    a = sys.argv[1:]
    case = a[0]
    d, arrows, mids, rel = load(case)
    aidx = {x: i for i, x in enumerate(arrows)}
    na = len(arrows)
    sq, circ, par = blocks(mids, rel)
    log("%s: %d arrows; squares (P, k=2) %d (sigma = +1: %d); circuits %d; proportional blocks k >= 3: %d" % (
        case, na, len(sq), sum(1 for v in sq.values() if v[2] == 1), len(circ), len(par)))
    assert all(abs(s) == 1 for (_, _, s) in sq.values())
    assert all(abs(c / list(r.values())[0]) == 1 for r in circ.values() for c in r.values())

    def faces(kind):
        F = []        # (T, V, Ua, Ub, rhs)
        if kind in ("SQ-", "SQ+", "KOS"):
            want = 1 if kind == "SQ+" else -1
            for (T, V), (Ua, Ub, s) in sq.items():
                F.append((T, V, Ua, Ub, 0 if s == want else 1))
        if kind in ("CIR+", "KOS"):
            for (T, V), r in circ.items():
                Us = sorted(r)
                for U in Us[1:]:
                    F.append((T, V, Us[0], U, 0 if r[U] == r[Us[0]] else 1))
        return F

    def frow(f):
        T, V, Ua, Ub, rhs = f
        row = 0
        for e in ((T, Ua), (Ua, V), (T, Ub), (Ub, V)):
            row ^= 1 << aidx[e]
        return row, rhs

    def solvable(F):
        piv = {}
        bad = 0
        for f in F:
            row, rhs = frow(f)
            row |= rhs << na
            while True:
                m = row & ((1 << na) - 1)
                if not m:
                    if row:
                        bad += 1
                    break
                h = m.bit_length() - 1
                if h in piv:
                    row ^= piv[h]
                else:
                    piv[h] = row
                    break
        return bad == 0, len(piv), bad

    def inconsistent_subset(F):
        """an inconsistent combination (indices into F) via elimination with history, then greedy minimisation"""
        piv = {}
        found = None
        for i, f in enumerate(F):
            row, rhs = frow(f)
            hist = 1 << i
            while True:
                m = row
                if not m:
                    if rhs:
                        found = hist
                    break
                h = m.bit_length() - 1
                if h in piv:
                    prow, prhs, phist = piv[h]
                    row ^= prow
                    rhs ^= prhs
                    hist ^= phist
                else:
                    piv[h] = (row, rhs, hist)
                    break
            if found is not None:
                break
        if found is None:
            return None
        S = [i for i in range(len(F)) if (found >> i) & 1]
        # greedy deletion keeping inconsistency
        changed = True
        while changed:
            changed = False
            for i in list(S):
                T = [j for j in S if j != i]
                ok, _, bad = solvable([F[j] for j in T])
                if not ok:
                    S = T
                    changed = True
        return S

    out = defaultdict(list)
    for (T, U) in arrows:
        out[T].append(U)
    outs = {T: set(v) for T, v in out.items()}
    res = {}
    kinds = [a[a.index("--only") + 1]] if "--only" in a else ["SQ-", "SQ+", "CIR+", "KOS"]
    for kind in kinds:
        F = faces(kind)
        ok, rk, bad = solvable(F)
        line = "%-5s faces %6d: solvable %s (rank %d, inconsistent rows %d)" % (kind, len(F), ok, rk, bad)
        info = dict(solvable=ok, faces=len(F), rank=rk)
        if not ok:
            # (1) cubes
            fmap = defaultdict(dict)     # (T,V) -> {frozenset(Ua,Ub): rhs}
            for (T, V, Ua, Ub, rhs) in F:
                fmap[(T, V)][frozenset((Ua, Ub))] = rhs
            # faces given only relative to U_0 for circuits: complete them (U_i, U_j) = (U_0,U_i)+(U_0,U_j) (same rhs sum)
            for (T, V), fm in list(fmap.items()):
                Us = sorted(set(u for k in fm for u in k))
                for x, y in combinations(Us, 2):
                    if frozenset((x, y)) not in fm and Us[0] not in (x, y):
                        fm[frozenset((x, y))] = fm[frozenset((Us[0], x))] ^ fm[frozenset((Us[0], y))]
            ncube = nbad = 0
            witness = None
            for T in sorted(out):
                for U1, U2, U3 in combinations(sorted(out[T]), 3):
                    Vs = {}
                    okc = True
                    for (x, y) in ((U1, U2), (U1, U3), (U2, U3)):
                        cands = [V for V in outs[x] & outs[y] if frozenset((x, y)) in fmap.get((T, V), {})]
                        Vs[(x, y)] = cands
                        if not cands:
                            okc = False
                    if not okc:
                        continue
                    for V12 in Vs[(U1, U2)]:
                        for V13 in Vs[(U1, U3)]:
                            for V23 in Vs[(U2, U3)]:
                                if len({V12, V13, V23}) < 3:
                                    continue
                                for W in outs[V12] & outs[V13] & outs[V23]:
                                    fs = [(T, V12, U1, U2), (T, V13, U1, U3), (T, V23, U2, U3),
                                          (U1, W, V12, V13), (U2, W, V12, V23), (U3, W, V13, V23)]
                                    rr = []
                                    for (x, y, p, q) in fs:
                                        r_ = fmap.get((x, y), {}).get(frozenset((p, q)))
                                        if r_ is None:
                                            break
                                        rr.append(r_)
                                    if len(rr) < 6:
                                        continue
                                    ncube += 1
                                    if sum(rr) % 2:
                                        nbad += 1
                                        if witness is None:
                                            witness = dict(T=T, U=[U1, U2, U3], V=[V12, V13, V23], W=W, faces=fs,
                                                           rhs=rr)
            line += "; cubes with all six faces in the system %d, of them witnesses (odd) %d" % (ncube, nbad)
            info.update(cubes=ncube, odd_cubes=nbad, cube_witness=witness)
            if witness is None:
                # local search: faces with all four corners in the ball of radius r around a seed type; the smallest
                # inconsistent local system over the seeds tried, minimised by greedy deletion
                und = defaultdict(set)
                for (x, y) in arrows:
                    und[x].add(y)
                    und[y].add(x)
                byT = defaultdict(list)
                for f in F:
                    byT[f[0]].append(f)
                seeds = sorted(set(f[0] for f in F if f[4]))
                import random as _r
                _r.Random(1).shuffle(seeds)
                best = None
                for s0 in seeds[:int(a[a.index("--seeds") + 1]) if "--seeds" in a else 60]:
                    ball = {s0}
                    front = {s0}
                    for rad in range(1, 5):
                        front = set(y for x in front for y in und[x]) - ball
                        ball |= front
                        Fl = [f for x in ball for f in byT[x] if f[1] in ball and f[2] in ball and f[3] in ball]
                        if best is not None and len(Fl) > 4000:
                            break
                        okl, _, _ = solvable(Fl)
                        if not okl:
                            S = inconsistent_subset(Fl)
                            if best is None or len(S) < len(best):
                                best = [Fl[i] for i in S]
                            break
                if best is None:
                    S = inconsistent_subset(F)
                    best = [F[i] for i in S]
                # verify the witness directly: arrows covered an even number of times, odd rhs sum
                cov = Counter()
                for (T, V, Ua, Ub, rhs) in best:
                    for e in ((T, Ua), (Ua, V), (T, Ub), (Ub, V)):
                        cov[e] += 1
                assert all(v % 2 == 0 for v in cov.values()) and sum(f[4] for f in best) % 2 == 1
                line += "; smallest local witness found: %d faces (verified: every arrow covered an even number of " \
                        "times, odd number of wrong signs)" % len(best)
                info.update(min_witness=best)
        log(line)
        res[kind] = info
    # details of the first witness: the actual coefficients
    for kind, info in res.items():
        w = info.get("cube_witness")
        if w:
            log("%s cube witness: T=%d, U=%s, V=%s, W=%d" % (kind, w["T"], w["U"], w["V"], w["W"]))
            for (x, y, p, q), r_ in zip(w["faces"], w["rhs"]):
                if (x, y) in sq:
                    Ua, Ub, s = sq[(x, y)]
                    desc = "square: p(%d,%d,%d) = %s p(%d,%d,%d)" % (x, Ub, y, s, x, Ua, y)
                elif (x, y) in circ:
                    desc = "circuit %s" % {U: str(c) for U, c in sorted(circ[(x, y)].items())}
                else:
                    desc = "?"
                log("     face (%d -> {%d,%d} -> %d): rhs %d; %s" % (x, p, q, y, r_, desc))
        elif info.get("min_witness"):
            log("%s minimal witness (%d faces):" % (kind, len(info["min_witness"])))
            for (T, V, Ua, Ub, rhs) in info["min_witness"]:
                desc = ("square sigma %s" % sq[(T, V)][2]) if (T, V) in sq else (
                    "circuit %s" % {U: str(c) for U, c in sorted(circ[(T, V)].items())})
                log("     face (%d -> {%d,%d} -> %d): rhs %d; %s" % (T, Ua, Ub, V, rhs, desc))
    tag = ("_" + a[a.index("--only") + 1].replace("-", "m").replace("+", "p")) if "--only" in a else ""
    json.dump(res, open(os.path.join(HERE, "R31_data", "signs_%s%s.json" % (case, tag)), "w"), default=str)


if __name__ == "__main__":
    main()
