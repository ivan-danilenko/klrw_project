"""
32 -- Stage 1: the 2-cycles alpha_{TU} alpha_{UT} at every WHOLE type T as explicit elements of g_T A g_T, read from the stored
products of all 2-paths (part files of 26_koszul4.py / 31_prod.py, loaded with 31_rel.load_parts; no klrw product here).

For a whole type T with state s = s_T (runs R_1, R_2, ... of black letters; reds are singletons that never move):
  * the double cosets S_s \\ {self-bijections of s} / S_s are the per-colour matrices m (m[R][R'] = number of strands of run R
    sent into run R'); delta(D) = deg psi_d - 2 N_s + 2 N_d (26 Lemma 26.2, d the run-minimal representative); for whole s
    every non-identity D has delta > 0, and dim (g_T A g_T)_2 = #runs + #{D : delta(D) = 2} (26 Lemma 26.2 + 26.4).  This is
    checked against the rank of the 2-cycles (= [q^2]C'_TT by degree-2 generation, 31).
  * every 2-cycle is split by the double coset of the permutation of each klrw key (braid word read from the left state s);
    the identity coset part is a polynomial times the braid words of g_T.
Output: 32_data/cycles_CASE.json: per whole type: state, runs, the delta <= 2 double cosets (with the moving strands), and per
neighbour U: the key-cosets of the 2-cycle, its identity-coset part as a polynomial (parameters kept), the Laurent data.

    sage -python 32_cycles.py CASE
"""
import os
import sys
import json
import time
import importlib
import itertools
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sage.all import QQ, PolynomialRing, matrix  # noqa: E402

R31 = importlib.import_module("31_rel")
W = importlib.import_module("26_whole")
T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


def perm_of_word(L, word):
    """target position (0-based) of the strand at source position p, for a braid word (1-based letters, first letter
    first) read from the left state"""
    P = list(range(L))
    for i in word:
        P[i - 1], P[i] = P[i], P[i - 1]
    tgt = [None] * L
    for q, p in enumerate(P):
        tgt[p] = q
    return tgt


def run_index(s):
    """run id of every position (reds: None) and the list of runs (colour, first position, length)"""
    rid = [None] * len(s)
    runs = []
    i = 0
    while i < len(s):
        if s[i] < 0:
            i += 1
            continue
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        for p in range(i, j + 1):
            rid[p] = len(runs)
        runs.append((s[i], i, j - i + 1))
        i = j + 1
    return rid, runs


def coset_of(s, rid, tgt):
    """the double coset of a self-bijection: the multiset of (source run, target run) with counts, off-diagonal part only
    (the identity coset is the empty tuple)"""
    cnt = Counter()
    for p, q in enumerate(tgt):
        if rid[p] is not None:
            cnt[(rid[p], rid[q])] += 1
    return tuple(sorted((k, v) for k, v in cnt.items() if k[0] != k[1]))


def compositions_matrix(sizes):
    """all non-negative integer square matrices with row sums = col sums = sizes"""
    r = len(sizes)
    out = []

    def rec(i, colrem, rows):
        if i == r:
            if all(c == 0 for c in colrem):
                out.append(tuple(rows))
            return
        # row i: distribute sizes[i] over columns with capacity colrem
        def rowrec(j, rem, row):
            if j == r:
                if rem == 0:
                    rec(i + 1, [c - x for c, x in zip(colrem, row)], rows + [tuple(row)])
                return
            for x in range(min(rem, colrem[j]) + 1):
                rowrec(j + 1, rem - x, row + [x])
        rowrec(0, sizes[i], [])
    rec(0, list(sizes), [])
    return out


def double_cosets(C, s, maxdelta=2):
    """all double cosets D of self-bijections of s with delta(D) <= maxdelta: list of (delta, coset key, run-minimal d)"""
    rid, runs = run_index(s)
    bycol = defaultdict(list)
    for k, (c, p0, ln) in enumerate(runs):
        bycol[c].append(k)
    cols = sorted(bycol)
    Ns = sum(ln * (ln - 1) // 2 for (_, _, ln) in runs)
    choices = [compositions_matrix([runs[k][2] for k in bycol[c]]) for c in cols]
    out = []
    for combo in itertools.product(*choices):
        tgt = [None] * len(s)
        for p, x in enumerate(s):
            if x < 0:
                tgt[p] = p
        Nd = 0
        for c, m in zip(cols, combo):
            rk = bycol[c]
            r = len(rk)
            for i in range(r):
                src_strands = list(range(runs[rk[i]][1], runs[rk[i]][1] + runs[rk[i]][2]))
                k = 0
                for j in range(r):
                    off = sum(m[i2][j] for i2 in range(i))
                    for t in range(m[i][j]):
                        tgt[src_strands[k]] = runs[rk[j]][1] + off + t
                        k += 1
                    Nd += m[i][j] * (m[i][j] - 1) // 2
        dg = W.deg_of(C, s, tgt)
        delta = dg - 2 * Ns + 2 * Nd
        if delta <= maxdelta:
            out.append((delta, coset_of(s, rid, tgt), tgt))
    return out


def main():
    case = sys.argv[1]
    C = W.Case(case)
    terms = json.load(open(os.path.join(HERE, "26_data", "terms_%s.json" % case)))
    types = terms["types"]
    nT = len(types)
    nW = sum(1 for t in types if t["member"])
    P0, prods = R31.load_parts(case)
    states = P0["states"]
    PN = P0["PN"]
    arrows = sorted(tuple(x) for x in P0["arrows"])
    L = importlib.import_module("23_laur")
    L.init([C.t, C.n], states[terms["cover_type"]].replace("V", ""))
    DN = list(L.DN)
    Pr = PolynomialRing(QQ, DN + PN)
    X = Pr.gens()
    log("%s: %d types (%d whole), %d arrows, %d products; dots %s" % (case, nT, nW, len(arrows), len(prods), DN))
    nbrs = defaultdict(list)
    for (a, b) in arrows:
        nbrs[a].append(b)
    out = []
    stat = Counter()
    for T in range(nW):
        s = C.parse(states[T].replace("V", ""))
        rid, runs = run_index(s)
        dcs = double_cosets(C, s, 2)
        assert sum(1 for d in dcs if d[0] <= 0) == 1, (T, s)     # whole: only the identity has delta <= 0
        d2 = [d for d in dcs if d[0] == 2]
        assert all(d[0] % 2 == 0 for d in dcs)
        gkeys = set(tuple(t["word"]) for t in P0["g_json"][T])
        rec = dict(T=T, state=states[T], runs=[list(r) for r in runs],
                   delta2=[dict(coset=[[list(k), v] for k, v in key], target=tgt) for (_, key, tgt) in d2], cycles=[])
        vecs = []
        seen = set()
        for U in nbrs[T]:
            z = prods[(T, U, T)]
            parts = defaultdict(lambda: Pr(0))
            v1 = defaultdict(lambda: QQ(0))
            for ((w, de), pe, cc) in z:
                tgt = perm_of_word(len(s), w)
                key = coset_of(s, rid, tgt)
                m = Pr(QQ(cc))
                for i, e in enumerate(de):
                    m *= X[i] ** e
                for i, e in enumerate(pe):
                    m *= X[len(DN) + i] ** e
                parts[(key, tuple(w))] += m
                v1[(tuple(w), tuple(de))] += QQ(cc)
            parts = {k: v for k, v in parts.items() if v}
            vecs.append({k: c for k, c in v1.items() if c})
            cos = sorted(set(k for (k, w) in parts))
            seen |= set(cos)
            stat["2-cycle cosets: %s" % ("zero" if not parts else ("identity only" if cos == [()] else
                                         ("identity + %d other" % (len(cos) - 1) if () in cos else "%d other, no identity" % len(cos))))] += 1
            rec["cycles"].append(dict(U=U, stateU=states[U], cosets=[[[list(k), v] for k, v in key] for key in cos],
                                      parts=[[[[list(k), v] for k, v in key], list(w), str(p)] for (key, w), p in sorted(parts.items())]))
        rk = R31.rank_of(vecs)
        exp = len(runs) + len(d2)
        rec["rank"] = rk
        rec["expected"] = exp
        stat["rank = #runs + #delta2" if rk == exp else "rank != #runs + #delta2"] += 1
        stat["#delta2 = %d" % len(d2)] += 1
        # cosets seen in the 2-cycles against the delta-2 cosets
        seen -= {()}
        d2keys = set(key for (_, key, _) in d2)
        stat["seen cosets subset of delta2" if seen <= d2keys else "seen cosets outside delta2"] += 1
        stat["all delta2 cosets seen" if d2keys <= seen else "some delta2 coset not seen"] += 1
        out.append(rec)
    log("whole types %d: %s" % (nW, sorted(stat.items())))
    os.makedirs(os.path.join(HERE, "32_data"), exist_ok=True)
    json.dump(dict(case=case, DN=DN, PN=PN, types=out), open(os.path.join(HERE, "32_data", "cycles_%s.json" % case), "w"))
    log("written 32_data/cycles_%s.json" % case)


if __name__ == "__main__":
    main()
