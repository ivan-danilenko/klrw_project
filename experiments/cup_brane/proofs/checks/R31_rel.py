#!/usr/bin/env python3
"""
R31 -- referee's own recomputation of the quadratic relations R(T,V) of B (31 §§1.1-1.4), from the 2-path products of
R26b_full.py (an implementation independent of 31_prod.py / 26_koszul4.py), exact over Q (Fractions).

Per case:
  (0) stored complex: every component = (rational) x (monomial) x (rep arrow = first stored component of its type pair);
      rep arrow = (c_TU) x (monomial) x (31's canonical arrow)  [31's arrow elements used ONLY for this normalisation];
  (1) every pair (T,V) joined by 2-paths: k, zero paths, b = rank at parameters 1, R(T,V) = exact left kernel;
      Laurent structure: every coefficient of every product on a basis key is ONE monomial, and its exponent is
      m(path) + n(key) (then the matrix at any parameter point is D_1 M(1) D_2: ranks and kernels are those at 1,
      rescaled by monomials) -- checked on ALL pairs, circuits and diagonal included;  zero paths at 1 are zero over the
      Laurent ring;
  (2) shapes Z / P / C / F and the coefficients, in the rep normalisation AND in 31's canonical normalisation;
  (3) diagonal: rank of the 2-cycles, relation spaces D(T), |coefficients| of the RREF basis, circuits of size <= 4;
  (4) faithfulness: span of the d^2 = 0 vectors (sum_y c_xy c_yz)_U  versus R(T,V) at every pair; each vector checked
      to lie in R(T,V); types / arrows occurring in d;
  (5) negative controls: (a) a perturbed product (one path doubled at a (C) pair) changes the shape test result,
      (b) a dropped component makes the faithfulness test fail somewhere or d^2-vectors leave R.
Output: R31_data/rel_CASE.json.gz (relations in the canonical normalisation, shapes), log on stdout.

    sage -python R31_rel.py CASE          (no sage objects are used; plain python3 works too)
"""
import os
import sys
import json
import gzip
import random
from fractions import Fraction
from itertools import combinations
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from R31_lib import Complex, load_products, rank, left_kernel, log  # noqa: E402


def laurent_factorises(vecs):
    """vecs: list of {key: {pexp: c}} (one per path).  True iff every coefficient is a single monomial and
    exponent(path i, key b) = m_i + n_b."""
    edges = []
    for i, v in enumerate(vecs):
        for b, P in v.items():
            if len(P) != 1:
                return False
            (pe, _), = P.items()
            edges.append((i, b, pe))
    if not edges:
        return True
    m, n = {}, {}
    adj = defaultdict(list)
    for (i, b, pe) in edges:
        adj[("p", i)].append((("k", b), pe))
        adj[("k", b)].append((("p", i), pe))
    L = len(edges[0][2])
    val = {}
    for start in adj:
        if start in val:
            continue
        val[start] = tuple([0] * L)          # constraint: val[path] + val[key] = exponent
        stack = [start]
        while stack:
            x = stack.pop()
            for (y, pe) in adj[x]:
                want = tuple(a - c for a, c in zip(pe, val[x]))
                if y in val:
                    if val[y] != want:
                        return False
                else:
                    val[y] = want
                    stack.append(y)
    return True


def main():
    case = sys.argv[1]
    random.seed(31)
    X = Complex(case)
    log("%s: %d types, %d summands, %d components (not rational x monomial x rep arrow: %d), %d arrow pairs in d" % (
        case, len(X.types), len(X.summ), X.ncomp, X.bad, len(X.arrows)))
    can, arrows31 = X.canonical_scalars()
    nonprop = [k for k, v in can.items() if v is None]
    log("rep arrow vs 31's canonical arrow: %d pairs compared, not (rational x monomial) proportional: %d; 31's arrow "
        "list %d, equal to the arrow pairs of d: %s" % (len(can), len(nonprop), len(arrows31),
                                                        set(arrows31) == set(X.arrows)))
    cs = {k: v[0] for k, v in can.items() if v is not None}
    log("   |c_TU| (rep = c x canonical): %s" % Counter(str(abs(c)) for c in cs.values()).most_common(8))
    P1, PL, PN, keyid = load_products(case, laurent=True)
    log("products loaded: %d (keys %d)" % (len(P1), len(keyid)))
    out = defaultdict(list)
    for (T, U) in X.arrows:
        out[T].append(U)
    npaths = sum(len(out[U]) for (T, U) in X.arrows)
    assert len(P1) == npaths, (len(P1), npaths)
    mids = defaultdict(list)
    for (T, U, V) in P1:
        mids[(T, V)].append(U)
    for k in mids:
        mids[k].sort()
    # ----------------------------------------------------------------------------- (1)-(3)
    shape = Counter()
    shapetab = Counter()
    lau_bad = 0
    zero_lau_bad = 0
    coef_can = Counter()      # |ratios| / |circuit coefficient ratios| in canonical normalisation, off-diagonal
    coef_rep = Counter()
    sig_can = Counter()
    outside = []
    rels = {}                 # (T, V) -> list of {U: Fraction} (canonical normalisation)
    dimR = {}
    diag_coef_can = Counter()
    diag_coef_rep = Counter()
    diag_circ = Counter()
    nrel = sumB2 = 0
    for (T, V), Us in sorted(mids.items()):
        vecs = [P1[(T, U, V)] for U in Us]
        if not laurent_factorises([PL[(T, U, V)] for U in Us]):
            lau_bad += 1
        for U, v in zip(Us, vecs):
            if not v and PL[(T, U, V)]:
                zero_lau_bad += 1
        k = len(Us)
        b = rank(vecs)
        ker = left_kernel(vecs)                       # rep normalisation, indices into Us
        assert len(ker) == k - b
        scal = [cs[(T, U)] * cs[(U, V)] for U in Us]  # p_rep = scal * p_can
        kerc = [{Us[i]: a * scal[i] for i, a in r.items()} for r in ker]
        rels[(T, V)] = kerc
        dimR[(T, V)] = k - b
        nrel += k - b
        sumB2 += b
        if T == V:
            for r in kerc:
                for U, a in r.items():
                    diag_coef_can[str(abs(a))] += 1
            for r in ker:
                for i, a in r.items():
                    diag_coef_rep[str(abs(a))] += 1
            # circuits of size <= 4 among the 2-cycles (gauge-relevant coefficient ratios)
            vc = [{kk: c / scal[i] for kk, c in vecs[i].items()} for i in range(k)]
            nzc = [i for i in range(k) if vc[i]]
            if len(nzc) <= 14:
                for m in (2, 3, 4):
                    for S in combinations(nzc, m):
                        if rank([vc[i] for i in S]) == m - 1 and all(rank([vc[i] for i in S if i != j]) == m - 1 for j in S):
                            kv = left_kernel([vc[i] for i in S])[0]
                            c0 = kv[min(kv)]
                            diag_circ[(m, tuple(sorted(str(abs(x / c0)) for x in kv.values())))] += 1
            continue
        z = sum(1 for v in vecs if not v)
        if b == 0:
            sh = "Z"
            ok = (z == k)
        elif b == 1:
            sh = "P"
            ok = (z == 0)
        elif b == k - 1:
            sh = "C"
            ok = (len(ker) == 1 and len(ker[0]) == k)
        elif b == k:
            sh = "F"
            ok = True
        else:
            sh = "other"
            ok = False
        if not ok:
            outside.append((T, V, k, b, z))
            sh = sh + "!"
        shape[sh] += 1
        shapetab[(sh, k)] += 1
        if sh == "P" and k >= 2:
            # all ratios p_U / p_{U0} (exact, at parameters 1)
            U0 = Us[0]
            v0 = vecs[0]
            kk = next(iter(v0))
            for i in range(1, k):
                rr = vecs[i][kk] / v0[kk]                         # rep: p_i = rr p_0
                assert all(vecs[i].get(x, 0) == rr * v0.get(x, 0) for x in set(v0) | set(vecs[i]))
                rc = rr * scal[0] / scal[i]                        # canonical
                coef_rep[str(abs(rr))] += 1
                coef_can[str(abs(rc))] += 1
                sig_can[str(rc)] += 1
        if sh == "C":
            r = kerc[0]
            c0 = r[Us[0]]
            for U in Us[1:]:
                coef_can[str(abs(r[U] / c0))] += 1
            r2 = ker[0]
            for i in range(1, k):
                coef_rep[str(abs(r2[i] / r2[0]))] += 1
    log("pairs: %d off-diagonal, %d diagonal; relations %d, sum dim B_2 %d; Laurent structure (single monomials, "
        "m(path) + n(key)) fails at %d pairs; zero at 1 but not over Laurent: %d" % (
            sum(1 for (a, c) in mids if a != c), sum(1 for (a, c) in mids if a == c), nrel, sumB2, lau_bad, zero_lau_bad))
    log("shapes (off-diagonal): %s; pairs outside the shape rule: %d %s" % (dict(shape), len(outside), outside[:5]))
    log("shape table (shape, k): %s" % sorted(shapetab.items()))
    log("off-diagonal |coefficient ratios|, canonical normalisation: %s" % coef_can.most_common(6))
    log("off-diagonal |coefficient ratios|, rep normalisation (stored component as arrow): %s" % coef_rep.most_common(6))
    log("binomial ratios sigma (canonical): %s" % dict(sig_can))
    log("diagonal relations, |coefficients| of the RREF basis (mids sorted): canonical %s; rep %s" % (
        dict(diag_coef_can), dict(diag_coef_rep)))
    log("diagonal circuits (size <= 4; |ratios| canonical): %s" % sorted(diag_circ.items()))
    # ----------------------------------------------------------------------------- (4) faithfulness
    S = X.summ
    comps = defaultdict(list)
    for (x, y), (c, m) in X.comp.items():
        comps[x].append((y, c))
    used_types = set(s["type"] for s in S.values())
    vis = Counter()
    notinR = 0
    seen = defaultdict(list)
    for x in S:
        T = S[x]["type"]
        acc = defaultdict(lambda: defaultdict(Fraction))
        for (y, c1) in comps[x]:
            U = S[y]["type"]
            for (zz, c2) in comps[y]:
                acc[zz][U] += c1 * c2
        for zz, vec in acc.items():
            vec = {U: a for U, a in vec.items() if a}
            if vec:
                seen[(T, S[zz]["type"])].append(vec)
    # rep-normalised R for the membership test
    for (T, V), Us in mids.items():
        if dimR[(T, V)] == 0:
            vis["no relation"] += 1
            continue
        scal = {U: cs[(T, U)] * cs[(U, V)] for U in Us}
        Rrep = [{U: a / scal[U] for U, a in r.items()} for r in rels[(T, V)]]
        rv = rank(seen.get((T, V), []))
        tag = "T=V" if T == V else "T!=V"
        vis["%s: %s" % (tag, "all of R seen" if rv == dimR[(T, V)] else ("part" if rv else "nothing"))] += 1
        # membership: the d^2-vectors lie in R (rank does not grow)
        if seen.get((T, V)) and rank(Rrep + seen[(T, V)]) != dimR[(T, V)]:
            notinR += 1
    log("faithfulness: %s; d^2-vectors outside R(T,V) at %d pairs; types occurring %d of %d; arrows occurring %d" % (
        dict(vis), notinR, len(used_types), len(X.types), len(X.arrows)))
    # ----------------------------------------------------------------------------- (5) negative controls
    cpairs = [(T, V) for (T, V), Us in mids.items() if T != V and len(Us) >= 3 and dimR[(T, V)] == 1]
    det = 0
    for (T, V) in random.sample(cpairs, min(50, len(cpairs))):
        Us = mids[(T, V)]
        vecs = [dict(P1[(T, U, V)]) for U in Us]
        vecs[1] = {kk: 2 * c for kk, c in vecs[1].items()}
        ker = left_kernel(vecs)
        r = {Us[i]: a for i, a in ker[0].items()}
        scal = [cs[(T, U)] * cs[(U, V)] for U in Us]
        rc = [ker[0][i] * scal[i] for i in range(len(Us))]
        if any(abs(x / rc[0]) != 1 for x in rc):
            det += 1
    log("CONTROL (a): one product doubled at %d random circuit pairs -> a coefficient ratio != +-1 detected at %d" % (
        min(50, len(cpairs)), det))
    # control (b): drop all components of one arrow pair from d
    fpairs = [(T, V) for (T, V), Us in mids.items() if dimR[(T, V)] >= 1 and len(seen.get((T, V), [])) >= 1]
    (T, V) = random.choice(fpairs)
    vec0 = seen[(T, V)][0]
    U = sorted(vec0)[0]
    bad = Counter()
    for x in S:
        if S[x]["type"] != T:
            continue
        acc = defaultdict(lambda: defaultdict(Fraction))
        for (y, c1) in comps[x]:
            Uy = S[y]["type"]
            if Uy == U:
                c1 = 2 * c1              # perturb every component T -> U at this source
            for (zz, c2) in comps[y]:
                acc[zz][Uy] += c1 * c2
        for zz, vec in acc.items():
            V2 = S[zz]["type"]
            vec = {u: a for u, a in vec.items() if a}
            if vec and (T, V2) in rels:
                scal = {u: cs[(T, u)] * cs[(u, V2)] for u in mids[(T, V2)]}
                Rrep = [{u: a / scal[u] for u, a in r.items()} for r in rels[(T, V2)]]
                if rank(Rrep + [vec]) != len(Rrep):
                    bad["vector outside R"] += 1
    log("CONTROL (b): components %d -> %d doubled at every source of type %d: d^2-vectors outside R: %s" % (
        T, U, T, dict(bad)))
    os.makedirs(os.path.join(HERE, "R31_data"), exist_ok=True)
    js = dict(case=case, ntypes=len(X.types), arrows=[list(a) for a in X.arrows],
              canon_scalar={"%d,%d" % k: str(v) for k, v in cs.items()},
              rel={"%d,%d" % k: [[[U, str(a)] for U, a in sorted(r.items())] for r in v] for k, v in rels.items()},
              mids={"%d,%d" % k: v for k, v in mids.items()},
              shapes=dict(shape), shapetab=[[list(k), v] for k, v in sorted(shapetab.items())], outside=outside,
              nrel=nrel, sumB2=sumB2, lau_bad=lau_bad, faith=dict(vis), notinR=notinR)
    with gzip.open(os.path.join(HERE, "R31_data", "rel_%s.json.gz" % case), "wt") as f:
        json.dump(js, f)
    log("written R31_data/rel_%s.json.gz" % case)


if __name__ == "__main__":
    main()
