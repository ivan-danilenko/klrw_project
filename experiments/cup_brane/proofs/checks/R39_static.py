"""
R39 (referee of 39) -- static checks of the complex 39_data/kosz_A6_w3.json.gz against 26 Lemma 26.15, own code
(imports nothing from 39_*; reads only data files).

  (S) structure: levels, types, one component per (source, target), non-zero coefficients, (T0, T1) in the arrow list
      of the Cartan file (an independent arrow list is produced by R39_terms.py and compared there), cover row;
  (3) injectivity: for every (T, h >= 1) the matrix of the generator map iota_h (rows: summands (T, h, r); columns:
      summands at level h - 1; entries c -- B_1(T, U) is spanned by the one element Z_TU) has full row rank.
      Rank mod the prime p = 2^61 - 1 equal to the number of rows PROVES full row rank over Q (the entries are rationals
      with denominators prime to p; a non-zero maximal minor mod p is a non-zero rational minor);
  (d2) the linear-algebra half of d^2 = 0: for every source x (level >= 2) and target z (level - 2), the vector
      v(U) = sum_{y of type U} c_xy c_yz over the middle types lies in the row space of R(T0, T2) (rel_A6_w3), EXACTLY:
      v is in the row space iff v . u = 0 for every u in a basis of the right null space of R (computed over Q with
      Fractions); with all quantities scaled to integers the test is an integer matrix identity
          sum_U u_j(U) * (C1 restricted to y of type U) @ C2 = 0   on the columns z of type T2,
      evaluated in Python integers through scipy sparse int64 products (an a-priori bound on every entry is checked
      to be < 2^62 before use, so there is no overflow).
  Negative controls: --ctl-double (one component doubled, chosen with my seed) and --ctl-rel (one relation coefficient
  changed in a block chosen with my seed among blocks with non-zero d^2 vectors) -- each must produce failures.

    python3 R39_static.py [--types a:b] [--ctl-double SEED] [--ctl-rel SEED] [--no-inj]
"""
import os
import sys
import json
import gzip
import time
import random
from fractions import Fraction
from math import lcm
from collections import defaultdict, Counter

import numpy as np
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
D39 = os.path.join(HERE, "39_data")
T0 = time.time()
PR = (1 << 61) - 1


def log(*a):
    import resource
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30
    print("[%7.1fs]" % (time.time() - T0), *a, "{%.2f GB}" % r, flush=True)


def jload(p):
    op = gzip.open if p.endswith(".gz") else open
    with op(p, "rt") as f:
        return json.load(f)


def rank_modp(rows, ncols):
    """rank mod PR of a list of dict rows {col: int}"""
    M = [dict(r) for r in rows if r]
    rank = 0
    piv_rows = []
    for r in M:
        r = {c: v % PR for c, v in r.items() if v % PR}
        for (pc, prow) in piv_rows:
            if pc in r:
                f = r[pc]
                for c, v in prow.items():
                    r[c] = (r.get(c, 0) - f * v) % PR
                r = {c: v for c, v in r.items() if v}
        if r:
            pc = min(r)
            iv = pow(r[pc], PR - 2, PR)
            r = {c: v * iv % PR for c, v in r.items()}
            piv_rows.append((pc, r))
            rank += 1
    return rank


def nullspace_frac(rows, k):
    """basis of {u in Q^k : r . u = 0 for every row r} (rows: lists of Fractions of length k)"""
    M = [list(r) for r in rows]
    piv = []
    rr = 0
    for c in range(k):
        p = next((i for i in range(rr, len(M)) if M[i][c] != 0), None)
        if p is None:
            continue
        M[rr], M[p] = M[p], M[rr]
        iv = 1 / M[rr][c]
        M[rr] = [x * iv for x in M[rr]]
        for i in range(len(M)):
            if i != rr and M[i][c] != 0:
                f = M[i][c]
                M[i] = [x - f * y for x, y in zip(M[i], M[rr])]
        piv.append(c)
        rr += 1
    free = [c for c in range(k) if c not in piv]
    basis = []
    for fcol in free:
        u = [Fraction(0)] * k
        u[fcol] = Fraction(1)
        for i, pc in enumerate(piv):
            u[pc] = -M[i][fcol]
        den = lcm(*[x.denominator for x in u])
        basis.append([int(x * den) for x in u])
    return basis, len(piv)


def main():
    a = sys.argv[1:]
    lo, hi = (int(x) for x in a[a.index("--types") + 1].split(":")) if "--types" in a else (0, 10 ** 9)
    ctl_double = int(a[a.index("--ctl-double") + 1]) if "--ctl-double" in a else None
    ctl_rel = int(a[a.index("--ctl-rel") + 1]) if "--ctl-rel" in a else None
    do_inj = "--no-inj" not in a
    pred = os.path.join(HERE, "R39_data", "pred_R39.txt")
    import hashlib
    log("prediction file %s SHA-256 %s" % (pred, hashlib.sha256(open(pred, "rb").read()).hexdigest()))
    kz = jload(os.path.join(D39, "kosz_A6_w3.json.gz"))
    summ = [tuple(s) for s in kz["summands"]]
    comps = kz["components"]
    cover = kz["cover"]
    cart = jload(os.path.join(D39, "cartan_A6_w3.json.gz"))
    arrows = set(tuple(x) for x in cart["arrows"])
    log("complex: %d summands, %d components, cover %d; Cartan file: %d arrows" % (len(summ), len(comps), cover,
                                                                                 len(arrows)))
    st = Counter()
    # ------------------------------------------------------------------ (S) structure
    lvl0 = [i for i, s in enumerate(summ) if s[1] == 0]
    st["(S) level 0 = the cover alone: %s" % (len(lvl0) == 1 and summ[lvl0[0]][0] == cover)] += 1
    st["(S) summand labels (T, h, r) distinct: %s" % (len(set(summ)) == len(summ))] += 1
    byTh = defaultdict(list)
    for i, (T, h, r) in enumerate(summ):
        byTh[(T, h)].append(i)
    st["(S) r runs over 0..m-1 at every (T, h): %s" % all(
        sorted(summ[i][2] for i in v) == list(range(len(v))) for v in byTh.values())] += 1
    den = 1
    seen = set()
    outc = defaultdict(list)
    for (s, t, c, Ta, Tb) in comps:
        cf = Fraction(c)
        ok = (summ[s][0] == Ta and summ[t][0] == Tb and summ[t][1] == summ[s][1] - 1 and cf != 0 and
              (Ta, Tb) in arrows and (s, t) not in seen)
        st["(S) component well formed (types, level h -> h-1, c != 0, arrow, unique): %s" % ok] += 1
        seen.add((s, t))
        den = lcm(den, cf.denominator)
        outc[s].append((t, cf))
    del seen
    st["(S) summands of level >= 1 without a component: %d" % sum(1 for i, s in enumerate(summ)
                                                                   if s[1] >= 1 and not outc[i])] += 1
    st["(S) arrows used: %d" % len(set((Ta, Tb) for (_, _, _, Ta, Tb) in comps))] += 1
    cov_row = [len(byTh.get((cover, h), [])) for h in range(25)]
    log("cover row %s; lcm of the denominators of the coefficients %d" % (cov_row[::2], den))
    byh = Counter(s[1] for s in summ)
    log("summands by level: %s" % [byh[h] for h in range(max(byh) + 1)])
    # ------------------------------------------------------------------ (3) injectivity
    if do_inj:
        nb = 0
        bad = []
        for (T, h), xs in sorted(byTh.items()):
            if h < 1 or not (lo <= T < hi):
                continue
            rows = []
            for x in xs:
                rows.append({t: (c.numerator * pow(c.denominator, PR - 2, PR)) % PR for t, c in outc[x]})
            rk = rank_modp(rows, None)
            nb += 1
            if rk != len(xs):
                bad.append((T, h, rk, len(xs)))
        st["(3) blocks (T, h >= 1) checked: %d" % nb] += 1
        st["(3) blocks with iota_h of full row rank (rank mod 2^61-1 = #rows; proves full rank over Q): %d" % (
            nb - len(bad))] += 1
        if bad:
            log("(3) NOT full rank mod p (inconclusive there, first 10): %s" % bad[:10])
        log("(3) done: %d blocks, %d not of full rank mod p" % (nb, len(bad)))
    # ------------------------------------------------------------------ (d2) membership, exact
    relf = jload(os.path.join(D39, "rel_A6_w3.json.gz"))
    n = len(summ)
    rr, cc, vv = [], [], []
    for s, lst in outc.items():
        for t, c in lst:
            rr.append(s)
            cc.append(t)
            vv.append(int(c * den))
    if ctl_double is not None:
        rnd = random.Random(ctl_double)
        cand = [i for i, (s, t, c, Ta, Tb) in enumerate(comps) if lo <= Ta < hi and summ[s][1] >= 2]
        i0 = rnd.choice(cand)
        # the index i0 of comps corresponds to the same position in rr/cc/vv only if outc preserved order: rebuild
        s0, t0 = comps[i0][0], comps[i0][1]
        for j in range(len(rr)):
            if rr[j] == s0 and cc[j] == t0:
                vv[j] *= 2
        log("CONTROL: component %d -> %d (types %d -> %d) doubled" % (s0, t0, comps[i0][3], comps[i0][4]))
    Dm = sp.csr_matrix((np.array(vv, dtype=np.int64), (np.array(rr), np.array(cc))), shape=(n, n))
    del rr, cc, vv
    maxc = int(abs(Dm).max())
    typ = np.array([s[0] for s in summ])
    lev = np.array([s[1] for s in summ])
    sum_by_type = defaultdict(list)
    for i, (T, h, r) in enumerate(summ):
        sum_by_type[T].append(i)
    ctl_block = None
    ctl_done = False
    rnd2 = random.Random(ctl_rel if ctl_rel is not None else 0)
    ncomp = nzero = nmem = nfail = 0
    nblocks_used = 0
    maxbound = 0
    t1 = time.time()
    types = sorted(T for T in sum_by_type if lo <= T < hi)
    if ctl_rel is not None:
        types = rnd2.sample(types, 40)
    for it, T in enumerate(types):
        xs = [x for x in sum_by_type[T] if lev[x] >= 2]
        if not xs:
            continue
        D1 = Dm[xs, :]                               # rows x, columns y
        ys = np.unique(D1.indices)
        if len(ys) == 0:
            continue
        D1y = D1[:, ys]                              # x by y
        D2 = Dm[ys, :]                               # y by z
        ytyp = typ[ys]
        mids_all = sorted(set(ytyp.tolist()))
        PU = {}
        for U in mids_all:
            mask = (ytyp == U).astype(np.int64)
            PU[U] = (D1y @ sp.diags(mask, dtype=np.int64) @ D2).tocsr()
            assert PU[U].dtype == np.int64
            PU[U].eliminate_zeros()
        # pattern of (x, z) reachable by a 2-path (before cancellation) and the non-zero vectors
        B1 = (D1y != 0).astype(np.int64)
        B2 = (D2 != 0).astype(np.int64)
        patt = (B1 @ B2).tocsr()
        nz = None
        for U in mids_all:
            Pb = (PU[U] != 0).astype(np.int64)
            nz = Pb if nz is None else (nz + Pb)
        nz = nz.tocsr()
        ncomp += patt.nnz
        nzero += patt.nnz - (nz != 0).nnz
        # target types present
        zcols = np.unique(nz.indices) if nz.nnz else np.array([], dtype=np.int64)
        ztyp = typ[zcols]
        for T2 in sorted(set(ztyp.tolist())):
            key = "%d,%d" % (T, T2)
            Us = relf["mids"][key]
            rows = relf["rel"][key]
            pos = {U: i for i, U in enumerate(Us)}
            R = []
            for row in rows:
                r = [Fraction(0)] * len(Us)
                for U, c in row:
                    r[pos[U]] = Fraction(c)
                R.append(r)
            if ctl_rel is not None and not ctl_done and len(R) >= 1 and len(Us) >= 2:
                # change one coefficient of the first relation (add 1 to the coefficient of its first non-zero entry)
                j0 = next(j for j in range(len(Us)) if R[0][j] != 0)
                R[0][j0] += 1
                ctl_done = True
                ctl_block = key
                log("CONTROL: block %s, relation 0, coefficient at middle %d changed %s -> %s" % (
                    key, Us[j0], R[0][j0] - 1, R[0][j0]))
            # middle types of this block that actually occur
            extra = [U for U in mids_all if U not in pos and PU[U][:, zcols[ztyp == T2]].nnz]
            if extra:
                st["(d2) BLOCK %s: a 2-path through a non-middle type (should not happen)" % key] += 1
            basis, rk = nullspace_frac(R, len(Us))
            nblocks_used += 1
            cols_T2 = zcols[ztyp == T2]
            sub = {U: PU[U][:, cols_T2] for U in Us if U in PU}
            # the non-zero (x, z) of this target type
            nzT = nz[:, cols_T2]
            nzT.eliminate_zeros()
            nvec = nzT.nnz
            fails = np.zeros(nzT.shape, dtype=bool) if basis else None
            failset = set()
            for u in basis:
                bound = sum(abs(u[pos[U]]) * (int(abs(sub[U]).max()) if sub[U].nnz else 0) for U in sub)
                maxbound = max(maxbound, bound)
                assert bound < 2 ** 62
                S = None
                for U, M in sub.items():
                    w = u[pos[U]]
                    if w and M.nnz:
                        S = M * w if S is None else S + M * w
                if S is not None:
                    S = S.tocsr()
                    S.eliminate_zeros()
                    if S.nnz:
                        coo = S.tocoo()
                        failset.update(zip(coo.row.tolist(), coo.col.tolist()))
            nmem += nvec - len(failset)
            nfail += len(failset)
            if failset and st["printed failures"] < 10:
                st["printed failures"] += 1
                log("   d2 membership FAILS at block %s: %d (x, z) pairs" % (key, len(failset)))
        if (it + 1) % 500 == 0:
            log("  %d / %d first types; components %d (zero vectors %d), in R %d, NOT in R %d [%.0fs]" % (
                it + 1, len(types), ncomp, nzero, nmem, nfail, time.time() - t1))
    st["(d2) (source, target) components reachable by a 2-path: %d" % ncomp] += 1
    st["(d2) ... with an identically zero coefficient vector: %d" % nzero] += 1
    st["(d2) ... non-zero vector IN the row space of R (exact): %d" % nmem] += 1
    st["(d2) ... non-zero vector NOT in the row space of R: %d" % nfail] += 1
    st["(d2) blocks (T0, T2) used: %d" % nblocks_used] += 1
    log("largest a-priori entry bound in the integer products: %d (< 2^62 asserted); max |2c| = %d" % (maxbound, maxc))
    if ctl_rel is not None:
        log("CONTROL (relation changed at %s) detected: %s" % (ctl_block, nfail > 0))
    if ctl_double is not None:
        log("CONTROL (component doubled) detected: %s" % (nfail > 0))
    log("RESULT R39_static types %d..%d%s:" % (lo, min(hi, 7914), " CONTROL" if (ctl_rel is not None or
                                                                                 ctl_double is not None) else ""))
    for k, v in sorted(st.items()):
        log("   %9d  %s" % (v, k))


if __name__ == "__main__":
    main()
