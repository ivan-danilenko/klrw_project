#!/usr/bin/env python3
"""
R34 (referee of 34) -- REGIONAL UNIQUENESS TEST (task B4), own code (R34_lib, R34_brute helpers; nothing of 34_*).

Region: Sigma = the types whose D(T) the baseline run of 34 left unknown (34_data/recon_A5_w3.json.gz, "unknownD",
28 types of sl_6 w3); FREE = every sign bit of a 2-path block that touches Sigma (radius 0) or Sigma + N(Sigma)
(radius 1), together with the bits the baseline left unpinned; D(X) free for X in Sigma.  Everything else (all other
bits, all other D(T)) is FIXED at the values of the complete reconstruction R' (recon_A5_w3_bb).
Question: do conditions (i)-(iii) (shapes with +-1, dim A_3 = [q^3]C' at every pair) have a solution other than R'
up to the gauge H = {arrow sign changes fixing every fixed bit and preserving every fixed D(T)}?

Method:
  1. every pair whose rows contain a free bit: Gamma_p = image on its free bits of the sign changes that fix its fixed
     bits and preserve its KNOWN D's; ALL 2^q coset representatives of GF(2)^{free(p)}/Gamma_p enumerated (q <= QMAX;
     larger pairs later inside the projection of the current solution set); admissible = rank = r0 (pairs with known
     D's), or rank of the remaining rows in [r0 - sum dim D(X), r0] when a D(X), X in Sigma, is dropped (34's step 2',
     a valid relaxation: proved in the report); one-sided modular ranks, exact over Q below r0;
  2. affine hulls -> GF(2) system over the free bits; solved by sage; compared with the image of H;
  3. if the signs are unique up to H: D(X), X in Sigma, by the certificate dim(D cap Z) = rank(other) + dim D - r0
     (own implementation; lower bound sum{Z : m = dim Z}, iterated as more D's become known), compared with R'.
Conclusion "unique in the region" iff the solution space of the free bits = R' + image(H) and every D(X) is forced.

    sage -python R34_region.py [--radius 0|1] [--qmax 16]
"""
import os
import sys
import time
from fractions import Fraction
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R34_lib as RL  # noqa: E402
import R34_brute as BR  # noqa: E402

T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


class P:
    pass


def admissible_iv(p, X, lo):
    """rank in [lo, r0]: modular rank > r0 -> no (certain); in [lo, r0] -> yes (weaker); < lo -> exact"""
    r, c = len(p.rows0), p.paths
    B = X.shape[0]
    if r == 0:
        return np.array([lo <= 0 <= p.r0] * B)
    base = np.zeros((r, c), dtype=np.int64)
    for i, row in enumerate(p.rows0):
        for k, v in row.items():
            base[i, k] = BR.fmod(v)
    out = np.zeros(B, dtype=bool)
    CH = max(1, 3000000 // max(1, r * c))
    for s0 in range(0, B, CH):
        Xb = X[s0:s0 + CH]
        sg = np.ones((Xb.shape[0], r, c), dtype=np.int64)
        for (i, k, t) in p.flips:
            sg[Xb[:, t] == 1, i, k] *= -1
        rk = BR.batch_rank_mod((base[None] * sg) % BR.PR)
        ok = (rk >= lo) & (rk <= p.r0)
        for b in np.nonzero(rk < lo)[0]:
            rows = [dict(rw) for rw in p.rows0]
            for (i, k, t) in p.flips:
                if Xb[b, t]:
                    rows[i][k] = -rows[i][k]
            q = RL.qrank(rows, c)
            ok[b] = lo <= q <= p.r0
        out[s0:s0 + Xb.shape[0]] = ok
    return out


def enum_iv(p, Gp, comp, y0, lo):
    e = len(p.bits)
    q = len(comp)
    m = np.arange(2 ** q, dtype=np.int64)
    co = ((m[:, None] >> np.arange(q)[None, :]) & 1) if q else np.zeros((1, 0), dtype=np.int64)
    B01 = np.array([[(v >> t) & 1 for t in range(e)] for v in comp], dtype=np.int64).reshape(q, e)
    X = (co @ B01) % 2 if q else np.zeros((1, e), dtype=np.int64)
    X = (X + np.array([(y0 >> t) & 1 for t in range(e)], dtype=np.int64)[None, :]) % 2
    ok = admissible_iv(p, X, lo)
    adm = [int(sum(int(X[i, t]) << t for t in range(e))) for i in np.nonzero(ok)[0]]
    if not adm:
        return None
    a0 = adm[0]
    diffs = list(BR.reduce_basis([a ^ a0 for a in adm]).values())
    L = list(BR.reduce_basis(list(Gp) + diffs).values())
    aff = (len(adm) == 2 ** (len(L) - len(Gp)))
    return [(h, BR.par(h & a0)) for h in BR.orth(L, e)], aff, len(adm)


def main():
    radius = int(sys.argv[sys.argv.index("--radius") + 1]) if "--radius" in sys.argv else 0
    QMAX = int(sys.argv[sys.argv.index("--qmax") + 1]) if "--qmax" in sys.argv else 16
    case = sys.argv[sys.argv.index("--case") + 1] if "--case" in sys.argv else "A5_w3"
    M = RL.Model(case)
    if case == "A5_w3":
        rec_s = RL.jl(os.path.join(HERE, "34_data", "recon_A5_w3.json.gz"))
        _, bits, Dfull = M.read_recon(os.path.join(HERE, "34_data", "recon_A5_w3_bb.json.gz"))
        Sig = set(rec_s["unknownD"])
        unp = set(j for j, ch in enumerate(rec_s["bits"]) if ch == "?")
    else:
        # Sigma = the types certified in round >= K of the decisive run (Dsrc of the complete reconstruction)
        K = int(sys.argv[sys.argv.index("--sigma-rounds") + 1])
        rec, bits, Dfull = M.read_recon(os.path.join(HERE, "34_data", "recon_%s.json.gz" % case))
        Sig = set(int(T) for T, s in rec["Dsrc"].items() if "round" in s and int(s.split("round")[1].split()[0]) >= K)
        unp = set()
    S1 = set(Sig)
    if radius >= 1:
        for T in Sig:
            S1 |= set(M.N[T])
    FREE = set(j for j, (T, V, U, U0) in enumerate(M.bits) if {T, V, U, U0} & S1) | unp
    fl = sorted(FREE)
    fidx = {j: i for i, j in enumerate(fl)}
    nf = len(fl)
    bv = lambda j: int(bits[j])  # noqa: E731
    D = {T: (None if T in Sig else Dfull[T]) for T in range(M.n)}
    A = M.aidx
    log("region radius %d: Sigma %d types %s; free bits %d (baseline-unpinned %d included); fixed bits %d" % (
        radius, len(Sig), sorted(Sig), nf, len(unp), M.nb - nf))
    comps_cache = {}

    def comps(T):
        if T not in comps_cache:
            comps_cache[T] = BR.comps(D[T], M.N[T])
        return comps_cache[T]

    pairs = M.pairs3()
    eqs = []
    st = Counter()
    deferred = []
    dpairs = []
    t1 = time.time()
    if "--load-eqs" in sys.argv:            # equations of an earlier identical run (deterministic first pass)
        import pickle
        with open(sys.argv[sys.argv.index("--load-eqs") + 1], "rb") as f:
            ck = pickle.load(f)
        assert ck["nf"] == nf and ck["Sig"] == sorted(Sig) and ck["case"] == case
        eqs, st, dpairs = ck["eqs"], Counter(ck["st"]), ck["dpairs"]
        pairs = []
        log("equations LOADED from %s: %d equations, %s" % (sys.argv[sys.argv.index("--load-eqs") + 1], len(eqs),
                                                            dict(st)))
    for k, (T, W) in enumerate(pairs):
        npth, rows0, flips, fb, miss = M.pair_template(T, W, bv, FREE, D)
        if not fb:
            if miss:
                dpairs.append((T, W))
            continue
        p = P()
        p.T, p.W, p.paths, p.rows0, p.flips, p.bits = T, W, npth, rows0, flips, fb
        p.r0 = npth - M.c3.get((T, W), 0)
        lo = p.r0 - sum(M.dimD[X] for X in miss)
        if miss:
            dpairs.append((T, W))
        # local gauge
        allb = M.bits_of_pair(T, W)
        la = {}
        for j in allb:
            (a, b, c0, d0) = M.bits[j]
            for ar in ((a, c0), (c0, b), (a, d0), (d0, b)):
                la.setdefault(A[ar], len(la))
        cons = []
        for j in allb:
            if j in FREE:
                continue
            (a, b, c0, d0) = M.bits[j]
            row = 0
            for ar in ((a, c0), (c0, b), (a, d0), (d0, b)):
                row ^= 1 << la[A[ar]]
            cons.append(row)
        needs = [T, W] if W in M.out[T] else []
        for X in needs:
            if D[X] is None:
                continue
            for cc in comps(X):
                for u, u2 in zip(cc, cc[1:]):
                    row = 0
                    for ar in ((X, u), (u, X), (X, u2), (u2, X)):
                        la.setdefault(A[ar], len(la))
                        row ^= 1 << la[A[ar]]
                    cons.append(row)
        gens = BR.orth(cons, len(la)) if cons else [1 << i for i in range(len(la))]
        barr = []
        for j in fb:
            (a, b, c0, d0) = M.bits[j]
            barr.append([la[A[ar]] for ar in ((a, c0), (c0, b), (a, d0), (d0, b))])
        Gp = []
        for g in gens:
            y = 0
            for t, vs in enumerate(barr):
                if sum((g >> v) & 1 for v in vs) & 1:
                    y |= 1 << t
            if y:
                Gp.append(y)
        Gp = list(BR.reduce_basis(Gp).values())
        comp = BR.complement(Gp, len(fb))
        p.Gp, p.lo, p.miss = Gp, lo, miss
        st["interval pairs" if miss else "exact pairs"] += 1
        if len(comp) > QMAX:
            deferred.append((T, W, Gp, lo))      # template recomputed later (memory)
            continue
        res = enum_iv(p, Gp, comp, 0, lo)
        if res is None:
            st["EMPTY (inconsistent)"] += 1
            continue
        eq, aff, nadm = res
        st["affine" if aff else "NOT affine"] += 1
        for (h, rhs) in eq:
            eqs.append(([fidx[fb[t]] for t in range(len(fb)) if (h >> t) & 1], rhs))
        if (st["exact pairs"] + st["interval pairs"]) % 5000 == 0:
            log("   %d pairs with free bits processed; %s (%.0f s)" % (st["exact pairs"] + st["interval pairs"],
                                                                     dict(st), time.time() - t1))
    log("first pass: %s; deferred (q > %d) %d; equations %d (%.0f s)" % (dict(st), QMAX, len(deferred), len(eqs),
                                                                      time.time() - t1))
    from sage.all import matrix, GF, vector
    F2 = GF(2)
    rnd = 0
    while True:
        rnd += 1
        cons_ok, sol, rk, basis = RL.gf2_solve(eqs, nf, want_basis=True)
        log("solve %d: consistent %s, rank %d, dim of the solution space of the free bits %d" % (rnd, cons_ok, rk,
                                                                                               nf - rk))
        if not deferred or not cons_ok:
            break
        # kernel of the system (from its RREF basis), to project onto the deferred pairs
        Kb = basis.matrix_from_columns(list(range(nf))).right_kernel_matrix()
        Kcols = {}
        for i in range(Kb.nrows()):
            for v in Kb.row(i).nonzero_positions():
                Kcols.setdefault(int(v), []).append(i)
        nd = []
        progress = False
        for (T_, W_, Gp_, lo_) in deferred:
            npth, rows0, flips, fb, miss = M.pair_template(T_, W_, bv, FREE, D)
            p = P()
            p.T, p.W, p.paths, p.rows0, p.flips, p.bits = T_, W_, npth, rows0, flips, fb
            p.r0 = npth - M.c3.get((T_, W_), 0)
            p.Gp, p.lo = Gp_, lo_
            loc = [fidx[j] for j in p.bits]
            pr = {}
            for t, v in enumerate(loc):
                for i in Kcols.get(v, ()):
                    pr[i] = pr.get(i, 0) | (1 << t)
            proj = [y for y in pr.values() if y]
            y0 = 0
            for t, v in enumerate(loc):
                if sol[v]:
                    y0 |= 1 << t
            piv = BR.reduce_basis(list(p.Gp))
            comp = []
            for b in proj:
                v = b
                while v:
                    h = v.bit_length() - 1
                    if h in piv:
                        v ^= piv[h]
                    else:
                        piv[h] = v
                        comp.append(b)
                        break
            if len(comp) > QMAX:
                nd.append((T_, W_, Gp_, lo_))
                continue
            res = enum_iv(p, p.Gp, comp, y0, p.lo)
            progress = True
            if res is None:
                st["EMPTY (inconsistent, deferred)"] += 1
                continue
            eq, aff, nadm = res
            st["deferred: affine" if aff else "deferred: NOT affine"] += 1
            for (h, rhs) in eq:
                eqs.append(([fidx[p.bits[t]] for t in range(len(p.bits)) if (h >> t) & 1], rhs))
        log("   deferred pairs processed inside the projection: %d; still too large %d; %s" % (
            len(deferred) - len(nd), len(nd), dict(st)))
        deferred = nd
        if not progress:
            break
    if "--slice-refine" in sys.argv and cons_ok:
        slice_refine(M, Sig, FREE, fl, fidx, nf, bv, D, Dfull, comps, eqs, dpairs, st, A)
        return
    if "--refine" in sys.argv and cons_ok:
        # 34's rounds, own code: certify D(X), X in Sigma, from pairs whose free bits are all PINNED (constant on the
        # current solution space of the hull system, values valid for every candidate), then re-process exactly the
        # pairs whose dropped D's became known; repeat.  Every added equation is valid (Lemmas R34.3, R34.4).
        Dr = dict(D)
        while True:
            cons_ok, sol, rk, basis = RL.gf2_solve(eqs, nf, want_basis=True)
            if not cons_ok:
                break
            Kb = basis.matrix_from_columns(list(range(nf))).right_kernel_matrix()
            notp = set(int(v) for i in range(Kb.nrows()) for v in Kb.row(i).nonzero_positions())
            pinned = set(range(nf)) - notp
            bfun = lambda j: (sol[fidx[j]] if j in FREE else bv(j))  # noqa: E731
            new = {}
            for X in sorted(x for x in Sig if Dr[x] is None):
                NX = M.N[X]
                inside = []
                for (a_, b_) in [(X, W) for W in NX if Dr[W] is not None] + [(Y, X) for Y in NX if Dr[Y] is not None]:
                    if any(fidx[j] not in pinned for j in M.bits_of_pair(a_, b_) if j in FREE):
                        continue
                    npth, rows0, _, _, miss = M.pair_template(a_, b_, bfun, set(), Dr)
                    ps = M.pair_paths(a_, b_)
                    idx = {pp: i for i, pp in enumerate(ps)}
                    Ecols = [idx[(U, X)] for U in NX] if a_ == X else [idx[(X, U)] for U in NX]
                    Z = zspace(rows0, Ecols, npth, NX)
                    m = RL.qrank(rows0, npth) + M.dimD[X] - (npth - M.c3.get((a_, b_), 0))
                    if Z and m == len(Z):
                        inside.extend(Z)
                Lo = RL.qrref(inside, NX) if inside else []
                if len(Lo) == M.dimD[X]:
                    new[X] = Lo
            for X, Lo in new.items():
                Dr[X] = Lo
            nre = 0
            if new:
                for (T, W) in dpairs:
                    if not ({T, W} & set(new)):
                        continue
                    npth, rows0, flips, fb, miss = M.pair_template(T, W, bv, FREE, Dr)
                    if not fb:
                        continue
                    p = P()
                    p.T, p.W, p.paths, p.rows0, p.flips, p.bits = T, W, npth, rows0, flips, fb
                    p.r0 = npth - M.c3.get((T, W), 0)
                    lo = p.r0 - sum(M.dimD[X] for X in miss)
                    # inside the projection of the current solution space (no local gauge reduction needed)
                    loc = [fidx[j] for j in fb]
                    pr = {}
                    for t, v in enumerate(loc):
                        for i in range(Kb.nrows()):
                            if Kb[i, v]:
                                pr[i] = pr.get(i, 0) | (1 << t)
                    proj = list(BR.reduce_basis([y for y in pr.values() if y]).values())
                    if len(proj) > 16:
                        continue
                    y0 = sum(sol[v] << t for t, v in enumerate(loc))
                    res = enum_iv(p, [], proj, y0, lo)
                    if res is None:
                        st["EMPTY (inconsistent, refinement)"] += 1
                        continue
                    nre += 1
                    for (h, rhs) in res[0]:
                        eqs.append(([fidx[fb[t]] for t in range(len(fb)) if (h >> t) & 1], rhs))
            log("refinement: pinned free bits %d / %d; newly certified D's %d (unknown now %d); pairs re-processed %d" % (
                len(pinned), nf, len(new), sum(1 for x in Sig if Dr[x] is None), nre))
            if not new:
                break
        cons_ok, sol, rk = RL.gf2_solve(eqs, nf)
        log("after refinement: consistent %s, dim of the solution space of the free bits %d" % (cons_ok, nf - rk))
    if "--save-eqs" in sys.argv and "--load-eqs" not in sys.argv:
        import pickle
        fn = sys.argv[sys.argv.index("--save-eqs") + 1]
        with open(fn, "wb") as f:
            pickle.dump(dict(case=case, nf=nf, Sig=sorted(Sig), eqs=eqs, st=dict(st), dpairs=dpairs), f, protocol=4)
        log("equations saved to %s" % fn)
    # R' satisfies the equations?
    badR = sum(1 for (vs, rhs) in eqs if (sum(bv(fl[v]) for v in vs) & 1) != rhs)
    log("R' (free bits at its values) violates %d of %d equations" % (badR, len(eqs)))
    # homogeneous RREF rows of the final system (for the gauge test below); then the equation list is freed
    _, _, _, bas = RL.gf2_solve(eqs, nf, want_basis=True)
    Hom = bas.matrix_from_columns(list(range(nf)))
    del bas, basis
    neqs = len(eqs)
    eqs = None
    # the gauge H and its image on the free bits (constraint rows reduced chunk by chunk: memory ~ #arrows^2 bits)
    rows = []
    for j in range(M.nb):
        if j in FREE:
            continue
        (a, b, c0, d0) = M.bits[j]
        rows.append(([A[(a, c0)], A[(c0, b)], A[(a, d0)], A[(d0, b)]], 0))
    for T in range(M.n):
        if D[T] is None:
            continue
        for cc in comps(T):
            for u, u2 in zip(cc, cc[1:]):
                rows.append(([A[(T, u)], A[(u, T)], A[(T, u2)], A[(u2, T)]], 0))
    na = len(M.arrows)
    _, _, _, Kb_ = RL.gf2_solve(rows, na, want_basis=True)
    del rows
    kerH = Kb_.matrix_from_columns(list(range(na))).right_kernel_matrix()
    del Kb_
    Mf = matrix(F2, nf, na, sparse=False)
    for i, j in enumerate(fl):
        (a, b, c0, d0) = M.bits[j]
        for ar in ((a, c0), (c0, b), (a, d0), (d0, b)):
            Mf[i, A[ar]] += 1
    Img = (Mf * kerH.transpose()).transpose() if kerH.nrows() else matrix(F2, 0, nf)
    del Mf
    dimH = Img.rank() if Img.nrows() else 0
    # image(H) inside the direction space of the solution set  <=>  (homogeneous RREF rows) * Img^T = 0
    prod = Hom * Img.transpose() if Img.nrows() else None
    badg = 0 if prod is None else len(set(int(c) for (r, c) in prod.nonzero_positions()))
    log("gauge H: dim %d; image on the free bits dim %d; generators violating a homogeneous equation: %d" % (
        kerH.nrows(), dimH, badg))
    sign_unique = cons_ok and badR == 0 and badg == 0 and (nf - rk) == dimH and not deferred
    log("SIGNS: %s (solution space of the free bits dim %d = dim image(H) %d: %s)" % (
        "UNIQUE up to H, = R'" if sign_unique else "NOT shown unique", nf - rk, dimH, (nf - rk) == dimH))
    # ---------------------------------------------------------------- the diagonal spaces at Sigma (certificate)
    Dk = dict(D)
    known = set(T for T in range(M.n) if Dk[T] is not None)
    it = 0
    while True:
        it += 1
        new = {}
        for X in sorted(Sig - known):
            dD = M.dimD[X]
            NX = M.N[X]
            inside = []
            nin = 0
            for (a, b) in [(X, W) for W in NX if W in known] + [(Y, X) for Y in NX if Y in known]:
                npth, rows0, flips, fb, miss = M.pair_template(a, b, bv, set(), Dk)
                assert miss == [X], (a, b, miss)
                ps = M.pair_paths(a, b)
                idx = {pp: i for i, pp in enumerate(ps)}
                Ecols = [idx[(U, X)] for U in NX] if a == X else [idx[(X, U)] for U in NX]
                r0 = npth - M.c3.get((a, b), 0)
                ro = RL.qrank(rows0, npth)
                # Z = {d : sum d_U e_{col(U)} in span(rows)}: left kernel of [rows; E] projected on the E part
                Z = zspace(rows0, Ecols, npth, NX)
                m = ro + dD - r0
                if m < 0 or m > min(len(Z), dD) or m < dD + len(Z) - len(NX):
                    st["CERTIFICATE INCONSISTENT"] += 1
                    continue
                if Z and m == len(Z):
                    inside.extend(Z)
                    nin += 1
            Lo = RL.qrref(inside, NX) if inside else []
            if len(Lo) == dD:
                new[X] = Lo
            elif len(Lo) > dD:
                st["lower bound > dim D (inconsistent)"] += 1
        for X, Lo in new.items():
            Dk[X] = Lo
            known.add(X)
        log("certificate iteration %d: %d new D's (now unknown %d)" % (it, len(new), len(Sig - known)))
        if not new:
            break
    agree = sum(1 for X in Sig if Dk[X] is not None and RL.same_space(Dk[X], Dfull[X], M.N[X]))
    log("D at Sigma: certified %d of %d; equal to R's D: %d; %s" % (len(Sig & known), len(Sig), agree, dict(st)))
    # every pair whose rows involve a D(X), X in Sigma, exact with R'
    nbad = 0
    for (T, W) in dpairs:
        ps, rows, miss = M.pair_rows(T, W, bv, Dk)
        if miss or RL.qrank(rows, len(ps)) != len(ps) - M.c3.get((T, W), 0):
            nbad += 1
    log("pairs involving D(Sigma), exact check with the certified D's: %d of %d fail" % (nbad, len(dpairs)))
    ok = sign_unique and len(Sig & known) == len(Sig) and agree == len(Sig) and nbad == 0
    log("RESULT region radius %d: %s" % (radius, "R' is the ONLY solution up to H in the region" if ok else
                                         "uniqueness NOT established"))


def intersect_q(Arows, Brows, NX):
    from sage.all import QQ, VectorSpace, vector
    V = VectorSpace(QQ, len(NX))
    SA = V.subspace([vector(QQ, [QQ(r.get(u, 0)) for u in NX]) for r in Arows])
    SB = V.subspace([vector(QQ, [QQ(r.get(u, 0)) for u in NX]) for r in Brows])
    S = SA.intersection(SB)
    return [{NX[t]: Fraction(int(b[t].numerator()), int(b[t].denominator())) for t in range(len(NX)) if b[t] != 0}
            for b in S.basis()]


def certify(M, X, Dr, bitfun, ok_pair):
    """own certificate (Lemma R34.4) at X with the pairs (X,W), (Y,X) whose other end is known and whose free bits are
    all pinned (ok_pair); sum form, then intersection form.  Returns (D or None, #inconsistencies)."""
    NX = M.N[X]
    dD = M.dimD[X]
    inside, cont, bad = [], [], 0
    for (a, b) in [(X, W) for W in NX if Dr[W] is not None] + [(Y, X) for Y in NX if Dr[Y] is not None]:
        if not ok_pair(a, b):
            continue
        npth, rows0, _, _, miss = M.pair_template(a, b, bitfun, set(), Dr)
        assert miss == [X], (a, b, miss)
        ps = M.pair_paths(a, b)
        idx = {pp: i for i, pp in enumerate(ps)}
        Ecols = [idx[(U, X)] for U in NX] if a == X else [idx[(X, U)] for U in NX]
        Z = zspace(rows0, Ecols, npth, NX)
        m = RL.qrank(rows0, npth) + dD - (npth - M.c3.get((a, b), 0))
        if m < 0 or m > min(len(Z), dD) or m < dD + len(Z) - len(NX):
            bad += 1
            continue
        if Z and m == len(Z):
            inside.extend(Z)
        if m == dD:
            cont.append(Z)
    Lo = RL.qrref(inside, NX) if inside else []
    if len(Lo) > dD:
        return None, bad + 1
    if len(Lo) == dD:
        return Lo, bad
    if cont:
        I = cont[0]
        for Z in cont[1:]:
            I = intersect_q(I, Z, NX) if I else []
        if len(I) == dD and (not Lo or RL.qrank_l(I + Lo, NX) == dD):
            return I, bad
    return None, bad


def slice_refine(M, Sig, FREE, fl, fidx, nf, bv, D, Dfull, comps, eqs, dpairs, st, A):
    """34's rounds with own code, in a slice of the gauge H: fix the free bits at the pivots F of image(H) to R''s values
    (every H-orbit of candidates meets {b_F = R'_F} exactly once); then repeat: solve; pinned free bits; certificate
    (both forms) at the unknown D(X), X in Sigma, from fully pinned pairs; re-process, inside the projection of the
    current solution space, the pairs whose dropped D's became known (exact or a tighter interval).  Unique in the
    region iff the end state is: solution space of dimension 0 and every D(X) certified."""
    from sage.all import matrix, GF
    F2 = GF(2)
    na = len(M.arrows)
    rows = []
    for j in range(M.nb):
        if j in FREE:
            continue
        (a, b, c0, d0) = M.bits[j]
        rows.append(([A[(a, c0)], A[(c0, b)], A[(a, d0)], A[(d0, b)]], 0))
    for T in range(M.n):
        if D[T] is None:
            continue
        for cc in comps(T):
            for u, u2 in zip(cc, cc[1:]):
                rows.append(([A[(T, u)], A[(u, T)], A[(T, u2)], A[(u2, T)]], 0))
    _, _, _, Kb_ = RL.gf2_solve(rows, na, want_basis=True)
    del rows
    kerH = Kb_.matrix_from_columns(list(range(na))).right_kernel_matrix()
    del Kb_
    Mf = matrix(F2, nf, na, sparse=False)
    for i, j in enumerate(fl):
        (a, b, c0, d0) = M.bits[j]
        for ar in ((a, c0), (c0, b), (a, d0), (d0, b)):
            Mf[i, A[ar]] += 1
    Img = (Mf * kerH.transpose()).transpose()
    del Mf
    Fp = list(Img.echelon_form().pivots())
    log("slice of H: dim H %d, image on the free bits %d; %d free bits fixed at R''s values" % (
        kerH.nrows(), len(Fp), len(Fp)))
    eqs = list(eqs) + [([v], bv(fl[v])) for v in Fp]
    Dr = dict(D)
    ninc = 0
    rnd = 0
    while True:
        rnd += 1
        cons_ok, sol, rk, basis = RL.gf2_solve(eqs, nf, want_basis=True)
        if not cons_ok:
            log("round %d: INCONSISTENT system" % rnd)
            ninc += 1
            break
        Kb = basis.matrix_from_columns(list(range(nf))).right_kernel_matrix()
        del basis
        Kcols = {}
        for i in range(Kb.nrows()):
            for v in Kb.row(i).nonzero_positions():
                Kcols.setdefault(int(v), []).append(i)
        pinned = set(range(nf)) - set(Kcols)
        bfun = lambda j: (sol[fidx[j]] if j in FREE else bv(j))  # noqa: E731
        okp = lambda a, b: all(fidx[j] in pinned for j in M.bits_of_pair(a, b) if j in FREE)  # noqa: E731
        new = {}
        nbad = 0
        for X in sorted(x for x in Sig if Dr[x] is None):
            Dx, bad = certify(M, X, Dr, bfun, okp)
            nbad += bad
            if Dx is not None:
                new[X] = Dx
        ninc += nbad
        nre = nskip = 0
        for X, Dx in new.items():
            Dr[X] = Dx
        if new:
            for (T, W) in dpairs:
                if not ({T, W} & set(new)):
                    continue
                npth, rows0, flips, fb, miss = M.pair_template(T, W, bv, FREE, Dr)
                if not fb:
                    continue
                p = P()
                p.T, p.W, p.paths, p.rows0, p.flips, p.bits = T, W, npth, rows0, flips, fb
                p.r0 = npth - M.c3.get((T, W), 0)
                lo = p.r0 - sum(M.dimD[X] for X in miss)
                loc = [fidx[j] for j in fb]
                pr = {}
                for t, v in enumerate(loc):
                    for i in Kcols.get(v, ()):
                        pr[i] = pr.get(i, 0) | (1 << t)
                proj = list(BR.reduce_basis([y for y in pr.values() if y]).values())
                if len(proj) > 16:
                    nskip += 1
                    continue
                y0 = sum(sol[v] << t for t, v in enumerate(loc))
                res = enum_iv(p, [], proj, y0, lo)
                if res is None:
                    ninc += 1
                    continue
                nre += 1
                for (h, rhs) in res[0]:
                    eqs.append(([fidx[fb[t]] for t in range(len(fb)) if (h >> t) & 1], rhs))
        log("round %d: solution space dim %d; pinned free bits %d / %d; newly certified D's %d (unknown now %d); "
            "certificate inconsistencies %d; pairs re-processed %d (skipped, projection > 2^16: %d)" % (
                rnd, nf - rk, len(pinned), nf, len(new), sum(1 for x in Sig if Dr[x] is None), nbad, nre, nskip))
        if ninc or not new:
            break
    cons_ok, sol, rk = RL.gf2_solve(eqs, nf)
    badR = sum(1 for (vs, rhs) in eqs if (sum(bv(fl[v]) for v in vs) & 1) != rhs)
    agree = sum(1 for X in Sig if Dr[X] is not None and RL.same_space(Dr[X], Dfull[X], M.N[X]))
    ncert = sum(1 for X in Sig if Dr[X] is not None)
    nbad = 0
    for (T, W) in dpairs:
        ps, rows, miss = M.pair_rows(T, W, bv, Dr)
        if miss or RL.qrank(rows, len(ps)) != len(ps) - M.c3.get((T, W), 0):
            nbad += 1
    log("END: consistent %s; solution space of the free bits in the slice: dim %d; R' violates %d of %d equations; "
        "D's certified %d / %d, equal to R''s %d; pairs involving D(Sigma) failing the exact check with the certified "
        "D's and R''s bits: %d of %d; inconsistencies %d" % (cons_ok, nf - rk, badR, len(eqs), ncert, len(Sig), agree,
                                                           nbad, len(dpairs), ninc))
    ok = cons_ok and nf - rk == 0 and badR == 0 and ncert == len(Sig) and agree == len(Sig) and nbad == 0 and not ninc
    log("RESULT region (slice-refine): %s" % ("R' is the ONLY solution up to H in the region" if ok else
                                             "uniqueness NOT established"))


def zspace(rows, Ecols, ncols, NX):
    """{d in Q^{N(X)} : sum_U d_U e_{Ecols[U]} in span(rows)} as RREF rows over NX"""
    from sage.all import matrix, QQ
    r = len(rows)
    Mx = matrix(QQ, r + len(Ecols), ncols)
    for i, row in enumerate(rows):
        for k, v in row.items():
            Mx[i, k] = QQ(v)
    for t, c in enumerate(Ecols):
        Mx[r + t, c] = 1
    K = Mx.left_kernel().basis_matrix()
    if K.nrows() == 0:
        return []
    Zm = K.matrix_from_columns(list(range(r, r + len(Ecols))))
    Zm = Zm.echelon_form()
    out = []
    for i in range(Zm.rank()):
        out.append({NX[t]: Fraction(int(Zm[i, t].numerator()), int(Zm[i, t].denominator()))
                    for t in range(len(NX)) if Zm[i, t] != 0})
    return out


if __name__ == "__main__":
    main()
