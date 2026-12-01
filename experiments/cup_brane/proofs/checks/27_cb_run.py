"""
27 round 2 -- Lusztig's canonical basis of VV_0 = (f (x) V(omega) (x) V(omega*))_0 by the quantum group alone, and the
coefficients of the invariant vector and of the pure tensors in it.  No input from fronts 21/23/26/29, no KLRW algebra.

    sage -python 27_cb_run.py CASE [--W 40] [--extra 4]

Steps (see 27_cb_lib.py for the conventions):
  1. B(infinity)_beta, beta <= nu, exactly (level algorithm; Gram in delta + qZ[[q]] verified).
  2. points t_1..t_K of GF(p) (K = W + extra) and their inverses; Gram matrices and L_i at all 2K points.
  3. structured states s = u R w_a R z_b (u = the monomial words from which B(infinity)_beta was extracted, w_a / z_b
     paths to v_a / v'_b in the minuscule modules): their m_s form a basis of VV_0 (block-unitriangular in the e-basis).
  4. A(t) = M(t) M(1/t)^{-1} = matrix of Psi in the e-basis (Psi(m_s) = m_s, Psi antilinear); unitriangularity w.r.t.
     the key (ht beta, -ht d_b) is CHECKED at every point (it is not built in).
  5. canonical basis P (columns b_k = sum_j P_jk e_j): level by level, r = sum_{lower} A Pbar at the points, P = negative
     part, recovered from r(t) = sum_{d=1..W} p_d (t^-d - t^d) with W points and checked at the extra points.
  6. checks Psi(b_k) = b_k (A(t) P(1/t) = P(t)) at two points; the invariant vector x (Delta(E_i) x = 0, normalised by
     1 at v_{w0 omega} (x) v'_{omega*}); y = P^{-1} x and y_lambda = P^{-1} P_lambda at all 2K points, interpolated.
Output: 27_data/cb_CASE.json.gz (B(infinity), e-labels, P exact, E_k(t), envelopes), log 27_logs/cb_CASE.log.
"""
import sys
import os
import json
import gzip
import time
import importlib
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("27_cb_lib")
p = L.PRIME


def sage_inverse(Mk):
    from sage.all import GF, matrix
    M = matrix(GF(p), Mk.tolist())
    Mi = M.inverse()
    return np.array(Mi.list(), dtype=np.int64).reshape(Mk.shape)


def main():
    case = sys.argv[1]
    args = sys.argv[2:]
    W = 40
    extra = 4
    if "--W" in args:
        W = int(args[args.index("--W") + 1])
    if "--extra" in args:
        extra = int(args[args.index("--extra") + 1])
    t0 = time.time()

    def log(*a):
        print(*a, "(%.0f s)" % (time.time() - t0), flush=True)

    cs = L.Case(case)
    log("case %s: g = %s, dim V = %d, N = %d, nu = %s; W = %d, extra = %d, p = %d"
        % (case, L.CASES[case][:2], cs.V.dim, cs.N, cs.nu, W, extra, p))
    # ---- 1. B(infinity)
    bi = L.BInf(cs)
    bi.compute_all()
    nonmono = {b: s[2] for b, s in bi.stats.items() if s[2]}
    log("B(infinity): all beta <= nu done, sum P(beta) = %d; Gram in delta + qZ[[q]] verified for every beta; "
        "non-monomial elements: %d (in %d weights); candidates tested at nu: %d"
        % (sum(len(v) for v in bi.B.values()), sum(nonmono.values()), len(nonmono), bi.stats[cs.nu][1]))
    # lead words: the extraction words of the level algorithm (b_k = m_{w_k} - sum_{earlier} c b, so their monomials are
    # related to B(infinity)_beta by a unitriangular integer matrix: a basis of f_beta)
    lead = bi.lead
    # ---- 2. points
    K = W + extra
    pts = L.choose_points(K, seed=271828)
    allpts = pts + [L.inv_mod(t) for t in pts]
    nm = L.Numeric(cs, bi, allpts, log=log)
    log("Gram matrices and L_i at %d points" % len(allpts))
    sp = L.Spaces(cs, cs.Pb)
    eng = L.Engine(nm, sp)
    top = sp.get(2, cs.nu)
    dim = top["dim"]
    expected = sum(cs.Pb[blk[2]] for blk in top["blocks"])
    log("dim VV_0 = %d" % dim)
    # e-basis in key order
    elab = []
    for bidx, (a, b, beta) in enumerate(top["blocks"]):
        for j in range(cs.Pb[beta]):
            elab.append((a, b, beta, j, top["offs"][bidx] + j))
    keyf = lambda e: (sum(e[2]), -sum(cs.W.d[e[1]]))
    elab.sort(key=lambda e: (keyf(e), e[0], e[1], e[3]))
    perm = np.array([e[4] for e in elab], dtype=np.int64)       # e-order index -> engine layout index
    keys = [keyf(e) for e in elab]
    levels = sorted(set(keys))
    lev_of = np.array([levels.index(k) for k in keys])
    log("e-basis ordered by (ht beta, -ht d_b): %d levels" % len(levels))
    # ---- 3. structured states
    states, slab = [], []
    for (a, b, beta) in top["blocks"]:
        wa = cs.V.path(a)
        zb = cs.W.path(b)
        for u in lead[beta]:
            states.append(tuple(u) + ("R",) + tuple(wa) + ("R",) + tuple(zb))
            slab.append((a, b, beta, u))
    assert len(states) == dim
    # ---- 4. M at all points, A at the K points
    Ms = []
    for k in range(2 * K):
        Vk = eng.vectors(states, k)
        Ms.append(Vk[perm])
    log("monomial vectors of the %d structured states at %d points" % (len(states), 2 * K))
    A = np.zeros((K, dim, dim), dtype=np.float32)
    for k in range(K):
        Minv_bar = sage_inverse(Ms[K + k])
        A[k] = L.matmul_mod(Ms[k], Minv_bar).astype(np.float32)
    log("A(t) = M(t) M(1/t)^-1 at %d points" % K)
    # unitriangularity check
    lv = lev_of
    bad_upper = 0
    bad_diag = 0
    for k in range(K):
        Ak = A[k]
        nz = np.nonzero(Ak)
        bad_upper += int(np.sum(lv[nz[0]] < lv[nz[1]]))
        same = (lv[nz[0]] == lv[nz[1]]) & (nz[0] != nz[1])
        bad_diag += int(np.sum(same)) + int(np.sum(np.diag(Ak) != 1))
    log("checks on Psi = A: entries above the key order (must be 0): %d; same level off-diagonal or diagonal != 1 "
        "(must be 0): %d  [over all %d points]" % (bad_upper, bad_diag, K))
    # ---- 5. level solve
    # P exact: dict (i, j) -> coefficient array over d = 1..W (P_ij = sum_d c_d v^-d)
    tk = np.array(pts, dtype=np.int64)
    # basis functions for r(t) = sum_d p_d (t^-d - t^d)
    Bfun = np.zeros((K, W), dtype=np.int64)
    for k in range(K):
        for d in range(1, W + 1):
            Bfun[k, d - 1] = (L.inv_mod(pow(int(tk[k]), d, p)) - pow(int(tk[k]), d, p)) % p
    Binv = L.solve_mod(Bfun[:W], np.eye(W, dtype=np.int64))
    # powers t^d (for Pbar = P(1/t) = sum c_d t^d) and t^-d
    powp = np.array([[pow(int(t), d, p) for d in range(1, W + 1)] for t in pts], dtype=np.int64)       # (K, W)
    powm = np.array([[L.inv_mod(pow(int(t), d, p)) for d in range(1, W + 1)] for t in pts], dtype=np.int64)
    Pbar = np.zeros((K, dim, dim), dtype=np.float32)      # P(1/t_k)
    for k in range(K):
        Pbar[k][np.arange(dim), np.arange(dim)] = 1
    Pexact = {}            # level -> (rows J, cols C, coef array (|J|, |C|, W))
    maxdeg = 0
    nfail = 0
    nonanti = 0
    order = np.argsort(lev_of, kind="stable")
    for li in range(len(levels)):
        J = np.nonzero(lev_of == li)[0]
        Cc = np.nonzero(lev_of < li)[0]
        if len(Cc) == 0:
            continue
        R = np.zeros((K, len(J), len(Cc)), dtype=np.int64)
        for k in range(K):
            R[k] = L.matmul_mod(A[k][np.ix_(J, Cc)].astype(np.int64), Pbar[k][np.ix_(Cc, Cc)].astype(np.int64))
        Rf = R.reshape(K, -1)
        coef = L.matmul_mod(Binv, Rf[:W])                                   # (W, |J||C|)
        chk = L.matmul_mod(Bfun[W:], coef)
        fails = np.any(chk != Rf[W:], axis=0)
        nfail += int(fails.sum())
        coef = np.where(coef > p // 2, coef - p, coef)
        cmax = np.abs(coef).max() if coef.size else 0
        if cmax > 10 ** 5:
            log("WARNING: large coefficient %d at level %d" % (cmax, li))
        coefs = coef.T.reshape(len(J), len(Cc), W)
        nzd = np.nonzero(np.any(coefs != 0, axis=(0, 1)))[0]
        if len(nzd):
            maxdeg = max(maxdeg, int(nzd.max()) + 1)
        Pexact[li] = (J, Cc, coefs.astype(np.int32))
        # update Pbar rows J
        for k in range(K):
            val = np.tensordot(coefs, powp[k], axes=([2], [0])) % p
            Pbar[k][np.ix_(J, Cc)] = val.astype(np.float32)
    log("canonical basis: %d elements; interpolation failures at the extra points: %d; max |degree| of P: %d "
        "(window %d)" % (dim, nfail, maxdeg, W))
    if maxdeg >= W - 1:
        log("WARNING: degree reaches the window; rerun with larger --W")

    # full exact P as dense (dim, dim, W) int32 (row, col, d-1)
    Pc = np.zeros((dim, dim, W), dtype=np.int32)
    for li, (J, Cc, coefs) in Pexact.items():
        Pc[np.ix_(J, Cc)] = coefs

    def P_at(t, inverse=False):
        """P(t) (or P(1/t) if inverse) mod p as int64 (dim, dim)"""
        pw = np.array([pow(int(t), d, p) for d in range(1, W + 1)], dtype=np.int64)
        if not inverse:
            pw = np.array([L.inv_mod(x) for x in pw], dtype=np.int64)
        out = (np.tensordot(Pc.astype(np.int64), pw, axes=([2], [0])) % p)
        out[np.arange(dim), np.arange(dim)] = 1
        return out
    # ---- 6. checks Psi(b) = b at two points
    for k in (0, K - 1):
        lhs = L.matmul_mod(A[k].astype(np.int64), P_at(pts[k], inverse=True))
        rhs = P_at(pts[k])
        log("Psi(b_k) = b_k for all k at point %d: %s" % (k, bool(np.all(lhs == rhs))))
    # invariant vector x: solve Delta(E_i) x = 0 on (V (x) V*)_0 at each of the 2K points
    V, Wm = cs.V, cs.W
    zp = [(a, b) for a in range(V.dim) for b in range(Wm.dim)
          if all(cs.nu[i] - V.d[a][i] - Wm.d[b][i] == 0 for i in range(cs.n))]
    eidx = {}
    for idx, e in enumerate(elab):
        if sum(e[2]) == 0:
            eidx[(e[0], e[1])] = idx
    xs = []
    for t in allpts:
        rows = defaultdict(lambda: [0] * len(zp))
        for u, (a, b) in enumerate(zp):
            for i in range(cs.n):
                a2 = V.Em[a][i]
                if a2 is not None:
                    rows[(i, a2, b)][u] = (rows[(i, a2, b)][u] + 1) % p
                b2 = Wm.Em[b][i]
                if b2 is not None:
                    rows[(i, a, b2)][u] = (rows[(i, a, b2)][u] + pow(int(t), V.lam[a][i] % (p - 1), p)) % p
        Mq = np.array(list(rows.values()), dtype=np.int64)
        # kernel: normalise x at a = low; solve for the others
        lowu = [u for u, (a, b) in enumerate(zp) if a == V.low][0]
        others = [u for u in range(len(zp)) if u != lowu]
        rhs = (-Mq[:, lowu]) % p
        # least-squares-free: pick a maximal independent set of rows
        Aq = Mq[:, others]
        # row reduce [Aq | rhs]
        sol = None
        Mfull = np.concatenate([Aq, rhs[:, None]], axis=1) % p
        # gaussian elimination
        Mfull = Mfull.copy()
        r = 0
        piv = []
        for c in range(Aq.shape[1]):
            nzr = np.nonzero(Mfull[r:, c])[0]
            if len(nzr) == 0:
                continue
            pr = r + nzr[0]
            Mfull[[r, pr]] = Mfull[[pr, r]]
            Mfull[r] = Mfull[r] * L.inv_mod(Mfull[r, c]) % p
            col = Mfull[:, c].copy()
            col[r] = 0
            Mfull = (Mfull - (col[:, None] * Mfull[r][None, :]) % p) % p
            piv.append(c)
            r += 1
        assert r == Aq.shape[1], "invariant vector not unique"
        assert not np.any(Mfull[r:, -1]), "no invariant vector"
        xv = np.zeros(len(zp), dtype=np.int64)
        xv[lowu] = 1
        for rr, c in enumerate(piv):
            xv[others[c]] = Mfull[rr, -1]
        xs.append(xv)
    # pattern check: x_lambda = (-q)^{ht(lambda - w0 omega)} = (-1/t)^{h}
    patt = True
    for k, t in enumerate(allpts):
        for u, (a, b) in enumerate(zp):
            h = sum(V.d[V.low]) - sum(V.d[a])
            if xs[k][u] != pow((-L.inv_mod(t)) % p, h, p):
                patt = False
    log("invariant vector (Delta(E_i) x = 0, normalised at v_{w0 omega} (x) v'_{omega*}): coefficient of P_lambda = "
        "(-q)^{ht(lambda - w0 omega)}, q = 1/v, at all %d points: %s" % (len(allpts), patt))
    # y = P^-1 x, y_lambda = P^-1 e_lambda at all 2K points; forward substitution by levels
    rhs_cols = len(zp) + 1
    Yv = np.zeros((2 * K, dim, rhs_cols), dtype=np.int64)
    for k, t in enumerate(allpts):
        Pk = P_at(t)
        X = np.zeros((dim, rhs_cols), dtype=np.int64)
        for u, (a, b) in enumerate(zp):
            X[eidx[(a, b)], 0] = xs[k][u]
            X[eidx[(a, b)], 1 + u] = 1
        Y = np.zeros_like(X)
        for li in range(len(levels)):
            J = np.nonzero(lev_of == li)[0]
            Cc = np.nonzero(lev_of < li)[0]
            if len(Cc):
                Y[J] = (X[J] - L.matmul_mod(Pk[np.ix_(J, Cc)], Y[Cc])) % p
            else:
                Y[J] = X[J]
        Yv[k] = Y
    Wy = K - 2
    coefY, badY = L.laurent_interp(Yv, allpts, Wy)
    log("coefficients of x and of the %d pure tensors in B at %d points interpolated (window %d): inconsistent "
        "entries %d" % (len(zp), 2 * K, Wy, badY))
    # E_k(t): v^e -> (-1)^e t^-e
    def to_t(cvec):
        out = {}
        for idx in range(cvec.shape[0]):
            c = int(cvec[idx])
            if c:
                e = idx - Wy
                out[-e] = out.get(-e, 0) + c * (-1) ** (e % 2)
        if not out:
            return []
        if min(out) < 0:
            return None
        return [out.get(h, 0) for h in range(max(out) + 1)]
    Es = [to_t(coefY[:, kk, 0]) for kk in range(dim)]
    badE = [kk for kk, E in enumerate(Es) if E is None or any(c < 0 for c in E)]
    tot = defaultdict(int)
    for E in Es:
        for h, c in enumerate(E or []):
            tot[h] += c
    terms = [tot[h] for h in range(2 * cs.N + 1)]
    log("E_k(t) = coefficient of b_k in [L] at v = -1/t: non-polynomial or negative: %d; zero: %d; nonzero: %d; "
        "terms by h %s, total %d" % (len(badE), sum(1 for E in Es if E == []), sum(1 for E in Es if E), terms,
                                      sum(terms)))
    pal = all(E == [] or E is None or (E + [0] * (2 * cs.N + 1 - len(E)))[::-1] == E + [0] * (2 * cs.N + 1 - len(E))
              for E in Es)
    log("palindromic about t^N type by type: %s" % pal)
    env = {}
    for u, (a, b) in enumerate(zp):
        env[a] = [to_t(coefY[:, kk, 1 + u]) for kk in range(dim)]
    badenv = sum(1 for a in env for d in env[a] if d is None or any(c < 0 for c in d))
    bgg = True
    for kk in range(dim):
        acc = defaultdict(int)
        for u, (a, b) in enumerate(zp):
            sh = sum(V.d[V.low]) - sum(V.d[a])
            for h, c in enumerate(env[a][kk] or []):
                acc[h + sh] += c
        Ek = Es[kk] or []
        if [acc[h] for h in range(2 * cs.N + 1)] != Ek + [0] * (2 * cs.N + 1 - len(Ek)):
            bgg = False
    log("pure tensors: coefficients d_{lambda,k}(t) non-polynomial or negative: %d; E_k = sum_lambda "
        "t^{ht(lambda - w0 omega)} d_{lambda,k}: %s" % (badenv, bgg))
    # ---- output
    Pnz = []
    nzi = np.nonzero(np.any(Pc != 0, axis=2))
    for i, j in zip(*nzi):
        Pnz.append([int(i), int(j), {str(-(d + 1)): int(Pc[i, j, d]) for d in range(W) if Pc[i, j, d]}])
    out = {"case": case, "N": cs.N, "nu": list(cs.nu), "dim": dim, "prime": p, "points": pts, "W": W,
           "binf": {",".join(map(str, beta)): [[[list(w), c] for w, c in b.items()] for b in Bb]
                    for beta, Bb in bi.B.items()},
           "elabels": [[e[0], e[1], list(e[2]), e[3]] for e in elab],
           "V_lam": [list(x) for x in V.lam], "W_lam": [list(x) for x in Wm.lam],
           "P_offdiag": Pnz, "E": Es, "env": {str(a): env[a] for a in env}, "terms": terms,
           "structured_states": [" ".join(("W" if x == "R" else str(x + 1)) for x in s) for s in states]}
    fn = os.path.join(HERE, "27_data", "cb_%s.json.gz" % case)
    with gzip.open(fn, "wt") as f:
        json.dump(out, f)
    log("written %s" % fn)


if __name__ == "__main__":
    main()
