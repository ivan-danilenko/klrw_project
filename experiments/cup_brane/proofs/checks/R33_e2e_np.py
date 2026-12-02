#!/usr/bin/env python3
"""
R33 -- the end-to-end (f-UT)_nu test of R33_e2e.py, re-implemented with numpy arrays MODULO A PRIME (p = 2^31 - 1) so
that it fits in memory for |KP(nu)| ~ 1100 (D_5, nu = 2 * highest root, an order with a NON-HOMOGENEOUS cuspidal, |Pat| = 2).
Same mathematics as R33_e2e.py (see its docstring).  Exactness: every operation is a ring operation, so the computation
is the reduction mod p of the exact one; the only numbers ever READ are small integers (the coefficients of the
bar-invariant corrections c, and the coefficients of (x_pi, x_pi) at x-degrees <= 0), recovered as symmetric residues.
Series in x = v^-1 are stored in a fixed window of exponents [-LOW, PREC] with a tracked precision bound per row; any
shift that would push a non-zero coefficient below -LOW raises.  Gram entries are computed in parallel (multiprocessing).
    python3 R33_e2e_np.py TYPE N ORDER NU [--prec P] [--low L] [--procs K]
"""
import sys, os, time, itertools, importlib, argparse
import numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
R = importlib.import_module("R33_lib")
E2 = importlib.import_module("R33_e2e")

P_MOD = 2147483647

_G = None
_DATA = None


def _init(t, n, nu, prec, words):
    global _G, _DATA
    C = R.cartan(t, n)
    _G = E2.Gram(C, n, nu, prec)
    _DATA = words


def _row(a, low, prec):
    words = _DATA
    L = low + prec + 1
    out = np.zeros((len(words) - a, L), dtype=np.int64)
    for b in range(a, len(words)):
        s = _G.entry(words[a], words[b])
        assert s.prec >= prec
        if s.c:
            assert s.lo >= -low, ("valuation below window", s.lo)
            for i, x in enumerate(s.c):
                k = s.lo + i
                if k <= prec:
                    out[b - a, k + low] = x % P_MOD
    return a, out


def lift(x):
    x = int(x) % P_MOD
    return x if x <= P_MOD // 2 else x - P_MOD


def shift(arr, e, low):
    """multiply the series along the last axis by x^e (window [-low, prec]); returns new array; checks underflow"""
    if e == 0:
        return arr
    out = np.zeros_like(arr)
    if e > 0:
        out[..., e:] = arr[..., :-e]
    else:
        d = -e
        if np.any(arr[..., :d]):
            raise OverflowError("shift below window: increase --low")
        out[..., :-d] = arr[..., d:]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("t")
    ap.add_argument("n", type=int)
    ap.add_argument("order")
    ap.add_argument("nu")
    ap.add_argument("--prec", type=int, default=70)
    ap.add_argument("--low", type=int, default=30)
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    t, n = a.t, a.n
    order = tuple(int(x) for x in a.order.split(","))
    nu = tuple(int(x) for x in a.nu.split(","))
    C = R.cartan(t, n)
    roots = R.positive_roots(C, n)
    O = R.Order(order)
    lyn = R.good_lyndon(C, n, roots, O)
    parts = E2.kostant_partitions(roots, nu)
    data = []
    for pi in parts:
        i_pi, j_pi = E2.words_of(pi, lyn, O)
        data.append((O.key(i_pi), pi, i_pi, j_pi))
    data.sort(reverse=True)
    P = len(data)
    words = [d[3] for d in data]
    low, prec = a.low, a.prec
    L = low + prec + 1
    zero = low                                     # index of exponent 0
    print("%s%d order %s nu %s: |KP| = %d, window [-%d, %d]" % (t, n, order, nu, P, low, prec), flush=True)
    T0 = time.time()
    G = np.zeros((P, P, L), dtype=np.int64)
    with Pool(a.procs, initializer=_init, initargs=(t, n, nu, prec, words)) as pool:
        for k, (ai, rows) in enumerate(pool.imap_unordered(lambda_row, [(i, low, prec) for i in range(P)],
                                                           chunksize=4)):
            G[ai, ai:, :] = rows
            G[ai:, ai, :] = rows
            if (k + 1) % 100 == 0:
                print("  gram rows %d/%d %.0fs" % (k + 1, P, time.time() - T0), flush=True)
    tg = time.time() - T0
    print("gram done %.0fs" % tg, flush=True)
    # level algorithm
    W = np.zeros((P, P, L), dtype=np.int64)        # W[s, alpha] = (b_s, m_alpha)
    Wprec = np.zeros(P, dtype=np.int64)
    H = np.zeros((P, P, L), dtype=np.int64)        # H[s, r] = (b_s, b_r)
    Hp = np.zeros((P, P), dtype=np.int64)          # precision of H[s, r]
    fails = []
    maxdeg, nonzero_c, minprec = 0, 0, prec
    for p in range(P):
        done = np.arange(p)
        res = W[:p, p, :].copy()                    # (m_p, b_s)
        rprec = Wprec[:p].copy() if p else np.zeros(0, dtype=np.int64)
        c = {}
        if p:
            # largest d with a non-zero coefficient at exponent -d (d >= 0)
            nzneg = np.nonzero(res[:, :zero + 1].any(axis=0))[0]
            D = (zero - nzneg.min()) if len(nzneg) else -1
            assert D <= low
            for d in range(D, -1, -1):
                col = res[:, zero - d]
                idx = np.nonzero(col)[0]
                for s in idx:
                    v = lift(col[s])
                    cs = c.setdefault(int(s), {})
                    cs[-d] = cs.get(-d, 0) + v
                    if d > 0:
                        cs[d] = cs.get(d, 0) + v
                    upd = shift(H[s, :p, :], -d, low) * (v % P_MOD)
                    if d > 0:
                        upd = (upd + shift(H[s, :p, :], d, low) * (v % P_MOD)) % P_MOD
                    res = (res - upd) % P_MOD
                    rprec = np.minimum(rprec, Hp[s, :p] - d)
            assert (rprec >= 0).all(), "precision lost"
            minprec = min(minprec, int(rprec.min()))
            bad = np.nonzero(res[:, :zero + 1].any(axis=1))[0]
            if len(bad):
                fails.append((data[p][1], "residual not cleared"))
                break
        # W[p] = G[p] - sum_s c_s W[s]
        Wp = G[p].copy()
        wprec = prec
        for s, cs in c.items():
            for e, v in cs.items():
                Wp = (Wp - shift(W[s], e, low) * (v % P_MOD)) % P_MOD
                wprec = min(wprec, int(Wprec[s]) + min(e, 0))
        # (b_p, b_p) = Wp[p] - sum_s c_s res_s
        bb = Wp[p].copy()
        bprec = wprec
        for s, cs in c.items():
            for e, v in cs.items():
                bb = (bb - shift(res[s], e, low) * (v % P_MOD)) % P_MOD
                bprec = min(bprec, int(rprec[s]) + min(e, 0))
        assert bprec >= 0, "precision lost (bb)"
        minprec = min(minprec, bprec)
        ok = (not bb[:zero].any()) and lift(bb[zero]) == 1
        if not ok:
            fails.append((data[p][1], data[p][2], [lift(bb[zero + k]) for k in range(-3, 2)]))
            break
        W[p] = Wp
        Wprec[p] = wprec
        if p:
            H[p, :p, :] = res
            H[:p, p, :] = res
        H[p, p, :] = bb
        if p:
            Hp[p, :p] = rprec
            Hp[:p, p] = rprec
        Hp[p, p] = bprec
        if c:
            nonzero_c += 1
            maxdeg = max(maxdeg, max(max(abs(e) for e in cs) for cs in c.values()))
        if (p + 1) % 100 == 0:
            print("  processed %d/%d  %.0fs  min precision %d" % (p + 1, P, time.time() - T0, minprec), flush=True)
    print("%s%d order %s nu %s: |KP(nu)| = %d, failures %d %s, max |deg c| %d, min precision %d, monomials with a "
          "correction %d, gram %.0fs, total %.0fs" % (t, n, order, nu, P, len(fails), fails[:2], maxdeg, minprec,
                                                      nonzero_c, tg, time.time() - T0), flush=True)


def lambda_row(args):
    return _row(*args)


if __name__ == "__main__":
    main()
