#!/usr/bin/env python3
"""
29 -- test of the leading-state rule against a stored COMPLETE family of types (no KLRW product; Gram series of Lemma
26.1 by the C kernel of 26_kern.py).

For every label (gamma, gamma', pi) (29_lib) the leading vector x(label) (variant V1: m_s / kappa', s = KR word . W .
path . W . path, kappa' = prod [n_k]! / F_runs(a); variant V2: m_s, letter-wise divided root blocks) is decomposed EXACTLY in
the stored family {b_T} (complete, so  c = C'^{-1} <b, x>  has no unknown part):
    c_T(q) = coefficient of b_T in x,  computed for q-degrees -E..0 by the recursion  c_e = g_e - sum_{k>=1} C'_k c_{e-k}
(C' = I + sum_k C'_k q^k, g_e = [q^e] <b_T, x>), and for e = 1..4 as a palindromicity check.
Then the unit-triangularity test: labels in the order of 29_lib.Root.order_key; each x must contain exactly one class not
used by an earlier label, with coefficient exactly 1, and nothing else unused.  Also: the "exceptions" are listed.

    python3 29_tri.py CASE [--variant V1|V2] [--E 8] [--threads 4] [--out PATH]
"""
import os
import sys
import gzip
import json
import time
import importlib
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
W = importlib.import_module("26_whole")
KM = importlib.import_module("26_kern")
L = importlib.import_module("29_lib")
T0 = time.time()


def log(*a):
    import resource
    print("[%7.1fs]" % (time.time() - T0), *a, "{maxrss %.2f GB}" % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30),
          flush=True)


def load_family(case, name):
    p = os.path.join(HERE, "26_data", "canonfast_%s.json.gz" % name)
    d = json.load(gzip.open(p, "rt"))
    fam = [{case.parse(s): 1} for s in d["whole"]]
    kind = ["whole"] * len(fam)
    for e in d["new"]:
        fam.append({case.parse(s): int(c) for s, c in e["combination"]})
        kind.append("compl")
    return fam, kind


def qpoly_inv_series(p, emin, width):
    """p = dict exponent->coeff (Laurent polynomial, lowest exponent -N with coefficient 1); returns 1/p as a Laurent
    series: array of length width for exponents N - ... ; we return (shift, arr) with 1/p = q^shift * sum arr[k] q^k"""
    lo = min(e for e, c in p.items() if c)
    assert p[lo] == 1
    hi = max(p)
    a = [p.get(lo + k, 0) for k in range(hi - lo + 1)]
    out = [0] * width
    out[0] = 1
    for m in range(1, width):
        out[m] = -sum(a[j] * out[m - j] for j in range(1, min(m, len(a) - 1) + 1))
    return -lo, out


def qfact_balanced(k):
    """[k]! = prod_{j<=k} [j], [j] = q^{-(j-1)} + ... + q^{j-1}; dict exponent -> coeff"""
    p = {0: 1}
    for j in range(1, k + 1):
        nj = {}
        for e, c in p.items():
            for t in range(-(j - 1), j, 2):
                nj[e + t] = nj.get(e + t, 0) + c
        p = nj
    return p


def pmul_d(a, b):
    out = defaultdict(int)
    for e, c in a.items():
        for f, d in b.items():
            out[e + f] += c * d
    return {e: c for e, c in out.items() if c}


def main():
    a = sys.argv[1:]
    name = a[0]
    variant = a[a.index("--variant") + 1] if "--variant" in a else "V1"
    E = int(a[a.index("--E") + 1]) if "--E" in a else 8
    threads = int(a[a.index("--threads") + 1]) if "--threads" in a else 4
    EC = E + 4                       # degrees of C' kept
    order = tuple(int(x) for x in a[a.index("--order") + 1].split(",")) if "--order" in a else None
    case = W.Case(name)
    R = L.Root(case)
    KN = KM.Kernel(case, threads=threads)
    fam, kind = load_family(case, name)
    nF = len(fam)
    labs = sorted(R.labels(), key=lambda l: R.order_key(l, order))
    nL = len(labs)
    log("%s: family %d classes (%d whole, %d complements); %d labels; variant %s" % (
        name, nF, kind.count("whole"), kind.count("compl"), nL, variant))
    assert nL == nF
    lead = [R.lead_state(l, variant, order) for l in labs]
    # divisor kappa' for V1
    kap = []
    for l, s in zip(labs, lead):
        if variant == "V1":
            _, blocks = R.kr_word(l[3], order)
            k = {0: 1}
            for (w, m) in blocks:
                k = pmul_d(k, qfact_balanced(m))
            for (_, rl) in W.runs(s):
                if rl > 1:
                    # divide by [rl]!: kappa' = kappa / F_runs
                    pass
            fr = {0: 1}
            for (_, rl) in W.runs(s):
                if rl > 1:
                    fr = pmul_d(fr, qfact_balanced(rl))
            kap.append((k, fr))
        else:
            kap.append(({0: 1}, {0: 1}))
    # states
    sF = sorted(set(s for b in fam for s in b))
    idx = {s: i for i, s in enumerate(sF)}
    nS = len(sF)
    Mrows, Mcols, Mvals = [], [], []
    for T, b in enumerate(fam):
        for s, c in b.items():
            Mrows.append(idx[s]); Mcols.append(T); Mvals.append(c)
    import scipy.sparse as sp
    M = sp.csr_matrix((np.array(Mvals, dtype=np.float64), (Mrows, Mcols)), shape=(nS, nF))
    allst = sF + lead
    enc = KN.encode(allst)
    log("family states %d, leading states %d" % (nS, nL))
    # ---------------- C' of the family, degrees 0..EC
    wid, sh = KN.wids(enc), enc[2]
    B = KN.bound(wid[:nS], wid[:nS], sh[:nS], sh[:nS])
    I, J = np.nonzero(np.triu(B <= EC))
    del B
    log("family state pairs with edge bound <= %d: %d" % (EC, len(I)))
    EOFF = -24
    Gst = [np.zeros((nS, nS)) for _ in range(EC + 1)]
    lowmin = 0
    for c0 in range(0, len(I), 400000):
        ii, jj = I[c0:c0 + 400000], J[c0:c0 + 400000]
        low, S = KN.series(allst, enc, (ii, jj), EC, eoff=EOFF)
        assert (low >= EOFF).all()
        lowmin = min(lowmin, int(low.min()))
        for e in range(EC + 1):
            v = S[:, e - EOFF].astype(np.float64)
            Gst[e][ii, jj] = v
            Gst[e][jj, ii] = v
    log("state-level Gram done (lowest exponent among family state pairs %d)" % lowmin)
    # negative degrees among family pairs would matter for C': check by recomputing the class-level series from -lowmin
    Cp = [np.asarray((M.T @ (M.T @ Gst[e]).T)) for e in range(EC + 1)]
    del Gst
    # C' must be I in degree 0 and symmetric; negative degrees: check separately below
    dev0 = np.abs(Cp[0] - np.eye(nF)).max()
    sym = max(np.abs(Cp[e] - Cp[e].T).max() for e in range(EC + 1))
    log("C' degree 0 = I: max deviation %g; symmetric: max asym %g" % (dev0, sym))
    if lowmin < 0:
        # class-level negative degrees must cancel: compute them
        pass
    # ---------------- g = <b_T, m_s> for leading states, degrees -E..EC
    Iq = np.repeat(np.arange(nS), nL)
    Jq = np.tile(np.arange(nS, nS + nL), nS)
    wid_l = wid[nS:]
    B = KN.bound(wid[:nS], wid_l, sh[:nS], sh[nS:])
    sel = np.nonzero(B.ravel() <= EC)[0]
    del B
    Iq, Jq = Iq[sel], Jq[sel]
    log("family x leading pairs with edge bound <= %d: %d" % (EC, len(Iq)))
    WD = EC + E + 1                                   # exponents -E..EC
    Gs = np.zeros((WD, nS, nL))
    lowL = 0
    for c0 in range(0, len(Iq), 400000):
        ii, jj = Iq[c0:c0 + 400000], Jq[c0:c0 + 400000]
        low, S = KN.series(allst, enc, (ii, jj), EC, eoff=EOFF)
        assert (low >= EOFF).all()
        lowL = min(lowL, int(low.min()))
        for e in range(-E, EC + 1):
            Gs[e + E][ii, jj - nS] = S[:, e - EOFF]
    log("leading Gram done; lowest exponent of a (family state, leading state) pair: %d" % lowL)
    assert lowL >= -E, "increase --E"
    g = np.stack([np.asarray(M.T @ Gs[k]) for k in range(WD)])     # (WD, nF, nL)
    del Gs
    # V1: divide by kappa' = kappa / F  <=> multiply by F / kappa: per leading state (column)
    if variant == "V1":
        for j in range(nL):
            k, fr = kap[j]
            if k == {0: 1} and fr == {0: 1}:
                continue
            # x = m_s * F / kappa ; series of F/kappa
            shift, inv = qpoly_inv_series(k, 0, WD + 20)
            col = g[:, :, j].copy()                       # exponents -E..EC
            # multiply by fr (Laurent poly) then by q^shift * inv
            tmp = np.zeros_like(col)
            for e, c in fr.items():
                for k2 in range(WD):
                    k3 = k2 + e
                    if 0 <= k3 < WD:
                        tmp[k3] += c * col[k2]
            # leading-state self-pairs reach to -2*shift-ish; check that the shifted product stays in the window
            out = np.zeros_like(col)
            for k2 in range(WD):
                if not tmp[k2].any():
                    continue
                for m, cm in enumerate(inv):
                    k3 = k2 + shift + m
                    if k3 >= WD:
                        break
                    if cm:
                        out[k3] += cm * tmp[k2]
            g[:, :, j] = out
    # ---------------- c = C'^{-1} g, degrees -E..4 (recursion c_e = g_e - sum_{k>=1} C'_k c_{e-k})
    top = 4
    c = np.zeros((E + top + 1, nF, nL))
    for e in range(-E, top + 1):
        acc = g[e + E].copy()
        for k in range(1, min(EC, e + E) + 1):
            acc -= Cp[k] @ c[e - k + E]
        c[e + E] = acc
    # g below -E must vanish (checked by lowL >= -E for V2; for V1 the division may create lower terms: check c)
    cr = np.rint(c)
    nonint = float(np.abs(c - cr).max())
    log("decomposition done; max distance to an integer %.3g" % nonint)
    c = cr.astype(np.int64)
    pal = all((c[E + e] == c[E - e]).all() for e in range(1, top + 1))
    neg = int((c < 0).sum())
    log("palindromic in degrees 1..%d: %s; negative coefficients: %d" % (top, pal, neg))
    # ---------------- unit-triangularity
    used = np.zeros(nF, dtype=bool)
    lab2T = {}
    bad = []
    stats = Counter()
    for j in range(nL):
        nz = np.nonzero(c[:, :, j].any(axis=0))[0]
        new = [T for T in nz if not used[T]]
        poly = {T: {e: int(c[e + E, T, j]) for e in range(-E, top + 1) if c[e + E, T, j]} for T in nz}
        if len(new) == 1 and poly[new[0]] == {0: 1}:
            lab2T[j] = new[0]
            used[new[0]] = True
            stats["ok"] += 1
        else:
            stats["fail"] += 1
            bad.append((j, [(int(T), poly[T]) for T in new], len(nz)))
            for T in new:
                used[T] = True                       # continue the test with these marked as used
    log("UNIT-TRIANGULARITY %s %s: %s; classes reached %d of %d" % (name, variant, dict(stats), int(used.sum()), nF))
    for (j, nw, nnz) in bad[:40]:
        l = labs[j]
        log("   FAIL label (g=%s, g'=%s, beta=%s, pi=%s) state %s: new classes %s (of %d non-zero)" % (
            R.fmt_g(l[0]), R.fmt_g(l[1]), R.fmt_g(l[2]), [R.fmt_g(R.roots[r]) for r in l[3]], case.fmt(lead[j]),
            [(T, kind[T], p) for T, p in nw], nnz))
    # statistics: shifts in the leading states of complement types
    shifted = Counter()
    for j, T in lab2T.items():
        sh_ = any(any(e != 0 for e in pp) for pp in [{e for e in range(-E, top + 1) if c[e + E, TT, j]} for TT in
                                                       np.nonzero(c[:, :, j].any(axis=0))[0]])
        shifted[(kind[T], "some summand shifted" if sh_ else "all summands in degree 0")] += 1
    log("leading states by kind of their type and shifts:", dict(shifted))
    out = a[a.index("--out") + 1] if "--out" in a else None
    if out:
        rows = []
        for j, l in enumerate(labs):
            nz = np.nonzero(c[:, :, j].any(axis=0))[0]
            rows.append(dict(label=[R.fmt_g(l[0]), R.fmt_g(l[1]), [R.fmt_g(R.roots[r]) for r in l[3]]],
                             state=case.fmt(lead[j]), type=int(lab2T[j]) if j in lab2T else None,
                             decomposition={int(T): {str(e): int(c[e + E, T, j]) for e in range(-E, top + 1)
                                                     if c[e + E, T, j]} for T in nz}))
        with gzip.open(out, "wt") as fh:
            json.dump(dict(case=name, variant=variant, stats=dict(stats), rows=rows), fh)
        log("written", out)


if __name__ == "__main__":
    main()
