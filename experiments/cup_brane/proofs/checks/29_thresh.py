#!/usr/bin/env python3
"""
29 -- terms of the minimal resolution (column E = C'(-t)^{-1} e_cover, formula (26.6), Theorem 26.12(c)) for a family
whose classes may have LAURENT coefficients (29_shift.py); a generalisation of 26_thresh.py (copied, not imported).

A class is b_U = sum_{s,l} M_l[s, U] q^l m_s with palindromic coefficients, so [q^j] C'_{TU} = sum_{k,l,i: i+k+l = j}
M_k[s,T] G_i(s,t) M_l[t,U]  (G_i = [q^i] of the state series of Lemma 26.1).  Lemma 26.6: E_0 = e_c and, for h >= 1,
    E_h = - sum_{j >= 1} (-1)^j C'_j E_{h-j}
        = - sum_k (-1)^k M_k^T z_{h,k},   z_{h,k}(s) = sum_t sum_m (-1)^{h-k-m} G_{h-k-m}(s, t) Ft_m(t),
    Ft_m(t) = sum_l (-1)^l (M_l E_{m-l})(t)   over the levels m - l <= h - 1 already computed
(the restriction "level <= h-1" is exactly j = i + k + l >= 1).  For integral families (only l = k = 0) this is 26_thresh.
Pairs (s, t) are found by the edge bound (proved lower bound) at the threshold h - k - kmin(t) and evaluated exactly by
26's C kernel.  Checks: E_h >= 0 (abort otherwise), cover column = P(G/P)(t^2), palindromic completion, types with E = 0.

    python3 29_thresh.py CASE --family PATH [--hmax H] [--threads 3] [--out FILE] [--resume]
"""
import sys
import os
import gzip
import json
import time
import importlib
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
W = importlib.import_module("26_whole")
TM = importlib.import_module("26_terms")
KM = importlib.import_module("26_kern")
FM = importlib.import_module("29_fam")
T0 = time.time()


def log(*a):
    import resource
    print("[%7.1fs]" % (time.time() - T0), *a, "{maxrss %.2f GB}" % (
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30), flush=True)


def heap_poincare(case):
    C = case.C
    n = len(C)
    k = case.k
    start = tuple(1 if i == k - 1 else 0 for i in range(n))
    seen = {start: 0}
    fr = [start]
    while fr:
        new = []
        for wt in fr:
            for i in range(n):
                if wt[i] == 1:
                    nw = tuple(wt[j] - C[i][j] for j in range(n))
                    if nw not in seen:
                        seen[nw] = seen[wt] + 1
                        new.append(nw)
        fr = new
    cnt = Counter(seen.values())
    return [cnt[d] for d in range(max(cnt) + 1)]


def main():
    a = sys.argv[1:]
    name = a[0]
    case = W.Case(name)
    N = len(TM.heap_word(case))
    hmax = int(a[a.index("--hmax") + 1]) if "--hmax" in a else N
    threads = int(a[a.index("--threads") + 1]) if "--threads" in a else 3
    fpath = a[a.index("--family") + 1]
    out_path = a[a.index("--out") + 1]
    fam, kind = FM.load_canonfast(case, fpath)
    raw = json.load(gzip.open(fpath, "rt")) if fpath.endswith(".gz") else json.load(open(fpath))
    nwhole = raw["nwhole"]
    classes = [FM.as_laurent(b) for b in fam]
    nT = len(classes)
    states = sorted(set(s for b in classes for s in b))
    sidx = {s: i for i, s in enumerate(states)}
    nS = len(states)
    Mk = defaultdict(lambda: ([], [], []))
    for U, b in enumerate(classes):
        for s, p in b.items():
            for l, x in p.items():
                if x:
                    Mk[l][0].append(sidx[s]); Mk[l][1].append(U); Mk[l][2].append(x)
    Mk = {l: (np.array(r), np.array(c), np.array(v, dtype=np.float64)) for l, (r, c, v) in Mk.items()}
    shifts = sorted(Mk)
    Kx = max(abs(l) for l in shifts)
    rows_k = {k: np.unique(Mk[k][0]) for k in shifts}
    pred = W.PREDICTED_TYPES.get(name)
    log("%s: N = %d, levels h <= %d; %d types (%d whole; simples %s); %d states; coefficient shifts %s (%s)" % (
        name, N, hmax, nT, nwhole, pred, nS, shifts, {k: len(rows_k[k]) for k in shifts}))
    KN = KM.Kernel(case, threads=threads)
    enc = KN.encode(states)
    wid = KN.wids(enc)
    sh = enc[2]
    pats = {}
    rid = np.array([pats.setdefault(W.runlens(s), len(pats)) for s in states], dtype=np.int64)
    patlist = sorted(pats, key=lambda p: pats[p])
    nb = case.nblack
    cs = TM.cover_state(case)
    whole = [s for s, b in zip(states, [None] * nS)]
    known = [next(iter(classes[U])) for U in range(nwhole)]
    encc = KN.encode([cs] + known)
    lowc, _ = KN.counts(encc, (np.zeros(len(known), dtype=np.int32), np.arange(1, len(known) + 1, dtype=np.int32)), 0)
    hit = [j for j in range(len(known)) if lowc[j] <= 0]
    if "--cover" in a:
        # the cover state need not be whole (D_6 omega_6: [q^0]G = 2); the projective cover of L is then given explicitly
        c = int(a[a.index("--cover") + 1])
        log("cover state %s; whole classes with lowest exponent <= 0 against it: %s; COVER TYPE GIVEN: %d" % (
            case.fmt(cs), hit, c))
    else:
        assert len(hit) == 1
        c = hit[0]
        log("cover state %s -> type %d (%s)" % (case.fmt(cs), c, case.fmt(known[c])))
    E = np.zeros((hmax + 1, nT), dtype=np.int64)
    E[0, c] = 1
    Ft = defaultdict(lambda: np.zeros(nS, dtype=np.float64))     # level m -> state vector

    def push(h):
        for l, (r, cc, v) in Mk.items():
            sgn = -1.0 if l % 2 else 1.0
            Ft[h + l] += sgn * np.bincount(r, weights=v * E[h][cc], minlength=nS)
    push(0)
    stats = []
    h_start = 1
    if "--resume" in a and os.path.exists(out_path + ".partial.gz"):
        ck = json.load(gzip.open(out_path + ".partial.gz", "rt"))
        assert ck["case"] == name and ck["cover_type"] == c and len(ck["ext"]) == nT
        done = ck["levels_done"]
        for U in range(nT):
            for hh in range(min(done, hmax) + 1):
                E[hh, U] = ck["ext"][U][hh]
        Ft.clear()
        for hh in range(0, min(done, hmax) + 1):
            push(hh)
        stats = ck["level_stats"]
        h_start = done + 1
        log("RESUMED: levels 0..%d loaded (terms by h %s)" % (done, [int(x) for x in E[:done + 1].sum(axis=1)]))
    EO = -8 - 2 * Kx
    for h in range(h_start, hmax + 1):
        t1 = time.time()
        Eh = np.zeros(nT, dtype=np.float64)
        npairs = nfilt = 0
        levels = sorted(m for m, v in Ft.items() if v.any())
        kmin = np.full(nS, 10 ** 6, dtype=np.int64)
        for m in reversed(levels):
            kmin[Ft[m] != 0] = m
        for k in shifts:
            H = h - k
            rows = rows_k[k]
            z = np.zeros(nS, dtype=np.float64)
            for k0 in sorted(set(kmin[kmin < 10 ** 6].tolist())):
                cols = np.nonzero(kmin == k0)[0]
                theta = H - k0
                if theta < EO:
                    continue
                rb = max(1, min(4000, 60000 // len(cols)))
                for r0 in range(0, len(rows), rb):
                    rr = rows[r0:r0 + rb]
                    fi, fj = KN.filt(wid[rr], wid[cols], sh[rr], sh[cols], theta, rows_per_call=max(1, rb // 4))
                    nfilt += len(fi)
                    if not len(fi):
                        continue
                    I = rr[fi].astype(np.int32)
                    J = cols[fj].astype(np.int32)
                    low, cnt = KN.counts(enc, (I, J), theta, eoff=EO)
                    assert (low >= EO).all(), "exponent below the window"
                    live = np.nonzero(low <= theta)[0]
                    if not len(live):
                        continue
                    I, J, cnt = I[live], J[live], cnt[live]
                    npairs += len(live)
                    width = cnt.shape[1]
                    key = rid[I] * len(patlist) + rid[J]
                    ser = np.zeros_like(cnt)
                    for kk in np.unique(key):
                        sel = np.nonzero(key == kk)[0]
                        p1, p2 = patlist[kk // len(patlist)], patlist[kk % len(patlist)]
                        Sx = W.Sseries(nb, p1, p2, width // 2 + 1)
                        src_ = cnt[sel]
                        acc = np.zeros_like(src_)
                        for j2, sj in enumerate(Sx):
                            if sj and 2 * j2 < width:
                                acc[:, 2 * j2:] += sj * src_[:, :width - 2 * j2]
                        ser[sel] = acc
                    # z(s) += sum_m (-1)^{H-m} G_{H-m}(s,t) Ft_m(t), m >= k0 (= kmin of these columns)
                    for m in levels:
                        if m < k0:
                            continue
                        i = H - m
                        if i < EO or i > theta:
                            continue
                        contrib = ser[:, i - EO].astype(np.float64) * Ft[m][J]
                        if i % 2:
                            contrib = -contrib
                        z += np.bincount(I, weights=contrib, minlength=nS)
            r, cc, v = Mk[k]
            part = np.bincount(cc, weights=v * z[r], minlength=nT)
            Eh -= (-1.0 if k % 2 else 1.0) * part
        assert np.allclose(Eh, np.rint(Eh)) and np.abs(Eh).max() < 2 ** 50
        E[h] = np.rint(Eh).astype(np.int64)
        push(h)
        neg = int((E[h] < 0).sum())
        stats.append(dict(h=h, pairs_filtered=nfilt, pairs_exact=npairs, seconds=round(time.time() - t1, 1)))
        log("level h = %d: terms %d (types %d), negative entries %d; edge-filtered pairs %d, exact pairs %d [%.0fs]" % (
            h, int(E[h].sum()), int((E[h] != 0).sum()), neg, nfilt, npairs, time.time() - t1))
        assert neg == 0, "negative Ext coefficient: the types or the Cartan data are wrong"
        with gzip.open(out_path + ".partial.gz", "wt") as fh:
            json.dump(dict(case=name, N=N, levels_done=h, cover_type=c, level_stats=stats,
                           terms_by_h=[int(x) for x in E[:h + 1].sum(axis=1)],
                           ext=[[int(E[hh, U]) for hh in range(h + 1)] for U in range(nT)]), fh)
    tot = E.sum(axis=1)
    P = heap_poincare(case)
    cover_ext = [int(E[h, c]) for h in range(hmax + 1)]
    pexp = [0] * (hmax + 1)
    for d, x in enumerate(P):
        if 2 * d <= hmax:
            pexp[2 * d] = x
    log("terms by h (h = 0..%d): %s; cover Ext %s, P(G/P) in t^2 = %s: %s" % (
        hmax, [int(x) for x in tot], cover_ext, P, "EQUAL" if cover_ext == pexp else "DIFFERENT"))
    full = None
    parity_ok = all(len(set(h % 2 for h in range(hmax + 1) if E[h, U])) <= 1 for U in range(nT))
    log("one parity of h per type: %s" % parity_ok)
    if hmax >= 2 * N:
        pal = all((E[h] == E[2 * N - h]).all() for h in range(N + 1))
        log("palindromic type by type (E_h = E_{2N-h}): %s; total summands %d" % (pal, int(tot[:2 * N + 1].sum())))
    elif hmax >= N + 1:
        pal1 = bool((E[N - 1] == E[N + 1]).all())
        log("E_{N-1} = E_{N+1} type by type: %s" % pal1)
        full = [int(tot[h]) if h <= hmax else int(tot[2 * N - h]) for h in range(2 * N + 1)]
        log("terms by h completed by palindromicity: %s; total summands %d" % (full, sum(full)))
    zero = int((E.sum(axis=0) == 0).sum())
    log("types with E_U = 0 up to h = %d: %d" % (hmax, zero))
    res = dict(case=name, source="29_thresh.py (26_thresh method, Laurent classes allowed; family %s)" % os.path.basename(fpath),
               N=N, hmax=hmax, ntypes=nT, nwhole=nwhole, cover=case.fmt(cs), cover_type=c,
               terms_by_h_computed=[int(x) for x in tot], terms_by_h_full=full,
               total_summands=(sum(full) if full else int(tot.sum())), cover_ext=cover_ext, poincare_G_P=P,
               level_stats=stats, ext=[[int(E[h, U]) for h in range(hmax + 1)] for U in range(nT)])
    with gzip.open(out_path, "wt") as fh:
        json.dump(res, fh)
    log("written %s" % out_path)


if __name__ == "__main__":
    main()
