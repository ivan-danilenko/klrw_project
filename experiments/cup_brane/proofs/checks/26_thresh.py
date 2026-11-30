#!/usr/bin/env python3
"""
26 (round 2) -- terms of the minimal resolution of the cup at scale: the column E = C'(-t)^{-1} e_cover (formula (26.6),
a theorem by Theorem 26.12) WITHOUT forming the Cartan matrix C'.  No KLRW product, no brane.

Types: whole classes (26_data/iso_CASE.json.gz, one normal form per class) + complements (26_data/canonfast_CASE.json.gz,
or canon_CASE.json / canondfs_CASE.json), each b_U = sum_s M[s, U] m_s over a set S of states.  With C'_j = M^T G_j M
(G_j = [q^j] of the state series of Lemma 26.1):
    E_0 = e_c,   E_h = - sum_{j=1..h} (-1)^j C'_j E_{h-j}     (C'_0 = I; Lemma 26.6),
computed level by level through the state vectors F_k = M E_k:  z_h(s) = sum_t sum_k (-1)^{h-k} G_{h-k}(s, t) F_k(t),
E_h = -M^T z_h.  At level h only the pairs (s, t) with lowest exponent <= h - kmin(t) contribute (kmin(t) = first k with
F_k(t) != 0); they are found by the edge bound (a proved lower bound, 26_pairs.c) and evaluated exactly by the C kernel
(dynamic programming over used-label masks, exact pruning at the threshold).  Nothing of size |S|^2 is stored.

Checks: E_h >= 0 (a necessary condition), types with E_U = 0, palindromicity of the computed levels when hmax = 2N
(Prop. 26.13), the cover's Ext polynomial = P(G/P) (Poincare polynomial of the minuscule flag variety, computed from the
heap: the rank generating function of the order ideals), comparison with 26_data/terms_CASE.json where it exists.

    python3 26_thresh.py CASE [--hmax H] [--threads 3] [--types canonfast|canon|canondfs|whole] [--out FILE] [--resume]
    (--resume: continue from the checkpoint FILE.partial.gz written after every level)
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
T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


def heap_poincare(case):
    """Poincare polynomial of G/P_omega in t^2-degrees: number of order ideals of the minuscule heap by size
    (Schubert cells), from the weight poset (each weight = an order ideal; size = height of omega - weight)"""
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


def load_types(case, name, which):
    iso = json.load(gzip.open(os.path.join(HERE, "26_data", "iso_%s.json.gz" % name), "rt"))
    known = [case.parse(min(v, key=lambda x: (len(W.runlens(case.parse(x))), x))) for v in iso["classes"]]
    combos = [{s: 1} for s in known]
    src = [None] * len(known)
    if which != "whole":
        paths = {"canonfast": "canonfast_%s.json.gz", "canon": "canon_%s.json", "canondfs": "canondfs_%s.json"}
        p = os.path.join(HERE, "26_data", paths[which] % name)
        d = json.load(gzip.open(p, "rt") if p.endswith(".gz") else open(p))
        if "whole" in d:
            assert [case.parse(x) for x in d["whole"]] == known
        for x in d["new"]:
            combos.append({case.parse(s): int(c) for s, c in x["combination"]})
            src.append(case.parse(x["source"]))
    return known, combos, src


def main():
    a = sys.argv[1:]
    name = a[0]
    case = W.Case(name)
    N = len(TM.heap_word(case))
    hmax = int(a[a.index("--hmax") + 1]) if "--hmax" in a else N
    threads = int(a[a.index("--threads") + 1]) if "--threads" in a else 3
    which = a[a.index("--types") + 1] if "--types" in a else "canonfast"
    out_path = a[a.index("--out") + 1] if "--out" in a else os.path.join(HERE, "26_data", "terms_%s.json" % name)
    known, combos, src = load_types(case, name, which)
    nT = len(combos)
    states = sorted(set(s for cb in combos for s in cb), key=lambda s: (s not in set(known), s))
    sidx = {s: i for i, s in enumerate(states)}
    nS = len(states)
    Mi, Mj, Mv = [], [], []
    for U, cb in enumerate(combos):
        for s, c in cb.items():
            Mi.append(sidx[s])
            Mj.append(U)
            Mv.append(c)
    Mi, Mj, Mv = np.array(Mi), np.array(Mj), np.array(Mv, dtype=np.float64)
    pred = W.PREDICTED_TYPES.get(name)
    log("%s: N = dim G/P = %d, levels h <= %d; %d types (%d whole + %d complements; simples %s); %d states" % (
        name, N, hmax, nT, len(known), nT - len(known), pred, nS))
    KN = KM.Kernel(case, threads=threads)
    enc = KN.encode(states)
    wid = KN.wids(enc)
    sh = enc[2]
    # run-pattern ids for the H-series 1/((1-q^2)^n R_s R_t)
    pats = {}
    rid = np.array([pats.setdefault(W.runlens(s), len(pats)) for s in states], dtype=np.int64)
    patlist = sorted(pats, key=lambda p: pats[p])
    nb = case.nblack
    # cover
    cs = TM.cover_state(case)
    encc = KN.encode([cs] + known)
    lowc, _ = KN.counts(encc, (np.zeros(len(known), dtype=np.int32), np.arange(1, len(known) + 1, dtype=np.int32)), 0)
    hit = [j for j in range(len(known)) if lowc[j] <= 0]          # Prop. 26.3 (whole states: lowest exponent 0 iff iso)
    assert len(hit) == 1
    c = hit[0]
    log("cover state %s -> type %d (%s)" % (case.fmt(cs), c, case.fmt(known[c])))
    E = np.zeros((hmax + 1, nT), dtype=np.int64)
    E[0, c] = 1
    F = np.zeros((hmax + 1, nS), dtype=np.float64)
    F[0] = np.bincount(Mi, weights=Mv * E[0][Mj], minlength=nS)
    stats = []
    h_start = 1
    if "--resume" in a and os.path.exists(out_path + ".partial.gz"):
        ck = json.load(gzip.open(out_path + ".partial.gz", "rt"))
        assert ck["case"] == name and ck["cover_type"] == c and len(ck["ext"]) == nT
        done = ck["levels_done"]
        for U in range(nT):
            for hh in range(min(done, hmax) + 1):
                E[hh, U] = ck["ext"][U][hh]
        for hh in range(1, min(done, hmax) + 1):
            F[hh] = np.bincount(Mi, weights=Mv * E[hh][Mj], minlength=nS)
        stats = ck["level_stats"]
        h_start = done + 1
        log("RESUMED from %s: levels 0..%d loaded (terms by h %s)" % (os.path.basename(out_path) + ".partial.gz", done,
                                                                    [int(x) for x in E[:done + 1].sum(axis=1)]))
    for h in range(h_start, hmax + 1):
        t1 = time.time()
        z = np.zeros(nS, dtype=np.float64)
        npairs = 0
        nfilt = 0
        # columns grouped by kmin
        kmin = np.full(nS, 10 ** 6, dtype=np.int64)
        for k in range(h - 1, -1, -1):
            kmin[F[k] != 0] = k
        for k0 in range(0, h):
            cols = np.nonzero(kmin == k0)[0]
            if not len(cols):
                continue
            theta = h - k0
            # all rows s against these columns: edge filter, then the exact kernel
            rb = max(1, min(4000, 60000 // len(cols)))
            for r0 in range(0, nS, rb):
                r1 = min(nS, r0 + rb)
                fi, fj = KN.filt(wid[r0:r1], wid[cols], sh[r0:r1], sh[cols], theta, rows_per_call=max(1, rb // 4))
                nfilt += len(fi)
                if not len(fi):
                    continue
                I = (fi + r0).astype(np.int32)
                J = cols[fj].astype(np.int32)
                EO = 8
                low, cnt = KN.counts(enc, (I, J), theta, eoff=-EO)
                assert (low >= -EO).all(), "exponent below the window"
                live = np.nonzero(low <= theta)[0]
                if not len(live):
                    continue
                I, J, cnt = I[live], J[live], cnt[live]
                npairs += len(live)
                # series S = cnt * H(q) per run-pattern pair; column x <-> exponent x - EO, up to theta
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
                # z(s) += sum_{k = k0..h-1} (-1)^{h-k} G_{h-k}(s, t) F_k(t)
                for k in range(k0, h):
                    j = h - k
                    contrib = ser[:, j + EO].astype(np.float64) * F[k][J]
                    if (-1) ** j < 0:
                        contrib = -contrib
                    z += np.bincount(I, weights=contrib, minlength=nS)
                if os.environ.get("THRESH_DEBUG"):
                    import subprocess
                    rssnow = int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())])) / 2 ** 20
                    log("   debug: h %d k0 %d rows %d-%d pairs %d rss %.3f GB" % (h, k0, r0, r1, len(I), rssnow))
        Eh = -np.bincount(Mj, weights=Mv * z[Mi], minlength=nT)
        assert np.allclose(Eh, np.rint(Eh)) and np.abs(Eh).max() < 2 ** 50
        E[h] = np.rint(Eh).astype(np.int64)
        F[h] = np.bincount(Mi, weights=Mv * E[h][Mj], minlength=nS)
        neg = int((E[h] < 0).sum())
        stats.append(dict(h=h, pairs_filtered=nfilt, pairs_exact=npairs, seconds=round(time.time() - t1, 1)))
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30
        log("level h = %d: terms %d (types %d), negative entries %d; edge-filtered pairs %d, exact pairs %d; max rss %.2f GB "
            "[%.0fs]" % (h, int(E[h].sum()), int((E[h] != 0).sum()), neg, nfilt, npairs, rss, time.time() - t1))
        assert neg == 0, "negative Ext coefficient: the types or the Cartan data are wrong"
        with gzip.open(out_path + ".partial.gz", "wt") as fh:          # checkpoint (levels 0..h)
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
    if hmax >= 2 * N:
        pal = all((E[h] == E[2 * N - h]).all() for h in range(N + 1))
        log("palindromic type by type (E_h = E_{2N-h}): %s; total summands %d" % (pal, int(tot[:2 * N + 1].sum())))
    else:
        # complete by palindromicity (Prop. 26.13; unconditional for the totals)
        full = [int(tot[h]) if h <= hmax else int(tot[2 * N - h]) for h in range(2 * N + 1)] if hmax >= N else None
        if full:
            log("terms by h completed by palindromicity: %s; total summands %d" % (full, sum(full)))
    zero = int((E.sum(axis=0) == 0).sum())
    log("types with E_U = 0 up to h = %d: %d" % (hmax, zero))
    # comparison with an existing terms file
    ref = os.path.join(HERE, "26_data", "terms_%s.json" % name)
    if os.path.exists(ref) and ref != out_path:
        d = json.load(open(ref))
        refE = {}
        for t in d["types"]:
            key = frozenset((case.parse(s), int(x)) for s, x in t["combination"])
            refE[key] = t["ext"][:hmax + 1]
        mine = {frozenset(cb.items()): [int(E[h, U]) for h in range(hmax + 1)] for U, cb in enumerate(combos)}
        same = sum(1 for k, v in mine.items() if k in refE and refE[k] == v)
        log("COMPARISON with %s: types matched by combination %d of %d, equal Ext polynomials (h <= %d) %d" % (
            os.path.basename(ref), sum(1 for k in mine if k in refE), nT, hmax, same))
    res = dict(case=name, source="26_thresh.py (column of C'(-t)^{-1} from the Cartan data of whole states and complements; "
                                  "no Cartan matrix stored, no KLRW product, no brane)",
               N=N, hmax=hmax, ntypes=nT, nwhole=len(known), cover=case.fmt(cs), cover_type=c,
               terms_by_h_computed=[int(x) for x in tot], terms_by_h_full=full,
               total_summands=(sum(full) if full else int(tot.sum())),
               cover_ext=cover_ext, poincare_G_P=P, level_stats=stats,
               types=[dict(member=(case.fmt(known[U]) if U < len(known) else None),
                           source=(case.fmt(src[U]) if src[U] is not None else None),
                           combination=[[case.fmt(s), int(x)] for s, x in combos[U].items()],
                           ext=[int(E[h, U]) for h in range(hmax + 1)]) for U in range(nT)])
    op = gzip.open(out_path, "wt") if out_path.endswith(".gz") else open(out_path, "w")
    json.dump(res, op)
    op.close()
    log("written %s" % out_path)


if __name__ == "__main__":
    main()
