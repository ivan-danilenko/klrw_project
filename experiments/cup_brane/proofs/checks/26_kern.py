#!/usr/bin/env python3
"""
26 (round 2) -- python side of the C kernel 26_pairs.c: exact truncated series G_{st}(q) of Lemma 26.1 for many pairs of
states, by dynamic programming over the used-label masks (no enumeration of bijections), and a cheap lower bound for their
lowest exponent (the "edge bound").  No KLRW product.

    python3 26_kern.py selftest CASE [NPAIRS]     compare with 26_terms.Pairing.series (vectorised enumeration) on random
                                                 pairs of type states; check edge bound <= lowest exponent; timing
"""
import os
import sys
import time
import ctypes
import itertools
import importlib
import subprocess
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
W = importlib.import_module("26_whole")
SCR = "/private/tmp/claude-501/-Users-marco-Documents--research-klrw-project/74b900cf-f14a-404c-8ada-376dc11468cc/scratchpad"
T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


_LIB = None
_LOCK = threading.Lock()


def lib():
    """compile the C kernel once per source version.  The source of record is 26_pairs_c_source.txt (tracked; the repository
    ignores *.c, so 26_pairs.c is only a convenience copy).  It is copied to the scratchpad as a .c file and compiled with the
    system compiler:  /usr/bin/clang -O3 -shared -fPIC -o lib26pairs.dylib 26_pairs.c   (no package is installed; the conda
    clang of the sage environment cannot link against this SDK, Apple's /usr/bin/clang can)."""
    global _LIB
    with _LOCK:
        if _LIB is None:
            import hashlib
            txt = open(os.path.join(HERE, "26_pairs_c_source.txt")).read()
            tag = hashlib.sha1(txt.encode()).hexdigest()[:12]
            os.makedirs(SCR, exist_ok=True)
            src = os.path.join(SCR, "26_pairs_%s.c" % tag)
            so = os.path.join(SCR, "lib26pairs_%s.dylib" % tag)
            if not os.path.exists(so):
                open(src, "w").write(txt)
                subprocess.check_call(["/usr/bin/clang", "-O3", "-shared", "-fPIC", "-o", so, src])
            _LIB = ctypes.CDLL(so)
            P = ctypes.c_void_p
            _LIB.pair_series.argtypes = [ctypes.c_int, P, P, ctypes.c_int, P, P, P, ctypes.c_int64, P, P, P,
                                         ctypes.c_int32, ctypes.c_int32, P, P]
            _LIB.pair_series.restype = ctypes.c_int
            _LIB.edge_bound.argtypes = [ctypes.c_int, P, P, P, P, P, ctypes.c_int64, ctypes.c_int64, P]
            _LIB.edge_filter.argtypes = [ctypes.c_int, P, P, P, P, P, P, P, ctypes.c_int64, ctypes.c_int64,
                                         ctypes.c_int32, P, P, ctypes.c_int64, ctypes.c_int, P, P]
            _LIB.edge_filter.restype = ctypes.c_int64
    return _LIB


def ptr(a):
    # plain address (ndarray.ctypes.data_as creates a reference cycle that delays freeing the array until the next GC);
    # the caller keeps the array alive during the call
    return ctypes.c_void_p(a.ctypes.data)


class Kernel:
    """labels as 26_whole.Labels; classes: the black colours (sorted), then the two reds"""

    def __init__(self, case, threads=4):
        self.case = case
        self.Lb = Lb = W.Labels(case)
        self.L = Lb.L
        cols = sorted(case.ncol)
        self.ktok = [c for c in cols] + [case.reds[0], case.reds[1]]
        self.K = len(self.ktok)
        kid = {("b", c): i for i, c in enumerate(cols)}
        kid[("r", 0)] = self.K - 2
        kid[("r", 1)] = self.K - 1
        self.cls = np.array([kid[("b", l[1])] if l[0] == "b" else kid[l] for l in Lb.labels], dtype=np.int8)
        D = np.zeros((self.K, self.K), dtype=np.int8)
        for a in range(self.K):
            for b in range(self.K):
                if a == b:
                    D[a, b] = -2 if a < self.K - 2 else 0
                elif a >= self.K - 2 and b >= self.K - 2:
                    D[a, b] = 0
                else:
                    D[a, b] = case.d(self.ktok[a], self.ktok[b])
        self.D = D
        self.mult = Counter(int(k) for k in self.cls)
        self.threads = threads
        self.pool = ThreadPoolExecutor(threads) if threads > 1 else None     # persistent: malloc caches are per thread
        self._edges()

    # ------------------------------------------------------------------ encoding
    def encode(self, states):
        n = len(states)
        L = self.L
        pos = np.zeros((n, L), dtype=np.int8)
        seq = np.zeros((n, L), dtype=np.int8)
        sh = np.zeros(n, dtype=np.int32)
        lid = self.Lb.lid
        ci = {c: i for i, c in enumerate(self.ktok)}
        for si, s in enumerate(states):
            cnt = Counter()
            rj = 0
            for p_, x in enumerate(s):
                if x > 0:
                    pos[si, lid[("b", x, cnt[x])]] = p_
                    cnt[x] += 1
                else:
                    pos[si, lid[("r", rj)]] = p_
                    rj += 1
                seq[si, p_] = ci[x] if x > 0 else (self.K - 2 if x == self.case.reds[0] and rj == 1 else self.K - 1)
            sh[si] = W.Nruns(s)
        return pos, seq, sh

    # ------------------------------------------------------------------ exact counts
    def counts(self, enc, pairs, thr, eoff=-8, outw=None):
        """enc = encode(states); pairs = (I, J) int arrays; thr = int or array.  Returns (lowest, C) with C[k, e - eoff] =
        number of bijections s_I[k] -> s_J[k] with exponent e = deg + N_s + N_t, for eoff <= e <= thr[k]"""
        pos, seq, sh = enc
        I = np.ascontiguousarray(pairs[0], dtype=np.int32)
        J = np.ascontiguousarray(pairs[1], dtype=np.int32)
        n = len(I)
        thr = np.broadcast_to(np.asarray(thr, dtype=np.int32), (n,)).copy()
        if outw is None:
            outw = int(thr.max()) - eoff + 1 if n else 1
        low = np.zeros(n, dtype=np.int32)
        out = np.zeros((n, outw), dtype=np.int64)
        lb = lib()
        chunks = [(a, min(n, a + max(1, n // (4 * self.threads) + 1))) for a in range(0, n, max(1, n // (4 * self.threads) + 1))]

        def work(ab):
            a, b = ab
            r = lb.pair_series(self.L, ptr(self.cls), ptr(self.D), self.K, ptr(pos), ptr(seq), ptr(sh), b - a,
                               ptr(I[a:]), ptr(J[a:]), ptr(thr[a:]), eoff, outw, ptr(low[a:]), ptr(out[a:]))
            assert r == 0, "kernel capacity exceeded"
        if self.pool is not None and len(chunks) > 1:
            list(self.pool.map(work, chunks))
        else:
            for ab in chunks:
                work(ab)
        return low, out

    def series(self, states, enc, pairs, thr, eoff=-8):
        """exact [q^e] G_{st} for eoff <= e <= thr (Lemma 26.1: counts times 1/((1-q^2)^n R_s R_t)); returns (low, S)"""
        low, cnt = self.counts(enc, pairs, thr, eoff)
        I, J = np.asarray(pairs[0]), np.asarray(pairs[1])
        n = self.case.nblack
        width = cnt.shape[1]
        if not hasattr(self, "_rid") or self._rid[0] is not states:
            pats = {}
            rid = np.array([pats.setdefault(W.runlens(s), len(pats)) for s in states], dtype=np.int64)
            self._rid = (states, rid, sorted(pats, key=lambda p: pats[p]))
        _, rid, patlist = self._rid
        npat = len(patlist)
        key = rid[I] * npat + rid[J]
        out = np.zeros_like(cnt)
        M = width // 2 + 1
        for kk in np.unique(key):
            sel = np.nonzero(key == kk)[0]
            S = W.Sseries(n, patlist[kk // npat], patlist[kk % npat], M)
            src = cnt[sel]
            acc = np.zeros_like(src)
            for j, sj in enumerate(S):
                if sj == 0 or 2 * j >= width:
                    continue
                acc[:, 2 * j:] += sj * src[:, :width - 2 * j]
            out[sel] = acc
        return low, out

    # ------------------------------------------------------------------ edge bound
    def _edges(self):
        """class edges with D = 1; per edge the table of minima of cross - 2 lam_k inv_k - 2 lam_k' inv_k' over the
        restricted bijections, indexed by the two-letter subwords of s and t"""
        K = self.K
        E = [(a, b) for a in range(K) for b in range(a + 1, K) if self.D[a, b] == 1]
        deg = Counter()
        for a, b in E:
            deg[a] += 1
            deg[b] += 1
        for k in range(K - 2):
            assert self.mult[k] < 2 or deg[k] >= 1
        self.edges = E
        self.tabs, self.wordid = [], []
        for (a, b) in E:
            ma, mb = self.mult[a], self.mult[b]
            words = sorted(set(itertools.permutations([0] * ma + [1] * mb)))
            wid = {w: i for i, w in enumerate(words)}
            la = 1.0 / deg[a] if a < K - 2 else 0.0
            lbm = 1.0 / deg[b] if b < K - 2 else 0.0
            T = np.zeros((len(words), len(words)))
            for i, ws in enumerate(words):
                ps = [[p for p, x in enumerate(ws) if x == 0], [p for p, x in enumerate(ws) if x == 1]]
                for j, wt in enumerate(words):
                    pt = [[p for p, x in enumerate(wt) if x == 0], [p for p, x in enumerate(wt) if x == 1]]
                    best = 1e9
                    for sa in itertools.permutations(range(ma)):
                        for sb in itertools.permutations(range(mb)):
                            src = [(ps[0][i_], pt[0][sa[i_]], 0) for i_ in range(ma)] + \
                                  [(ps[1][i_], pt[1][sb[i_]], 1) for i_ in range(mb)]
                            v = 0.0
                            for x in range(len(src)):
                                for y in range(x + 1, len(src)):
                                    if (src[x][0] - src[y][0]) * (src[x][1] - src[y][1]) < 0:
                                        if src[x][2] != src[y][2]:
                                            v += 1
                                        else:
                                            v -= 2 * (la if src[x][2] == 0 else lbm)
                            best = min(best, v)
                    T[i, j] = best
            self.tabs.append(T)
            self.wordid.append(wid)
        self.tabsize = np.array([t.shape[0] for t in self.tabs], dtype=np.int32)
        self.taboff = np.cumsum([0] + [t.size for t in self.tabs[:-1]]).astype(np.int64)
        self.tabcat = np.concatenate([t.ravel() for t in self.tabs])

    def wids(self, enc):
        pos, seq, sh = enc
        n = len(seq)
        out = np.zeros((n, len(self.edges)), dtype=np.int32)
        for e, (a, b) in enumerate(self.edges):
            wid = self.wordid[e]
            for i in range(n):
                w = tuple(0 if x == a else 1 for x in seq[i] if x == a or x == b)
                out[i, e] = wid[w]
        return out

    def filt(self, wid_s, wid_t, sh_s, sh_t, thr, rows_per_call=2000, inv_s=None, inv_t=None):
        """all pairs (i, j) whose edge bound for the lowest exponent is <= thr (threaded over row blocks); optionally
        also inv_s[i] >= inv_t[j] entrywise"""
        lb = lib()
        nr = 0 if inv_s is None else inv_s.shape[1]
        is_ = np.ascontiguousarray(inv_s if nr else np.zeros((1, 1)), dtype=np.int16)
        it_ = np.ascontiguousarray(inv_t if nr else np.zeros((1, 1)), dtype=np.int16)
        ws = np.ascontiguousarray(wid_s, dtype=np.int32)
        wt = np.ascontiguousarray(wid_t, dtype=np.int32)
        ss = np.ascontiguousarray(sh_s, dtype=np.int32)
        st = np.ascontiguousarray(sh_t, dtype=np.int32)
        blocks = [(a, min(len(ws), a + rows_per_call)) for a in range(0, len(ws), rows_per_call)]

        def work(ab):
            a, b = ab
            args = (len(self.edges), ptr(self.tabsize), ptr(self.taboff), ptr(self.tabcat), ptr(ws[a:]), ptr(wt),
                    ptr(ss[a:]), ptr(st), b - a, len(wt), int(thr))
            tail = (nr, ptr(is_[a:] if nr else is_), ptr(it_))
            dummy = np.zeros(1, dtype=np.int32)
            n = lb.edge_filter(*args, ptr(dummy), ptr(dummy), 0, *tail)          # count first, then fill
            oi = np.empty(max(n, 1), dtype=np.int32)
            oj = np.empty(max(n, 1), dtype=np.int32)
            n2 = lb.edge_filter(*args, ptr(oi), ptr(oj), n, *tail)
            assert n2 == n
            oi += a
            return oi[:n], oj[:n]
        res = list(self.pool.map(work, blocks)) if self.pool is not None else [work(ab) for ab in blocks]
        if not res:
            return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32)
        return np.concatenate([r[0] for r in res]), np.concatenate([r[1] for r in res])

    def bound(self, wid_s, wid_t, sh_s, sh_t):
        """lower bound (integer, ceil) for the lowest exponent, matrix (len s) x (len t)"""
        out = np.zeros((len(wid_s), len(wid_t)))
        lib().edge_bound(len(self.edges), ptr(self.tabsize), ptr(self.taboff), ptr(self.tabcat),
                         ptr(np.ascontiguousarray(wid_s)), ptr(np.ascontiguousarray(wid_t)), len(wid_s), len(wid_t),
                         ptr(out))
        return np.ceil(out - 1e-9).astype(np.int64) + sh_s[:, None] + sh_t[None, :]


def selftest(name, npairs=3000):
    import json
    case = W.Case(name)
    TM = importlib.import_module("26_terms")
    terms = json.load(open(os.path.join(HERE, "26_data", "terms_%s.json" % name)))
    states = sorted(set(case.parse(s) for t in terms["types"] for s, _ in t["combination"]))
    log("%s: %d states of the types" % (name, len(states)))
    KN = Kernel(case)
    enc = KN.encode(states)
    rnd = np.random.RandomState(1)
    I = rnd.randint(0, len(states), npairs)
    J = rnd.randint(0, len(states), npairs)
    I[:200] = J[:200]
    hmax = 12
    t1 = time.time()
    low, S = KN.series(states, enc, (I, J), hmax)
    t2 = time.time()
    log("kernel: %d pairs, threshold %d, %.1f us per pair (wall, %d threads)" % (npairs, hmax, 1e6 * (t2 - t1) / npairs,
                                                                               KN.threads))
    PR = TM.Pairing(case)
    bad = badlow = 0
    t3 = time.time()
    for k in range(0, npairs, 100):
        for kk in range(k, min(npairs, k + 100)):
            pass
    # reference: Pairing.series pair by pair (vectorised over bijections)
    ref_low = []
    for k in range(npairs):
        e0, arr = PR.series([states[I[k]]], [states[J[k]]], hmax)
        r = np.zeros(hmax + 9, dtype=np.int64)
        for e in range(max(e0, -8), hmax + 1):
            r[e + 8] = arr[0, 0, e - e0]
        if (r != S[k, :hmax + 9]).any():
            bad += 1
        if e0 != low[k]:
            badlow += 1
    t4 = time.time()
    log("reference (26_terms.Pairing, per pair): %.0f us per pair; series differ at %d pairs, lowest exponent at %d" % (
        1e6 * (t4 - t3) / npairs, bad, badlow))
    wid = KN.wids(enc)
    B = KN.bound(wid, wid, enc[2], enc[2])
    bb = B[I, J]
    log("edge bound: violations (bound > lowest) %d; bound == lowest at %d of %d; mean gap %.2f" % (
        int((bb > low).sum()), int((bb == low).sum()), npairs, float((low - bb).mean())))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "selftest":
        selftest(a[1], int(a[2]) if len(a) > 2 else 3000)
