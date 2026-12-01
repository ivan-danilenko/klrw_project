#!/usr/bin/env python3
"""
29 -- a family of known classes and exact low-degree pairings with arbitrary states, at scale (C kernel of 26_kern.py;
no KLRW product).

A class is b = sum_s rho_s(q) m_s with rho_s a PALINDROMIC Laurent polynomial (dict shift -> int); classes of 26
(whole states, complements) have rho_s in Z (shift 0 only).  Since every rho_s is palindromic,
    [q^e] <b_T, m_x> = sum_s sum_k rho_{s,k} [q^{e-k}] G_{s x}       (no bar needed).

    F = Family(case, classes)           classes = list of dicts {state: int or {shift: int}}
    F.q0(states)    -> sparse (len(states) x ncl) [q^0] <b_T, m_s>  (fast path: only valid if every family state and
                       every s has G free of negative degrees and every class is integral; asserted)
    F.series(states, emin, emax) -> (list over e = emin..emax of sparse matrices [q^e] <b_T, m_s>, lowest, npairs)
"""
import os
import sys
import gzip
import json
import time
import importlib

import numpy as np
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
W = importlib.import_module("26_whole")
KM = importlib.import_module("26_kern")
T0 = time.time()


def log(*a):
    import resource
    print("[%7.1fs]" % (time.time() - T0), *a, "{maxrss %.2f GB}" % (
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30), flush=True)


def load_canonfast(case, path):
    """26's format {whole, new: [{source, combination: [[state, int]]}]} + optional new_laurent: [{source,
    combination: [[state, {exp: coef}]]}] (29_shift.py)"""
    d = json.load(gzip.open(path, "rt")) if path.endswith(".gz") else json.load(open(path))
    fam = [{case.parse(s): 1} for s in d["whole"]]
    kind = ["whole"] * len(fam)
    for e in d["new"]:
        fam.append({case.parse(s): int(c) for s, c in e["combination"]})
        kind.append("compl")
    for e in d.get("new_laurent", []):
        fam.append({case.parse(s): {int(k): int(v) for k, v in p.items()} for s, p in e["combination"]})
        kind.append("laurent")
    return fam, kind


def as_laurent(b):
    return {s: (x if isinstance(x, dict) else {0: int(x)}) for s, x in b.items()}


class Family:
    def __init__(self, case, classes, threads=4, KN=None, split=True):
        self.case = case
        self.split = split
        self.KN = KN or KM.Kernel(case, threads=threads)
        self.classes = [as_laurent(b) for b in classes]
        st = sorted(set(s for b in self.classes for s in b))
        self.states = st
        self.idx = {s: i for i, s in enumerate(st)}
        self._buildM()
        self.enc = self.KN.encode(st)
        self.wid = self.KN.wids(self.enc)
        self.pats = {}
        self.rid = np.array([self.pats.setdefault(W.runlens(x), len(self.pats)) for x in st], dtype=np.int64)

    def _rids(self, states):
        return np.array([self.pats.setdefault(W.runlens(x), len(self.pats)) for x in states], dtype=np.int64)

    _SS = {}

    def sser(self, rs1, rs2, M=64):
        """1/((1-u)^n R_1(u) R_2(u)) up to u^M, cached (same series as 26_whole.Sseries; faster polynomial products)"""
        key = (rs1, rs2) if rs1 <= rs2 else (rs2, rs1)
        if key not in self._SS:
            den = np.zeros(M + 1, dtype=object)
            den[0] = 1
            def mul(a, b):
                out = np.zeros(M + 1, dtype=object)
                for i, x in enumerate(b):
                    if x:
                        out[i:] += x * a[:M + 1 - i]
                return out
            for _ in range(self.case.nblack):
                den = mul(den, [1, -1])
            for kk in rs1 + rs2:
                for j in range(1, kk + 1):
                    den = mul(den, [1] * j)
            inv = [0] * (M + 1)
            inv[0] = 1
            for m in range(1, M + 1):
                inv[m] = -sum(int(den[j]) * inv[m - j] for j in range(1, m + 1))
            self._SS[key] = inv
        return self._SS[key]

    def _ser(self, ridI, ridJ, cnt):
        """counts (exponent window starting at the kernel offset) -> series coefficients (times 1/((1-q^2)^n R R'))"""
        n = self.case.nblack
        patlist = sorted(self.pats, key=lambda p: self.pats[p])
        npat = len(patlist)
        key = ridI * npat + ridJ
        width = cnt.shape[1]
        out = np.zeros_like(cnt)
        for kk in np.unique(key):
            sel = np.nonzero(key == kk)[0]
            S = self.sser(patlist[kk // npat], patlist[kk % npat])[:width // 2 + 1]
            Tm = np.zeros((width, width))
            for j, sj in enumerate(S):
                if sj and 2 * j < width:
                    idx = np.arange(width - 2 * j)
                    Tm[idx, idx + 2 * j] = float(sj)
            res = cnt[sel].astype(np.float64) @ Tm
            assert np.abs(res).max(initial=0) < 2 ** 52
            out[sel] = np.rint(res).astype(np.int64)
        return out

    def _buildM(self):
        trip = {}
        for T, b in enumerate(self.classes):
            for s, p in b.items():
                for k, x in p.items():
                    if x:
                        trip.setdefault(k, ([], [], []))
                        trip[k][0].append(self.idx[s]); trip[k][1].append(T); trip[k][2].append(x)
        self.Ms = {k: sp.csr_matrix((np.array(v, dtype=np.int64), (r, c)), shape=(len(self.states), len(self.classes)))
                   for k, (r, c, v) in trip.items()}
        self.kmax = max([abs(k) for k in self.Ms] + [0])

    def add_class(self, b):
        """append a class (dict state -> int or {shift: int}); returns its index"""
        b = as_laurent(b)
        new = [s for s in b if s not in self.idx]
        if new:
            for s in new:
                self.idx[s] = len(self.states)
                self.states.append(s)
            e2 = self.KN.encode(new)
            self.enc = tuple(np.concatenate([a, b_]) for a, b_ in zip(self.enc, e2))
            self.wid = np.concatenate([self.wid, self.KN.wids(e2)])
            self.rid = np.concatenate([self.rid, self._rids(new)])
        self.classes.append(b)
        self._buildM()
        return len(self.classes) - 1

    def _pairs(self, states, thr):
        KN = self.KN
        encS = KN.encode(states)
        widS = KN.wids(encS)
        fi, fj = KN.filt(widS, self.wid, encS[2], self.enc[2], thr, rows_per_call=200)
        enc = tuple(np.concatenate([a, b]) for a, b in zip(self.enc, encS))
        return enc, fi, fj

    def q0(self, states, chunk=2_000_000, block=4000):
        """[q^0] <b_T, m_s> for all classes T, as a sparse (len(states) x ncl) int matrix (candidates in blocks)"""
        if self.kmax:
            mats, low, n = self.series(states, 0, 0)
            return mats[0], n
        if len(states) > block:
            parts, ntot = [], 0
            for b0 in range(0, len(states), block):
                Gp, npp = self.q0(states[b0:b0 + block], chunk, block)
                parts.append(Gp)
                ntot += npp
            return sp.vstack(parts).tocsr(), ntot
        enc, fi, fj = self._pairs(states, 0)
        nF = len(self.states)
        rows, cols, vals = [], [], []
        for c0 in range(0, len(fi), chunk):
            i, j = fi[c0:c0 + chunk], fj[c0:c0 + chunk]
            low, cnt = self.KN.counts(enc, (j, i + nF), 0, eoff=0)
            assert (low >= 0).all(), "negative exponent between a family state and a candidate"
            nz = np.nonzero(cnt[:, 0])[0]
            rows.append(i[nz]); cols.append(j[nz]); vals.append(cnt[nz, 0])
        G = sp.csr_matrix((np.concatenate(vals) if vals else np.zeros(0, dtype=np.int64),
                           (np.concatenate(rows) if rows else np.zeros(0, dtype=np.int64),
                            np.concatenate(cols) if cols else np.zeros(0, dtype=np.int64))),
                          shape=(len(states), nF))
        return (G @ self.Ms[0]).tocsr(), len(fi)

    def _subs(self):
        """two sub-families: the integral classes (window not widened) and the classes with Laurent coefficients"""
        if getattr(self, "_subcache", None) is not None and self._subcache[0] == len(self.classes):
            return self._subcache[1]
        I0 = [T for T, b in enumerate(self.classes) if all(set(p) == {0} for p in b.values())]
        IL = [T for T in range(len(self.classes)) if T not in set(I0)]
        F0 = Family(self.case, [self.classes[T] for T in I0], KN=self.KN, split=False)
        FL = Family(self.case, [self.classes[T] for T in IL], KN=self.KN, split=False)
        n = len(self.classes)
        P0 = sp.csr_matrix((np.ones(len(I0), dtype=np.int64), (np.arange(len(I0)), I0)), shape=(len(I0), n))
        PL = sp.csr_matrix((np.ones(len(IL), dtype=np.int64), (np.arange(len(IL)), IL)), shape=(len(IL), n))
        self._subcache = (n, (F0, FL, P0, PL))
        return self._subcache[1]

    def series(self, states, emin, emax, chunk=500_000, block=4000):
        """[q^e] <b_T, m_s> for e = emin..emax (exact), list of sparse matrices (len(states) x ncl)"""
        if self.kmax and self.split:
            F0, FL, P0, PL = self._subs()
            o0, l0, n0 = F0.series(states, emin, emax, chunk, block)
            oL, lL, nL = FL.series(states, emin, emax, chunk, block)
            return [(x @ P0 + y @ PL).tocsr() for x, y in zip(o0, oL)], min(l0, lL), n0 + nL
        if len(states) > block:
            outs, lows, ns = None, [], 0
            for b0 in range(0, len(states), block):
                o, lw, n = self.series(states[b0:b0 + block], emin, emax, chunk, block)
                outs = [[x] for x in o] if outs is None else [a + [x] for a, x in zip(outs, o)]
                lows.append(lw); ns += n
            return [sp.vstack(x).tocsr() for x in outs], min(lows), ns
        km = self.kmax
        lo, hi = emin - km, emax + km
        enc, fi, fj = self._pairs(states, hi)
        nF = len(self.states)
        ridS = self._rids(states)
        acc = [[[], [], []] for _ in range(hi - lo + 1)]
        lowest = 10 ** 6
        for c0 in range(0, len(fi), chunk):
            i, j = fi[c0:c0 + chunk], fj[c0:c0 + chunk]
            EO = lo - 2 * km - 4                # kernel window (exponents below lo still feed the series above lo)
            low, cnt = self.KN.counts(enc, (j, i + nF), hi, eoff=EO)
            if len(low) and low.min() < EO:     # rare: widen the window for this chunk and recompute
                EO = int(low.min()) - 2
                low, cnt = self.KN.counts(enc, (j, i + nF), hi, eoff=EO)
            assert (low >= EO).all(), "pair below the kernel window"
            S = self._ser(self.rid[j], ridS[i], cnt)
            lowest = min(lowest, int(low.min()) if len(low) else lowest)
            for e in range(lo, hi + 1):
                v = S[:, e - EO]
                nz = np.nonzero(v)[0]
                acc[e - lo][0].append(i[nz]); acc[e - lo][1].append(j[nz]); acc[e - lo][2].append(v[nz])
        Gs = []
        for e in range(lo, hi + 1):
            r, c, v = acc[e - lo]
            Gs.append(sp.csr_matrix((np.concatenate(v) if v else np.zeros(0, dtype=np.int64),
                                     (np.concatenate(r) if r else np.zeros(0, dtype=np.int64),
                                      np.concatenate(c) if c else np.zeros(0, dtype=np.int64))), shape=(len(states), nF)))
        out = []
        for e in range(emin, emax + 1):
            tot = None
            for k, Mk in self.Ms.items():
                f = e - k
                if lo <= f <= hi:
                    t = Gs[f - lo] @ Mk
                    tot = t if tot is None else tot + t
            out.append((tot if tot is not None else sp.csr_matrix((len(states), len(self.classes)), dtype=np.int64)).tocsr())
        return out, lowest, len(fi)
