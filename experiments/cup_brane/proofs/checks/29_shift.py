#!/usr/bin/env python3
"""
29 -- the triangular recipe for candidates whose G_ss HAS negative degrees (shifted summands), against a known family.

For a candidate state s with lowest(G_ss) = -2K:  m_s = sum_V c_V(q) b_V, c_V in N[q, q^-1] palindromic (positivity, (S)).
If every UNKNOWN type occurs in m_s only in degree 0 (true for a leading state whose higher labels are all known: then the
unknown part is b_U(label) alone), the known multiplicities are determined by the pairings g_T = <b_T, m_s> in degrees
<= 0 ("level algorithm"):  for k = K..1:  c_{T,-k} = [q^-k] g_T  (current g),  g <- g - sum_V c_{V,-k} q^-k C'_{.V};
then c_{T,0} = [q^0] g_T  (C' = I + q N, the unknown part contributes only in degrees >= 1).  The residual
r = m_s - sum_T c_T(q) b_T (c_T completed palindromically) is then sum_U a_U b_U over the unknown types.
CERTIFICATE (Lemma 26.7: positivity + (S), r is bar-invariant and integral): if [q^e]<r, r> = 0 for e < 0 and = 1 for
e = 0, then r = +-b_U for a type U; the sign is + iff [q^{<=0}]<r, m_s> has a positive coefficient (it is <b_U, m_s>);
and U is new because [q^{<=0}]<b_T, r> = 0 for every known T by construction.  The certificate does not depend on the
"degree 0 unknowns" assumption: a polluted extraction only fails the norm test.

    python3 29_shift.py CASE --family PATH --cand PATH [--out PATH] [--maxK 8] [--threads 4]
    (--cand: json {"left": [{"state"|"source": ...}, ...]}; candidates are processed in the given order, the loop
     restarts after every new class; the output adds the new classes, with Laurent coefficients, to the family:
     canonfast format + "new_laurent": [{source, combination: [[state, {exp: coef}], ...]}])
"""
import os
import sys
import gzip
import json
import time
import importlib
from collections import Counter, defaultdict

import numpy as np
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
W = importlib.import_module("26_whole")
FM = importlib.import_module("29_fam")
log = FM.log


class Shift:
    """columns of C' are cached as numpy arrays: cols[V] = (deg, [(idx, val) for e = 1..deg]) with
    [q^e] <b_T, b_V> = val at T = idx"""

    def __init__(self, F):
        self.F = F
        self.cols = {}

    def _colrows_many(self, Fam, Vs, deg, offset=0, classes=None):
        """[q^e] <b_T, b_V> for the classes T of Fam (indices + offset), e = 1..deg, for every V in Vs (classes of
        self.F unless `classes` given); one series call for all their states"""
        classes = classes if classes is not None else self.F.classes
        sts = sorted(set(s for V in Vs for s in classes[V]))
        if not sts:
            return {V: [(np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)) for _ in range(deg)] for V in Vs}
        pos = {s: i for i, s in enumerate(sts)}
        jm = max(abs(j) for V in Vs for p in classes[V].values() for j in p)
        lo = -jm
        mats, low, _ = Fam.series(sts, lo, deg + jm)
        mats = [m.tocsr() for m in mats]
        out = {}
        for V in Vs:
            b = classes[V]
            rows = []
            for e in range(1, deg + 1):
                acc = None
                for st, p in b.items():
                    for j, x in p.items():
                        r = mats[e - j - lo].getrow(pos[st])
                        acc = x * r if acc is None else acc + x * r
                acc = acc.tocoo() if acc is not None else None
                if acc is None or acc.nnz == 0:
                    rows.append((np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)))
                else:
                    keep = acc.data != 0
                    rows.append((acc.col[keep].astype(np.int64) + offset, acc.data[keep].astype(np.int64)))
            out[V] = rows
        return out

    def prefetch(self, Vs, deg, chunk=3000):
        need = [V for V in set(Vs) if not (V in self.cols and self.cols[V][0] >= deg)]
        for c0 in range(0, len(need), chunk):
            part = need[c0:c0 + chunk]
            got = self._colrows_many(self.F, part, deg)
            for V, rows in got.items():
                self.cols[V] = (deg, rows)

    def extend_cols(self, U):
        """after class U was appended to the family: add the entries T = U to every cached column"""
        FU = FM.Family(self.F.case, [self.F.classes[U]], KN=self.F.KN)
        by_deg = defaultdict(list)
        for V, (deg, rows) in self.cols.items():
            by_deg[deg].append(V)
        for deg, Vs in by_deg.items():
            for c0 in range(0, len(Vs), 3000):
                part = Vs[c0:c0 + 3000]
                extra = self._colrows_many(FU, part, deg, offset=U)
                for V in part:
                    rows = self.cols[V][1]
                    for e in range(deg):
                        i2, v2 = extra[V][e]
                        if len(i2):
                            rows[e] = (np.concatenate([rows[e][0], i2]), np.concatenate([rows[e][1], v2]))

    def col(self, V, deg):
        if not (V in self.cols and self.cols[V][0] >= deg):
            self.prefetch([V], deg)
        return self.cols[V][1][:deg]

    def decompose(self, s, K):
        """c_T (dict T -> {e: c}, palindromic) by the level algorithm; g = dense vectors over the classes, degrees -K..K"""
        F = self.F
        n = len(F.classes)
        mats, low, _ = F.series([s], -K - 1, K)
        assert mats[0].nnz == 0 or not mats[0].data.any(), "class-level pairing below -K: increase K"
        g = [np.asarray(mats[e + K + 1].todense()).ravel().astype(np.int64) for e in range(-K, K + 1)]
        gcur = [x.copy() for x in g[:K + 1]]
        c = defaultdict(dict)
        for k in range(K, 0, -1):
            lev = np.nonzero(gcur[K - k])[0]
            if not len(lev):
                continue
            self.prefetch(lev.tolist(), k)
            for V in lev.tolist():
                x = int(gcur[K - k][V])
                c[V][-k] = x
                rows = self.cols[V][1]
                for i in range(1, k + 1):
                    idx, val = rows[i - 1]
                    if len(idx):
                        gcur[K - k + i][idx] -= x * val
        for T in np.nonzero(gcur[K])[0].tolist():
            c[T][0] = int(gcur[K][T])
        out = {}
        for T, p in c.items():
            q = {e: x for e, x in p.items() if x}
            for e, x in list(q.items()):
                if e < 0:
                    q[-e] = x
            if q:
                out[T] = q
        return out, g

    def norm_le0(self, c, g, K, Gss):
        """[q^e] <r, r> for e = -2K..0, r = m_s - sum c_T b_T:  <r,r> = G_ss - 2 sum_T c_T g_T + sum_{T,V} c_T c_V C'_TV"""
        out = np.zeros(2 * K + 1, dtype=np.int64)            # index e + 2K
        for e in range(-2 * K, 1):
            out[e + 2 * K] += Gss.get(e, 0)
        for T, p in c.items():
            for a_, x in p.items():
                for e in range(-2 * K, 1):
                    f = e - a_
                    if -K <= f <= K:
                        out[e + 2 * K] -= 2 * x * int(g[f + K][T])
        for T, p in c.items():
            for a_, x in p.items():
                for b_, y in p.items():
                    if -2 * K <= a_ + b_ <= 0:
                        out[a_ + b_ + 2 * K] += x * y
        n = len(self.F.classes)
        cd = {}
        for T, p in c.items():
            for a_, x in p.items():
                if a_ not in cd:
                    cd[a_] = np.zeros(n, dtype=np.int64)
                cd[a_][T] = x
        self.prefetch(list(c), 2 * K)
        for V, pv in c.items():
            rows = self.cols[V][1]
            for i in range(1, 2 * K + 1):
                idx, val = rows[i - 1]
                if not len(idx):
                    continue
                for a_, vec in cd.items():
                    sa = int(vec[idx] @ val)
                    if not sa:
                        continue
                    for b_, z in pv.items():
                        e = a_ + b_ + i
                        if -2 * K <= e <= 0:
                            out[e + 2 * K] += z * sa
        return out

    def residual(self, s, c):
        """r = m_s - sum_T c_T(q) b_T as dict state -> {exp: coef}"""
        r = defaultdict(lambda: defaultdict(int))
        r[s][0] += 1
        for T, p in c.items():
            for st, xp in self.F.classes[T].items():
                for e0, x in xp.items():
                    for e, y in p.items():
                        r[st][e0 + e] -= x * y
        out = {}
        for st, p in r.items():
            q = {e: x for e, x in p.items() if x}
            if q:
                out[st] = q
        return out

    def pair_series(self, A, B, emin, emax):
        """<a, b> for Laurent combinations of states a = A, b = B (dict state -> {exp: coef}); degrees emin..emax;
        <q^i m_u, q^j m_v> = q^{j-i} G_uv"""
        F = self.F
        KN = F.KN
        sa, sb = list(A), list(B)
        allst = sa + sb
        enc = KN.encode(allst)
        I, J = np.meshgrid(np.arange(len(sa)), np.arange(len(sa), len(allst)), indexing="ij")
        I, J = I.ravel(), J.ravel()
        ea = [e for p in A.values() for e in p]
        eb = [e for p in B.values() for e in p]
        lo_need = emin - max(eb) + min(ea)
        hi_need = emax - min(eb) + max(ea)
        out = np.zeros(emax - emin + 1, dtype=np.int64)
        EO = min(lo_need, -24)
        for c0 in range(0, len(I), 400000):
            ii, jj = I[c0:c0 + 400000], J[c0:c0 + 400000]
            low, S = KN.series(allst, enc, (ii, jj), hi_need, eoff=EO)
            assert (low >= EO).all()
            for k in range(len(ii)):
                pa, pb = A[allst[ii[k]]], B[allst[jj[k]]]
                row = S[k]
                if not row.any():
                    continue
                for i_, x in pa.items():
                    for j_, y in pb.items():
                        sh = j_ - i_
                        for e in range(emin, emax + 1):
                            f = e - sh
                            if EO <= f <= hi_need:
                                out[e - emin] += x * y * int(row[f - EO])
        return out


def main():
    a = sys.argv[1:]
    name = a[0]
    case = W.Case(name)
    fpath = a[a.index("--family") + 1]
    fam, kind = FM.load_canonfast(case, fpath)
    raw = json.load(gzip.open(fpath, "rt")) if fpath.endswith(".gz") else json.load(open(fpath))
    lam = raw.get("new_laurent", [])
    threads = int(a[a.index("--threads") + 1]) if "--threads" in a else 4
    maxK = int(a[a.index("--maxK") + 1]) if "--maxK" in a else 8
    F = FM.Family(case, fam, threads=threads)
    SH = Shift(F)
    cj = json.load(open(a[a.index("--cand") + 1]))
    cand = [case.parse(r["state"] if "state" in r else r["source"]) for r in cj["left"]]
    KN = F.KN
    enc = KN.encode(cand)
    ar = np.arange(len(cand))
    low, S = KN.series(cand, enc, (ar, ar), 0, eoff=-40)
    Ks = [int(-l // 2) if l < 0 else 0 for l in low]
    pred = W.PREDICTED_TYPES[name]
    log("%s: family %d; %d candidates; K by candidate %s" % (name, len(fam), len(cand), dict(Counter(Ks))))
    newl = []
    done = set()
    if "--start" in a:                       # candidates before START were screened to residual 0 in an earlier run
        done |= set(range(int(a[a.index("--start") + 1])))
    if "--skipfile" in a:                    # "done" indices of an earlier (partial) output
        done |= set(json.load(gzip.open(a[a.index("--skipfile") + 1], "rt")).get("done", []))
    maxcols = int(a[a.index("--maxcols") + 1]) if "--maxcols" in a else 12000
    res_rows = []
    outp = a[a.index("--out") + 1] if "--out" in a else None

    def save(final=False):
        if not outp:
            return
        res = dict(case=name, nwhole=raw["nwhole"], whole=raw["whole"],
                   new=raw["new"] + [dict(source=x["source"], combination=[[st, int(p["0"])] for st, p in x["combination"]])
                                     for x in newl if x["integral"]],
                   new_laurent=lam + [x for x in newl if not x["integral"]], shift_rows=res_rows if final else [],
                   done=sorted(done), final=final)
        with gzip.open(outp + ("" if final else ".partial.gz"), "wt") as fh:
            json.dump(res, fh)
    progress = True
    while progress:
        progress = False
        for i, s in enumerate(cand):
            if i in done or Ks[i] > maxK:
                continue
            if i % 500 == 0:
                log("   at candidate %d of %d; new so far %d; done %d; columns cached %d" % (
                    i, len(cand), len(newl), len(done), len(SH.cols)))
                save()
            if len(SH.cols) > maxcols:
                SH.cols = {}                 # bound the memory of the column cache
            K = max(Ks[i], 1)
            c, g = SH.decompose(s, K)
            r = SH.residual(s, c)
            if not r:
                done.add(i)
                res_rows.append(dict(state=case.fmt(s), K=Ks[i], result="residual 0"))
                continue
            Gss = {e: int(S[i, e + 40]) for e in range(-40, 1) if S[i, e + 40]}
            # screen: [q^e] <r, m_s> = G_ss - sum_T c_T g_T, e <= 0 (no columns needed).  If r = sum a_U b_U (a >= 0,
            # unknown types in degree 0) then [q^0] <r, m_s> >= sum a_U^2; zero means r = 0 in that case.  Skipping a
            # candidate is always sound (it can only cost completeness, which the final count checks).
            rm = np.zeros(K + 1, dtype=np.int64)
            for e in range(-K, 1):
                rm[e + K] = Gss.get(e, 0)
            for T, p in c.items():
                for a_, x in p.items():
                    for e in range(-K, 1):
                        f = e - a_
                        if -K <= f <= K:
                            rm[e + K] -= x * int(g[f + K][T])
            if not rm.any():
                done.add(i)
                res_rows.append(dict(state=case.fmt(s), K=Ks[i], result="screen: [q^<=0]<r, m_s> = 0"))
                continue
            nrm = SH.norm_le0(c, g, K, Gss)
            if "--checknorm" in a:
                nrm2 = SH.pair_series(r, r, -2 * K, 0)
                assert (nrm == nrm2).all(), (nrm, nrm2)
            neg = nrm[:-1]
            d0 = int(nrm[-1])
            info = dict(state=case.fmt(s), K=Ks[i], norm_le0={str(e): int(x) for e, x in zip(range(-2 * K, 1), nrm) if x},
                        n_terms=len(r), n_known=len(c))
            if (neg == 0).all() and d0 == 1:
                ms = {s: {0: 1}}
                pr = SH.pair_series(r, ms, -K, 0)
                sign = 1 if pr[pr != 0][0] > 0 else -1
                if sign < 0:
                    r = {st: {e: -x for e, x in p.items()} for st, p in r.items()}
                integral = all(set(p) == {0} for p in r.values())
                U = F.add_class(r)
                info["result"] = "NEW class %d (%s, sign %+d)" % (U, "integral" if integral else "Laurent", sign)
                newl.append(dict(source=case.fmt(s), combination=[[case.fmt(st), {str(e): int(x) for e, x in p.items()}]
                                                                    for st, p in r.items()], integral=integral))
                done.add(i)
                log("candidate %d %s: K=%d, NEW (%d new so far) %s" % (i, case.fmt(s), Ks[i], len(newl), info["result"]))
                res_rows.append(info)
                SH.extend_cols(U)
                save()
                progress = True
                break
            elif d0 == 0 and (neg == 0).all():
                # [q^{<=0}]<r, r> = 0 forces r = 0 in K_0 (top-coefficient argument of Lemma 26.7)
                done.add(i)
                info["result"] = "residual 0 in K_0 (non-zero as a combination of states)"
                res_rows.append(info)
            else:
                info["result"] = "d0=%d, negative part %s" % (d0, [int(x) for x in neg])
                res_rows.append(info)
                log("candidate %d %s: K=%d, %s" % (i, case.fmt(s), Ks[i], info["result"]))
    tot = len(F.classes)
    log("RESULT %s: family %d + new %d = %d; simples %d: %s" % (name, tot - len(newl), len(newl), tot, pred,
                                                              "EQUAL" if tot == pred else "DIFFERENT"))
    save(final=True)


if __name__ == "__main__":
    main()
