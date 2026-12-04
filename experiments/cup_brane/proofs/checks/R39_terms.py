"""
R39 (referee of 39) -- condition 4 of 26 Lemma 26.15 and the family's (F1), from my own Gram series; imports nothing
from 39_* / 26_* code (reads data files only: 26's types and combinations, the complex, 39's Cartan and idempotent files
for COMPARISON).

Gram series (26 Lemma 26.1, own implementation):  G_st(q) = q^{N_s+N_t} W_st(q) / ((1-q^2)^n R_s(q^2) R_t(q^2)),
W_st(q) = sum over colour-preserving bijections w: s -> t (reds fixed) of q^{deg psi_w}, deg psi_w = sum over the pairs
of strands inverted by w of d(a, b): -2 (same black colour), +1 (adjacent black colours, or black k with red W_k), 0.
Computed for ALL state pairs: with G = prod_c S_{n_c}, deg = -2 inv(g) + sum over Dynkin edges (c, c') of the number of
inverted (c, c') pairs (a function of (g_c, g_c') only, evaluated for all target states at once by one integer matrix
product) + the red terms; no pruning, all degrees.
Family classes: C'_TU = sum_{s,t} a_Ts a_Ut G_st with 26's integer combinations a (whole types: one state).

Checks.
  (4)  sum_U C'_TU(q) E_U(-q) = delta_{T, cover}  modulo q^K (default K = 30) for EVERY type T, with E_U(t) = sum_h
       dim E_h(U) t^h read from the complex file.  As C'(0) = I this is equivalent to "E = [C'(-t)^{-1}]_{., cover}
       modulo t^K", i.e. the counts of the file are (26.6) for h < K (and 0 for 25 <= h < K).  Computed as
       sum_s a_Ts q^{N_s} / ((1-q^2)^n R_s(q^2)) * sum_t W_st(q) * [q^{N_t} F_t(q) / R_t(q^2)],  F_t = sum_U a_Ut E_U(-q),
       the inner sum as one float64 matrix product per s with an asserted bound < 2^52 (so exact).
  (F1) [q^j]C' for j <= 2 for all type pairs: [q^{<0}]C' = 0, [q^0]C' = I, symmetry, [q^1]C' in {0, 1}; the arrows
       {[q^1]C' = 1} and [q^2]C' compared with 39's Cartan file.
  (H1) for every complement T: combination(T) = [x_T] - sum_W c_W combination(W) with 39's recorded summands.
  Control --ctl: one count of the complex changed -> (4) must fail.

    python3 R39_terms.py CASE [--K 30] [--ctl SEED] [--kosz PATH]
"""
import os
import sys
import json
import gzip
import time
import random
import itertools
import hashlib
from collections import defaultdict, Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
T00 = time.time()


def log(*a):
    import resource
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30
    print("[%7.1fs]" % (time.time() - T00), *a, "{%.2f GB}" % r, flush=True)


def jload(p):
    op = gzip.open if p.endswith(".gz") else open
    with op(p, "rt") as f:
        return json.load(f)


def parse(text):
    out = []
    for tok in text.replace("V", "").split():
        out.append(-int(tok[1:]) if tok[0] == "W" else int(tok))
    return tuple(out)


EDGES = {"A5_w3": [(i, i + 1) for i in range(1, 5)], "A6_w3": [(i, i + 1) for i in range(1, 6)]}


def runs(s):
    out = []
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i] and s[i] > 0:
            j += 1
        if s[i] > 0:
            out.append(j - i + 1)
        i = j + 1
    return out


def ser_mul(a, b, K):
    out = np.zeros(K, dtype=object)
    for i in range(min(K, len(a))):
        if a[i]:
            for j in range(min(K - i, len(b))):
                out[i + j] += a[i] * b[j]
    return out


def ser_inv(a, K):
    """inverse of a power series with a[0] = 1 (integers)"""
    assert a[0] == 1
    out = np.zeros(K, dtype=object)
    out[0] = 1
    for n in range(1, K):
        acc = 0
        for i in range(1, min(n, len(a) - 1) + 1):
            acc += a[i] * out[n - i]
        out[n] = -acc
    return out


def qfact_u2(k, K):
    """[k]!_u at u = q^2 as a series in q (length K)"""
    a = np.zeros(K, dtype=object)
    a[0] = 1
    for j in range(1, k + 1):
        b = np.zeros(K, dtype=object)
        for i in range(j):
            if 2 * i < K:
                b[2 * i] = 1
        a = ser_mul(a, b, K)
    return a


def main():
    a = sys.argv[1:]
    case = a[0]
    K = int(a[a.index("--K") + 1]) if "--K" in a else 30
    ctl = int(a[a.index("--ctl") + 1]) if "--ctl" in a else None
    pred = os.path.join(HERE, "R39_data", "pred_R39.txt")
    log("prediction file %s SHA-256 %s" % (pred, hashlib.sha256(open(pred, "rb").read()).hexdigest()))
    tl = jload(os.path.join(HERE, "26_data", "terms_%s.json" % case))
    types = tl["types"]
    nT = len(types)
    cover = tl["cover_type"]
    kpath = a[a.index("--kosz") + 1] if "--kosz" in a else os.path.join(HERE, "39_data", "kosz_%s.json.gz" % case)
    kz = jload(kpath)
    assert kz["cover"] == cover
    # ---- states and combinations
    states = []
    sidx = {}
    comb = []
    for t in types:
        row = {}
        for txt, c in t["combination"]:
            s = parse(txt)
            if s not in sidx:
                sidx[s] = len(states)
                states.append(s)
            row[sidx[s]] = row.get(sidx[s], 0) + int(c)
        comb.append(row)
    for T, t in enumerate(types):
        if t["member"]:
            assert comb[T] == {sidx[parse(t["member"])]: 1}
    nS = len(states)
    log("%s: %d types (%d whole), cover %d, %d distinct states in the combinations, file %s" % (
        case, nT, sum(1 for t in types if t["member"]), cover, nS, kpath))
    # ---- (H1) complement decompositions against 39's recorded summands
    ip = os.path.join(HERE, "39_data", "idem_%s.json.gz" % case)
    if os.path.exists(ip):
        rows = jload(ip)["rows"]
        okc = Counter()
        for r in rows:
            T = r["T"]
            x = sidx.get(parse(r["x"]))
            lhs = Counter(comb[T])
            rhs = Counter({x: 1}) if x is not None else None
            if rhs is None:
                okc["source state not among the combination states"] += 1
                continue
            rhs = defaultdict(int, {x: 1})
            for W, m in r["summands"].items():
                for s, c in comb[int(W)].items():
                    rhs[s] -= m * c
            rhs = {k: v for k, v in rhs.items() if v}
            lhs = {k: v for k, v in comb[T].items() if v}
            okc["(H1) combination(T) = [x_T] - sum_W c_W combination(W): %s" % (lhs == rhs)] += 1
            okc["(H1) x_T is the first state of T's combination: %s" % (parse(types[T]["combination"][0][0]) == parse(r["x"]))] += 1
            okc["(H1) multiplicities all 1: %s" % all(m == 1 for m in r["summands"].values())] += 1
        log("(H1) %s" % dict(okc))
    # ---- E from the complex
    E = np.zeros((nT, K), dtype=np.int64)
    hmax = 0
    for (T, h, r) in kz["summands"]:
        if h < K:
            E[T, h] += 1
        hmax = max(hmax, h)
    assert hmax < K
    del kz
    import gc
    gc.collect()
    if ctl is not None:
        rnd = random.Random(ctl)
        T1 = rnd.randrange(nT)
        h1 = rnd.randrange(1, 24)
        E[T1, h1] += 1
        log("CONTROL: count at (T, h) = (%d, %d) increased by 1" % (T1, h1))
    # ---- per-state data
    cols = sorted(set(x for x in states[0] if x > 0))
    reds = [-x for x in states[0] if x < 0]                 # red occurrences, left to right (colours)
    ncol = {c: sum(1 for x in states[0] if x == c) for c in cols}
    nblack = sum(ncol.values())
    edges = [e for e in EDGES[case] if e[0] in ncol and e[1] in ncol]
    for s in states:
        assert Counter(x for x in s) == Counter(x for x in states[0])
    pos = {c: np.zeros((nS, ncol[c]), dtype=np.int64) for c in cols}
    rpos = {r: np.zeros(nS, dtype=np.int64) for r in range(len(reds))}
    for i, s in enumerate(states):
        cnt = defaultdict(int)
        nr = 0
        for p, x in enumerate(s):
            if x > 0:
                pos[x][i, cnt[x]] = p
                cnt[x] += 1
            else:
                assert -x == reds[nr]
                rpos[nr][i] = p
                nr += 1
    perms = {c: list(itertools.permutations(range(ncol[c]))) for c in cols}
    Nst = np.array([sum(k * (k - 1) // 2 for k in runs(s)) for s in states], dtype=np.int64)
    # B matrices: for edge (c, c'), B[i, j, j'] = pos_i(c, j) < pos_i(c', j')
    Bm = {}
    for (c, c2) in edges:
        Bm[(c, c2)] = (pos[c][:, :, None] < pos[c2][:, None, :]).astype(np.float64)
    Rside = {(r, k): (pos[k] < rpos[r][:, None]).astype(np.float64) for r, k in enumerate(reds) if k in ncol}
    inv_c = {c: np.array([sum(1 for i in range(len(p)) for j in range(i + 1, len(p)) if p[i] > p[j])
                          for p in perms[c]], dtype=np.int64) for c in cols}
    shape = [len(perms[c]) for c in cols]
    nG = int(np.prod(shape))
    ax = {c: i for i, c in enumerate(cols)}
    invsum = np.zeros(shape, dtype=np.int64)
    for c in cols:
        sh = [1] * len(cols)
        sh[ax[c]] = len(perms[c])
        invsum = invsum + inv_c[c].reshape(sh)
    dlo = -2 * sum(n * (n - 1) // 2 for n in ncol.values())
    dhi = sum(ncol[c] * ncol[c2] for (c, c2) in edges) + sum(ncol[k] for (r, k) in Rside)
    nD = dhi - dlo + 1
    log("colours %s, reds %s, |G| = %d, edges %s, degree range of psi_w [%d, %d]" % (ncol, reds, nG, edges, dlo, dhi))

    def degs(i):
        """deg psi_w for w: s_i -> s_t, all t (rows) and all g (columns, product order of cols)"""
        acc = np.broadcast_to(-2 * invsum, (nS,) + tuple(shape)).astype(np.int64).copy()
        for (c, c2) in edges:
            A = Bm[(c, c2)][i]
            P1, P2 = perms[c], perms[c2]
            Wm = np.zeros((ncol[c] * ncol[c2], len(P1) * len(P2)))
            for a1, g1 in enumerate(P1):
                for a2, g2 in enumerate(P2):
                    # sum_{k,k'} A[k,k'] B_t[g1(k), g2(k')]
                    for k in range(ncol[c]):
                        for k2 in range(ncol[c2]):
                            if A[k, k2]:
                                Wm[g1[k] * ncol[c2] + g2[k2], a1 * len(P2) + a2] += 1
            Bt = Bm[(c, c2)].reshape(nS, -1)
            X = A.sum() + Bt.sum(axis=1)[:, None] - 2 * (Bt @ Wm)
            X = np.rint(X).astype(np.int64).reshape(nS, len(P1), len(P2))
            sh = [nS] + [1] * len(cols)
            sh[1 + ax[c]] = len(P1)
            sh[1 + ax[c2]] = len(P2)
            acc += X.reshape(sh)
        for (r, k), Sd in Rside.items():
            A = Sd[i]
            P1 = perms[k]
            Wm = np.zeros((ncol[k], len(P1)))
            for a1, g1 in enumerate(P1):
                for j in range(ncol[k]):
                    if A[j]:
                        Wm[g1[j], a1] += 1
            X = A.sum() + Sd.sum(axis=1)[:, None] - 2 * (Sd @ Wm)
            X = np.rint(X).astype(np.int64)
            sh = [nS] + [1] * len(cols)
            sh[1 + ax[k]] = len(P1)
            acc += X.reshape(sh)
        return acc.reshape(nS, nG)

    # ---- self-test of degs against a direct count on a few pairs
    rnd0 = random.Random(3939)
    G_list = list(itertools.product(*[perms[c] for c in cols]))
    adjset = set(edges) | set((b, a_) for (a_, b) in edges)
    for _ in range(30):
        i, j = rnd0.randrange(nS), rnd0.randrange(nS)
        gi = rnd0.randrange(nG)
        g = G_list[gi]
        s, t = states[i], states[j]
        # strands of s: list of (label, position in s, position in t)
        ptk = defaultdict(list)
        for p, x in enumerate(t):
            ptk[x].append(p)
        strands = []
        cnt = defaultdict(int)
        for p, x in enumerate(s):
            if x > 0:
                k = cnt[x]
                cnt[x] += 1
                strands.append((x, p, ptk[x][g[ax[x]][k]]))
            else:
                k = cnt[x]
                cnt[x] += 1
                strands.append((x, p, ptk[x][k]))
        dd = 0
        for u in range(len(strands)):
            for v in range(u + 1, len(strands)):
                (xa, pa, qa), (xb, pb, qb) = strands[u], strands[v]
                if (pa < pb) == (qa < qb):
                    continue
                if xa > 0 and xb > 0:
                    dd += -2 if xa == xb else (1 if (xa, xb) in adjset else 0)
                elif xa > 0 and xb < 0:
                    dd += 1 if xa == -xb else 0
                elif xa < 0 and xb > 0:
                    dd += 1 if xb == -xa else 0
        assert degs(i)[j, gi] == dd, ("degree self-test failed", i, j, gi, degs(i)[j, gi], dd)
    log("self-test of the vectorised degree against a direct count: 30 / 30 random (pair, bijection)")
    # ---- series: 1/R_s(q^2), F_t
    Kp = K - dlo + 2
    invR = {}
    for rk in set(tuple(sorted(runs(s))) for s in states):
        a_ = np.zeros(Kp, dtype=object)
        a_[0] = 1
        for k in rk:
            a_ = ser_mul(a_, qfact_u2(k, Kp), Kp)
        invR[rk] = ser_inv(a_, Kp)
    one_m_q2_n = np.zeros(Kp, dtype=object)
    one_m_q2_n[0] = 1
    base = np.array([1, 0, -1] + [0] * (Kp - 3), dtype=object)
    for _ in range(nblack):
        one_m_q2_n = ser_mul(one_m_q2_n, base, Kp)
    inv_one_m = ser_inv(one_m_q2_n, Kp)
    # F_t(q) = sum_U a_Ut E_U(-q); Ft~ = q^{N_t} F_t / R_t(q^2), length Kp
    sgn = np.array([(-1) ** h for h in range(K)], dtype=np.int64)
    F = np.zeros((nS, Kp), dtype=object)
    for U in range(nT):
        eu = E[U] * sgn
        for t_, c in comb[U].items():
            F[t_, :K] += c * eu
    Ft = np.zeros((nS, Kp), dtype=object)
    for t_ in range(nS):
        sh = int(Nst[t_])
        prod = ser_mul(F[t_], invR[tuple(sorted(runs(states[t_])))], Kp)
        Ft[t_, sh:] = prod[:Kp - sh]
    mx = max(abs(int(x)) for x in Ft.reshape(-1))
    bound = nG * nS * mx
    log("max |Ft| = %d; a-priori bound of the float sums %d (< 2^52: %s)" % (mx, bound, bound < 2 ** 52))
    assert bound < 2 ** 52
    Ftf = Ft.astype(np.float64)
    # ---- main loop over s
    low = {j: np.zeros((nS, nS), dtype=np.int32) for j in range(0, 3)}
    minexp = 10 ** 9
    H = np.zeros((nT, K), dtype=object)
    Zs = np.zeros((nS, K), dtype=object)
    t1 = time.time()
    lowcoef = {}
    for i in range(nS):
        dg = degs(i)                                     # (nS, nG)
        # counts per degree
        idx = (dg - dlo) + nD * np.arange(nS)[:, None]
        cnt = np.bincount(idx.reshape(-1), minlength=nD * nS).reshape(nS, nD)   # cnt[t, d]
        # lowest exponent of G_{s t}: N_s + N_t + min deg
        mind = dg.min(axis=1)
        minexp = min(minexp, int((Nst[i] + Nst + mind).min()))
        # low coefficients of G_{s_i t}: [q^j] = sum_m [q^{j - N_s - N_t - 2m}]W * [u^m] 1/((1-u)^n R_s R_t), m = 0, 1
        rho_i = -sum(k - 1 for k in runs(states[i]))
        for j in range(0, 3):
            v = np.zeros(nS, dtype=np.int64)
            for m in (0, 1):
                d = j - 2 * m - Nst[i] - Nst                   # array over t
                ok = (d >= dlo) & (d <= dhi)
                w = np.zeros(nS, dtype=np.int64)
                w[ok] = cnt[np.nonzero(ok)[0], (d[ok] - dlo)]
                if m == 0:
                    v += w
                else:
                    rho_t = np.array([-sum(k - 1 for k in runs(states[t_])) for t_ in range(nS)]) \
                        if "rho" not in lowcoef else lowcoef["rho"]
                    lowcoef["rho"] = rho_t
                    v += w * (nblack + rho_i + rho_t)
            low[j][i] = v
        # Y_s(q) = sum_t W_st(q) Ft_t(q):  M[d, m] = sum_t cnt[t, d] Ft[t, m]
        M = cnt.T.astype(np.float64) @ Ftf                    # (nD, Kp)
        M = np.rint(M).astype(np.int64)
        # Y at exponents e = d + m, keep e from dlo .. K-1
        Y = np.zeros(K - dlo, dtype=object)                    # index e - dlo
        for di in range(nD):
            d = di + dlo
            for m in range(Kp):
                e = d + m
                if e < K:
                    Y[e - dlo] += int(M[di, m])
        # Z_s = q^{N_s} Y / ((1-q^2)^n R_s(q^2)), exponents dlo + N_s .. ; truncate to < K
        fac = ser_mul(inv_one_m, invR[tuple(sorted(runs(states[i])))], Kp)
        Zfull = np.zeros(K - dlo, dtype=object)
        for e_i in range(K - dlo):
            if Y[e_i]:
                for m in range(K - dlo - e_i):
                    Zfull[e_i + m] += Y[e_i] * fac[m]
        # shift by N_s: exponent e -> e + N_s
        sh = int(Nst[i])
        Zsh = np.zeros(K - dlo, dtype=object)
        Zsh[sh:] = Zfull[:K - dlo - sh]
        Zs[i] = Zsh[-dlo:]
        if any(Zsh[:-dlo]):
            lowcoef.setdefault("negstates", []).append(i)
            lowcoef.setdefault("negZ", {})[i] = Zsh[:-dlo]
        if (i + 1) % 1000 == 0:
            log("  states %d / %d [%.0fs]" % (i + 1, nS, time.time() - t1))
    log("lowest exponent of all %d^2 state-pair Gram series: %d" % (nS, minexp))
    # ---- (4) identity per type
    negZ = lowcoef.get("negZ", {})
    bad4 = []
    for T in range(nT):
        acc = np.zeros(K, dtype=object)
        accn = np.zeros(-dlo, dtype=object)
        for s_, c in comb[T].items():
            acc += c * Zs[s_]
            if s_ in negZ:
                accn += c * negZ[s_]
        want = np.zeros(K, dtype=object)
        if T == cover:
            want[0] = 1
        if any(acc != want) or any(accn):
            bad4.append(T)
    log("(4) sum_U C'_TU(q) E_U(-q) = delta_{T,cover} mod q^%d: holds at %d / %d types; fails at %d %s" % (
        K, nT - len(bad4), nT, len(bad4), bad4[:10]))
    # ---- (F1) low coefficients of C' = A G A^T
    import scipy.sparse as sp
    rr, cc, vv = [], [], []
    for T in range(nT):
        for s_, c in comb[T].items():
            rr.append(T)
            cc.append(s_)
            vv.append(c)
    Am = sp.csr_matrix((np.array(vv, dtype=np.int64), (rr, cc)), shape=(nT, nS))
    # one degree at a time, freeing memory (the first full run was killed at 5 GB here)
    cd = jload(os.path.join(HERE, "39_data", "cartan_%s.json.gz" % case)) if os.path.exists(
        os.path.join(HERE, "39_data", "cartan_%s.json.gz" % case)) else None
    I0 = ones = None
    arrows = set()
    for j in range(3):
        Gj = low.pop(j)
        sym = bool((Gj == Gj.T).all())
        Cj = np.asarray(Am @ np.asarray((Am @ Gj.T.astype(np.int64)).T))       # A G A^T, dense (nT, nT)
        del Gj
        log("[q^%d]G (states) symmetric: %s; [q^%d]C' symmetric: %s, min %d, max %d" % (
            j, sym, j, bool((Cj == Cj.T).all()), Cj.min(), Cj.max()))
        if j == 0:
            I0 = bool((Cj == np.eye(nT, dtype=Cj.dtype)).all())
            log("(F1) [q^0]C' = I: %s; lowest exponent of any state pair %d (>= 0: no negative power anywhere)" % (
                I0, minexp))
        elif j == 1:
            arrows = set((int(x), int(y)) for x, y in zip(*np.nonzero(Cj == 1)))
            ones = bool(np.isin(Cj, [0, 1]).all())
            log("(F1) [q^1]C' in {0,1}: %s; arrows {[q^1]C' = 1}: %d" % (ones, len(arrows)))
            if cd is not None:
                a39 = set((int(x), int(y)) for x, y in cd["arrows"])
                log("arrows = 39's Cartan file arrows: %s (mine %d, 39's %d, symmetric difference %d)" % (
                    arrows == a39, len(arrows), len(a39), len(arrows ^ a39)))
        else:
            mine = {(int(x), int(y)): int(Cj[x, y]) for x, y in zip(*np.nonzero(Cj))}
            if cd is not None:
                c2 = {tuple(int(x) for x in k.split(",")): v for k, v in cd["c2"].items()}
                log("[q^2]C' = 39's c2 at every pair: %s (mine: %d non-zero pairs, sum %d; 39's: %d pairs, sum %d)" % (
                    mine == c2, len(mine), sum(mine.values()), len(c2), sum(c2.values())))
            with gzip.open(os.path.join(HERE, "R39_data", "c2_%s.json.gz" % case), "wt") as f:
                json.dump({"%d,%d" % k: v for k, v in mine.items()}, f)
        del Cj
    # connectivity of the arrow quiver
    adjl = defaultdict(set)
    for (x, y) in arrows:
        adjl[x].add(y)
        adjl[y].add(x)
    seen = {cover}
    todo = [cover]
    while todo:
        x = todo.pop()
        for y in adjl[x]:
            if y not in seen:
                seen.add(y)
                todo.append(y)
    log("(F4) arrow quiver connected: %s" % (len(seen) == nT))
    log("RESULT R39_terms %s%s: (4) %s at %d types; [q^0]C' = I %s; arrows %d" % (
        case, " CONTROL" if ctl is not None else "", "HOLDS" if not bad4 else "FAILS", nT, I0, len(arrows)))


if __name__ == "__main__":
    main()
