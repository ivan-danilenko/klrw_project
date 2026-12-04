"""
39 -- exactness of the complex STATE BY STATE and DEGREE BY DEGREE: H_h(e_u P_.)_j = Tor_h(e_u A, L)_j for a state u
and internal degrees j in a window, by ranks of the actual differential.  PORT of 36_exact.py (SHA-256 printed at run
time) to front 39's engine (sparse orbit evaluation, complement idempotents, runs of length 3).
Grading as 36 / 28: (e_u P_h)_j = (+)_{summands x at level h} (e_u A g_{T(x)})_{j - h - o_T}, o_T = N_{x_T}.

Spaces.  (e_u A g_T)_k is spanned by x^m psi_w g_{x_T} (G_T for a complement), w a colour-preserving bijection
u -> x_T (reds in order), m a dot monomial at u of degree (k - deg psi_w)/2.  Its true dimension:
   whole T:      dim_q e_u A g_s = sum_w q^{deg psi_w} / ((1 - q^2)^n R_s(q^2))   (26 Lemma 26.1; R_s = prod_runs [l]_{q^2}!)
   complement T: dim_q e_u A g_T = sum_s M[s,T] q^{N_s - N_x} dim_q e_u A g_s        (26's combination; [P'_T] in K_0)
Certificate of the linear algebra (as 36): every rank mod P of evaluated (and randomly projected) elements is a LOWER
bound of the rank over Q.  (1) If the evaluated spanning set of a space has rank = its true dimension, an independent
subset is a basis.  (2) dim H_h <= D_h - r_h - r_{h+1}; a vanishing bound is a proof (given d^2 = 0 over Q).
Expected (25 Thm 25.6 / 28 P28.4): H_0 = kappa at j = 0 at the support states, 0 elsewhere.

    sage -python 39_exact.py CASE "STATE" JMIN JMAX [--seed S] [--Q NVALUESETS (default 48)]
"""
import os
import sys
import time
import random
import hashlib
import itertools
import importlib
from fractions import Fraction
from collections import defaultdict, Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
X = importlib.import_module("39_lib")
I = importlib.import_module("39_idem")
R_ = importlib.import_module("39_rel")
P = X.P


def bijections(u, s):
    cols = sorted(set(a for a in u if a > 0))
    pu = {c: [p for p, a in enumerate(u) if a == c] for c in cols}
    ps = {c: [p for p, a in enumerate(s) if a == c] for c in cols}
    ru = [p for p, a in enumerate(u) if a < 0]
    rs = [p for p, a in enumerate(s) if a < 0]
    if [u[p] for p in ru] != [s[p] for p in rs]:
        return
    for combo in itertools.product(*[itertools.permutations(ps[c]) for c in cols]):
        w = [None] * len(u)
        for a, b in zip(ru, rs):
            w[a] = b
        for c, img in zip(cols, combo):
            for p, q in zip(pu[c], img):
                w[p] = q
        yield w


def series_whole(adj, u, s, kmax, kmin=-200):
    """{k: dim (e_u A g_s)_k} for k <= kmax"""
    n = sum(1 for a in u if a > 0)
    degs = Counter()
    for w in bijections(u, s):
        degs[X.RL.deg_perm(adj, u, w)] += 1
    if not degs:
        return {}
    lo = min(degs)
    N = kmax - lo + 1
    if N <= 0:
        return {}
    num = [0] * N
    for d, c in degs.items():
        if d - lo < N:
            num[d - lo] += c

    def mul_series(a, b):
        out = [0] * N
        for i, x in enumerate(a):
            if x:
                for j, y in enumerate(b):
                    if i + j < N:
                        out[i + j] += x * y
        return out

    def inv_series(den):
        out = [0] * N
        out[0] = 1
        for m in range(1, N):
            out[m] = -sum(den[j] * out[m - j] for j in range(1, min(m, len(den) - 1) + 1))
        return out
    den = [1]
    for _ in range(n):
        den = mul_series(den, [1, 0, -1])
    for (_, _, ln) in X.runs(s):
        for j in range(1, ln + 1):         # [ln]_{q^2}! = prod_j (1 - q^{2j}) / (1 - q^2)
            f = [0] * (2 * j + 1)
            f[0], f[2 * j] = 1, -1
            den = mul_series(den, f)
            den = mul_series(den, inv_series([1, 0, -1]))
    num = mul_series(num, inv_series(den))
    return {lo + i: v for i, v in enumerate(num) if v}


def monomials(nvar, deg):
    for c in itertools.combinations_with_replacement(range(nvar), deg):
        yield c


class Proj:
    """a fixed random linear map from operators (dict key -> (Q, nG) arrays) to Z/P^m (rank lower bounds):
    v |-> sum_k (v_k * d_k) @ R, with one shared random matrix R (Q nG x m) and a random scaling vector d_k per key
    (memory: one vector per key instead of one matrix per key)"""

    def __init__(self, E, m, seed):
        self.E, self.m, self.rnd = E, m, random.Random(seed)
        n = E.Q * E.nG
        rs = np.random.RandomState(seed % (2 ** 31))
        self.R = rs.randint(1, 2 ** 20, size=(n, m)).astype(np.int64)
        self.d = {}
        self.rs = rs

    def __call__(self, op):
        out = np.zeros(self.m, dtype=np.int64)
        for k, v in op.items():
            if k not in self.d:
                self.d[k] = self.rs.randint(1, 2 ** 20, size=v.size).astype(np.int64)
            w = (v.reshape(-1) * self.d[k]) % P
            out = (out + (w @ self.R) % P) % P
        return out


def rank_rows(rows):
    if not rows:
        return 0, []
    r, _ = X.rank_mod([list(map(int, x)) for x in rows])
    return r


def indep(rows):
    """indices of an independent subset (greedy, incremental echelon form mod P)"""
    piv = {}            # pivot column -> normalised row (list of ints)
    chosen = []
    for i, v in enumerate(rows):
        r = [int(x) % P for x in v]
        for c in sorted(piv):
            if r[c]:
                f = r[c]
                pr = piv[c]
                r = [(x - f * y) % P for x, y in zip(r, pr)]
        nz = next((c for c, x in enumerate(r) if x), None)
        if nz is None:
            continue
        iv = pow(r[nz], P - 2, P)
        r = [(x * iv) % P for x in r]
        for c in list(piv):
            if piv[c][nz]:
                f = piv[c][nz]
                piv[c] = [(x - f * y) % P for x, y in zip(piv[c], r)]
        piv[nz] = r
        chosen.append(i)
    return chosen


def main():
    a = sys.argv[1:]
    case, utext, jmin, jmax = a[0], a[1], int(a[2]), int(a[3])
    seed = int(a[a.index("--seed") + 1]) if "--seed" in a else 4039     # idempotents of 39_idem.py --seed 4039
    src = open(os.path.join(HERE, "36_exact.py"), "rb").read()
    X.log("ported from 36_exact.py (current SHA-256 %s)" % hashlib.sha256(src).hexdigest())
    t0 = time.time()
    Qn = int(a[a.index("--Q") + 1]) if "--Q" in a else 40
    C = X.Case(case, Q=Qn, seed=seed)
    E = C.E
    # complement idempotents rebuilt in this process with this engine (Q value sets), on demand, by 35 Thm 35.2
    built = {}

    def Gget(W):
        if W not in built:
            dec = I.decompose(C, W)
            for V in dec:
                if not C.whole[V]:
                    Gget(V)
            built[W], _ = I.build(E, C, W, Gget, dec)
        return built[W]
    arr = R_.load_arrow_table(case)
    kz = X.jload(os.path.join(X.DATA, "kosz_%s.json.gz" % case))
    u = X.parse_state(utext)
    summ = kz["summands"]
    outs = defaultdict(list)
    for (s, t, c, T0, T1) in kz["components"]:
        outs[s].append((t, Fraction(c), T0, T1))
    byh = defaultdict(list)
    for x, (T, h, r) in enumerate(summ):
        byh[h].append(x)
    H = max(byh)
    off = {T: X.Nruns(C.st[T]) for T in range(C.n)}
    ublack = [q for q, x in enumerate(u) if x > 0]
    dimc = {}

    def dims(T):
        if T not in dimc:
            x = C.st[T]
            if C.whole[T]:
                dimc[T] = series_whole(E.adj, u, x, jmax + 30)
            else:
                acc = Counter()
                for s, mc in C.combo[T].items():
                    sh = X.Nruns(s) - X.Nruns(x)
                    for k, v in series_whole(E.adj, u, s, jmax + 30 + abs(sh)).items():
                        acc[k + sh] += mc * v
                dimc[T] = {k: v for k, v in acc.items() if v}
        return dimc[T]
    wdeg = {}

    def wlist(T):
        """[(deg psi_w, w)] for the bijections u -> x_T (operators built lazily)"""
        if T not in wdeg:
            x = C.st[T]
            wdeg[T] = sorted(((X.RL.deg_perm(E.adj, u, w), w) for w in bijections(u, x)), key=lambda z: z[0])
        return wdeg[T]
    gxc = {}

    def gx(T):
        if T not in gxc:
            gxc[T] = E.gdiv(C.st[T])
        return gxc[T]
    bcache = {}

    def space_basis(T, k, dk):
        """a basis (list of operators) of (e_u A g_T)_k found greedily among x^m psi_w g (lazily; only the chosen
        elements are kept), and the number found"""
        key = (T, k)
        if key in bcache:
            return bcache[key]
        x = C.st[T]
        if key not in projs:
            projs[key] = Proj(E, dk + 12, seed * 100000 + T * 100 + (k % 100))
        pj = projs[key]
        piv = {}
        chosen = []
        for (d, w) in wlist(T):
            if d > k or (k - d) % 2:
                continue
            op = None
            for mono in monomials(len(ublack), (k - d) // 2):
                if op is None:
                    op, t = E.word(u, X.bubble(w))
                    assert t == x
                    op = E.comp(op, gx(T))
                    if not C.whole[T]:
                        op = E.comp(op, Gget(T))
                el = op
                for i in mono:
                    el = E.dot_left(el, u, ublack[i], 1)
                r = [int(v) % P for v in pj(el)]
                for c in sorted(piv):
                    if r[c]:
                        f = r[c]
                        r = [(a_ - f * b_) % P for a_, b_ in zip(r, piv[c])]
                nz = next((c for c, v in enumerate(r) if v), None)
                if nz is None:
                    continue
                iv = pow(r[nz], P - 2, P)
                r = [(v * iv) % P for v in r]
                for c in list(piv):
                    if piv[c][nz]:
                        f = piv[c][nz]
                        piv[c] = [(a_ - f * b_) % P for a_, b_ in zip(piv[c], r)]
                piv[nz] = r
                chosen.append(el)
                if len(chosen) == dk:
                    break
            if len(chosen) == dk:
                break
        bcache[key] = chosen
        return chosen
    zc = {}

    def Z(T0, T1):
        if (T0, T1) not in zc:
            if len(zc) > 200:
                zc.clear()
            zc[(T0, T1)] = X.arrow_op(C, T0, T1, arr[(T0, T1)][0], Gget)
        return zc[(T0, T1)]
    report = {}
    projs = {}
    for j in range(jmin, jmax + 1):
        tj = time.time()
        bcache.clear()
        projs.clear()
        basis = {}
        Dh = Counter()
        bad = []
        for h in range(0, H + 1):
            for x in byh[h]:
                T = summ[x][0]
                k = j - h - off[T]
                dk = dims(T).get(k, 0)
                if dk == 0:
                    continue
                bs = space_basis(T, k, dk)
                if len(bs) != dk:
                    bad.append((x, T, h, k, len(bs), dk))
                basis[x] = bs
                Dh[h] += dk
        if bad:
            X.log("j = %d: rank of the evaluated spanning set != true dimension at %d summands, e.g. %s" % (
                j, len(bad), bad[:3]))
            report[j] = None
            continue
        ranks = {}
        for h in range(1, H + 1):
            src = [x for x in byh[h] if x in basis]
            tgt = [y for y in byh[h - 1] if y in basis]
            if not src or not tgt:
                ranks[h] = 0
                continue
            rows = []
            for x in src:
                for b in basis[x]:
                    parts = {}
                    for (y, c, T0, T1) in outs[x]:
                        if y not in basis:
                            continue
                        v = projs[(T1, j - (h - 1) - off[T1])](E.comp(b, Z(T0, T1)))
                        cm = X.fr_mod(c)
                        parts[y] = ((parts.get(y, 0) + v * cm) % P)
                    rows.append(np.concatenate([parts[y] if y in parts else
                                                np.zeros(projs[(summ[y][0], j - (h - 1) - off[summ[y][0]])].m,
                                                         dtype=np.int64) for y in tgt]))
            ranks[h], _ = X.rank_mod([list(map(int, r)) for r in rows])
        homol = {}
        for h in range(0, H + 1):
            hd = Dh[h] - ranks.get(h, 0) - ranks.get(h + 1, 0)
            if hd:
                homol[h] = hd
        report[j] = homol
        X.log("j = %3d: chain dims %s; ranks %s; homology (upper bound; 0 is a proof) %s [%.0fs]" % (
            j, {h: v for h, v in sorted(Dh.items()) if v}, {h: v for h, v in sorted(ranks.items()) if v}, homol,
            time.time() - tj))
    X.log("RESULT %s at u = %s, j in [%d, %d]: %s [%.0fs]" % (case, utext, jmin, jmax, report, time.time() - t0))


if __name__ == "__main__":
    main()
