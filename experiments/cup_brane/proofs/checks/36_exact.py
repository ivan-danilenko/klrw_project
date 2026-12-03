"""
36 -- exactness of the complex STATE BY STATE and DEGREE BY DEGREE:  H_h(e_u P_.)_j = Tor_h(e_u A, L)_j  for a state u
and internal degrees j in a window, by ranks of the actual differential, in the evaluation form of the faithful
polynomial representation (36_lib.EvalRep, one prime, many value sets).  Grading as front 28 (28_hom.py, side 'right'):
(e_u P_h)_j = (+)_{summands x at level h} (e_u A g_{T(x)})_{j - h - o_T}.

Spaces.  (e_u A g_T)_k is spanned by x^m psi_w g_T (w a colour-preserving bijection u -> s_T with the reds in order, psi_w
a reduced word, m a dot monomial at u of degree (k - deg psi_w)/2): the basis theorem gives a basis x^m psi_w of
e_u A e_{s_T}, and right multiplication by g_T maps it onto e_u A g_T.  Its true dimension is the coefficient of q^k in
sum_w q^{deg psi_w} / ((1 - q^2)^n R_{s_T}(q^2))   (26 Lemma 26.1 with A e_s = A g_s (x) R_s(q^2)).
Certificate of the linear algebra.  The evaluation map ev (values mod p of the coefficient functions on the orbits of
random value sets) is additive and compatible with p-integral scalars, so ev of Q-dependent elements is dependent mod p:
every rank computed mod p is a LOWER bound of the rank over Q.  (1) If the evaluated spanning set of (e_u A g_T)_k has
rank = the true dimension, its independent subset is a Q-basis.  (2) With r_h = rank_p(d_h) <= rank_Q(d_h) and
D_h = dim (e_u P_h)_j:  if D_h - r_h - r_{h+1} = 0 then H_h = 0 over Q (given d^2 = 0 over Q), and in general
dim H_h(Q) <= D_h - r_h - r_{h+1}.  So a vanishing result is a proof (modulo d^2 = 0); a non-zero result is an upper
bound (equality expected).
Expected (25 Thm 25.6 / 28 P28.4): H_0 = kappa at j = 0 at the two support states (the heap states), 0 elsewhere.

    sage -python 36_exact.py CASE "STATE" JMIN JMAX [--nsets K] [--tag TAG]
"""
import os
import sys
import time
import itertools
from fractions import Fraction
from collections import defaultdict, Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import importlib  # noqa: E402
X = importlib.import_module("36_lib")
GA = importlib.import_module("36_gauge")
log = X.log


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


def series_dims(adj, u, s, kmax):
    """{k: dim (e_u A g_s)_k} for k <= kmax"""
    n = sum(1 for a in u if a > 0)
    degs = Counter()
    for w in bijections(u, s):
        d = sum(X.crossing_degree(adj, u[p], u[q]) for p in range(len(u)) for q in range(p + 1, len(u)) if w[p] > w[q])
        degs[d] += 1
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
    # divide by (1 - q^2)^n R_s(q^2): multiply by 1/(1-q^2)^n and 1/(1+q^2) per run of length 2 (runs <= 2 here)
    def mul_inv_1mq2(a):
        out = list(a)
        for i in range(2, N):
            out[i] += out[i - 2]
        return out

    def mul_inv_1pq2(a):
        out = list(a)
        for i in range(2, N):
            out[i] -= out[i - 2]
        return out
    for _ in range(n):
        num = mul_inv_1mq2(num)
    for (_, _, ln) in X.runs(s):
        if ln == 2:
            num = mul_inv_1pq2(num)
        elif ln > 2:
            raise NotImplementedError
    return {lo + i: v for i, v in enumerate(num) if v}


def monomials(nvar, deg):
    for c in itertools.combinations_with_replacement(range(nvar), deg):
        yield c


def main():
    case, utext, jmin, jmax = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    K = int(sys.argv[sys.argv.index("--nsets") + 1]) if "--nsets" in sys.argv else 48
    tag = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else ""
    t0 = time.time()
    ty = X.jload(os.path.join(X.DATA, "types_%s.json.gz" % case))
    kz = X.jload(os.path.join(X.DATA, "kosz_%s%s.json.gz" % (case, ("_" + tag) if tag else "")))
    u = X.parse_state(utext)
    st = [X.parse_state(s) for s in ty["states"]]
    off = ty["offsets"]
    p = X.PRIMES[0]
    E = X.EvalRep(case, st[0], nsets=K, seed=3601, primes=(p,))
    A = GA.Arrows(case, ty, E)
    adj = E.adj
    summ = kz["summands"]
    outs = defaultdict(list)
    for (s, t, c, T0, T1) in kz["components"]:
        outs[s].append((t, Fraction(c), T0, T1))
    byh = defaultdict(list)
    for x, (T, h, r) in enumerate(summ):
        byh[h].append(x)
    H = max(byh)
    ublack = [q for q, a in enumerate(u) if a > 0]
    Yu = E.Y(u)
    dimcache = {}

    def dims(T):
        if T not in dimcache:
            dimcache[T] = series_dims(adj, u, st[T], jmax + 2)
        return dimcache[T]
    wcache = {}

    def psiw(T):
        if T not in wcache:
            lst = []
            for w in bijections(u, st[T]):
                d = sum(X.crossing_degree(adj, u[a], u[b]) for a in range(len(u)) for b in range(a + 1, len(u))
                        if w[a] > w[b])
                RL = X.r32()
                op, t = E.word(u, RL.bubble(w))
                assert t == st[T]
                lst.append((d, E.comp_ops(op, A.G(T))))
            wcache[T] = lst
        return wcache[T]
    report = {}
    for j in range(jmin, jmax + 1):
        tj = time.time()
        basis = {}          # summand -> (list of eval vectors (flattened), pivot data for coordinates)
        Dh = Counter()
        bad_dim = []
        for h in range(0, H + 1):
            for x in byh[h]:
                T = summ[x][0]
                k = j - h - off[T]
                dk = dims(T).get(k, 0)
                if dk == 0:
                    continue
                vecs = []
                for (d, op) in psiw(T):
                    if d > k or (k - d) % 2:
                        continue
                    for mono in monomials(len(ublack), (k - d) // 2):
                        f = np.ones((E.Q, E.nG), dtype=np.int64)
                        for i in mono:
                            f = (f * Yu[ublack[i]]) % E.mods[:, None]
                        el = E.comp_ops(E.scalar(u, f), op)
                        vecs.append(el)
                # independent subset mod p
                rk, chosen = indep(vecs, p)
                if rk != dk:
                    bad_dim.append((x, T, h, k, rk, dk))
                basis[x] = [vecs[i] for i in chosen]
                Dh[h] += dk
        if bad_dim:
            log("j = %d: evaluation NOT injective on some spaces (rank < true dim) at %d summands, e.g. %s -- increase "
                "--nsets" % (j, len(bad_dim), bad_dim[:3]))
            report[j] = None
            continue
        # differential d_h : (e_u P_h)_j -> (e_u P_{h-1})_j, rank mod p
        ranks = {}
        for h in range(1, H + 1):
            src = [x for x in byh[h] if x in basis]
            tgt = [y for y in byh[h - 1] if y in basis]
            if not src or not tgt:
                ranks[h] = 0
                continue
            # coordinates in the target: stack target basis vectors; images are expressed by solving mod p
            toff = {}
            o = 0
            for y in tgt:
                toff[y] = o
                o += len(basis[y])
            rows = []
            for x in src:
                for b in basis[x]:
                    img = {}
                    for (y, c, T0, T1) in outs[x]:
                        if y not in basis:
                            continue
                        v = E.comp_ops(b, A.Phi(T0, T1))
                        cm = (c.numerator % p) * pow(c.denominator % p, p - 2, p) % p
                        img[y] = (img.get(y, 0) + v * cm) % p if y in img else (v * cm) % p
                    rows.append(img)
            # rank of the image: concatenate the evaluation vectors of all target blocks (ev injective on each block,
            # hence on their direct sum) -- the rank of the images' evaluations equals the rank of their coordinates
            vec_rows = []
            for img in rows:
                parts = [img[y].reshape(-1) if y in img else np.zeros(E.nG * E.Q * E.nG, dtype=np.int64) for y in tgt]
                vec_rows.append(np.concatenate(parts))
            ranks[h] = rank_mod(vec_rows, p)
        homol = {}
        for h in range(0, H + 1):
            hdim = Dh[h] - ranks.get(h, 0) - ranks.get(h + 1, 0)
            if hdim:
                homol[h] = hdim
        report[j] = homol
        log("j = %3d: chain dims %s; ranks %s; homology (upper bound; 0 is a proof) %s [%.0fs]" % (
            j, {h: v for h, v in sorted(Dh.items()) if v}, {h: v for h, v in sorted(ranks.items()) if v}, homol,
            time.time() - tj))
    log("RESULT %s at u = %s, j in [%d, %d]: %s [%.0fs, %.2f GB]" % (case, utext, jmin, jmax, report, time.time() - t0,
                                                                   X.rss_gb()))


def indep(vecs, p):
    """rank mod p and indices of an independent subset (greedy, row echelon)"""
    piv = []           # list of (pivot col, row); int64 arithmetic (entries < p < 2^31, products < 2^62)
    chosen = []
    for i, v in enumerate(vecs):
        r = (v.reshape(-1) % p).astype(np.int64)
        for (c, pr) in piv:
            if r[c]:
                r = (r - int(r[c]) * pr) % p
        nz = np.nonzero(r)[0]
        if len(nz) == 0:
            continue
        c = int(nz[0])
        iv = pow(int(r[c]), p - 2, p)
        r = (r * iv) % p
        piv.append((c, r))
        chosen.append(i)
    return len(chosen), chosen


def rank_mod(rows, p):
    return indep(rows, p)[0]


if __name__ == "__main__":
    main()
