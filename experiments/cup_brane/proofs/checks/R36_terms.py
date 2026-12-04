"""
R36 -- independent combinatorics of the deliverable (no product, no code of 36/34/26/R26b/R32 imported):
  (1) the type list of 36_data/types_CASE.json.gz: every state whole ([q^0]G_ss = 1, 26 Prop. 26.2), pairwise
      non-isomorphic and (F1) ([q^{<=0}]C' = I, no negative powers), C' symmetric; same states as 26_data/terms_CASE.json;
  (2) (F2): the number of simples = sum over weights lambda, mu of V(omega_1) (D_n, self-dual) of the Kostant partition
      number K(lambda + mu) -- own dynamic programme over the positive roots;
  (3) arrows = {[q^1]C' = 1}, [q^1] <= 1, (F4) connectivity; compared with 36's cartan file (arrows, [q^2], [q^3]) and
      with the type pairs of the components of the deliverable;
  (4) the terms (26.6) E_U(t) = [C'(-t)^{-1}]_{U,c} from my own C' (Lemma 26.1, own vectorised series) through t^24,
      compared with the multiplicities of the deliverable at every (T, h); total, by h, palindromy, Ext(L, L);
  (5) the deliverable's own static facts: X_0 = P'_c only; components only on arrow pairs, from level h to h-1;
      injectivity of iota_h (exact rank over Q of the coefficient matrix at every (T, h)).

    sage -python R36_terms.py CASE
"""
import os
import sys
import time
from collections import defaultdict, Counter, deque
from fractions import Fraction

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R36_lib as RL  # noqa: E402

T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


def kostant_count(ct):
    typ, n = ct
    assert typ == "D"
    # epsilon coordinates; simple roots a_i = e_i - e_{i+1} (i < n), a_n = e_{n-1} + e_n
    pos = []
    for i in range(n):
        for j in range(i + 1, n):
            for sg in (-1, 1):
                v = [0] * n
                v[i] += 1
                v[j] += sg
                pos.append(tuple(v))

    def to_simple(v):
        # v = sum c_k a_k: c_k = v_1 + ... + v_k for k <= n-2; c_{n-1} = (sum_{i<n} v_i - v_n)/2... solve directly
        c = [0] * n
        s = 0
        for k in range(n - 2):
            s += v[k]
            c[k] = s
        # remaining: coefficient of e_{n-1}: c_{n-2}(-1) + c_{n-1} + c_n = v_{n-1};  e_n: -c_{n-1} + c_n = v_n
        a = v[n - 2] + c[n - 3] if n >= 3 else v[n - 2]
        # c_{n-1} + c_n = a ; -c_{n-1} + c_n = v_n
        cn = Fraction(a + v[n - 1], 2)
        cn1 = Fraction(a - v[n - 1], 2)
        c[n - 2], c[n - 1] = cn1, cn
        return tuple(c)
    simple_pos = [to_simple(v) for v in pos]
    assert all(all(x >= 0 and Fraction(x).denominator == 1 for x in c) for c in simple_pos), "positive roots not in Q+"
    simple_pos = [tuple(int(x) for x in c) for c in simple_pos]
    assert len(simple_pos) == n * (n - 1)
    W = []
    for i in range(n):
        for sg in (1, -1):
            v = [0] * n
            v[i] = sg
            W.append(tuple(v))
    targets = []
    for la in W:
        for mu in W:
            c = to_simple(tuple(a + b for a, b in zip(la, mu)))
            if all(Fraction(x).denominator == 1 and x >= 0 for x in c):
                targets.append(tuple(int(x) for x in c))
    top = tuple(max(t[k] for t in targets) for k in range(n))
    # DP over the positive roots (unbounded multiplicities) on the box [0, top]
    dp = defaultdict(int)
    dp[tuple([0] * n)] = 1
    box = list(itertools_product(top))
    for r in simple_pos:
        for v in box:                      # increasing order: unbounded use of r
            w = tuple(a - b for a, b in zip(v, r))
            if min(w) >= 0:
                dp[v] += dp[w]
    return sum(dp[t] for t in targets), len(targets)


def itertools_product(top):
    import itertools
    return itertools.product(*[range(x + 1) for x in top])


def main():
    case = sys.argv[1]
    M = 26
    ty = RL.jload(os.path.join(RL.DATA36, "types_%s.json.gz" % case))
    t26 = RL.jload(os.path.join(HERE, "26_data", "terms_%s.json" % case))
    st = [RL.parse_state(x) for x in ty["states"]]
    n = len(st)
    cover = ty["cover"]
    adj = RL.adjacency(RL.CT[case])
    same26 = [RL.parse_state(t["member"]) for t in t26["types"]] == st
    log("%s: %d types; states equal to 26's terms file members: %s; cover %d = 26's cover_type %d; state %s" % (
        case, n, same26, cover, t26["cover_type"], RL.state_text(st[cover])))
    # ---- (2) Kostant
    ks, nt = kostant_count(RL.CT[case])
    log("(2) (F2) own Kostant count: sum_{lambda,mu} K(lambda+mu) = %d (%d pairs (lambda, mu) with lambda+mu in Q+); "
        "|types| = %d: %s" % (ks, nt, n, ks == n))
    # ---- (1),(3) series
    lab0 = RL.labels(st[0])
    LAB = sorted(set(lab0))
    li = {l: i for i, l in enumerate(LAB)}
    P = np.zeros((n, len(LAB)), dtype=np.int16)
    for T, s in enumerate(st):
        lab = RL.labels(s)
        assert sorted(lab) == LAB
        for p, l in enumerate(lab):
            P[T, li[l]] = p
    cols2 = sorted(set(c for (c, k) in LAB if c > 0 and (c, 1) in li))
    G = []
    for bits in range(1 << len(cols2)):
        perm = list(range(len(LAB)))
        for b, c in enumerate(cols2):
            if (bits >> b) & 1:
                perm[li[(c, 0)]], perm[li[(c, 1)]] = li[(c, 1)], li[(c, 0)]
        G.append(perm)
    assert all(sum(1 for (c, k) in LAB if c == cc) <= 2 for cc in set(c for c, _ in LAB if c > 0))
    pairs = [(i, j) for i in range(len(LAB)) for j in range(i + 1, len(LAB))]
    Wt = np.array([RL.cdeg(adj, LAB[i][0], LAB[j][0]) for i, j in pairs], dtype=np.int32)
    ia = np.array([i for i, j in pairs])
    ja = np.array([j for i, j in pairs])
    B = np.zeros((len(G), n, len(pairs)), dtype=bool)
    for gi, perm in enumerate(G):
        Pg = P[:, perm]
        B[gi] = Pg[:, ia] < Pg[:, ja]
    Sless = P[:, ia] < P[:, ja]
    Nr = np.array([RL.Nruns(s) for s in st], dtype=np.int32)
    r2 = np.array([sum(1 for (_, _, k) in RL.runs(s) if k == 2) for s in st], dtype=np.int32)
    assert all(k <= 2 for s in st for (_, _, k) in RL.runs(s))
    nblack = sum(1 for a in st[0] if a > 0)
    Htab = np.array([RL.series_inv_factor(nblack, m, M) for m in range(int(2 * r2.max()) + 1)], dtype=np.int64)
    C = np.zeros((n, n, M + 1), dtype=np.int64)
    bad = Counter()
    minexp_off = 10 ** 9
    for T in range(n):
        inv = B ^ Sless[T][None, None, :]
        deg = (inv.astype(np.int32) @ Wt).T                 # (n, |G|)
        E = deg + Nr[T] + Nr[:, None]
        mm = r2[T] + r2
        for j in range(M + 1):
            idx = j - E
            ok = idx >= 0
            vals = Htab[mm[:, None], np.clip(idx, 0, M)] * ok
            C[T, :, j] = vals.sum(axis=1)
        emin = E.min(axis=1)
        if (emin < 0).any():
            bad["negative powers"] += int((emin < 0).sum())
        off = np.delete(emin, T)
        minexp_off = min(minexp_off, int(off.min()))
        if T % 400 == 0:
            log("   series row %d / %d" % (T, n))
    sym = bool((C == C.transpose(1, 0, 2)).all())
    q0 = C[:, :, 0]
    whole = int((np.diag(q0) == 1).sum())
    offd0 = int((q0 - np.diag(np.diag(q0)) != 0).sum())
    q1 = C[:, :, 1]
    log("(1) [q^0]G_ss = 1 (whole, 26 Prop. 26.2) at %d / %d types; [q^0] off-diagonal non-zero at %d pairs; negative "
        "powers %s; smallest exponent off the diagonal %d; C' symmetric: %s" % (whole, n, offd0, dict(bad), minexp_off, sym))
    arrows = set(zip(*np.nonzero(q1 == 1)))
    arrows = set((int(a), int(b)) for a, b in arrows)
    log("(3) [q^1]C' values %s; arrows ([q^1] = 1): %d; diagonal [q^1] non-zero: %d" % (
        dict(Counter(q1.reshape(-1).tolist())), len(arrows), int((np.diag(q1) != 0).sum())))
    nb = defaultdict(list)
    for a, b in arrows:
        nb[a].append(b)
    seen = {cover}
    dq = deque([cover])
    while dq:
        u = dq.popleft()
        for v in nb[u]:
            if v not in seen:
                seen.add(v)
                dq.append(v)
    log("(3) (F4) arrow quiver connected: %s (%d of %d reached from the cover)" % (len(seen) == n, len(seen), n))
    cart = RL.jload(os.path.join(RL.DATA36, "cartan_%s.json.gz" % case))
    a36 = set(tuple(a) for a in cart["arrows"])
    c2 = {tuple(int(x) for x in k.split(",")): v for k, v in cart["c2"].items()}
    c3 = {tuple(int(x) for x in k.split(",")): v for k, v in cart["c3"].items()}
    my2 = {(int(a), int(b)): int(C[a, b, 2]) for a, b in zip(*np.nonzero(C[:, :, 2]))}
    my3 = {(int(a), int(b)): int(C[a, b, 3]) for a, b in zip(*np.nonzero(C[:, :, 3]))}
    log("(3) vs 36's cartan file: arrows equal %s; [q^2] equal %s (sum %d); [q^3] equal %s (sum %d)" % (
        a36 == arrows, my2 == c2, sum(my2.values()), my3 == c3, sum(my3.values())))
    # ---- (4) terms
    x = [np.zeros(n, dtype=np.int64)]
    x[0][cover] = 1
    assert int(np.abs(C).max()) < 10 ** 8
    for k in range(1, M + 1):
        acc = np.zeros(n, dtype=np.int64)
        for j in range(1, k + 1):
            assert int(np.abs(x[k - j]).max()) < 10 ** 6       # products stay far below 2^63
            acc = acc + ((-1) ** j) * C[:, :, j].dot(x[k - j])
        x.append(-acc)
    Ext = {(T, k): int(x[k][T]) for k in range(M + 1) for T in range(n) if x[k][T]}
    neg = {kk: v for kk, v in Ext.items() if v < 0}
    hmax = max(k for (_, k) in Ext)
    byh = [sum(v for (T, k), v in Ext.items() if k == h) for h in range(hmax + 1)]
    log("(4) own terms (26.6) through t^%d: negative coefficients %d; non-zero up to h = %d; total %d; by h %s; "
        "palindromic: %s; types occurring %d" % (M, len(neg), hmax, sum(byh), byh, byh == byh[::-1],
                                                  len(set(T for T, _ in Ext))))
    log("(4) Ext(L, L) = cover row: %s" % [Ext.get((cover, h), 0) for h in range(hmax + 1)])
    ext26 = {(T, h): v for T in range(n) for h, v in enumerate(ty["ext"][T]) if v}
    log("(4) own terms = 36's / 26's ext (types file) at every (T, h): %s" % (Ext == ext26))
    pal = all(Ext.get((T, h), 0) == Ext.get((T, hmax - h), 0) for T in range(n) for h in range(hmax + 1))
    log("(4) palindromic type by type (26 Prop. 26.13(b)): %s" % pal)
    # ---- (5) the deliverable
    kz = RL.jload(os.path.join(RL.DATA36, "kosz_%s.json.gz" % case))
    summ = kz["summands"]
    mult = Counter((T, h) for (T, h, r) in summ)
    log("(5) deliverable: %d summands; multiplicities = own (26.6) at every (T, h): %s; level 0 = [cover]: %s" % (
        len(summ), dict(mult) == Ext, [tuple(s) for s in summ if s[1] == 0] == [(cover, 0, 0)]))
    assert len(set(tuple(s) for s in summ)) == len(summ)
    comps = kz["components"]
    stc = Counter()
    rows = defaultdict(dict)       # (T, h) -> {(src index): {column: coeff}}
    for (src, tgt, c, T, U) in comps:
        Ts, hs, _ = summ[src]
        Ut, ht, _ = summ[tgt]
        stc["type labels consistent" if (Ts, Ut) == (T, U) else "TYPE LABEL MISMATCH"] += 1
        stc["level h -> h-1" if ht == hs - 1 else "LEVEL WRONG"] += 1
        stc["on an arrow ([q^1]C' = 1)" if (T, U) in arrows else "NOT ON AN ARROW"] += 1
        stc["coefficient non-zero" if Fraction(c) != 0 else "ZERO COEFFICIENT"] += 1
        rows[(Ts, hs)].setdefault(src, {})[tgt] = Fraction(c)
    log("(5) %d components: %s" % (len(comps), dict(stc)))
    from sage.all import QQ, matrix
    bad_inj = 0
    nonzero_src = 0
    for (T, h), byx in rows.items():
        srcs = sorted(byx)
        colsset = sorted(set(k for v in byx.values() for k in v))
        ci = {k: i for i, k in enumerate(colsset)}
        Mx = matrix(QQ, len(srcs), len(colsset), {(i, ci[k]): QQ(v) for i, x_ in enumerate(srcs)
                                                  for k, v in byx[x_].items()}, sparse=True)
        if Mx.rank() != len(srcs):
            bad_inj += 1
        nonzero_src += len(srcs)
    nsrc_pos = sum(1 for s in summ if s[1] >= 1)
    log("(5) iota_h injective (exact rank over Q, written in the basis {Phi_TU} of B_1) at every (T, h >= 1): %s "
        "(failures %d; %d blocks; sources with a component %d of %d at h >= 1)" % (bad_inj == 0, bad_inj, len(rows),
                                                                                nonzero_src, nsrc_pos))
    np.save(os.path.join(RL.PARTS, "C_%s_q4.npy" % case), C[:, :, :4])
    log("RESULT %s: whole %d/%d, F1 ok %s, F2 %s, F4 %s, arrows = 36's %s, terms = deliverable %s, injective %s" % (
        case, whole, n, (offd0 == 0 and not bad and minexp_off >= 1 and sym), ks == n, len(seen) == n, a36 == arrows,
        dict(mult) == Ext, bad_inj == 0))


if __name__ == "__main__":
    main()
