"""
39 -- the Koszul complex P^K = B (x)_{B_0} K_. e_c from the RELATION SPACES alone (no product of arrows).
COPY of 36_koszul.py (SHA-256 0128661931fc5a9a59e09c65a1f00aca555199a0325cca0d553c92eb59601e52, front 36 after its
referee R36, i.e. WITH the real injectivity check on the written file), adapted to front 39's data:
relations 39_data/rel_CASE.json.gz (39_merge.py), arrows and [q^2]C' from the case's Cartan file (39_lib.Case), cover
and predicted terms from 26_data/terms_CASE.json (completed by palindromicity m_T(h) = m_T(2N - h), 30 Cor. 30.10(d)).
The quotient coordinates of each block are computed with Python Fractions (same RREF convention: pivots of the reduced
echelon form of R, coordinates = the non-pivot columns).

Recursion (26 §4 / 26_koszul4.py, as in 36): K_1 e_c = V e_c, K_h(T0) = kernel of (mu (x) id) on V (x) K_{h-1}, mu the
quotient map V (x) V -> V(x)V/R.  The differential: the summand (T0, h, r) maps to (T1, h-1, i) by coefficient * Z_{T0 T1}.

Checks: (a) dim of the quotient = [q^2]C' at every block; (b) Koszul dimensions = the predicted terms (26.6) at every
(T, h) [Lemma 26.15 (4)]; (c) the generator maps iota_h are injective on the WRITTEN file (exact rank over Q at every
(T, h >= 1)) [Lemma 26.15 (3)]; control --ctl-inj for (c), --flip-rel T,V,k for (b).

    sage -python 39_koszul.py CASE [--flip-rel T,V,k] [--tag TAG] [--overwrite] [--pred FILE]
    sage -python 39_koszul.py CASE --check-file PATH [--ctl-inj]
Output 39_data/kosz_CASE[_TAG].json.gz: summands [type, h, r], components [src, tgt, coeff, T0, T1].
"""
import os
import sys
import time
from fractions import Fraction
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import importlib  # noqa: E402
X = importlib.import_module("39_lib")
log = X.log
from sage.all import QQ, matrix, vector  # noqa: E402


def check_injective(fn, cover, ctl=False):
    """condition (3) of Lemma 26.15 on the components AS WRITTEN in fn (copy of 36_koszul.check_injective)"""
    t0 = time.time()
    kz = X.jload(fn)
    summ = [tuple(s) for s in kz["summands"]]
    comps = kz["components"]
    log("(c) re-reading %s: %d summands, %d components" % (fn, len(summ), len(comps)))
    st = defaultdict(int)
    lev0 = [x for x, (T, h, r) in enumerate(summ) if h == 0]
    st["level 0 = the cover summand alone"] = int(len(lev0) == 1 and summ[lev0[0]][0] == cover)
    rows = defaultdict(lambda: defaultdict(Fraction))
    for (s, t, c, T0, T1) in comps:
        (Ts, hs, _), (Tt, ht, _) = summ[s], summ[t]
        ok = (Ts == T0 and Tt == T1 and ht == hs - 1 and Fraction(c) != 0)
        st["components with correct types, levels, non-zero coefficient" if ok else "BAD component"] += 1
        rows[s][t] += Fraction(c)
    blocks = defaultdict(list)
    for x, (T, h, r) in enumerate(summ):
        if h >= 1:
            blocks[(T, h)].append(x)
    if ctl:
        key = min(k for k, v in blocks.items() if len(v) >= 2)
        x0, x1 = blocks[key][0], blocks[key][1]
        rows[x1] = defaultdict(Fraction, rows[x0])
        log("CONTROL (c): in the block (T, h) = %s the components of summand %d replaced by those of summand %d" % (
            key, x1, x0))
    bad = []
    nempty = 0
    for key in sorted(blocks):
        xs = blocks[key]
        cols = sorted(set(t for x in xs for t in rows[x]))
        ci = {t: j for j, t in enumerate(cols)}
        nempty += sum(1 for x in xs if not rows[x])
        M = matrix(QQ, len(xs), len(cols), {(i, ci[t]): QQ(c) for i, x in enumerate(xs) for t, c in rows[x].items() if c},
                   sparse=True)
        rk = M.rank()
        if rk != len(xs):
            bad.append((key, len(xs), rk))
    st["(T, h >= 1) blocks with iota_h of full row rank (exact over Q)"] = len(blocks) - len(bad)
    ok = (st["level 0 = the cover summand alone"] == 1 and st.get("BAD component", 0) == 0 and not bad)
    log("(c) %s; summands of level >= 1 without a component: %d; blocks NOT of full rank: %d %s [%.0fs]" % (
        dict(st), nempty, len(bad), bad[:5], time.time() - t0))
    log("(c) generator maps iota_h injective at every (T, h) of the written file: %s%s" % (
        ok, " [CONTROL run: must be False]" if ctl else ""))
    return ok


def quotient_coords(Us, rows):
    """RREF of the relation rows (Fractions, columns = Us); returns (pivots, map j -> list of (non-pivot index, coeff))"""
    k = len(Us)
    M = [r[:] for r in rows]
    piv = []
    r = 0
    for c in range(k):
        pr = next((i for i in range(r, len(M)) if M[i][c] != 0), None)
        if pr is None:
            continue
        M[r], M[pr] = M[pr], M[r]
        iv = 1 / M[r][c]
        M[r] = [x * iv for x in M[r]]
        for i in range(len(M)):
            if i != r and M[i][c] != 0:
                f = M[i][c]
                M[i] = [x - f * y for x, y in zip(M[i], M[r])]
        piv.append(c)
        r += 1
    npv = [j for j in range(k) if j not in piv]
    cidx = {j: t for t, j in enumerate(npv)}
    out = {}
    for j in range(k):
        if j in cidx:
            out[j] = ((cidx[j], 1),)
        else:
            rr = piv.index(j)
            out[j] = tuple((cidx[jj], small(-M[rr][jj])) for jj in npv if M[rr][jj] != 0)
    return len(npv), out


def small(x):
    """a Fraction as an int when integral (memory)"""
    return int(x) if x.denominator == 1 else x


def main():
    case = sys.argv[1]
    tag = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else ""
    t0 = time.time()
    if "--pred" in sys.argv:
        X.print_pred(sys.argv[sys.argv.index("--pred") + 1])
    tl = X.jload(os.path.join(HERE, "26_data", "terms_%s.json" % case))
    cover = tl["cover_type"]
    if "--check-file" in sys.argv:
        fn = sys.argv[sys.argv.index("--check-file") + 1]
        ok = check_injective(fn, cover, ctl="--ctl-inj" in sys.argv)
        log("RESULT %s --check-file%s: iota_h injective (exact) and file structure ok: %s [%.0fs]" % (
            case, " --ctl-inj" if "--ctl-inj" in sys.argv else "", ok, time.time() - t0))
        return
    C = X.Case(case, Q=1)
    nT = C.n
    arrowset = C.aset
    c2 = C.c2
    out_arrows = defaultdict(list)
    for (a, b) in sorted(arrowset):
        out_arrows[a].append(b)
    relf = X.jload(os.path.join(X.DATA, "rel_%s.json.gz" % case))
    mids = {tuple(int(x) for x in k.split(",")): v for k, v in relf["mids"].items()}
    rel = {tuple(int(x) for x in k.split(",")): v for k, v in relf["rel"].items()}
    del relf
    if "--flip-rel" in sys.argv:
        T, V, kk = (int(x) for x in sys.argv[sys.argv.index("--flip-rel") + 1].split(","))
        rows = rel[(T, V)]
        U = mids[(T, V)][kk]
        r0 = rows[0]
        rel[(T, V)] = [[[u, (str(-Fraction(c)) if u == U else c)] for u, c in r0]] + rows[1:]
        log("CONTROL: in the block (%d, %d) the coefficient of the 2-path through %d of the first relation flipped: %s -> %s"
            % (T, V, U, r0, rel[(T, V)][0]))
        tag = tag or "ctl"
    fn = os.path.join(X.DATA, "kosz_%s%s.json.gz" % (case, ("_" + tag) if tag else ""))
    if os.path.exists(fn) and "--overwrite" not in sys.argv:
        log("REFUSED: %s exists (use --tag or --overwrite); nothing written" % fn)
        sys.exit(2)
    # ---- quotient coordinates of every block: prod1[(T0, T2)][U] = ((coordinate, coefficient), ...)
    prod1 = {}
    bad_b2 = []
    for (T0, T2), Us in mids.items():
        rows = rel.get((T0, T2))
        assert rows is not None, (T0, T2)
        ui = {U: i for i, U in enumerate(Us)}
        fr = []
        for row in rows:
            r = [Fraction(0)] * len(Us)
            for U, c in row:
                r[ui[U]] = Fraction(c)
            fr.append(r)
        dq, coords = quotient_coords(Us, fr)
        if dq != c2.get((T0, T2), 0):
            bad_b2.append((T0, T2, dq, c2.get((T0, T2), 0)))
        prod1[(T0, T2)] = {U: coords[j] for j, U in enumerate(Us)}
    del rel, mids
    log("(a) quotients V(x)V/R: %d blocks; dim = [q^2]C' at all blocks with 2-paths except %d %s [%.0fs]" % (
        len(prod1), len(bad_b2), bad_b2[:5], time.time() - t0))
    # ---- Koszul recursion (as 36_koszul / 26_koszul4.assemble); only the previous level is kept; the components of
    # every level are kept as compact tuples (T0, r, T1, i, coeff)
    dimsK = {(cover, 0): 1}
    prev = {cover: [None]}
    levels = {0: {cover: 1}}
    comp_lv = {}
    K1 = {T0: [{(T0, cover, 0): 1}] for T0 in range(nT) if (T0, cover) in arrowset}
    h = 1
    cur = K1
    while cur:
        levels[h] = {T: len(v) for T, v in cur.items()}
        comp_lv[h] = [(T0, r, T1, i, cf) for T0, sols in cur.items() for r, v in enumerate(sols)
                      for (_, T1, i), cf in v.items()]
        for T, v in cur.items():
            dimsK[(T, h)] = len(v)
        log("   h = %d: %d types, %d vectors [%.0fs]" % (h, len(cur), sum(len(v) for v in cur.values()), time.time() - t0))
        prev = cur
        h += 1
        cur = {}
        for T0 in range(nT):
            unk = [(T1, i) for T1 in out_arrows[T0] for i in range(len(prev.get(T1, [])))]
            if not unk:
                continue
            rows = defaultdict(lambda: defaultdict(Fraction))
            for u, (T1, i) in enumerate(unk):
                for (_, T2, j), cf in prev[T1][i].items():
                    for kk, cc in prod1[(T0, T2)][T1]:
                        rows[(T2, j, kk)][u] += cf * cc
            if rows:
                Mc = matrix(QQ, len(rows), len(unk), sparse=True)
                for r, (key, rr) in enumerate(rows.items()):
                    for u, cf in rr.items():
                        if cf:
                            Mc[r, u] = QQ(cf)
                ker = Mc.right_kernel().basis()
            else:
                ker = [vector(QQ, [1 if j == u else 0 for j in range(len(unk))]) for u in range(len(unk))]
            sols = []
            for v in ker:
                d_ = {}
                for u, cf in enumerate(v):
                    if cf:
                        q = Fraction(int(cf.numerator()), int(cf.denominator()))
                        d_[(T0,) + unk[u]] = small(q)
                sols.append(d_)
            if sols:
                cur[T0] = sols
        if h > 80:
            break
    del prev, cur
    twoN = 2 * tl.get("N", sum(1 for a_ in C.st[cover] if a_ > 0))     # N = dim G/P = number of black strands
    hmc = len(tl["types"][0]["ext"]) - 1
    pred = {}
    for T in range(nT):
        for hh, mlt in enumerate(tl["types"][T]["ext"]):
            if mlt:
                pred[(T, hh)] = mlt
                if twoN - hh > hmc:
                    pred[(T, twoN - hh)] = mlt
    hmax = max(h_ for _, h_ in dimsK)
    byh = [sum(v for (T, hh), v in dimsK.items() if hh == x) for x in range(hmax + 1)]
    diff = sorted(set(dimsK) ^ set(pred) | set(k for k in dimsK if k in pred and dimsK[k] != pred[k]))
    log("(b) Koszul spaces at the cover: total %d; = predicted terms (26.6) at every (T, h): %s (differences at %d: %s); "
        "by h %s" % (sum(dimsK.values()), dimsK == pred, len(diff), diff[:6], byh))
    ksumm, kid = [], {}
    for h_ in sorted(levels):
        for T in sorted(levels[h_]):
            for r in range(levels[h_][T]):
                kid[(T, h_, r)] = len(ksumm)
                ksumm.append((T, h_, r))
    comps = []
    for h_ in sorted(comp_lv):
        for (T0, r, T1, i, cf) in comp_lv[h_]:
            comps.append((kid[(T0, h_, r)], kid[(T1, h_ - 1, i)], str(cf), T0, T1))
    del comp_lv
    comps.sort()
    used = set((c[3], c[4]) for c in comps)
    log("complex: %d summands, %d components; arrows used %d of %d [%.0fs]" % (len(ksumm), len(comps), len(used),
                                                                             len(arrowset), time.time() - t0))
    cov_row = [levels.get(x, {}).get(cover, 0) for x in range(hmax + 1)]
    loops = sum(1 for c in comps if c[3] == cover and c[4] == cover)
    log("Ext(L, L) = the summands of the cover type by level (components between two of them: %d): %s" % (loops, cov_row))
    X.jdump(dict(case=case, cover=cover, summands=ksumm, components=comps, equal_terms=(dimsK == pred),
                 b2_bad=len(bad_b2), byh=byh), fn)
    del comps
    inj_ok = check_injective(fn, cover)
    log("RESULT %s%s: terms equal (26.6): %s; injective (real check on the written file): %s; quotient dims = [q^2]C': "
        "%s; written %s [%.0fs]" % (case, (" [" + tag + "]") if tag else "", dimsK == pred, inj_ok, not bad_b2, fn,
                                    time.time() - t0))


if __name__ == "__main__":
    main()
