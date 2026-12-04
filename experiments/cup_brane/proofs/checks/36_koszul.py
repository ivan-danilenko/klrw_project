"""
36 -- step 7: the Koszul complex P^K = B (x)_{B_0} K_. e_c from the RELATION SPACES alone (no product of arrows).

Input: 36_data/rel_CASE.json.gz (relations of the explicit arrows, 36_gauge.py), cartan (arrows, [q^2]C'), types (cover,
predicted Ext polynomials of (26.6)).  For every block (T0, T2): B_2(T0, T2) is replaced by the quotient Q^{2-paths}/R(T0,T2)
(coordinates = the non-pivot columns of the RREF of R); the image of a 2-path is its class there.  Then the recursion of
26 §4 / 26_koszul4.py (copied in substance): K_1 e_c = V e_c, K_h(T0) = kernel of (mu (x) id) on V (x) K_{h-1}, with mu
the quotient map.  The differential: the summand (T0, h, r) maps to (T1, h-1, i) by coefficient * Phi_{T0 T1}.

Checks: (a) dim B_2 from R = [q^2]C' at every block with 2-paths (consistency of the shapes); (b) Koszul dimensions =
the predicted terms (26.6) at every (T, h) [Lemma 26.15 (4)]; (c) the generator maps iota_h are injective, i.e. the
Koszul vectors at every (T, h) are linearly independent [Lemma 26.15 (3)].
[after R36] As first coded, (c) was NOT a check: its rows are a basis of a right kernel, independent by construction
(R36 §1.4); that line is kept and now logged as "(c0) ... not a check".  The real check (c) reads the WRITTEN file back:
at every (T, h >= 1) the matrix of iota_h in the basis {Phi_TU (x) target summand} (rows: the summands (T, h, r); columns:
the target summands; entries: the coefficients c of the components) must have full row rank, exact over Q; with the
structure of the file (level 0 = the cover alone; every component goes from level h to h - 1 and carries the types of its
two summands; no zero coefficient).  It runs after every build, or alone on an existing file (nothing rebuilt, nothing
written):  --check-file PATH.  Its negative control, --ctl-inj (in memory only): the components of the second summand of
the first (T, h) with >= 2 summands replaced by those of the first one; the check must report that block.
[after R36] The output file is never overwritten (the D_6 w_1 deliverable is kosz_D6_w1.json.gz): an existing output is
refused unless --overwrite is given.
Negative control: --flip-rel T,V,k  flips the sign of the k-th coefficient (in the sorted mids) of the first relation of
the off-diagonal block (T, V) before the recursion; output tagged ctl.

Output 36_data/kosz_CASE[_TAG].json.gz: summands [type, h, r], components [src, tgt, coeff, T0, T1].

    sage -python 36_koszul.py CASE [--flip-rel T,V,k] [--tag TAG] [--rel rel|rel37] [--overwrite]
    sage -python 36_koszul.py CASE --check-file PATH [--ctl-inj]          [after R36]
"""
import os
import sys
import time
from fractions import Fraction
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import importlib  # noqa: E402
X = importlib.import_module("36_lib")
log = X.log
from sage.all import QQ, matrix, vector  # noqa: E402


def check_injective(fn, cover, ctl=False):
    """[after R36] condition (3) of Lemma 26.15 on the components AS WRITTEN in fn: exact rank over Q of iota_h at every
    (T, h >= 1), rows = summands (T, h, r), columns = target summands, entries = coefficients; plus the file structure.
    Returns True iff everything holds.  ctl: negative control (one row replaced by another row of the same block)."""
    t0 = time.time()
    kz = X.jload(fn)
    summ = [tuple(s) for s in kz["summands"]]
    comps = kz["components"]
    log("(c) re-reading %s: %d summands, %d components" % (fn, len(summ), len(comps)))
    st = defaultdict(int)
    lev0 = [x for x, (T, h, r) in enumerate(summ) if h == 0]
    st["level 0 = the cover summand alone"] = int(len(lev0) == 1 and summ[lev0[0]][0] == cover)
    rows = defaultdict(lambda: defaultdict(Fraction))           # src -> {tgt: coeff}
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
    log("(c) generator maps iota_h injective at every (T, h) of the written file (real check, after R36): %s%s" % (
        ok, " [CONTROL run: must be False]" if ctl else ""))
    return ok


def main():
    case = sys.argv[1]
    tag = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else ""
    t0 = time.time()
    if "--check-file" in sys.argv:                 # [after R36] the real check (c) alone, read-only
        ty = X.jload(os.path.join(X.DATA, "types_%s.json.gz" % case))
        fn = sys.argv[sys.argv.index("--check-file") + 1]
        ok = check_injective(fn, ty["cover"], ctl="--ctl-inj" in sys.argv)
        log("RESULT %s --check-file%s: iota_h injective (exact) and file structure ok: %s [%.0fs]" % (
            case, " --ctl-inj" if "--ctl-inj" in sys.argv else "", ok, time.time() - t0))
        return
    ty = X.jload(os.path.join(X.DATA, "types_%s.json.gz" % case))
    cart = X.jload(os.path.join(X.DATA, "cartan_%s.json.gz" % case))
    relname = sys.argv[sys.argv.index("--rel") + 1] if "--rel" in sys.argv else "rel"     # rel (propagation) | rel37
    relf = X.jload(os.path.join(X.DATA, "%s_%s.json.gz" % (relname, case)))
    nT = ty["n"]
    cover = ty["cover"]
    arrowset = set(tuple(a) for a in cart["arrows"])
    c2 = {tuple(int(x) for x in k.split(",")): v for k, v in cart["c2"].items()}
    out_arrows = defaultdict(list)
    for (a, b) in sorted(arrowset):
        out_arrows[a].append(b)
    mids = {tuple(int(x) for x in k.split(",")): v for k, v in relf["mids"].items()}
    rel = {tuple(int(x) for x in k.split(",")): v for k, v in relf["rel"].items()}
    if "--flip-rel" in sys.argv:
        T, V, kk = (int(x) for x in sys.argv[sys.argv.index("--flip-rel") + 1].split(","))
        rows = rel[(T, V)]
        U = mids[(T, V)][kk]
        r0 = rows[0]
        rel[(T, V)] = [[[u, (str(-Fraction(c)) if u == U else c)] for u, c in r0]] + rows[1:]
        log("CONTROL: in the block (%d, %d) the coefficient of the 2-path through %d of the first relation flipped: %s -> %s"
            % (T, V, U, r0, rel[(T, V)][0]))
        tag = tag or "ctl"
    # ---- quotient coordinates of every block
    prod1 = {}
    bad_b2 = []
    for (T0, T2), Us in mids.items():
        rows = rel.get((T0, T2))
        assert rows is not None, (T0, T2)
        k = len(Us)
        ui = {U: i for i, U in enumerate(Us)}
        if rows:
            M = matrix(QQ, len(rows), k, {(r, ui[U]): QQ(c) for r, row in enumerate(rows) for U, c in row})
            Ech = M.echelon_form()
            pv = Ech.pivots()
        else:
            Ech, pv = None, ()
        npv = [j for j in range(k) if j not in pv]
        cidx = {j: t for t, j in enumerate(npv)}
        if len(npv) != c2.get((T0, T2), 0):
            bad_b2.append((T0, T2, len(npv), c2.get((T0, T2), 0)))
        for j, U in enumerate(Us):
            if j in cidx:
                prod1[(T0, U, T2)] = [(cidx[j], QQ(1))]
            else:
                r = list(pv).index(j)
                prod1[(T0, U, T2)] = [(cidx[jj], -Ech[r, jj]) for jj in npv if Ech[r, jj]]
    log("(a) quotients V(x)V/R: %d blocks; dim = [q^2]C' at all blocks with 2-paths except %d %s [%.0fs]" % (
        len(mids), len(bad_b2), bad_b2[:5], time.time() - t0))
    # ---- Koszul recursion (as 26_koszul4.assemble, with the abstract products)
    Kz = {0: {cover: [None]}}
    Kz[1] = {T0: [{((T0, cover), 0): QQ(1)}] for T0 in range(nT) if (T0, cover) in arrowset}
    inj_bad = 0
    for h in range(2, 80):
        Kh = {}
        prev = Kz[h - 1]
        for T0 in range(nT):
            unk = [((T0, T1), i) for T1 in out_arrows[T0] for i in range(len(prev.get(T1, [])))]
            if not unk:
                continue
            rows = defaultdict(lambda: defaultdict(lambda: QQ(0)))
            for u, ((T0_, T1), i) in enumerate(unk):
                for ((T1_, T2), j), cf in prev[T1][i].items():
                    for kk, cc in prod1[(T0, T1, T2)]:
                        rows[(T2, j, kk)][u] += cf * cc
            if rows:
                Mc = matrix(QQ, len(rows), len(unk), sparse=True)
                for r, (key, rr) in enumerate(rows.items()):
                    for u, cf in rr.items():
                        if cf:
                            Mc[r, u] = cf
                ker = Mc.right_kernel().basis()
            else:
                ker = [vector(QQ, [1 if j == u else 0 for j in range(len(unk))]) for u in range(len(unk))]
            sols = [{unk[u]: cf for u, cf in enumerate(v) if cf} for v in ker]
            if sols:
                # (c0) [after R36: NOT a check -- the rows of ker are a kernel basis, independent by construction;
                # kept as an internal assertion only; the real check (c) is check_injective on the written file]
                Mi = matrix(QQ, len(sols), len(unk), {(r, u): cf for r, v in enumerate(ker) for u, cf in enumerate(v) if cf},
                            sparse=True)
                if Mi.rank() != len(sols):
                    inj_bad += 1
                Kh[T0] = sols
        if not Kh:
            break
        Kz[h] = Kh
        log("   h = %d: %d types, %d vectors [%.0fs]" % (h, len(Kh), sum(len(v) for v in Kh.values()), time.time() - t0))
    dimsK = {(T, h): len(sols) for h, byT in Kz.items() for T, sols in byT.items()}
    pred = {(T, hh): mlt for T in range(nT) for hh, mlt in enumerate(ty["ext"][T]) if mlt}
    hmax = max(h for _, h in dimsK)
    byh = [sum(v for (T, hh), v in dimsK.items() if hh == x) for x in range(hmax + 1)]
    diff = sorted(set(dimsK) ^ set(pred) | set(k for k in dimsK if k in pred and dimsK[k] != pred[k]))
    log("(b) Koszul spaces at the cover: total %d; = predicted terms (26.6) at every (T, h): %s (differences at %d: %s); "
        "by h %s" % (sum(dimsK.values()), dimsK == pred, len(diff), diff[:6], byh))
    log("(c0) kernel-basis rows independent (true by construction -- not a check, R36 §1.4): %s (failures %d)" % (
        inj_bad == 0, inj_bad))
    ksumm, kid = [], {}
    for h in sorted(Kz):
        for T, sols in sorted(Kz[h].items()):
            for r in range(len(sols)):
                kid[(T, h, r)] = len(ksumm)
                ksumm.append((T, h, r))
    comps = []
    for h in sorted(Kz):
        if h == 0:
            continue
        for T0, sols in Kz[h].items():
            for r, v in enumerate(sols):
                for ((T0_, T1), i), cf in v.items():
                    comps.append((kid[(T0, h, r)], kid[(T1, h - 1, i)], str(cf), T0, T1))
    comps.sort()
    used = set((c[3], c[4]) for c in comps)
    log("complex: %d summands, %d components; arrows used %d of %d [%.0fs]" % (len(ksumm), len(comps), len(used),
                                                                             len(arrowset), time.time() - t0))
    fn = os.path.join(X.DATA, "kosz_%s%s.json.gz" % (case, ("_" + tag) if tag else ""))
    if os.path.exists(fn) and "--overwrite" not in sys.argv:         # [after R36] protect the deliverable
        log("REFUSED: %s exists (use --tag or --overwrite); nothing written" % fn)
        sys.exit(2)
    X.jdump(dict(case=case, cover=cover, summands=ksumm, components=comps, equal_terms=(dimsK == pred),
                 injective=(inj_bad == 0), b2_bad=len(bad_b2), byh=byh), fn)
    inj_ok = check_injective(fn, cover)                              # [after R36] the real check (c)
    same = None
    fn0 = os.path.join(X.DATA, "kosz_%s.json.gz" % case)
    if tag and os.path.exists(fn0):                                  # [after R36] reproducibility of the stored file
        k0, k1 = X.jload(fn0), X.jload(fn)
        same = (k0["summands"] == k1["summands"] and k0["components"] == k1["components"])
        log("[after R36] summands and components identical to %s: %s" % (fn0, same))
    log("RESULT %s%s: terms equal (26.6): %s; injective (real check on the written file): %s; quotient dims = [q^2]C': "
        "%s; written %s%s [%.0fs]" % (case, (" [" + tag + "]") if tag else "", dimsK == pred, inj_ok, not bad_b2, fn,
                                      "" if same is None else "; identical to the stored kosz_%s: %s" % (case, same),
                                      time.time() - t0))


if __name__ == "__main__":
    main()
