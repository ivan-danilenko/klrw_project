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
Negative control: --flip-rel T,V,k  flips the sign of the k-th coefficient (in the sorted mids) of the first relation of
the off-diagonal block (T, V) before the recursion; output tagged ctl.

Output 36_data/kosz_CASE[_TAG].json.gz: summands [type, h, r], components [src, tgt, coeff, T0, T1].

    sage -python 36_koszul.py CASE [--flip-rel T,V,k] [--tag TAG] [--rel rel|rel37]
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


def main():
    case = sys.argv[1]
    tag = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else ""
    t0 = time.time()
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
                # (c) injectivity of iota_h: the Koszul vectors are independent (rank = number)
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
    log("(c) generator maps iota_h injective at every (T, h): %s (failures %d)" % (inj_bad == 0, inj_bad))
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
    X.jdump(dict(case=case, cover=cover, summands=ksumm, components=comps, equal_terms=(dimsK == pred),
                 injective=(inj_bad == 0), b2_bad=len(bad_b2), byh=byh), fn)
    log("RESULT %s%s: terms equal (26.6): %s; injective: %s; quotient dims = [q^2]C': %s; written %s [%.0fs]" % (
        case, (" [" + tag + "]") if tag else "", dimsK == pred, inj_bad == 0, not bad_b2, fn, time.time() - t0))


if __name__ == "__main__":
    main()
