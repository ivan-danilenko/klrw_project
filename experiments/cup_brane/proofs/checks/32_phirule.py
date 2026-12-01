"""
32 -- the push-pull elements  Phi_TU = g_T psi_d psi_{w^U} g_U  (d = run-minimal representative of the unique delta = 1 double
coset s_T -> s_U, by bubble sort; w^U = in every U-run, the reversal of the order of the blocks received from the T-runs) for
every arrow pair of WHOLE types, computed in the localized polynomial representation (32_loc.py) only -- no klrw product, no
stored arrow.  Checks:
  (1) deg Phi_TU = 1 + o_T - o_U (element degree: crossing degrees of the word);
  (2) Phi_TU != 0 (operator non-zero on run-symmetric inputs);
  (3) the stored 2-cycle alpha_TU alpha_UT equals kappa_TU * Phi_TU Phi_UT as operators on run-symmetric inputs of s_T,
      kappa a constant (reported); also the stored arrow alpha_TU = lambda_TU * Phi_TU (lambda reported).
Output 32_data/phirule_CASE.json.

    sage -python 32_phirule.py CASE [--max N] [--nocycle] [--sample N]     (--nocycle: only (1), (2) and alpha = lambda Phi)
"""
import os
import sys
import json
import time
import importlib
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

R31 = importlib.import_module("31_rel")
W = importlib.import_module("26_whole")
LOC = importlib.import_module("32_loc")
LR = importlib.import_module("32_locrule")
GC = importlib.import_module("32_gysin_check")
CY = importlib.import_module("32_cycles")
T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


def block_reversal(s_tgt, d, s_src):
    """w on the positions of s_tgt: inside every run of s_tgt, reverse the order of the blocks of strands that come from the
    same run of s_src (d: source position -> target position)"""
    ridS, _ = CY.run_index(s_src)
    ridT, runsT = CY.run_index(s_tgt)
    inv = {q: p for p, q in enumerate(d)}
    w = list(range(len(s_tgt)))
    for (c, p0, ln) in runsT:
        pos = list(range(p0, p0 + ln))
        blocks = []
        for q in pos:
            r = ridS[inv[q]]
            if blocks and blocks[-1][0] == r:
                blocks[-1][1].append(q)
            else:
                blocks.append((r, [q]))
        assert len(set(r for r, _ in blocks)) == len(blocks), "blocks not consecutive"
        new = [q for _, b in reversed(blocks) for q in b]
        for q, q2 in zip(sum([b for _, b in blocks], []), [None] * ln):
            pass
        order = [q for _, b in blocks for q in b]      # positions in block order (= pos)
        # strand at order[i] goes to position p0 + (index of order[i] in the reversed listing)
        for i, q in enumerate(new):
            w[q] = p0 + i
    return w


def ratio_const(A, B):
    """A = k * B with k constant (A, B operator dicts); returns k, 0 if both zero, None otherwise"""
    if not A and not B:
        return 0
    if not A or not B or set(A) != set(B):
        return None
    k = None
    for key in A:
        r = A[key] / B[key]
        if not (r.numerator().is_constant() and r.denominator().is_constant()):
            return None
        if k is None:
            k = r
        elif r != k:
            return None
    return k


def main():
    case = sys.argv[1]
    mx = int(sys.argv[sys.argv.index("--max") + 1]) if "--max" in sys.argv else None
    C = W.Case(case)
    terms = json.load(open(os.path.join(HERE, "26_data", "terms_%s.json" % case)))
    nW = sum(1 for t in terms["types"] if t["member"])
    d_, M_ = R31.PARTS[case]
    import pickle
    P0 = pickle.load(open(os.path.join(R31.SCRATCH, d_, "%s_part_0_of_%d.pkl" % (case, M_)), "rb"))
    P0.pop("products", None)
    st = P0["states"]
    PN = P0["PN"]
    S = lambda X: C.parse(st[X].replace("V", ""))
    Lc = LOC.Loc(C, len(S(0)), PN, keep_params=False)
    arrows = sorted(tuple(x) for x in P0["arrows"] if x[0] < nW and x[1] < nW)
    tag = ""
    if "--sample" in sys.argv:
        # the same random sample of whole types as 32_locrule.py --sample N (random.seed(32)); arrows out of them
        import random as _r
        _r.seed(32)
        samp = set(_r.sample(list(range(nW)), min(int(sys.argv[sys.argv.index("--sample") + 1]), nW)))
        arrows = [a for a in arrows if a[0] in samp]
        tag = "_sample"
    gop = {}

    def G(X):
        if X not in gop:
            gop[X] = Lc.elem_from_json(S(X), P0["g_json"][X])
        return gop[X]
    phi = {}
    stat = Counter()
    lam = Counter()
    for (T, U) in arrows[:mx] if mx else arrows:
        sT, sU = S(T), S(U)
        mv = LR.moves(C, sT, sU)
        one = [x for x in mv if x[0] == 1]
        assert min(x[0] for x in mv) == 1 and len(one) == 1
        _, d, piece, _ = one[0]
        wU = block_reversal(sU, d, sT)
        wd = GC.bubble_word(d)
        ww = GC.bubble_word(wU)
        # degree
        deg = W.deg_of(C, sT, d) + W.deg_of(C, sU, wU)
        want = 1 + W.Nruns(sT) - W.Nruns(sU)
        stat["degree ok" if deg == want else "degree WRONG"] += 1
        op1, t1 = Lc.word_op(sT, wd)
        assert t1 == sU
        op2, t2 = Lc.word_op(sU, ww)
        assert t2 == sU
        ph = Lc.compose(Lc.compose(G(T), op1), Lc.compose(op2, G(U)))
        phs = Lc.on_symmetric(ph, sT)
        phi[(T, U)] = ph
        stat["Phi != 0" if phs else "Phi = 0"] += 1
        inv = sum(1 for p in range(len(sT)) for q in range(p + 1, len(sT)) if sT[p] > 0 and sT[p] == sT[q] and d[p] > d[q])
        al = Lc.on_symmetric(Lc.elem_from_json(sT, P0["arrow_json"]["%d->%d" % (T, U)]), sT)
        k = ratio_const(al, phs)
        lam[("inv" if inv else "no inv", str(k))] += 1
    log("%s: %d arrow pairs of whole types: %s" % (case, len(phi), sorted(stat.items())))
    log("stored arrow = lambda * Phi: %s" % sorted(lam.items()))
    kap = Counter()
    if "--nocycle" in sys.argv:
        phi = {}
    for (T, U) in phi:
        if (U, T) not in phi:
            continue
        sT = S(T)
        cyc = Lc.on_symmetric(Lc.compose(Lc.elem_from_json(sT, P0["arrow_json"]["%d->%d" % (T, U)]),
                                         Lc.elem_from_json(S(U), P0["arrow_json"]["%d->%d" % (U, T)])), sT)
        pp = Lc.on_symmetric(Lc.compose(phi[(T, U)], phi[(U, T)]), sT)
        mv = LR.moves(C, sT, S(U))
        d = [x for x in mv if x[0] == 1][0][1]
        inv = sum(1 for p in range(len(sT)) for q in range(p + 1, len(sT)) if sT[p] > 0 and sT[p] == sT[q] and d[p] > d[q])
        kap[("inv" if inv else "no inv", str(ratio_const(cyc, pp)))] += 1
    log("2-cycle = kappa * Phi_TU Phi_UT (full operator on run-symmetric inputs): %s" % sorted(kap.items()))
    json.dump(dict(case=case, stat=dict(stat), lam={"%s|%s" % k: v for k, v in lam.items()},
                   kappa={"%s|%s" % k: v for k, v in kap.items()}),
              open(os.path.join(HERE, "32_data", "phirule_%s%s.json" % (case, tag)), "w"))


if __name__ == "__main__":
    main()
