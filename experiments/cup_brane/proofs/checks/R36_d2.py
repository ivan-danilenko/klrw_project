"""
R36 -- EXACT checks of the deliverable 36_data/kosz_CASE.json.gz in MY OWN polynomial representation (R36_lib; over Z /
Q, parameters 1; no evaluation at random points, no code of 36 / R32 / 34 imported).

  arrows:  for every arrow pair (T, U) of 36's cartan file:
           * my Move: exactly one delta = 1 double coset, all delta >= 1, degree of psi_d psi_{w^U} = 1 + o_T - o_U;
           * g_T^2 = g_T (on the test polynomials), Phi_TU != 0, g_T Phi_TU g_U = Phi_TU;
           * word independence: Phi_TU with bubble-sort words = Phi_TU with "rightmost inverted pair first" words;
           * the export 36_data/kosz36_CASE.json.gz (klrw-basis expansions at parameters 1, written by 36): every
             component element = c * (my Phi_TU) (one component per arrow pair checked, and its coefficient c).
           (equalities are tested on the 2^m basis polynomials of Q[y_s] over the colour-symmetric polynomials, which is
           an exact test, R36_lib docstring)
  d2:      d^2 = 0 at (source x, target z) components: sum_y c_xy c_yz Phi_{T U} Phi_{U V} acts by 0 on the test
           polynomials of s_T (exact; = 0 in A by faithfulness).  --sample N (random sources) or all sources of the
           source types T with T % M == k (--part k M).

    sage -python R36_d2.py CASE arrows
    sage -python R36_d2.py CASE d2 [--part k M] [--sample-sources N --seed S]
"""
import os
import sys
import time
import random
from fractions import Fraction
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R36_lib as RL  # noqa: E402

T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


def eq_list(F, G):
    return all(f == g for f, g in zip(F, G))


def main_arrows(case):
    ty = RL.jload(os.path.join(RL.DATA36, "types_%s.json.gz" % case))
    st = [RL.parse_state(x) for x in ty["states"]]
    cart = RL.jload(os.path.join(RL.DATA36, "cartan_%s.json.gz" % case))
    arrows = sorted(tuple(a) for a in cart["arrows"])
    A = RL.Arrows(case, st)
    A2 = RL.Arrows(case, st, wordfun=RL.word_rightmost_first)
    adj = A.adj
    stt = Counter()
    # g_T^2 = g_T; offsets
    for T, s in enumerate(st):
        tp = RL.test_polys(s)
        g1 = [RL.apply_g(f, s, adj) for f in tp]
        g2 = [RL.apply_g(f, s, adj) for f in g1]
        stt["g^2 = g" if eq_list(g1, g2) else "g^2 != g"] += 1
        stt["offset o_T = N_s as in 36's file" if ty["offsets"][T] == RL.Nruns(s) else "OFFSET DIFFERS"] += 1
    log("idempotents: %s" % dict(stt))
    # export: one component per arrow pair
    ex = RL.jload(os.path.join(RL.DATA36, "kosz36_%s.json.gz" % case))
    kz = RL.jload(os.path.join(RL.DATA36, "kosz_%s.json.gz" % case))
    first = {}
    for n_, (src, tgt, c, T, U) in enumerate(kz["components"]):
        if (T, U) not in first:
            first[(T, U)] = (n_, Fraction(c))
    exd = ex["differential"]
    assert len(exd) == len(kz["components"])
    st2 = Counter()
    bad = []
    for n_, (T, U) in enumerate(arrows):
        M = A.move(T, U)
        s = st[T]
        st2["one delta=1 coset, all delta >= 1" if M.ok else "MOVE NOT OK"] += 1
        st2["degree = 1 + o_T - o_U" if M.deg == M.want else "DEGREE WRONG"] += 1
        st2["with same-colour inversions" if M.ncc else "inversion-free"] += 1
        tp = RL.test_polys(s)
        ph = [A.act(f, T, U) for f in tp]
        st2["Phi != 0" if any(ph) else "PHI = 0"] += 1
        gpg = [RL.apply_g(A.act(RL.apply_g(f, s, adj), T, U), st[U], adj) for f in tp]
        st2["g Phi g = Phi" if eq_list(gpg, ph) else "g Phi g != Phi"] += 1
        ph2 = [A2.act(f, T, U) for f in tp]
        if A2.move(T, U).wd != M.wd:
            st2["word of d differs from bubble"] += 1
        st2["Phi word-independent (bubble = rightmost-first)" if eq_list(ph, ph2) else "PHI DEPENDS ON THE WORD"] += 1
        if (T, U) in first:
            k, c = first[(T, U)]
            e = exd[k]
            assert e["src"] == kz["components"][k][0] and e["tgt"] == kz["components"][k][1]
            assert e["arrow"] == "%d->%d" % (T, U)
            el = [A.act_json(f, s, e["element"]) for f in tp]
            want = [{m: c * v for m, v in f.items()} for f in ph]
            ok = eq_list(el, want)
            st2["export element = c * my Phi" if ok else "EXPORT ELEMENT != c * my Phi"] += 1
            if not ok:
                bad.append((T, U))
        else:
            st2["arrow not used by the complex"] += 1
        if n_ % 2000 == 1999:
            log("   %d / %d arrows; %s" % (n_ + 1, len(arrows), dict(st2)))
    log("arrows: %d; %s; mismatches %s" % (len(arrows), dict(st2), bad[:5]))
    # all export elements: c * (expansion of the first component of the pair) -- the expansions agree up to the coefficient
    st3 = Counter()
    exp_by_pair = {}
    for k, (src, tgt, c, T, U) in enumerate(kz["components"]):
        e = exd[k]
        if e["src"] != src or e["tgt"] != tgt or e["arrow"] != "%d->%d" % (T, U):
            st3["EXPORT INDEXING MISMATCH"] += 1
            continue
        terms = {(t_["right_state"], tuple(t_["word"]), tuple(sorted(t_["dots"].items()))): Fraction(t_["coeff"])
                 for t_ in e["element"]}
        c = Fraction(c)
        norm = {kk: v / c for kk, v in terms.items()}
        if (T, U) not in exp_by_pair:
            exp_by_pair[(T, U)] = norm
            st3["pair seen"] += 1
        else:
            st3["export element = c * same expansion" if norm == exp_by_pair[(T, U)] else "EXPORT ELEMENT DIFFERS"] += 1
    sm = ex["summands"]
    st4 = Counter()
    for i, (T, h, r) in enumerate(kz["summands"]):
        s_ = sm[i]
        st4["summand (id, type, h, index) equal" if (s_["id"], s_["type"], s_["h"], s_["koszul_index"]) == (i, T, h, r)
            else "SUMMAND MISMATCH"] += 1
        st4["state = type's state" if s_["state"].replace("V", "") == ty["states"][T] else "STATE MISMATCH"] += 1
        g = [A.act_json(f, st[T], s_["idempotent"]) for f in RL.test_polys(st[T])]
        g0 = [RL.apply_g(f, st[T], adj) for f in RL.test_polys(st[T])]
        st4["idempotent = my g_T" if eq_list(g, g0) else "IDEMPOTENT MISMATCH"] += 1
    log("export: components %s; summands %s" % (dict(st3), dict(st4)))
    badkeys = [k for k in list(st2) + list(st3) + list(st4) + list(stt)
               if k in ("g^2 != g", "OFFSET DIFFERS", "MOVE NOT OK", "DEGREE WRONG", "PHI = 0", "g Phi g != Phi",
                        "PHI DEPENDS ON THE WORD", "EXPORT ELEMENT != c * my Phi", "EXPORT INDEXING MISMATCH",
                        "EXPORT ELEMENT DIFFERS", "SUMMAND MISMATCH", "STATE MISMATCH", "IDEMPOTENT MISMATCH")]
    log("RESULT %s arrows: %s" % (case, "all checks passed" if not bad and not badkeys else "FAILURES %s" % badkeys))


def main_d2(case):
    ty = RL.jload(os.path.join(RL.DATA36, "types_%s.json.gz" % case))
    st = [RL.parse_state(x) for x in ty["states"]]
    kz = RL.jload(os.path.join(RL.DATA36, "kosz_%s.json.gz" % case))
    A = RL.Arrows(case, st)
    summ = kz["summands"]
    outs = defaultdict(list)
    for (src, tgt, c, T, U) in kz["components"]:
        outs[src].append((tgt, Fraction(c), T, U))
    if "--part" in sys.argv:
        k, M = int(sys.argv[sys.argv.index("--part") + 1]), int(sys.argv[sys.argv.index("--part") + 2])
    else:
        k, M = 0, 1
    srcs_by_T = defaultdict(list)
    for x, (T, h, r) in enumerate(summ):
        if h >= 2 and T % M == k:
            srcs_by_T[T].append(x)
    if "--sample-sources" in sys.argv:
        N = int(sys.argv[sys.argv.index("--sample-sources") + 1])
        seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 3636
        allx = sorted(x for v in srcs_by_T.values() for x in v)
        pick = set(random.Random(seed).sample(allx, min(N, len(allx))))
        srcs_by_T = {T: [x for x in v if x in pick] for T, v in srcs_by_T.items()}
        srcs_by_T = {T: v for T, v in srcs_by_T.items() if v}
        log("sampled %d sources (seed %d) in %d source types" % (len(pick), seed, len(srcs_by_T)))
    stat = Counter()
    bad = []
    nprod = 0
    ncomp = 0
    nvec = 0
    inv_paths = 0
    for n_, T in enumerate(sorted(srcs_by_T)):
        s = st[T]
        tp = RL.test_polys(s)
        # coefficient vectors of d^2 at (x, z), indexed by the middle type
        vecs = defaultdict(dict)       # (V) -> {normalised vector}
        need = set()
        for x in srcs_by_T[T]:
            acc = defaultdict(lambda: defaultdict(Fraction))
            for (y, c1, _, U) in outs[x]:
                for (z, c2, _, V) in outs[y]:
                    acc[z][U] += c1 * c2
            for z, vec in acc.items():
                ncomp += 1
                V = summ[z][0]
                items = tuple(sorted((U, c) for U, c in vec.items() if c))
                if not items:
                    stat["d^2 component with all coefficients 0 (trivially 0)"] += 1
                    continue
                c0 = items[0][1]
                key = tuple((U, c / c0) for U, c in items)
                vecs[V][key] = (x, z)
                for U, _ in items:
                    need.add((U, V))
        # products of the needed 2-paths on the test polynomials of s_T
        first = {}
        prod = {}
        for (U, V) in sorted(need):
            if U not in first:
                first[U] = [A.act(f, T, U) for f in tp]
            prod[(U, V)] = [A.act(f, U, V) for f in first[U]]
            nprod += 1
            if A.move(T, U).ncc or A.move(U, V).ncc:
                inv_paths += 1
        for V, keys in vecs.items():
            for key, (x, z) in keys.items():
                nvec += 1
                tot = [dict() for _ in tp]
                for U, c in key:
                    for i, f in enumerate(prod[(U, V)]):
                        RL.Poly.add_into(tot[i], f, c)
                if any(tot):
                    bad.append((x, z))
                    stat["d^2 component NON-ZERO"] += 1
                else:
                    stat["d^2 component = 0 (exact)"] += 1
                if stat["control run"] < 300:
                    # negative control: the same combination with the sign of one 2-path whose product is non-zero
                    # flipped must be non-zero (vectors all of whose products vanish -- zero relations -- are counted)
                    nzU = [i_ for i_, (U, c) in enumerate(key) if any(prod[(U, V)])]
                    if not nzU:
                        stat["control skipped: every 2-path product in the vector is 0"] += 1
                    else:
                        stat["control run"] += 1
                        tot = [dict() for _ in tp]
                        for i_, (U, c) in enumerate(key):
                            for i, f in enumerate(prod[(U, V)]):
                                RL.Poly.add_into(tot[i], f, -c if i_ == nzU[0] else c)
                        stat["control detected (non-zero)" if any(tot) else "CONTROL NOT DETECTED"] += 1
        A.mv.clear()
        if n_ % 20 == 19:
            log("   %d / %d source types; (x, z) components %d (distinct normalised vectors %d); 2-path products %d "
                "(%d through an inversion arrow); %s" % (n_ + 1, len(srcs_by_T), ncomp, nvec, nprod, inv_paths,
                                                         dict(stat)))
    log("RESULT %s d2 part %d/%d: source types %d, sources %d, (x, z) components %d, distinct normalised coefficient "
        "vectors checked %d, 2-path products %d (%d through an arrow with a same-colour inversion); %s; non-zero at %s" % (
            case, k, M, len(srcs_by_T), sum(len(v) for v in srcs_by_T.values()), ncomp, nvec, nprod, inv_paths,
            dict(stat), bad[:5]))


if __name__ == "__main__":
    case, mode = sys.argv[1], sys.argv[2]
    if mode == "arrows":
        main_arrows(case)
    else:
        main_d2(case)
