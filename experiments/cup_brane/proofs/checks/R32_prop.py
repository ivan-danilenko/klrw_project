"""
R32 -- independent check of 32's Lemma 32.1, Lemma 32.2, Lemma 32.A, Prop. 32.4 (a)-(c) and of P32.4 (canonical arrow =
Phi_TU), with the referee's own code (R32_lib; nothing from 32_*).  For every arrow pair (T, U) of whole types (or a
sample):
  L1   brute force over ALL colour-preserving bijections s_T -> s_U: min_w deg psi_w + N_s + N_t >= 1, and the number of
       double cosets (contingency matrices) whose maximal-degree member has delta = 1 is exactly one; it agrees with the
       run-minimal construction of R32_lib.double_cosets;
  L2   deg Phi_TU = deg psi_d + deg psi_{w^U} = 1 + N(s_T) - N(s_U);
  LA   g_T acts as the identity on M_s (run-symmetric polynomials);
  Phi  operator of Phi_TU = g_T psi_d psi_{w^U} g_U (bubble-sort words; also with a second reduced word of d) on M_s,
       non-zero;
  (a)  equal to r^{f_U} pi^t_*(A_d f o tau_d)   (only for moves without same-colour inversion);
  P4   the stored canonical arrow (arrow_json of 31 / 26_koszul4, read-only) = lambda * Phi_TU: lambda reported;
  (b)  for arrow pairs both ways: operator of Phi_TU Phi_UT on M_s = the closed formula of Prop. 32.4(b);
  (c)  identity component of Phi_TU Phi_UT = r^{f_T+f_U} pi^s_*(E_TU / e^U_K);
  data the stored 2-cycle (R26b's klrw product of the rep arrows, read-only) = kappa * Phi_TU Phi_UT (kappa constant at
       parameters 1, a monomial with parameters).

    sage -python R32_prop.py CASE [--params] [--sample K] [--seed S] [--both] [--nocycle] [--nodata] [--only-inv]
    (--both: with --sample, also the arrows INTO the sampled types, so that the 2-cycles at them are complete)
"""
import os
import sys
import time
import random
import pickle
from collections import Counter, defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R32_lib as L  # noqa: E402

T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


def brute_L1(adj, s, t):
    Ns, Nt = L.Nruns(s), L.Nruns(t)
    rs, rt = L.runs(s), L.runs(t)
    rid_s, rid_t = L.run_id(s), L.run_id(t)
    best = {}
    mn = None
    for w in L.all_bijections(s, t):
        dg = L.deg_perm(adj, s, w)
        mn = dg if mn is None else min(mn, dg)
        key = tuple(sorted(Counter((rid_s[p], rid_t[w[p]]) for p in range(len(s)) if s[p] > 0).items()))
        if key not in best or dg > best[key][0]:
            Nd = sum(m * (m - 1) // 2 for (_, m) in key)
            best[key] = (dg, Nd)
    deltas = sorted(dg - Ns - Nt + 2 * Nd for (dg, Nd) in best.values())
    return mn + Ns + Nt, deltas


def main():
    case = sys.argv[1]
    keep = "--params" in sys.argv
    P0, whole = L.load_case(case)
    st = [L.parse_state(x) for x in P0["states"]]
    arrows = sorted(tuple(a) for a in P0["arrows"] if whole[a[0]] and whole[a[1]])
    aset = set(arrows)
    tag = ""
    if "--sample" in sys.argv:
        K = int(sys.argv[sys.argv.index("--sample") + 1])
        seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 3232
        rnd = random.Random(seed)
        Ts = set(rnd.sample(sorted(set(a for a, _ in arrows)), K))
        arrows = [a for a in arrows if a[0] in Ts or (a[1] in Ts and "--both" in sys.argv)]
        tag = "_sample%d_seed%d" % (K, seed)
    R = L.Rep(case, len(st[0]), keep=keep)
    gop = {}

    def G(X):
        if X not in gop:
            gop[X] = R.from_json(st[X], P0["g_json"][X])
        return gop[X]
    stat = Counter()
    lam = Counter()
    phi = {}
    moves = {}
    examples = defaultdict(list)
    for (T, U) in arrows:
        s, t = st[T], st[U]
        M = L.Move(R, s, t)
        moves[(T, U)] = M
        # L1
        mn, deltas = brute_L1(R.adj, s, t)
        stat["L1 brute: min delta >= 1 and exactly one delta=1 coset" if (mn >= 1 and deltas.count(1) == 1 and min(deltas) >= 1)
             else "L1 brute FAILS"] += 1
        stat["L1 run-minimal construction agrees with brute force" if M.deltas == deltas else "L1 construction DISAGREES"] += 1
        if not M.ok:
            stat["move not unique"] += 1
            continue
        if "--only-inv" in sys.argv and not M.ncc:
            continue
        # L2
        dg = L.deg_perm(R.adj, s, M.d) + L.deg_perm(R.adj, t, M.wU)
        stat["L2 degree ok" if dg == 1 + L.Nruns(s) - L.Nruns(t) else "L2 degree WRONG"] += 1
        # LA
        for X in (T, U):
            if ("LA", X) not in examples:
                examples[("LA", X)] = True
                stat["LA g acts as identity on M_s" if R.sym(G(X), st[X]) == {R.ident: R.one} else "LA FAILS"] += 1
        wd = L.bubble(M.d)
        ww = L.bubble(M.wU)
        assert L.apply_word_state(s, wd) == t and L.apply_word_state(t, ww) == t
        assert len(wd) == sum(1 for p in range(len(s)) for q in range(p + 1, len(s)) if M.d[p] > M.d[q])
        opd, _ = R.word(s, wd)
        opw, _ = R.word(t, ww)
        ph = R.comp(R.comp(G(T), opd), R.comp(opw, G(U)))
        phs = R.sym(ph, s)
        phi[(T, U)] = ph
        stat["Phi != 0" if phs else "Phi = 0"] += 1
        kind = "inv%d" % M.ncc
        # second reduced word of d
        wd2 = L.other_reduced_word(M.d)
        if wd2 != wd:
            opd2, _ = R.word(s, wd2)
            ph2 = R.sym(R.comp(R.comp(G(T), opd2), R.comp(opw, G(U))), s)
            stat["Phi independent of the reduced word of d (%s)" % kind if R.equal(ph2, phs)
                 else "Phi DEPENDS on the reduced word of d (%s)" % kind] += 1
            if not R.equal(ph2, phs) and len(examples["worddep"]) < 3:
                examples["worddep"].append((T, U, wd, wd2, str(R.ratio_const(ph2, phs))))
        if not M.ncc:
            fa = M.phi_formula()
            stat["(a) formula = operator of Phi" if R.equal(R.sym(fa, s), phs) else "(a) FAILS"] += 1
        # canonical arrow
        al = R.sym(R.from_json(s, P0["arrow_json"]["%d->%d" % (T, U)]), s)
        k = R.ratio_const(al, phs)
        lam[(kind, str(k))] += 1
    log("%s (%s): %d arrow pairs of whole types%s" % (case, "parameters kept" if keep else "parameters 1", len(arrows), tag))
    for k, v in sorted(stat.items()):
        log("   %s: %d" % (k, v))
    log("   stored canonical arrow = lambda * Phi_TU: %s" % sorted(lam.items()))
    for e in examples["worddep"]:
        log("   word dependence example (T, U, bubble word, other word, ratio):", e)
    if "--nocycle" in sys.argv:
        return
    # 2-cycles
    prods = {}
    if "--nodata" not in sys.argv:
        pref, nch = L.R26B[case]
        PN = None
        want = set((T, U, T) for (T, U) in phi if (U, T) in phi)
        for ch in range(nch):
            z = pickle.load(open(os.path.join(L.SCRATCH, "R26b_full", "%s_chunk_%03d_of_%03d.pkl" % (pref, ch, nch)), "rb"))
            PN = z["PN"]
            for k in want & set(z["res"]):
                prods[k] = z["res"][k]
            del z
        from alg import Alg
        A = Alg(list(L.CT[case]), L.state_text(st[0]))
        DN = [str(g) for g in A.D.gens() if str(g).startswith("x_")]
    st2 = Counter()
    kap = Counter()
    for (T, U) in sorted(phi):
        if (U, T) not in phi:
            continue
        s = st[T]
        M = moves[(T, U)]
        cyc = R.sym(R.comp(phi[(T, U)], phi[(U, T)]), s)
        kind = "inv%d" % M.ncc
        if not M.ncc:
            fb = R.sym(M.cycle_formula(), s)
            st2["(b) closed formula = operator of Phi_TU Phi_UT" if R.equal(fb, cyc) else "(b) FAILS"] += 1
            fc = M.id_formula()
            idc = cyc.get(R.ident, R.zero)
            st2["(c) identity component = r^(fT+fU) pi_*(E/e^U)" if fc == idc else "(c) FAILS"] += 1
            if fc != idc and len(examples["cfail"]) < 3:
                examples["cfail"].append((T, U, str(fc), str(idc)))
            st2["(c) zero" if not fc else "(c) non-zero"] += 1
        if prods:
            op = R.sym(R.from_r26b(s, prods[(T, U, T)], DN, PN), s)
            k = R.ratio_const(op, cyc)
            if k is None:
                kap[(kind, "NOT proportional")] += 1
            elif keep and k != 0:
                num, den = k.numerator(), k.denominator()
                mono = (len(num.monomials()) == 1 and len(den.monomials()) == 1)
                kap[(kind, "+-monomial" if mono and abs(num.coefficients()[0]) == abs(den.coefficients()[0]) else str(k))] += 1
            else:
                kap[(kind, str(k))] += 1
    for k, v in sorted(st2.items()):
        log("   %s: %d" % (k, v))
    if prods:
        log("   stored 2-cycle (R26b product of the rep arrows) = kappa * Phi_TU Phi_UT: %s" % sorted(kap.items()))
    for e in examples["cfail"]:
        log("   (c) failure example:", e)


if __name__ == "__main__":
    main()
