"""
R38 -- independent verification of a reported counterexample to (HI) (38 Theorem 38.4's hypothesis): a whole state s
and a self double coset D with delta(D) = 2 whose run-minimal representative d is not an involution.

Checks, with code paths independent of the tree DP that found it (R38_lib.LowDelta):
 (a) d is a colour-preserving self-bijection of s (reds fixed), run-minimal (increasing on every source run; d^{-1}
     increasing on every target run), and run_minimal_of(s, s, d) = d (iterated sorting); d is not an involution;
 (b) delta(D) = deg psi_d - 2 N_s + 2 N_d computed directly from d (pairwise crossing degrees, run counts);
 (c) wholeness of s by the FULL contingency-matrix enumeration of all self double cosets (R38_lib.double_cosets):
     every non-identity coset has delta > 0; list of all delta = 2 cosets and their involution status;
 (d) for D: (HCyc) of 38 Remark 38.4'' and the cycle type;
 (e) optionally (--id): the conclusion of Theorem 38.4 at s -- rank of the identity components of
     {e_1(R) g_s} u {Psi_D : delta(D) = 2} at #+4 random points mod p (parameters 1) = #runs + #{delta = 2}.

    python3 R38_verify_ce.py CASE "STATE" "d0,d1,..." [--id]
"""
import os
import sys
import time
import random
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R38_lib as L  # noqa: E402
from R38_hi_scan import analyse_d, cycles  # noqa: E402
T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


def main():
    name, stext, dtext = sys.argv[1], sys.argv[2], sys.argv[3]
    cs = L.case(name)
    s = L.parse(stext)
    d = tuple(int(x) for x in dtext.replace("(", "").replace(")", "").split(","))
    n = len(s)
    log("case %s content %s, state %s (%d strands), d = %s" % (name, cs.content, L.text(s), n, d))
    # (a)
    assert sorted(d) == list(range(n))
    colour_ok = all(s[d[p]] == s[p] for p in range(n))
    reds = [p for p in range(n) if s[p] < 0]
    reds_ok = all(d[p] == p for p in reds)
    src_inc = all(d[p] < d[p + 1] for (_, p0, ln) in L.runs(s) for p in range(p0, p0 + ln - 1))
    dinv = [None] * n
    for p, q in enumerate(d):
        dinv[q] = p
    tgt_inc = all(dinv[q] < dinv[q + 1] for (_, q0, ln) in L.runs(s) for q in range(q0, q0 + ln - 1))
    log("(a) colour-preserving %s, reds fixed %s, increasing on source runs %s, d^-1 increasing on target runs %s, "
        "run_minimal_of(d) = d %s, involution %s" % (colour_ok, reds_ok, src_inc, tgt_inc,
                                                     L.run_minimal_of(s, s, d) == d, all(d[d[p]] == p for p in range(n))))
    # (b)
    Ns = L.Nst(s)
    rid = L.runid(s)
    m = Counter((rid[p], rid[d[p]]) for p in range(n) if s[p] > 0)
    Nd = sum(v * (v - 1) // 2 for v in m.values())
    deg = L.degpsi(cs.adj, s, d)
    log("(b) deg psi_d = %d, N_s = %d, N_d = %d, delta = %d" % (deg, Ns, Nd, deg - 2 * Ns + 2 * Nd))
    log("    cycles of d: %s" % cycles(d))
    log("    same-colour inversions: %s" % [(p, q) for p in range(n) for q in range(p + 1, n)
                                             if s[p] > 0 and s[p] == s[q] and d[p] > d[q]])
    inv, hcyc, ctype, k = analyse_d(s, d)
    log("(d) (HCyc) %s, cycle type %s, ncc %d" % (hcyc, ctype, k))
    # (c)
    cos = L.double_cosets(cs.adj, s, s)
    nontriv = [D for D in cos if any(D["d"][p] != p for p in range(n))]
    mind = min(D["delta"] for D in nontriv)
    d2 = [D for D in nontriv if D["delta"] == 2]
    log("(c) full enumeration: %d self double cosets, min delta over non-identity = %d (whole iff > 0); %d with "
        "delta = 2, of which non-involutions: %d; our d among them: %s" % (
            len(cos), mind, len(d2), sum(1 for D in d2 if any(D["d"][D["d"][p]] != p for p in range(n))),
            any(D["d"] == d for D in d2)))
    for D in d2:
        if any(D["d"][D["d"][p]] != p for p in range(n)):
            log("    non-involution delta=2: %s cycles %s" % (D["d"], cycles(D["d"])))
    if "--id" in sys.argv:
        # REDUCTION (from the proof of 38 Theorem 38.4, which is correct): if b = p g + sum beta_D Psi_D has Id(b) = 0,
        # every <=-maximal D with beta_D != 0 has a NON-involutive d (otherwise Lemmas 38.5, 38.6 give a
        # contradiction).  So the support of beta lies in the down-set (Bruhat order on minimal representatives) of
        # the non-involutive delta = 2 cosets, and Id is injective on B_2(T,T) iff it is injective on
        # span{e_1(R) g} + span{Psi_D : D in that down-set}.  The left idempotent is omitted: on M_s it acts as the
        # identity, so the class coefficients on M_s are unchanged.
        bad = [D for D in d2 if any(D["d"][D["d"][p]] != p for p in range(n))]
        down = [D for D in d2 if any(L.bruhat_leq(D["d"], B["d"]) for B in bad)]
        if "--full" in sys.argv:
            down = d2
        log("(e) non-involutive delta=2 cosets: %d; delta=2 cosets in their down-set: %d (of %d)" % (
            len(bad), len(down), len(d2)))
        rnd = random.Random(3838)
        par1 = L.ParamsMod(cs, ones=True)
        rr = [(p0, ln) for (_, p0, ln) in L.runs(s)]
        mpts = len(rr) + len(down) + 4
        Ps = [L.rand_point_mod(n, rnd) for _ in range(mpts)]
        ident = tuple(range(n))
        rows = [[sum(P[p] for p in range(p0, p0 + ln)) % L.PR for P in Ps] for (p0, ln) in rr]
        for j, D in enumerate(down):
            sc, gens = L.pushpull_mod(s, s, D["d"], par1, left_g=False)
            # identity-class coefficient only, with pruning (validated: R38_prune_check.py)
            rows.append(L.id_component_mod(s, gens, Ps, par1, sc))
            if (j + 1) % 10 == 0 or j + 1 == len(down):
                log("    Psi_D %d / %d computed" % (j + 1, len(down)))
        rk = L.modp_rank(rows, L.PR)
        log("(e) rank of the identity components = %d, #runs + #(delta2 cosets used) = %d -> %s" % (
            rk, len(rows), "Id INJECTIVE on B_2(T,T) (certificate, with the reduction above)" if rk == len(rows)
            else "RANK DEFICIT"))
        rk2 = L.modp_rank(rows + [rows[-1]], L.PR)
        log("    control: a duplicated row gives rank %d of %d rows" % (rk2, len(rows) + 1))


if __name__ == "__main__":
    main()
