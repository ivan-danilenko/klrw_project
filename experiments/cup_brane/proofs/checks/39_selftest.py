"""
39 -- validation of the engine of 39_lib (sparse modular orbit evaluation) against R32_lib's exact symbolic polynomial
representation (the referee's library of R32, validated against klrw in R32 §2.0; imported read-only).

For random pairs of stored states (whole states and complement sources of the case) and random double cosets D between
them (all delta, with and without same-colour inversions): the push-pull g_s psi_d psi_{w^t} g_t on M_s computed by both
libraries; every coefficient of R32's operator is evaluated EXACTLY (Fraction) at the base point of every value set of
the engine and reduced mod P, and compared with the engine's value; also the compositions of two push-pulls
(s -> t -> v, on M_s), full and at the base point (comp_base), against R32's composite.  Negative control: one engine
coefficient perturbed must be detected.

    sage -python 39_selftest.py CASE [NPAIRS] [SEED]
"""
import os
import sys
import random
import importlib
from fractions import Fraction
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
X = importlib.import_module("39_lib")
RL = X.RL


def r32_eval(R, f, E, t, q):
    """exact value of the R32 coefficient f (variables y_p of the state t) at the base point of value set q, mod P"""
    if not f:
        return 0
    pt = E.pk(t)
    point = []
    for p in range(len(t)):
        if pt[p] is None:
            point.append(0)
        else:
            c, k = pt[p]
            point.append(E.V[q][c][k])
    v = RL.qev(f, point)
    return X.fr_mod(v)


def compare(R, E, opR, opE, s, t, nq=3):
    """opR: R32 operator on M_s (keys position bijections s -> t, normalised); opE: engine operator on M_s"""
    rep = E.rep_table(s)
    conv = {}
    for k, f in opR.items():
        gi = int(rep[E.gindex(k, s, t)])
        conv.setdefault(gi, []).append(f)
    bad = 0
    keys = set(conv) | set(opE)
    for gi in keys:
        for q in range(nq):
            vr = sum(r32_eval(R, f, E, t, q) for f in conv.get(gi, [])) % X.P
            ve = int(opE[gi][q, E.e]) if gi in opE else 0
            if vr != ve:
                bad += 1
    return bad, len(keys)


def main():
    case = sys.argv[1]
    npairs = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    rnd = random.Random(seed)
    terms = X.jload(os.path.join(HERE, "26_data", "terms_%s.json" % case))
    states = [X.parse_state(t["member"] or t["combination"][0][0]) for t in terms["types"]]
    s0 = states[0]
    cc = Counter(a for a in s0 if a > 0)
    E = X.Eng(case, cc, Q=4, seed=seed)
    RL.CT.setdefault(case, X.CASES[case])
    R = RL.Rep(case, len(s0))
    X.log("%s: %d states, |G| = %d" % (case, len(states), E.nG))
    stat = Counter()
    done = 0
    tries = 0
    while done < npairs and tries < 50 * npairs:
        tries += 1
        s, t, v = rnd.choice(states), rnd.choice(states), rnd.choice(states)
        cos1 = X.cosets(E.adj, s, t)
        cos2 = X.cosets(E.adj, t, v)
        # prefer cosets with a same-colour inversion half of the time
        c1 = rnd.choice([c for c in cos1 if c["delta"] <= 3] or cos1)
        c2 = rnd.choice([c for c in cos2 if c["delta"] <= 3] or cos2)
        if rnd.random() < 0.5:
            inv1 = [c for c in cos1 if X.ncc_of(s, c["d"]) > 0 and c["delta"] <= 4]
            if inv1:
                c1 = rnd.choice(inv1)
        d1, d2 = c1["d"], c2["d"]
        # R32 symbolic
        op1, t1 = R.word(s, RL.bubble(d1))
        op1b, _ = R.word(t, RL.bubble(RL.block_reversal(t, d1, s)))
        g_t = gdiv_r32(R, t)
        A_R = R.sym(R.comp(R.comp(op1, op1b), g_t), s)
        op2, _ = R.word(t, RL.bubble(d2))
        op2b, _ = R.word(v, RL.bubble(RL.block_reversal(v, d2, t)))
        g_v = gdiv_r32(R, v)
        B_R = R.sym(R.comp(R.comp(op2, op2b), g_v), t)
        AB_R = R.sym(R.comp(A_R, B_R), s)
        # engine
        A_E = E.pp(s, t, d1)
        B_E = E.pp(t, v, d2)
        AB_E = E.sym(E.comp(A_E, B_E), s)
        b1, n1 = compare(R, E, A_R, A_E, s, t)
        b2, n2 = compare(R, E, AB_R, AB_E, s, v)
        # base-point composition
        Bb = E.base(B_E)
        AB_b = E.comp_base(A_E, Bb, s)
        b3 = sum(1 for k in set(AB_b) | set(AB_E)
                 if not ((AB_b.get(k) if k in AB_b else 0) == (AB_E[k][:, E.e] if k in AB_E else 0)).all())
        wanted = list(AB_E)[:3]
        AB_w = E.comp_base(A_E, Bb, s, wanted)
        b4 = sum(1 for k in wanted if not (AB_w[k] == AB_E[k][:, E.e]).all())
        inv = "inv" if X.ncc_of(s, d1) else "noinv"
        stat["push-pull (%s): keys compared %s" % (inv, "all equal" if b1 == 0 else "MISMATCH")] += 1
        stat["composite: keys compared %s" % ("all equal" if b2 == 0 else "MISMATCH")] += 1
        stat["comp_base (all classes) = full composite at the base point: %s" % (b3 == 0)] += 1
        stat["comp_base (wanted classes) = full composite: %s" % (b4 == 0)] += 1
        stat["nonzero push-pull"] += int(bool(A_E))
        # negative control: perturb one coefficient
        if A_E:
            k0 = next(iter(A_E))
            A_bad = dict(A_E)
            A_bad[k0] = (A_E[k0] + 1) % X.P
            bb, _ = compare(R, E, A_R, A_bad, s, t)
            stat["control (one coefficient + 1) detected: %s" % (bb > 0)] += 1
        done += 1
        if done % 5 == 0:
            X.log("  %d pairs: %s" % (done, dict(stat)))
    X.log("RESULT %s:" % case)
    for k, v in sorted(stat.items()):
        X.log("   %5d  %s" % (v, k))


def gdiv_r32(R, s):
    """divided-power idempotent of the runs of s in R32's representation (copy of 37_lib.gdiv / 35_lib.Ops.gdiv)"""
    op = {R.ident: R.one}
    for (c, p0, ln) in RL.runs(s):
        if ln == 1:
            continue
        if ln == 2:
            mono, w = R.y[p0], [p0 + 1]
        elif ln == 3:
            mono, w = R.y[p0] ** 2 * R.y[p0 + 1], [p0 + 1, p0 + 2, p0 + 1]
        else:
            raise NotImplementedError(ln)
        wo, t = R.word(s, w)
        assert t == s
        f = R.comp({R.ident: mono * R.r(c) ** (-(ln * (ln - 1) // 2))}, wo)
        op = R.comp(op, f)
    return op


if __name__ == "__main__":
    main()
