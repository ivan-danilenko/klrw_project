"""
R41 -- the complement idempotents of 39_data/idem_CASE.json.gz, checked EXACTLY with my own engine (R41_eng.py; nothing
from 39_* / 41_* imported), at points of MY value sets.  For every complement type T with source x:
  (H1)  [x] - combo(T) = sum_W combo(W) as an identity of 26's combinations (multiplicity 1);
  (dim) dim (g_xAg_x)_0 = #{delta = 0 self double cosets of x} (26 Lemma 26.2; R32_lib's enumeration) = 1 + #summands;
  (inj) the pull-backs of {g_x} u {a_W b_W} have rank (mod 2^61 - 1, a lower bound) = that dimension, so the evaluation
        is injective on (g_xAg_x)_0 (41 Lemma 41.1(i); the elements have degree 0);
  (idem) G_T^2 - G_T vanishes EXACTLY at the points, hence G_T^2 = G_T in A; G_T != 0, G_T != g_x;
  (lam) b_W a_W = lambda_W g_W (whole W) / lambda_W G_W (complement W) EXACTLY at points of t_W, for every summand.
Control (--ctl K): for the first K complements, the recorded lambda of the first summand negated: (lam) and (idem) must
fail.

    python3 R41_idem.py CASE [--types a:b] [--seed S] [--ctl K]
"""
import os
import sys
import random
import time
from fractions import Fraction
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R41_eng as E  # noqa: E402


def diff_zero(D1, D2):
    out = defaultdict(Fraction)
    for z, w in D1.items():
        out[z] += w
    for z, w in D2.items():
        out[z] -= w
    return not any(out.values())


def main():
    a = sys.argv[1:]
    case = a[0]
    seed = int(a[a.index("--seed") + 1]) if "--seed" in a else 4141043
    C = E.Case(case)
    lo, hi = (int(x) for x in a[a.index("--types") + 1].split(":")) if "--types" in a else (0, C.n)
    K = int(a[a.index("--ctl") + 1]) if "--ctl" in a else 0
    rng = random.Random(seed)
    cc = E.colours(C.st[0])
    VS = E.value_sets(cc, 4, rng)
    E.log("%s: idem file SHA-256 %s; my value sets (seed %d): %s" % (
        case, E.sha(os.path.join(HERE, "39_data", "idem_%s.json.gz" % case)), seed, VS))
    comps = [T for T in range(lo, min(hi, C.n)) if not C.whole[T]]
    st = Counter()
    bad = []
    t0 = time.time()
    lamc = Counter()
    for i, T in enumerate(comps):
        x = C.st[T]
        rec = C.idem[T]
        Ws = sorted(int(w) for w in rec["summands"])
        ok = {}
        ok["(H1) identity of 26's combinations"] = C.decomposition_ok(T)
        dim0 = sum(1 for c in C.cosets(x, x) if c["delta"] == 0)
        neg = sum(1 for c in C.cosets(x, x) if c["delta"] < 0)
        ok["no delta < 0 self coset; dim (g_xAg_x)_0 = 1 + #summands"] = (neg == 0 and dim0 == 1 + len(Ws))
        G = C.G(T)
        GG = E.prod(G, G)
        gx = C.g(x)
        abs_ = [term for (c, term) in G.parts[1:]]           # the products a_W b_W (in the order of the summands)
        pts = [E.point(x, VS[0])]
        rk = 0
        for stage in range(2):
            if stage == 1:
                pts = [E.point(x, vs, {c: rng.sample(range(n), n) for c, n in cc.items()}) for vs in VS for _ in range(2)]
            rows_d = []
            for el in [gx] + abs_:
                rd = {}
                for z in pts:
                    for zp, w in C.eng.pb(el, {z: Fraction(1)}).items():
                        rd[(z, zp)] = w
                rows_d.append(rd)
            cols = sorted(set(k for rd in rows_d for k in rd), key=repr)
            rk, _ = E.rank_mod_pivots(E.int_rows([[rd.get(c, Fraction(0)) for c in cols] for rd in rows_d]))
            if rk >= dim0:
                break
        ok["evaluation injective on (g_xAg_x)_0 (rank = dim)"] = (rk == dim0)
        idem_ok = True
        nz = False
        neq = False
        for z in pts:
            Dg = C.eng.pb(G, {z: Fraction(1)})
            Dgg = C.eng.pb(GG, {z: Fraction(1)})
            idem_ok &= diff_zero(Dg, Dgg)
            nz |= bool(Dg)
            neq |= not diff_zero(Dg, C.eng.pb(gx, {z: Fraction(1)}))
        ok["G_T^2 = G_T exactly at the points"] = idem_ok
        ok["G_T != 0"] = nz
        ok["G_T != g_x"] = neq
        # lambda: b_W a_W = lambda_W g_W (or G_W)
        lam_ok = True
        for W in Ws:
            info = rec["info"][str(W)]
            lam = Fraction(info["lam"])
            lamc[str(lam)] += 1
            prodterm = G.parts[1 + Ws.index(W)][1]
            aW, bW = prodterm.parts
            ba = E.prod(bW, aW)
            ref = C.g(C.st[W]) if C.whole[W] else C.G(W)
            zt = E.point(C.st[W], VS[1])
            Dba = C.eng.pb(ba, {zt: Fraction(1)})
            Dref = C.eng.pb(ref, {zt: Fraction(1)})
            lam_ok &= bool(Dref) and diff_zero(Dba, {k: lam * v for k, v in Dref.items()})
        ok["b_W a_W = lambda_W g_W exactly, every summand"] = lam_ok
        for k_, v in ok.items():
            st["%s: %s" % (k_, v)] += 1
        if not all(ok.values()):
            bad.append(T)
            E.log("  FAILED at type %d: %s" % (T, ok))
        # control
        if i < K:
            W0 = Ws[0]
            lam0 = Fraction(rec["info"][str(W0)]["lam"])
            Gc = C.G(T, lam_override={W0: -lam0})
            z = pts[0]
            det_idem = not diff_zero(C.eng.pb(Gc, {z: Fraction(1)}), C.eng.pb(E.prod(Gc, Gc), {z: Fraction(1)}))
            st["CONTROL lambda negated: G^2 != G detected: %s" % det_idem] += 1
        if (i + 1) % 100 == 0 or i + 1 == len(comps):
            E.log("  %d / %d complements (%.0f s); failed so far %d" % (i + 1, len(comps), time.time() - t0, len(bad)))
    E.log("RESULT %s complement idempotents %d..%d (%d types), own engine:" % (case, lo, hi, len(comps)))
    for k_, v in sorted(st.items()):
        E.log("   %6d  %s" % (v, k_))
    E.log("   lambda values: %s (total %d)" % (dict(lamc), sum(lamc.values())))
    E.log("types with a failed check: %d %s" % (len(bad), bad[:50]))


if __name__ == "__main__":
    main()
