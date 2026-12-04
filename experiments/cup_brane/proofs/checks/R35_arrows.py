"""
R35 -- independent recomputation of front 35's Rule SHORT (35 §5.1) with the referee's own code (R35_lib, R35_idem).

For an arrow T1 -> T2 with a complement end (stored states x1, x2; complement idempotents = the referee's own Theorem 35.2
elements, R35_idem.Builder; whole: g_x), every double coset D: x1 -> x2 with delta(D) = 1 (own enumeration):
    Z_D := g_{T1} Phi_D g_{T2}   (Phi_D with RIGHT-INSERTION reduced words, not 35's bubble sort)
Since Z_D and the stored arrow alpha (klrw json element) both lie in Hom^1(P'_{T1}, P'_{T2}), one-dimensional when
[q^1]C' = 1 (positivity), Z_D = kappa_D alpha EXACTLY with kappa_D = (f.Z_D)/(f.alpha) for ANY f with f.alpha != 0; a
second f is used as a consistency check of the implementation.  Rule SHORT: D* = the coset with kappa != 0 and
l(d) - N_d minimal; test kappa_{D*} = 1 and that D* is unique.
Controls: (n2) the complement idempotent(s) left out (Phi_D alone, or with one idempotent): proportional to alpha on the
two tests?  (n4) "Rule LONG" (longest non-zero coset): kappa = 1?  (n5) the shortest delta = 1 coset regardless of Z.

    sage -python R35_arrows.py CASE [--sample N] [--seed S] [--zero35]   (--zero35: add the arrows at which front 35
    recorded that the shortest coset gives 0, read from 35_data/arrows_CASE_p1.json for SELECTION ONLY)
"""
import os
import sys
import json
import time
import random
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import R35_lib as L  # noqa: E402
import R35_idem as I  # noqa: E402

T0 = time.time()


def log(*a):
    import resource
    print("[%7.1fs]" % (time.time() - T0), *a,
          "{%.2f GB}" % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30), flush=True)


def ratio(P, h, a):
    """h = k a with k constant?  -> k (0 if h = 0), None if not proportional"""
    if h == 0:
        return 0
    if a == 0:
        return None
    m, c = next(iter(a.dict().items()))
    k = h.dict().get(m, 0) / c
    return k if h == k * a else None


def main():
    a = sys.argv[1:]
    case = a[0]
    C = L.Case(case)
    P = L.Poly(C.ct, C.L)
    dec = {r["U"]: r for r in L.jload(os.path.join(L.CK, "35_data", "decomp_%s.json" % case))["rows"]}
    B = I.Builder(C, P, dec)
    if "--deg" in a:        # larger test sets (degree up to D, 8 random combinations), for arrows the default misses
        D = int(a[a.index("--deg") + 1])
        B.T = (lambda s, B=B, D=D: B.tests.setdefault(s, L.run_symmetric_tests(P, s, nrand=8, deg=D, seed=hash(s) % 1000)))
    arrows = [tuple(x) for x in C.P0["arrows"] if not (C.whole[x[0]] and C.whole[x[1]])]
    rnd = random.Random(int(a[a.index("--seed") + 1]) if "--seed" in a else 3535)
    sel = set()
    if "--sample" in a:
        sel |= set(rnd.sample(arrows, int(a[a.index("--sample") + 1])))
    zero35 = set()
    if "--zero35" in a:
        A35 = L.jload(os.path.join(L.CK, "35_data", "arrows_%s_p1.json" % case))
        for r in A35["rows"]:
            nz = [c for c in r["cosets"] if c["kappa"] != "0"]
            mn = min(c["len"] - c["Nd"] for c in r["cosets"])
            short = [c for c in r["cosets"] if c["len"] - c["Nd"] == mn]
            if any(c["kappa"] == "0" for c in short) and nz:      # 35's '58': some coset of minimal length gives 0
                zero35.add((r["T1"], r["T2"]))
        sel |= zero35
        log("arrows where front 35 recorded that the shortest coset gives 0: %d" % len(zero35))
    if "--minus35" in a:     # arrows at which front 35 recorded a coset with kappa = -1 (selection only)
        A35 = L.jload(os.path.join(L.CK, "35_data", "arrows_%s_p1.json" % case))
        m35 = set((r["T1"], r["T2"]) for r in A35["rows"] if any(c["kappa"] == "-1" for c in r["cosets"]))
        log("arrows where front 35 recorded a coset with kappa = -1: %d" % len(m35))
        sel |= m35
    sel = sorted(sel)
    log("%s: %d arrows to test (of %d with a complement end)" % (case, len(sel), len(arrows)))
    stat = Counter()
    rows = []
    for n, (T1, T2) in enumerate(sel):
        x1, x2 = C.state[T1], C.state[T2]
        kind = ("C" if not C.whole[T1] else "W") + "->" + ("C" if not C.whole[T2] else "W")
        alpha = P.json_element(x1, C.P0["arrow_json"]["%d->%d" % (T1, T2)])
        g1 = B.gfun(T1)
        g2 = B.gfun(T2)
        if g1 is None or g2 is None:
            stat["complement idempotent not built (arrow skipped)"] += 1
            continue
        tests = []
        for f in B.T(x1):
            af = alpha(f)
            if af != 0:
                tests.append((f, af))
            if len(tests) == 2:
                break
        if len(tests) < 2:
            for f in B.T2(x1):
                af = alpha(f)
                if af != 0:
                    tests.append((f, af))
                if len(tests) == 2:
                    break
            if tests:
                stat["extended test set needed for f.alpha != 0"] += 1
        if not tests:
            stat["no test polynomial with f.alpha != 0 (arrow skipped)"] += 1
            continue
        if g1 is None or g2 is None:
            stat["complement idempotent not built (arrow skipped)"] += 1
            continue
        cos = L.double_cosets(C.adj, x1, x2)
        le0 = [c for c in cos if c["delta"] <= 0]
        one = [c for c in cos if c["delta"] == 1]
        g1f = [g1(f) for f, _ in tests]
        res = []
        for c in one:
            phi = P.pushpull(x1, x2, c["d"])
            zs = [g2(phi(h)) for h in g1f]
            ks = [ratio(P, z, af) for z, (f, af) in zip(zs, tests)]
            k = ks[0] if all(kk == ks[0] for kk in ks) else "INCONSISTENT %s" % ks
            # control n2: idempotents left out
            n2 = None
            if not isinstance(k, str) and k != 0:
                # without the complement idempotent(s): Phi_D (W->C, C->W) or g_{T1} Phi_D (C->C, right one left out);
                # compared with k * alpha on ALL test polynomials of M_{x1}
                n2 = any((g1(f) if (kind == "C->C") else f) is not None and
                         phi(g1(f) if kind == "C->C" else f) != k * alpha(f) for f in B.T(x1))
            res.append(dict(kappa=str(k), len=c["len"], Nd=c["Nd"], ncc=c["ncc"], d=list(c["d"]), n2_detected=n2))
        nz = [r for r in res if r["kappa"] != "0"]
        stat["%s: delta<=0 cosets: %d" % (kind, len(le0))] += 1
        stat["%s: kappa values %s" % (kind, sorted(set(r["kappa"] for r in res)))] += 1
        if nz:
            mn = min(r["len"] - r["Nd"] for r in nz)
            star = [r for r in nz if r["len"] - r["Nd"] == mn]
            stat["%s: RULE SHORT kappa = %s, ties %d" % (kind, star[0]["kappa"], len(star))] += 1
            mx = max(r["len"] - r["Nd"] for r in nz)
            lng = [r for r in nz if r["len"] - r["Nd"] == mx]
            if len(nz) > 1:
                stat["control (n4) Rule LONG (longest non-zero coset, >= 2 non-zero): kappa = %s" % lng[0]["kappa"]] += 1
            mn_all = min(r["len"] - r["Nd"] for r in res)
            sh = [r for r in res if r["len"] - r["Nd"] == mn_all]
            stat["control (n5) shortest coset(s) regardless of Z: kappa %s (number of cosets of minimal length %d)" % (
                sorted(set(r["kappa"] for r in sh)), len(sh))] += 1
            if (T1, T2) in zero35:
                stat["front-35 'shortest gives 0' arrows: own shortest coset kappa %s, own Rule SHORT kappa %s" % (
                    sorted(set(r["kappa"] for r in sh)), star[0]["kappa"])] += 1
            stat["%s: D* has a same-colour inversion: %s" % (kind, star[0]["ncc"] > 0)] += 1
        else:
            stat["%s: NO non-zero coset" % kind] += 1
        if kind != "W->W":
            for r in res:
                if r["n2_detected"] is not None:
                    stat["control (n2) idempotent left out (per non-zero coset): detected %s" % r["n2_detected"]] += 1
        rows.append(dict(T1=T1, T2=T2, kind=kind, cosets=res, n_le0=len(le0)))
        if (n + 1) % 10 == 0:
            log("  %d arrows" % (n + 1))
    for k, v in sorted(stat.items()):
        log("  %5d  %s" % (v, k))
    tag = "%s_%s" % (case, "_".join(z.strip("-") for z in a[1:]) or "all")
    json.dump(dict(case=case, rows=rows, stats=dict(stat)), open(os.path.join(L.CK, "R35_data", "arrows_%s.json" % tag), "w"))
    log("done")


if __name__ == "__main__":
    main()
