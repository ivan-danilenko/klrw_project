"""
R35 -- spot check of front 35's P35.5 / §4 (leading states) with the referee's own code.

 (1) at every leading state l (29_data via 35_data/decomp_CASE.json 'lead', 'lead_summands'; read-only): own double
     cosets for every shifted pair P'_V<+1> + P'_V<-1>: number of cosets l -> t_V and t_V -> l with delta = -1 and +1
     (35's claim: exactly one delta = -1 coset, no delta = +1 coset, in either direction);
 (2) for a sample of types WITHOUT shifted slots: Theorem 35.2 at the leading state with the referee's own elements
     (complement summands through the referee's SOURCE-state idempotents, R35_idem.Builder), idempotent on test
     polynomials, and isomorphic to the stored complement: u = g^lead Phi_D g^stored, v = g^stored Phi_D' g^lead for
     delta = 0 cosets l -> x, x -> l with non-zero u, v; u v = c g^lead with a constant c != 0 on the tests.

    sage -python R35_lead.py CASE [--sample N] [--seed S]
"""
import os
import sys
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


def main():
    a = sys.argv[1:]
    case = a[0]
    C = L.Case(case)
    P = L.Poly(C.ct, C.L)
    dec = {r["U"]: r for r in L.jload(os.path.join(L.CK, "35_data", "decomp_%s.json" % case))["rows"]}
    B = I.Builder(C, P, dec)
    stat = Counter()
    unshifted = []
    for U in range(C.nW, C.nT):
        l = L.parse(dec[U]["lead"])
        sh = [e for e in dec[U]["lead_summands"] if set(e["mult"]) != {"0"}]
        for e in sh:
            assert e["whole"] and e["mult"] == {"-1": 1, "1": 1}, e
            t = C.state[e["V"]]
            c1 = Counter(c["delta"] for c in L.double_cosets(C.adj, l, t) if c["delta"] <= 1)
            c2 = Counter(c["delta"] for c in L.double_cosets(C.adj, t, l) if c["delta"] <= 1)
            stat["shifted pair: cosets l->t_V (delta=-1, delta=+1) = (%d, %d), t_V->l = (%d, %d)" % (
                c1[-1], c1[1], c2[-1], c2[1])] += 1
        if not sh:
            unshifted.append(U)
    for k, v in sorted(stat.items()):
        log("  %5d  %s" % (v, k))
    rnd = random.Random(int(a[a.index("--seed") + 1]) if "--seed" in a else 3537)
    if "--sample" in a:
        unshifted = sorted(rnd.sample(unshifted, min(len(unshifted), int(a[a.index("--sample") + 1]))))
    log("types without shifted slots tested: %s" % unshifted)
    st2 = Counter()
    for U in unshifted:
        l = L.parse(dec[U]["lead"])
        x = C.state[U]
        S = [e["V"] for e in dec[U]["lead_summands"]]
        parts = []
        for V in S:
            res = B.split(l, V)
            assert res is not None, (U, V)
            aV, bV, lam, info = res
            assert lam is not None and lam != 0
            parts.append((aV, bV, lam))

        def gl(f, l=l, parts=parts):
            out = P.gidem(f, l)
            for aV, bV, lam in parts:
                out -= bV(aV(f)) / lam
            return out
        tl = B.T(l)
        for aV, bV, lam in parts:
            pass
        idem = all(gl(gl(f)) == gl(f) for f in tl)
        gs = P.json_element(x, C.P0["g_json"][U])
        tx = B.T(x)
        u = v = None
        for attempt in (0, 1):
            if attempt == 1:
                if u is not None and v is not None:
                    break
                tl, tx = tl + B.T2(l), tx + B.T2(x)        # extended test sets
                st2["extended test sets needed for the isomorphism test"] += 1
            if u is None:
                for c in [c for c in L.double_cosets(C.adj, l, x) if c["delta"] == 0]:
                    phi = P.pushpull(l, x, c["d"])
                    cand = (lambda f, phi=phi: gs(phi(gl(f))))
                    if any(cand(f) != 0 for f in tl):
                        u = cand
                        break
            if v is None:
                for c in [c for c in L.double_cosets(C.adj, x, l) if c["delta"] == 0]:
                    phi = P.pushpull(x, l, c["d"])
                    cand = (lambda f, phi=phi: gl(phi(gs(f))))
                    if any(cand(f) != 0 for f in tx):
                        v = cand
                        break
        iso = None
        if u is not None and v is not None:
            cs = set()
            for f in tl:
                g0 = gl(f)
                h = v(u(f))
                if g0 == 0:
                    if h != 0:
                        cs.add("not proportional")
                    continue
                m, cc = next(iter(g0.dict().items()))
                k = h.dict().get(m, 0) / cc
                cs.add(str(k) if h == k * g0 else "not proportional")
            iso = (len(cs) == 1 and next(iter(cs)) not in ("0", "not proportional"))
            cstr = sorted(cs)
        else:
            cstr = "no non-zero u or v"
        st2["leading-state idempotent (own, Thm 35.2 at l): idempotent %s, iso with stored %s" % (idem, iso)] += 1
        log("U=%d lead=%s |S|=%d idempotent %s  u v = c g^lead with c %s" % (U, L.fmt(l), len(S), idem, cstr))
    for k, v in sorted(st2.items()):
        log("  %5d  %s" % (v, k))
    log("done")


if __name__ == "__main__":
    main()
