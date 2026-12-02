"""
35 -- item 4: the idempotent of the projective cover of the cup at D_6 w_6 (type 32805 of 29_data/types_D6_w6.json.gz) by
the splitting formula of 35 Thm 35.2, from the states alone (no KLRW product; polynomial representation only).

Input (29, certified there): m_{s_c} = b_{17033} + b_{32805}, s_c = W6 6 4 3 2 1 5 4 3 2 6 4 3 5 4 6 W6 (the cover state),
17033 whole with state t = W6 2 1 4 6 6 4 3 3 3 2 5 5 4 4 6 W6.
Checks here (cheap): [q^0]G_{s_c s_c} = 2 and no negative degree; G_{s_c t} lowest term 1*q^0; the delta = 0 double coset
s_c -> t unique and inversion-free; a = Phi_D, b = Phi_{D^-1}; b a = lambda g_t with lambda from the operator and from the
Gysin formula (all parameters kept); eps = a b / lambda idempotent as an operator on V_{s_c}; controls: lambda with the
wrong sign (eps' not idempotent), a delta = 2 coset in place of the delta = 0 one (b'a' not a multiple of g_t, or the
resulting eps' not idempotent).  "D6_w6" is registered in R32_lib.CT at run time (memory only).

    sage -python 35_d6.py
"""
import os
import sys
import time
import json
import importlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
X = importlib.import_module("35_lib")
RL = X.RL
W = X.W
RL.CT["D6_w6"] = ("D", 6)
T0 = time.time()


def log(*a):
    import resource
    print("[%7.1fs]" % (time.time() - T0), *a, "{%.2f GB}" % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30),
          flush=True)


def main():
    keep = "--p1" not in sys.argv
    C = W.Case("D6_w6")
    sc = C.parse("W6 6 4 3 2 1 5 4 3 2 6 4 3 5 4 6 W6")
    t = C.parse("W6 2 1 4 6 6 4 3 3 3 2 5 5 4 4 6 W6")
    import gzip
    d29 = json.load(gzip.open(os.path.join(HERE, "29_data", "types_D6_w6.json.gz"), "rt"))
    assert C.parse(d29["whole"][17033]) == t
    e = d29["new"][32805 - d29["nwhole"]]
    assert C.parse(e["source"]) == sc
    log("29's class 32805 =", e["combination"])
    Gss = W.G_series(C, sc, sc, 4)
    Gst = W.G_series(C, sc, t, 4)
    Gtt = W.G_series(C, t, t, 4)
    log("[q^0] by 26_whole.g0 (value, lowest exponent): s_c s_c %s, s_c t %s, t t %s" % (
        W.g0(C, sc), W.g0(C, sc, t), W.g0(C, t)))
    log("G_{s_c s_c} (low terms):", dict(sorted(Gss.items())))
    log("G_{s_c t}   (low terms):", dict(sorted(Gst.items())))
    log("G_{t t}     (low terms):", dict(sorted(Gtt.items())), "(t whole iff [q^0] = 1)")
    O = X.Ops("D6_w6", len(sc), keep=keep)
    R = O.rep
    cos = X.cosets_upto(O.adj, sc, t, 2)
    log("double cosets s_c -> t with delta <= 2: deltas", [c["delta"] for c in cos])
    c0 = [c for c in cos if c["delta"] == 0]
    assert len(c0) == 1 and all(c["delta"] >= 0 for c in cos)
    d = c0[0]["d"]
    di = X.inverse(d)
    log("move d (strand at p goes to d[p]) =", d, "; ncc =", X.ncc_of(sc, d))
    log("  word of psi_d (bubble sort, 1-based) =", RL.bubble(d))
    log("  word of psi_{w^t} =", RL.bubble(RL.block_reversal(t, d, sc)))
    log("  word of psi_{d^-1} =", RL.bubble(di), "; psi_{w^{s_c}} =", RL.bubble(RL.block_reversal(sc, di, t)))
    log("  runs of t:", RL.runs(t), "; N_t =", RL.Nruns(t), "; N_{s_c} =", RL.Nruns(sc))
    a = O.phi_M(sc, t, d)
    b = O.phi_M(t, sc, di)
    log("operators: a %d terms, b %d terms" % (len(a), len(b)))
    lam = O.scalar_on(R.comp(b, a), t)
    mv = X.make_move(R, t, sc, di)
    lam_c = mv.id_formula()
    log("lambda (operator of b a on M_t) =", lam, "; Gysin formula =", lam_c, "; equal:", lam == lam_c)
    eps = {k: v / lam for k, v in R.comp(a, b).items()}
    idem = R.equal(R.comp(eps, eps), eps)
    log("eps = a b / lambda: %d terms; idempotent: %s" % (len(eps), idem))
    one = {R.ident: R.one}
    g = R.lin((1, one), (-1, eps))
    log("g_c = e - eps idempotent:", R.equal(R.comp(g, g), g), "; g_c eps = 0:", R.comp(g, eps) == {})
    # controls
    epsw = {k: -v for k, v in eps.items()}
    log("control: lambda -> -lambda: eps' idempotent?", R.equal(R.comp(epsw, epsw), epsw), "(must be False)")
    c2 = [c for c in cos if c["delta"] == 2]
    if c2:
        a2 = O.phi_M(sc, t, c2[0]["d"])
        b2 = O.phi_M(t, sc, X.inverse(c2[0]["d"]))
        try:
            l2 = O.scalar_on(R.comp(b2, a2), t)
            e2 = {k: v / l2 for k, v in R.comp(a2, b2).items()} if l2 else None
            log("control: delta = 2 coset: b'a' scalar", l2, "; eps' idempotent?",
                (R.equal(R.comp(e2, e2), e2) if e2 else "lambda' = 0"), "(must not be a valid splitting)")
        except ValueError as ex:
            log("control: delta = 2 coset: b'a' is not a multiple of g_t (%s) -- detected" % str(ex)[:60])
    if "--alt" in sys.argv:
        # other whole states of the class of 17033 in the commutation class of t, with an inversion-free delta = 0 move
        seen = {t}
        frontier = [t]
        while frontier and len(seen) < 4000:
            nxt = []
            for u in frontier:
                for i in range(len(u) - 1):
                    p, q = u[i], u[i + 1]
                    if p == q:
                        continue
                    if p > 0 and q > 0 and frozenset((p, q)) in C.adj:
                        continue
                    if (p < 0 and q == -p) or (q < 0 and p == -q) or (p < 0 and q < 0):
                        continue
                    v = u[:i] + (q, p) + u[i + 2:]
                    if v not in seen:
                        seen.add(v)
                        nxt.append(v)
            frontier = nxt
        log("commutation class of t: %d states (BFS capped at 4000)" % len(seen))
        found = 0
        for u in sorted(seen):
            if u == t or W.g0(C, u)[0] != 1:
                continue
            cs = [c for c in X.cosets_upto(O.adj, sc, u, 0) if c["delta"] == 0]
            if len(cs) != 1 or X.ncc_of(sc, cs[0]["d"]) != 0:
                continue
            du = cs[0]["d"]
            a2 = O.phi_M(sc, u, du)
            b2 = O.phi_M(u, sc, X.inverse(du))
            l2 = O.scalar_on(R.comp(b2, a2), u)
            lc2 = X.make_move(R, u, sc, X.inverse(du)).id_formula()
            e2 = {k: v / l2 for k, v in R.comp(a2, b2).items()}
            log("alternative whole state t' = %s: inversion-free delta = 0 move; lambda' = %s; Gysin formula = %s; "
                "equal: %s; eps' == eps: %s" % (X.fmt(u), l2, lc2, l2 == lc2, R.equal(e2, eps)))
            found += 1
            if found >= 3:
                break
        log("alternative states with an inversion-free move tested: %d" % found)
    log("done")


if __name__ == "__main__":
    main()
