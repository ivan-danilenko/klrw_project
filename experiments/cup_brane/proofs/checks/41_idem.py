"""
41 -- the complement idempotents of 35 Thm 35.2', EXACTLY at the integer points of 41_cert.py (one engine per call):
G_T = 1 - sum_W a_W b_W / lambda_W on M_x with the cosets and scalars recorded by 39_idem.py, built by 41_lib.build_G,
which checks EXACTLY (see its docstring): every recorded lambda_W (b_W a_W = lambda_W g_W, by the one-dimensionality
of (g_WAg_W)_0), the injectivity of the evaluation on (g_xAg_x)_0 (rank = [q^0]G_xx = 1 + #summands), and then
G_T^2 = G_T and G_T != 0.  Pickles go to PARTS/<case>_G_<tag>/<T>.pkl (read by 41_cert.py).
Control (--ctl-lam K): for the first K complements with a summand, one recorded lambda negated (in memory, nothing
saved): the lambda check must fail and G_T^2 != G_T.

    python3 41_idem.py CASE --engine A1|B8 [--types a:b] [--ctl-lam K]
"""
import os
import sys
import time
import importlib
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("41_lib")
CE = importlib.import_module("41_cert")


def main():
    a = sys.argv[1:]
    case = a[0]
    eng = a[a.index("--engine") + 1]
    C = L.CaseData(case)
    lo, hi = (int(x) for x in a[a.index("--types") + 1].split(":")) if "--types" in a else (0, C.n)
    idem = {r["T"]: r for r in L.jload(os.path.join(L.DATA39, "idem_%s.json.gz" % case))["rows"]}
    if eng.startswith("A"):
        V = L.make_points(sorted(C.cc), C.cc, int(eng[1:]), "A")
    else:
        V = L.make_points(sorted(C.cc), C.cc, int(eng[1:]), "B")
    E = L.XEng(case, C.cc, V)
    L.log("%s: engine %s, points %s, |G| = %d, L = %d" % (case, eng, V, E.nG, E.L))
    G = CE.Gstore(E, C, eng, idem, maxn=60)
    comps = [T for T in range(lo, min(hi, C.n)) if not C.whole[T]]
    t0 = time.time()
    if "--ctl-lam" in a:
        K = int(a[a.index("--ctl-lam") + 1])
        st = Counter()
        done = 0
        for T in comps:
            dec = L.decompose(C, T)
            if not dec:
                continue
            W = sorted(dec)[0]
            Gc, chk = L.build_G(E, C, T, G, dec, idem[T]["info"], control=("lam", W))
            st["control lambda_%d negated at type %d: lambda check detects: %s; G^2 != G: %s" % (
                W, T, not chk["lam %d exact" % W], not chk["G_T^2 = G_T (exact evaluation)"])] += 1
            done += 1
            if done >= K:
                break
        L.log("RESULT controls:")
        for k, v in sorted(st.items()):
            L.log("   %4d  %s" % (v, k))
        return
    allchk = {}
    for i, T in enumerate(comps):
        G(T)
        if (i + 1) % 50 == 0 or i + 1 == len(comps):
            L.log("  %d / %d complements (%.0f s); checks so far: %s" % (i + 1, len(comps), time.time() - t0,
                                                                        dict(G.built)))
    # read back every pickle's checks (also those built in earlier runs)
    import pickle
    tot = Counter()
    for T in comps:
        with open(os.path.join(G.dir, "%d.pkl" % T), "rb") as f:
            rec = pickle.load(f)
        allchk[T] = rec["chk"]
        for k, v in rec["chk"].items():
            tot["%s: %s" % ("lambda exact" if k.startswith("lam") else k, v)] += 1
    L.log("RESULT %s engine %s: %d complement idempotents (pickles in %s):" % (case, eng, len(comps), G.dir))
    for k, v in sorted(tot.items()):
        L.log("   %6d  %s" % (v, k))
    bad = [T for T, c in allchk.items() if not all(c.values())]
    L.log("types with a failed check: %d %s" % (len(bad), bad[:50]))
    L.jdump(dict(case=case, engine=eng, points=V, checks={str(T): c for T, c in allchk.items()}),
            os.path.join(L.DATA, "idemchk_%s_%s.json.gz" % (case, eng)))


if __name__ == "__main__":
    main()
