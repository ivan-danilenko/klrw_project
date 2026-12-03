"""
36 -- step 8: VERIFICATION of the complex by actual multiplication of the explicit elements (not used to build it).

In the modular evaluation form of the faithful polynomial representation (36_lib.EvalRep; parameters 1; 2 primes ~2^31,
3 independent random value sets each):
  (A) every idempotent: g_T^2 = g_T;  every arrow: Phi_TU != 0 (a non-zero value proves it exactly), g_T Phi g_U = Phi,
      degree 1 + o_T - o_U (combinatorial);
  (B) every relation of R(Phi) (36_data/rel_CASE) holds: sum_U r_U Phi_TU Phi_UV = 0  [Schwartz-Zippel];
      rank of the 2-path products of every block (mod p, a lower bound for the true rank) = number of 2-paths - dim R:
      so R(Phi) is the WHOLE relation space of the explicit arrows (with (B) first half), not only a part of it;
  (C) d^2 = 0 of the complex 36_data/kosz_CASE[_TAG] at every source summand: for every target summand z,
      sum_{y} c_xy c_yz Phi_{T(x)T(y)} Phi_{T(y)T(z)} = 0;
  (D) negative control: one component doubled (--ctl-double), or a complex built from a corrupted relation (--tag ctl):
      d^2 != 0 must be reported.
Prints the prediction file if --pred NAME.

    sage -python 36_verify.py CASE [--tag TAG] [--pred NAME] [--ctl-double] [--skip-B]
"""
import os
import sys
import time
from fractions import Fraction
from collections import defaultdict, Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import importlib  # noqa: E402
X = importlib.import_module("36_lib")
GA = importlib.import_module("36_gauge")
log = X.log


class Coef:
    """Fraction -> its residues mod the EvalRep moduli (cached)"""

    def __init__(self, E):
        self.E = E
        self.c = {}

    def __call__(self, f):
        if f not in self.c:
            f = Fraction(f)
            self.c[f] = np.array([(f.numerator % int(p)) * pow(f.denominator % int(p), int(p) - 2, int(p)) % int(p)
                                  for p in self.E.mods], dtype=np.int64)
        return self.c[f]


def main():
    case = sys.argv[1]
    tag = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else ""
    if "--pred" in sys.argv:
        X.print_pred(sys.argv[sys.argv.index("--pred") + 1])
    t0 = time.time()
    ty = X.jload(os.path.join(X.DATA, "types_%s.json.gz" % case))
    cart = X.jload(os.path.join(X.DATA, "cartan_%s.json.gz" % case))
    relf = X.jload(os.path.join(X.DATA, "rel_%s.json.gz" % case))
    kz = X.jload(os.path.join(X.DATA, "kosz_%s%s.json.gz" % (case, ("_" + tag) if tag else "")))
    E = X.EvalRep(case, X.parse_state(ty["states"][0]))
    A = GA.Arrows(case, ty, E)
    co = Coef(E)
    mq = E._mq
    arrows = sorted(tuple(a) for a in cart["arrows"])
    nT = ty["n"]
    log("%s%s: %d types, %d arrows; complex: %d summands, %d components; EvalRep: |G| = %d, %d moduli" % (
        case, (" [" + tag + "]") if tag else "", nT, len(arrows), len(kz["summands"]), len(kz["components"]), E.nG, E.Q))
    # ---------------------------------------------------------------- (A)
    st = Counter()
    for T in range(nT):
        g = A.G(T)
        st["g^2 = g" if not ((E.comp_ops(g, g) - g) % mq).any() else "g^2 != g"] += 1
    for (T, U) in arrows:
        ph = A.Phi(T, U)
        pd = A.data(T, U)
        st["Phi != 0" if ph.any() else "Phi = 0"] += 1
        st["degree 1 + o_T - o_U" if pd.deg == pd.want else "degree WRONG"] += 1
        st["with same-colour inversions" if pd.ncc else "inversion-free"] += 1
        sand = E.comp_ops(E.comp_ops(A.G(T), ph), A.G(U))
        st["g Phi g = Phi" if not ((sand - ph) % mq).any() else "g Phi g != Phi"] += 1
    log("(A) idempotents and arrows: %s [%.0fs]" % (dict(st), time.time() - t0))
    # ---------------------------------------------------------------- products by source type
    mids = {tuple(int(x) for x in k.split(",")): v for k, v in relf["mids"].items()}
    rel = {tuple(int(x) for x in k.split(",")): v for k, v in relf["rel"].items()}
    out_arrows = defaultdict(list)
    for (a, b) in arrows:
        out_arrows[a].append(b)
    summ = kz["summands"]
    outs = defaultdict(list)
    for (s, t, c, T0, T1) in kz["components"]:
        outs[s].append((t, Fraction(c), T0, T1))
    if "--ctl-double" in sys.argv:
        k0 = sorted(outs)[len(outs) // 2]
        t, c, T0, T1 = outs[k0][0]
        outs[k0][0] = (t, 2 * c, T0, T1)
        log("CONTROL: component %d -> %d (%d -> %d) doubled" % (k0, t, T0, T1))
    bysrc = defaultdict(list)
    for x, (T, h, r) in enumerate(summ):
        bysrc[T].append(x)
    stB = Counter()
    badrel = []
    d2bad = []
    nd2 = 0
    nprod = 0
    for T0 in range(nT):
        P = {}
        for T1 in out_arrows[T0]:
            a1 = A.Phi(T0, T1)
            for T2 in out_arrows[T1]:
                P[(T1, T2)] = E.comp_ops(a1, A.Phi(T1, T2))
        nprod += len(P)
        if "--skip-B" not in sys.argv:
            byV = defaultdict(list)
            for (T1, T2) in P:
                byV[T2].append(T1)
            for T2, Us in byV.items():
                Us = sorted(Us)
                assert Us == mids[(T0, T2)]
                rows = rel[(T0, T2)]
                for row in rows:
                    acc = E.zero()
                    for U, c in row:
                        acc = (acc + P[(U, T2)] * co(c)[None, :, None]) % mq
                    if acc.any():
                        badrel.append((T0, T2, row))
                stB["relations checked"] += len(rows)
                # rank of the products (first modulus, all its value sets): lower bound of the true rank.  Off the
                # diagonal only: the 2-cycles at T are run-symmetric, so every value set gives essentially one evaluation
                # of them; the diagonal blocks are done below with a richer evaluation (E2).
                if T2 != T0:
                    p0 = int(E.mods[0])
                    rk, _ = X.modrank_kernel([P[(U, T2)][:, :E.nsets, :].reshape(-1) for U in Us], p0)
                    want = len(Us) - len(rows)
                    stB["off-diagonal blocks: rank of products = #paths - dim R" if rk == want else
                        ("blocks: rank SMALLER" if rk < want else "blocks: rank LARGER (R too big)")] += 1
        # (C) d^2 at the sources of type T0
        for x in bysrc[T0]:
            acc = {}
            for (y, c1, T0_, T1) in outs[x]:
                for (z, c2, T1_, T2) in outs[y]:
                    v = P[(T1, T2)] * co(c1 * c2)[None, :, None]
                    acc[z] = (acc[z] + v) % mq if z in acc else v % mq
            for z, v in acc.items():
                nd2 += 1
                if v.any():
                    d2bad.append((x, z))
        if T0 % 200 == 199:
            log("   %d / %d source types; products %d; relation failures %d; d^2 checks %d, non-zero %d; %s [%.0fs]" % (
                T0 + 1, nT, nprod, len(badrel), nd2, len(d2bad), dict(stB), time.time() - t0))
    if "--skip-B" not in sys.argv:
        # diagonal blocks: rank of the 2-cycles with 24 independent value sets (one prime)
        E2 = X.EvalRep(case, X.parse_state(ty["states"][0]), nsets=24, seed=3636, primes=(X.PRIMES[0],))
        A2 = GA.Arrows(case, ty, E2)
        for T0 in range(nT):
            Us = sorted(out_arrows[T0])
            cyc = [E2.comp_ops(A2.Phi(T0, U), A2.Phi(U, T0)).reshape(-1) for U in Us]
            rk, _ = X.modrank_kernel(cyc, X.PRIMES[0])
            want = len(Us) - len(rel[(T0, T0)])
            stB["diagonal blocks: rank of 2-cycles = |N(T)| - dim D(T)" if rk == want else
                ("blocks: rank SMALLER" if rk < want else "blocks: rank LARGER (R too big)")] += 1
            if len(A2.phi) > 20000:
                A2.phi.clear()
        log("   diagonal ranks done [%.0fs]" % (time.time() - t0))
    log("(B) relations of R(Phi): %s; failing %d %s" % (dict(stB), len(badrel), badrel[:3]))
    log("(C) d^2: %d (source, target) components checked, non-zero at %d %s; 2-path products computed %d [%.0fs]" % (
        nd2, len(d2bad), d2bad[:5], nprod, time.time() - t0))
    srcs_bad = len(set(x for x, z in d2bad))
    okA = all(k in ("g^2 = g", "Phi != 0", "degree 1 + o_T - o_U", "g Phi g = Phi", "with same-colour inversions",
                    "inversion-free") for k in st)
    log("RESULT %s%s: (A) %s; (B) relations hold %s, rank = complement %s; (C) d^2 = 0 at every source: %s (%d sources "
        "with d^2 != 0) [%.0fs, %.2f GB]" % (case, (" [" + tag + "]") if tag else "", "ok" if okA else "FAILED",
                                            not badrel if "--skip-B" not in sys.argv else "skipped",
                                            stB.get("blocks: rank SMALLER", 0) + stB.get("blocks: rank LARGER (R too big)",
                                                                                       0) == 0,
                                            not d2bad, srcs_bad, time.time() - t0, X.rss_gb()))


if __name__ == "__main__":
    main()
