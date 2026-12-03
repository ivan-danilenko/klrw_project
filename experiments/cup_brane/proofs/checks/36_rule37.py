"""36 (front 36, end-to-end) -- COPY of 37_rule.py (front 37, version of 2026-12-03 13:02, SHA-256 prefix
c92ea7f1e166514f; not refereed), copied 2026-12-03 ~13:50.  Changes: imports 36_lib37 (36's copy of 37_lib, reading
36's own states / C' and comparing with 36's R(Phi) = front 34's propagation + 36's gauge fixing, in the Phi
normalisation, so the comparison is EXACT, with no gauge); output 36_data/rule37_CASE.json.gz.  The word "stored" in the
messages below means 36's R(Phi).
"""
"""
37 -- the local rule for the off-diagonal relations R(T, V), T != V, at the "whole pairs" (T, V and every middle U
whole).  No KLRW product and no stored element is used to COMPUTE anything; the stored relation spaces of R31
(R31_data/rel_CASE.json.gz, canonical normalisation) are read only to COMPARE.

For a whole pair (T, V) with middles U_1..U_k (arrows from [q^1]C' = 1, 34_data/cartan; equal to the stored arrow list):
  * Delta2 = the double cosets D: s_T -> s_V with delta(D) = 2 (26 Lemma 26.2); b := |Delta2|; check b = [q^2]C'_TV
    (Lemma 37.0, proved; a check of the code);
  * Psi_D = g_T psi_{d_D} psi_{w^V} g_V (push-pull of D, 32 §2 / 35 Lemma 35.1); c_{D'}(x) := coefficient of the operator
    of x on M_{s_T} at the substitution d_{D'} (run-minimal representative); N = (c_{D'}(Psi_D))_{D, D'};
  * c(U) = (c_D(Phi_TU Phi_UV))_D; coordinates x(U) = c(U)(p) N(p)^{-1} at one integer point p with det N(p) != 0
    (Prop. 37.2: exact, given positivity); a second point p' is used as a CHECK that x(U) is constant;
  * the rule: R_rule(T,V) = {mu : sum_U mu_U x(U) = 0}  (Phi normalisation);
  * compare with the stored R(T, V).
Fast path (pure Python, exact): if every delta2 coset and both moves of every 2-path are inversion-free (then N is
diagonal by 35 Lemma 35.1(b)); otherwise the operators of R32_lib (Sage, exact over Q at parameters 1).

Negative controls (where they apply): (c1) one 2-path negated (U in the support of the stored R(T,V), a pair whose
stored R is neither 0 nor everything): must change the kernel; (c2) the Euler classes of the push-forwards taken with the
opposite orientation in the FIRST move of one 2-path (its operator multiplied by (-1)^{#Euler factors of that move}),
applied where that number is odd: must change the kernel unless the path is alone in its block.

    sage -python 37_rule.py CASE [--pred FILE] [--types a:b] [--sample K] [--out NAME] [--slowcheck K]
"""
import os
import sys
import time
import json
import gzip
import random
import importlib
from collections import Counter, defaultdict
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("36_lib37")
RL = L.RL
T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


def left_kernel_Q(X, k):
    """X: list of k rows (lists of Fractions, length b).  Basis of {mu in Q^k : mu X = 0}"""
    from sage.all import matrix, QQ
    if not X or not X[0]:
        return [[Fraction(int(i == j)) for j in range(k)] for i in range(k)], 0
    M = matrix(QQ, [[QQ(x) for x in row] for row in X])
    K = M.left_kernel().basis()
    return [[Fraction(int(x.numerator()), int(x.denominator())) for x in v] for v in K], M.rank()


def main():
    case = sys.argv[1]
    if "--pred" in sys.argv:
        L.sha_header(sys.argv[sys.argv.index("--pred") + 1])
    C = L.Case(case)
    R = C.R
    P = C.pairs()
    pairs = sorted(P)
    if "--types" in sys.argv:
        a, b = sys.argv[sys.argv.index("--types") + 1].split(":")
        pairs = [pr for pr in pairs if int(a) <= pr[0] < int(b)]
    if "--sample" in sys.argv:
        K = int(sys.argv[sys.argv.index("--sample") + 1])
        pairs = sorted(random.Random(37).sample(pairs, min(K, len(pairs))))
    slowcheck = int(sys.argv[sys.argv.index("--slowcheck") + 1]) if "--slowcheck" in sys.argv else 0
    outname = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else "rule37_%s" % case
    log("%s: %d types (%d whole), %d arrows, %d pairs T != V joined by 2-paths; %d to do" % (
        case, C.n, sum(C.whole), len(C.arrows), len(P), len(pairs)))
    stat = Counter()
    vals = Counter()
    ctrl = Counter()
    shapes = Counter()
    fails = []
    rec = {}
    rnd = random.Random(3737)
    fm = {}

    def fmove(s, t, d):
        k = (s, t, tuple(d))
        if k not in fm:
            if len(fm) > 50000:
                fm.clear()
            fm[k] = L.FastMove(C.adj, s, t, d)
        return fm[k]
    nslow = 0
    for ip, (T, V) in enumerate(pairs):
        Us = P[(T, V)]
        if not (C.whole[T] and C.whole[V] and all(C.whole[U] for U in Us)):
            stat["pairs skipped (a complement type involved)"] += 1
            continue
        stat["whole pairs"] += 1
        k = len(Us)
        s, v = C.st[T], C.st[V]
        cos = L.Cosets(C.adj, s, v)
        D2 = cos.delta2()
        b = len(D2)
        c2 = C.c2.get((T, V), 0)
        stat["b = [q^2]C'" if b == c2 else "b != [q^2]C' (code error)"] += 1
        mins = min(c["delta"] for c in cos.list)
        stat["min delta >= 1" if mins >= 1 else "min delta <= 0"] += 1
        mids, rows = C.stored(T, V)
        st = L.stored_rows(mids if mids else Us, rows, Us)
        if b == 0:
            ker = [[Fraction(int(i == j)) for j in range(k)] for i in range(k)]
            X = [[] for _ in Us]
            path = "b=0"
        else:
            mvs1 = [C.move(T, U) for U in Us]
            mvs2 = [C.move(U, V) for U in Us]
            assert all(m.ok for m in mvs1 + mvs2)
            fast = all(m.ncc == 0 for m in mvs1 + mvs2)
            fD = [fmove(s, v, c["d"]) for c in D2]
            fast = fast and all(f.ncc == 0 for f in fD)
            keys = [tuple(c["d"]) for c in D2]
            if fast and (not slowcheck or ip % slowcheck):
                path = "fast"
                pts = []
                while len(pts) < 2:
                    p = rnd.sample(range(1, 10 ** 6), len(s))
                    pts.append(p)
                diagN = [[L.term_value(f.id_term[1], f.id_term[2], p) for p in pts] for f in fD]
                X, X2 = [], []
                for U in Us:
                    m1 = fmove(s, C.st[U], C.move(T, U).d)
                    m2 = fmove(C.st[U], v, C.move(U, V).d)
                    comp = L.fast_path_components(m1, m2, keys, pts)
                    X.append([comp[kk][0] / diagN[j][0] for j, kk in enumerate(keys)])
                    X2.append([comp[kk][1] / diagN[j][1] for j, kk in enumerate(keys)])
            else:
                path = "slow"
                nslow += 1
                from sage.all import matrix
                psis = [C.psi(c, T, V)[0] for c in D2]
                Nf = [[op.get(kk, R.zero) for kk in keys] for op in psis]
                cs = []
                for U in Us:
                    pa = C.path_at(T, U, V, keys)
                    cs.append([pa.get(kk, R.zero) for kk in keys])
                allf = [f for row in Nf for f in row] + [f for row in cs for f in row]
                X, X2 = None, None
                for attempt in range(20):
                    pts = L.points(R, len(s), 2, allf, rnd)
                    Ns = [matrix(R.R.base_ring(), [[L.ev(f, p) for f in row] for row in Nf]) for p in pts]
                    if all(Nm.det() != 0 for Nm in Ns):
                        break
                else:
                    stat["slow: det N(p) = 0 at 20 point pairs (no certificate)"] += 1
                    fails.append((T, V, "detN"))
                    continue
                Ninv = [Nm.inverse() for Nm in Ns]
                X, X2 = [], []
                for row in cs:
                    for j, (p, Ni) in enumerate(zip(pts, Ninv)):
                        cv = [L.ev(f, p) for f in row]
                        xx = [sum(cv[a] * Fraction(int(Ni[a][bb].numerator()), int(Ni[a][bb].denominator()))
                                  for a in range(b)) for bb in range(b)]
                        (X if j == 0 else X2).append(xx)
                diag = all(Nf[a][bb] == 0 for a in range(b) for bb in range(b) if a != bb)
                stat["slow: N diagonal" if diag else "slow: N not diagonal"] += 1
            const = (X == X2)
            stat["x(U) constant (equal at two points)" if const else "x(U) NOT constant"] += 1
            for row in X:
                for x in row:
                    vals[str(x)] += 1
            ker, rk = left_kernel_Q(X, k)
            stat["rank X = b" if rk == b else "rank X < b"] += 1
        stat["path: " + path] += 1
        eq = L.same_space(ker, st, k)
        stat["R_rule(T,V) = stored R(T,V)" if eq else "R_rule(T,V) != stored R(T,V)"] += 1
        shp = "Z" if b == 0 else ("P" if b == 1 else ("F" if b == k else ("C" if b == k - 1 else "other")))
        shapes["%s k=%d" % (shp, k)] += 1
        if not eq and len(fails) < 10:
            fails.append((T, V, Us, X, ker, st))
        rec["%d,%d" % (T, V)] = {"U": Us, "X": [[str(x) for x in row] for row in X] if b else [], "path": path}
        # controls
        if b and 0 < len(st) < k:
            supp = sorted(set(i for row in st for i, x in enumerate(row) if x))
            if supp:
                i = supp[0]
                Xc = [list(r) for r in X]
                Xc[i] = [-x for x in Xc[i]]
                kc, _ = left_kernel_Q(Xc, k)
                ctrl["(c1) one 2-path negated: " + ("detected" if not L.same_space(kc, st, k) else "NOT detected")] += 1
            if path == "fast":
                for i, U in enumerate(Us):
                    m1 = fmove(s, C.st[U], C.move(T, U).d)
                    if len(m1.den) % 2 == 1 and i in supp:
                        Xc = [list(r) for r in X]
                        Xc[i] = [-x for x in Xc[i]]
                        kc, _ = left_kernel_Q(Xc, k)
                        ctrl["(c2) Euler classes of one move reversed: " +
                             ("detected" if not L.same_space(kc, st, k) else "NOT detected")] += 1
                        break
        if ip % 2000 == 0:
            log("  %d / %d pairs; %s" % (ip, len(pairs), dict(stat)))
    log("RESULT %s:" % case)
    for kk, vv in sorted(stat.items()):
        log("   %s: %d" % (kk, vv))
    log("   coordinate values x_D(U): %s" % dict(vals))
    log("   shapes (whole pairs): %s" % dict(sorted(shapes.items())))
    for kk, vv in sorted(ctrl.items()):
        log("   control %s: %d" % (kk, vv))
    for f in fails[:10]:
        log("   FAIL", f)
    out = os.path.join(HERE, "36_data", outname + ".json.gz")
    with gzip.open(out, "wt") as fh:
        json.dump({"case": case, "stat": dict(stat), "vals": dict(vals), "rec": rec}, fh)
    log("wrote", out)


if __name__ == "__main__":
    main()
