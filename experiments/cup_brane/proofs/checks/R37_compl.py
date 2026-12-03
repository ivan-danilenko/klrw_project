"""
R37 -- spot check of 37's P37.3 (pairs of sl_6 w3 involving a complement type) with the referee's own code:
  * idempotents: the STORED g_json of every type (complements included), as operators on M_x (x = the stored state);
    on the sample they are compared with front 35's formula idempotents (cache SCRATCH/35_parts/G_CASE_p1.pkl,
    read-only) -- the input 37_compl.py uses;
  * arrows: whole -> whole: Phi of the unique delta = 1 coset; with a complement end: Rule SHORT implemented here from
    35 §5.1 (delta = 1 cosets x_T -> x_U ordered by l(d) - N_d; the first with Z_D = G_T Phi_D G_U != 0); ties recorded;
    Z compared with the stored canonical arrow (kappa = 1?);
  * the 2-path operators on M_{x_T}; components at the keys of the delta <= 2 double cosets x_T -> x_V (all keys if that
    does not reach the rank), exact evaluation at 2 integer points; certificate rank = b = [q^2]C'_TV (34_data/cartan,
    Gram series, read-only); kernel compared with R31's stored R(T,V);
  * controls: (c1) one 2-path in the stored support negated; (c2) every complement idempotent of the path replaced by
    the plain state idempotent g_x (the complement projection dropped) -- must break the certificate or the kernel.

    sage -python R37_compl.py CASE K [--seed S]
"""
import os
import sys
import time
import json
import pickle
import random
from collections import Counter
from fractions import Fraction
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R37_lib as L  # noqa: E402
RL = L.RL
T0 = time.time()


def log(*a):
    import resource
    print("[%7.1fs]" % (time.time() - T0), *a,
          "{%.2f GB}" % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30), flush=True)


def length(d):
    L_ = len(d)
    return sum(1 for p in range(L_) for q in range(p + 1, L_) if d[p] > d[q])


def main():
    case, K = sys.argv[1], int(sys.argv[2])
    seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 3733
    C = L.Case(case)
    R = C.R
    rel = L.load_rel(case)
    cart = RL.jload(os.path.join(HERE, "34_data", "cartan_%s.json.gz" % case))
    c2 = {tuple(int(x) for x in k.split(",")): v for k, v in cart["c2"].items()}
    G35 = pickle.load(open(os.path.join(L.SCRATCH, "35_parts", "G_%s_p1.pkl" % case), "rb"))
    P = C.pairs()
    allc = sorted(pr for pr, Us in P.items() if not C.whole_pair(pr[0], pr[1], Us))
    rnd0 = random.Random(seed)
    kinds = {}
    for (T, V) in allc:
        Us = P[(T, V)]
        kinds.setdefault("".join("W" if C.whole[x] else "C" for x in (T, V)) +
                         ("-midC" if any(not C.whole[U] for U in Us) else "-midW"), []).append((T, V))
    pairs = set()
    for kd, lst in sorted(kinds.items()):           # at least 25 of every kind, the rest proportional
        pairs |= set(rnd0.sample(lst, min(25, len(lst))))
    rest = [pr for pr in allc if pr not in pairs]
    pairs |= set(rnd0.sample(rest, max(0, K - len(pairs))))
    pairs = sorted(pairs)
    log("%s: %d pairs with a complement type; kinds %s; sample %d" % (
        case, len(allc), {k: len(v) for k, v in sorted(kinds.items())}, len(pairs)))

    gsym = {}

    def G(X):                                         # stored idempotent, full operator on V_x
        return C.g(X)

    def Gs(X):
        if X not in gsym:
            gsym[X] = R.sym(C.g(X), C.st[X])
        return gsym[X]
    g35_checked = Counter()

    def check35(X):
        if C.whole[X] or X in g35_checked:
            return
        mine = Gs(X)
        theirs = {tuple(k): R.F(v) for k, v in G35[X]}
        theirs = R.sym(theirs, C.st[X])
        g35_checked[X] = 1 if R.equal(mine, theirs) else -1
    zc = {}
    stat = Counter()

    def Zc(T, U, c, plain):
        x1, x2 = C.st[T], C.st[U]
        d = c["d"]
        opd, t1 = R.word(x1, L.bubble_word(d))
        opw, t2 = R.word(x2, L.bubble_word(L.block_rev(x1, x2, d)))
        assert t1 == x2 and t2 == x2
        left = Gs(T) if (not C.whole[T] and not plain) else {R.ident: R.one}
        z = R.sym(R.comp(R.comp(left, opd), opw), x1)
        if C.whole[U] or not plain:
            right = G(U)                      # stored idempotent of U (whole or complement)
        else:
            right = gx(x2)                    # control (c2): the divided-power idempotent of the state x_U instead
        return R.sym(R.comp(z, right), x1)
    alt_of = {}

    def Z(T, U, plain=False, alt=False):
        """the arrow T -> U as an operator on M_{x_T}; plain=True: complement idempotents replaced by g_x;
        alt=True (control c3): a delta = 1 coset OTHER than Rule SHORT's (the next one in the order), or None"""
        key = (T, U, plain, alt)
        if key in zc:
            return zc[key]
        x1, x2 = C.st[T], C.st[U]
        cs = C.cos(T, U)
        one = sorted([c for c in cs if c["delta"] == 1], key=lambda c: (length(c["d"]) - c["Nd"], c["d"]))
        assert min(c["delta"] for c in cs) >= 1
        if C.whole[T] and C.whole[U]:
            assert len(one) == 1
            z = None if alt else C.pushpull(T, U, one[0]["d"])
            zc[key] = z
            return z
        found = None
        for i, c in enumerate(one):
            z = Zc(T, U, c, plain)
            if z:
                found = (i, c)
                break
        if alt:
            z = None
            if found is not None and len(one) > 1:
                i = found[0]
                z = Zc(T, U, one[i + 1] if i + 1 < len(one) else one[i - 1], False)
            zc[key] = z
            return z
        if not plain:
            if found is None:
                stat["arrow: no non-zero delta=1 coset (Rule SHORT fails)"] += 1
            else:
                i, c = found
                ties = [cc for cc in one if cc is not c and length(cc["d"]) - cc["Nd"] == length(c["d"]) - c["Nd"]]
                nzt = [cc for cc in ties if Zc(T, U, cc, False)]
                stat["arrow: Rule SHORT coset = shortest" if i == 0 else "arrow: Rule SHORT coset = %d-th shortest" % (i + 1)] += 1
                stat["arrow: delta=1 cosets: %d" % len(one)] += 1
                if nzt:
                    stat["arrow: TIE in l(d) - N_d among non-zero sandwiches"] += 1
                elif ties:
                    stat["arrow: tie in l(d) - N_d only with zero sandwiches"] += 1
                stored = R.sym(R.from_json(x1, C.P0["arrow_json"]["%d->%d" % (T, U)]), x1)
                kap = R.ratio_const(z, stored)
                stat["arrow: Z = kappa * stored canonical arrow, kappa = %s" % kap] += 1
        zc[key] = z
        return z

    gxc = {}

    def gx(x):
        """operator of the divided-power idempotent of the state x (runs of length <= 3), from klrw-style words:
        per run of length 2: r^-1 x_i psi_i; length 3: r^-3 x_i^2 x_{i+1} psi_i psi_{i+1} psi_i (26 §4)"""
        if x in gxc:
            return gxc[x]
        op = {R.ident: R.one}
        for (c, p0, ln) in L.runs(x):
            if ln == 1:
                continue
            if ln == 2:
                mono, w = R.y[p0], [p0 + 1]
            elif ln == 3:
                mono, w = R.y[p0] ** 2 * R.y[p0 + 1], [p0 + 1, p0 + 2, p0 + 1]
            else:
                raise NotImplementedError
            wo, t = R.word(x, w)
            op = R.comp(op, R.comp({R.ident: mono * R.r(c) ** (-(ln * (ln - 1) // 2))}, wo))
        gxc[x] = op
        return op
    rnd = random.Random(373701)
    ctrl = Counter()
    for ip, (T, V) in enumerate(pairs):
        Us = P[(T, V)]
        k = len(Us)
        kind = "".join("W" if C.whole[x] else "C" for x in (T, V)) + (
            "-midC" if any(not C.whole[U] for U in Us) else "-midW")
        for X in [T, V] + Us:
            check35(X)
        b = c2.get((T, V), 0)
        st = L.stored_rel(rel, T, V, Us)

        def kernel_of(plain, altarrow=None):
            ops = []
            for U in Us:
                z1 = Z(T, U, plain, alt=(altarrow == (T, U)))
                z2 = Z(U, V, plain, alt=(altarrow == (U, V)))
                ops.append(R.sym(R.comp(z1, z2), C.st[T]))
            if b == 0:
                return ops, True, [[Fraction(int(i == j)) for j in range(k)] for i in range(k)], "b=0", None
            cs = C.cos(T, V)
            bym = {c["mat"]: c for c in cs}
            keys = sorted(set(kk for op in ops for kk in op if bym[L.coset_of(C.st[T], C.st[V], kk)]["delta"] <= 2))
            mode = "delta<=2 keys"
            from sage.all import matrix, QQ
            for attempt in range(2):
                cols = []
                pts = []
                while len(pts) < 2:
                    p = [rnd.randint(-10 ** 6, 10 ** 6) for _ in range(R.L)]
                    try:
                        vals = [[L.ev(R, op.get(kk, R.zero), p) for kk in keys] for op in ops]
                        pts.append(vals)
                    except ZeroDivisionError:
                        continue
                X = [pts[0][i] + pts[1][i] for i in range(k)]
                M = matrix(QQ, [[QQ(a) for a in row] for row in X]) if keys else matrix(QQ, k, 0)
                rk = M.rank()
                if rk == b:
                    break
                keys = sorted(set(kk for op in ops for kk in op))
                mode = "all keys"
            ker = [[Fraction(int(a.numerator()), int(a.denominator())) for a in v] for v in M.left_kernel().basis()]
            return ops, rk == b, ker, mode, X
        ops, cert, ker, mode, X = kernel_of(False)
        if b == 0:
            stat["%s: b=0, all 2-paths zero: %s" % (kind, all(not op for op in ops))] += 1
        stat["%s: certificate rank = [q^2]C' %s" % (kind, "holds" if cert else "FAILS")] += 1
        stat["mode " + mode] += 1
        eq = L.same_space(ker, st, k)
        stat["%s: kernel = stored R(T,V): %s" % (kind, eq)] += 1
        supp = sorted(set(i for row in st for i, a in enumerate(row) if a))
        if b and 0 < len(st) < k and supp:
            Xc = [list(r) for r in X]
            Xc[supp[0]] = [-a for a in Xc[supp[0]]]
            if any(Xc[supp[0]]):
                ctrl["(c1) one 2-path negated: " + ("detected" if not L.same_space(L.left_kernel(Xc, k), st, k)
                                                    else "NOT detected")] += 1
            else:
                ctrl["(c1) vacuous (zero path)"] += 1
        if b and (not C.whole[T] or not C.whole[V] or any(not C.whole[U] for U in Us)):
            try:
                _, cert2, ker2, _, _ = kernel_of(True)
                det = (not cert2) or (not L.same_space(ker2, st, k))
                ctrl["(c2) complement idempotents dropped: " + ("detected" if det else "NOT detected")] += 1
            except AssertionError:
                ctrl["(c2) complement idempotents dropped: detected (no non-zero arrow)"] += 1
        # (c3): at one complement arrow of a path in the stored support, a delta = 1 coset other than Rule SHORT's
        if b and supp:
            cand = [(A, B) for i in supp for (A, B) in ((T, Us[i]), (Us[i], V))
                    if not (C.whole[A] and C.whole[B]) and Z(A, B, False, alt=True) is not None]
            if not cand:
                ctrl["(c3) other coset at a complement arrow: vacuous (one delta=1 coset only)"] += 1
            else:
                _, cert3, ker3, _, _ = kernel_of(False, altarrow=cand[0])
                det = (not cert3) or (not L.same_space(ker3, st, k))
                ctrl["(c3) other coset at a complement arrow: " + ("detected" if det else "NOT detected")] += 1
        if ip % 25 == 0:
            log("  %d / %d pairs" % (ip + 1, len(pairs)))
    log("RESULT %s (%d pairs with a complement type, sample seed %d)" % (case, len(pairs), seed))
    for kk, vv in sorted(stat.items()):
        log("   %s: %d" % (kk, vv))
    for kk, vv in sorted(ctrl.items()):
        log("   control %s: %d" % (kk, vv))
    log("   35's formula idempotent (cache) = stored g_json on M_x: %d of %d complement types met" % (
        sum(1 for v in g35_checked.values() if v == 1), len(g35_checked)))


if __name__ == "__main__":
    main()
