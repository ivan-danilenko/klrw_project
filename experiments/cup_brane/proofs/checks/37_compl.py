"""
37 -- the off-diagonal relations R(T, V), T != V, at the pairs that involve a complement type (T, V or a middle U), in
the polynomial representation, from the states alone (no KLRW product, no stored element):
  * complement idempotents G_U = the formula of 35 Thm 35.2 (operators on M_{x_U}, x_U = 35's source state), read from
    front 35's cache SCRATCH/35_parts/G_CASE_p1.pkl (read-only; regenerable by 35_idem.build_all; checked by 35 equal to
    the stored idempotents at every complement type);
  * arrows Z_TU = G_T Phi_D G_U with D the delta=1 coset given by Rule SHORT (35 §5.1; table 35_data/arrowrule_CASE.json,
    computed by 35 from the states and the formula idempotents; kappa = 1 everywhere) -- whole-whole arrows: the unique
    delta=1 coset (32);
  * the 2-path operators Z_TU Z_UV on M_{x_T}; their components at the keys of the delta <= 2 double cosets
    x_T -> x_V (all keys if that does not reach the rank), evaluated exactly at integer points;
  * certificate: rank = b = [q^2]C'_TV (34_data/cartan; Gram series, no product) -> the kernel is exactly the relation
    space of the 2-paths (rank <= dim span <= dim B_2(T,V) = b);
  * compare with the stored R(T,V) (R31, canonical normalisation) -- read only for the comparison.
Control (c1): one 2-path negated (U in the support of the stored relation).

    sage -python 37_compl.py CASE [--pred FILE] [--sample K] [--types a:b]
"""
import os
import sys
import time
import json
import gzip
import pickle
import random
import importlib
from collections import Counter, defaultdict
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("37_lib")
RL = L.RL
T0 = time.time()


def log(*a):
    import resource
    print("[%7.1fs]" % (time.time() - T0), *a, "{%.2f GB}" % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30),
          flush=True)


def main():
    case = sys.argv[1]
    if "--pred" in sys.argv:
        L.sha_header(sys.argv[sys.argv.index("--pred") + 1])
    X = importlib.import_module("35_lib")
    F = X.Fam(case, load_parts=False)
    C = L.Case(case)
    R = C.R
    assert F.nT == C.n
    xs = F.state
    for T in range(C.n):
        if C.whole[T]:
            assert xs[T] == C.st[T]
    gp = os.path.join(L.SCRATCH, "35_parts", "G_%s_p1.pkl" % case)
    G = {U: {k: R.F(v) for k, v in items} for U, items in pickle.load(open(gp, "rb")).items()}
    rule = json.load(open(os.path.join(HERE, "35_data", "arrowrule_%s.json" % case)))
    assert all(v["kappa"] == "1" for v in rule.values())
    log("%s: %d types, %d complements (idempotents loaded), %d arrows in the rule table" % (
        case, C.n, C.n - sum(C.whole), len(rule)))
    P = C.pairs()
    pairs = sorted(pr for pr, Us in P.items()
                   if not (C.whole[pr[0]] and C.whole[pr[1]] and all(C.whole[U] for U in Us)))
    if "--types" in sys.argv:
        a, b = sys.argv[sys.argv.index("--types") + 1].split(":")
        pairs = [pr for pr in pairs if int(a) <= pr[0] < int(b)]
    if "--sample" in sys.argv:
        K = int(sys.argv[sys.argv.index("--sample") + 1])
        pairs = sorted(random.Random(3737).sample(pairs, min(K, len(pairs))))
    log("pairs with a complement type: %d to do" % len(pairs))
    zc = {}

    def Z(T, U):
        if (T, U) in zc:
            return zc[(T, U)]
        x1, x2 = xs[T], xs[U]
        k = rule["%d->%d" % (T, U)]
        cos = [c for c in L.Cosets(C.adj, x1, x2).list if c["delta"] == 1]
        cos.sort(key=lambda c: (c["delta"], c["d"]))
        d = cos[k["coset"]]["d"]
        mv = L.make_move(R, x1, x2, d)
        if mv.ncc == 0 and C.whole[U]:
            z = mv.phi_formula()                                  # g_x1 psi_d psi_w g_x2 on M_x1 (Prop. 32.4(a))
        else:
            opd, t1 = R.word(x1, RL.bubble(d))
            opw, t2 = R.word(x2, RL.bubble(mv.wU))
            assert t1 == x2 and t2 == x2
            z = R.sym(R.comp(R.comp(opd, opw), L.gdiv(R, x2)), x1)
        if not C.whole[T]:
            z = R.sym(R.comp(G[T], z), x1)
        if not C.whole[U]:
            z = R.sym(R.comp(z, G[U]), x1)
        if len(zc) > 6000:
            zc.clear()
        zc[(T, U)] = z
        return z
    stat = Counter()
    ctrl = Counter()
    fails = []
    rnd = random.Random(373737)
    rec = {}
    for ip, (T, V) in enumerate(pairs):
        Us = P[(T, V)]
        k = len(Us)
        kind = "".join("C" if not C.whole[x] else "W" for x in (T, V)) + \
            ("-mid C" if any(not C.whole[U] for U in Us) else "-mid W")
        b = C.c2.get((T, V), 0)
        mids, rows = C.stored(T, V)
        st = L.stored_rows(mids if mids else Us, rows, Us)
        if b == 0:
            ker = [[Fraction(int(i == j)) for j in range(k)] for i in range(k)]
            cert = True
            mode = "b=0"
        else:
            ops = [R.sym(R.comp(Z(T, U), Z(U, V)), xs[T]) for U in Us]
            cos = L.Cosets(C.adj, xs[T], xs[V])
            keys = sorted(set(kk for op in ops for kk in op if cos.of(kk)["delta"] <= 2))
            mode = "delta<=2 keys"
            for attempt in range(2):
                funcs = [op.get(kk, R.zero) for op in ops for kk in keys]
                pts = L.points(R, len(xs[T]), 2, funcs, rnd)
                cols = [[L.ev(op.get(kk, R.zero), p) for kk in keys for p in pts] for op in ops]
                rk, ker = L.rank_kernel(cols)
                if rk == b:
                    break
                keys = sorted(set(kk for op in ops for kk in op))
                mode = "all keys"
            cert = (rk == b)
            if rk > b:
                stat["rank > b (impossible: code error)"] += 1
        stat["%s: certificate rank = [q^2]C' %s" % (kind, "holds" if cert else "FAILS")] += 1
        stat["mode " + mode] += 1
        eq = L.same_space(ker, st, k)
        stat["%s: kernel = stored R(T,V): %s" % (kind, eq)] += 1
        if not eq and len(fails) < 10:
            fails.append((T, V, Us, ker, st))
        if b and 0 < len(st) < k:
            supp = sorted(set(i for row in st for i, x in enumerate(row) if x))
            if supp:
                cols2 = [list(c) for c in cols]
                cols2[supp[0]] = [-x for x in cols2[supp[0]]]
                _, k2 = L.rank_kernel(cols2)
                ctrl["(c1) one 2-path negated: " + ("detected" if not L.same_space(k2, st, k) else "NOT detected")] += 1
        rec["%d,%d" % (T, V)] = {"U": Us, "kind": kind, "cert": cert, "eq": eq}
        if ip % 500 == 0:
            log("  %d / %d pairs; %s" % (ip, len(pairs), dict(stat)))
    log("RESULT %s:" % case)
    for kk, vv in sorted(stat.items()):
        log("   %s: %d" % (kk, vv))
    for kk, vv in sorted(ctrl.items()):
        log("   control %s: %d" % (kk, vv))
    for f in fails:
        log("   FAIL", f)
    tag = "_sample" if "--sample" in sys.argv else ""
    with gzip.open(os.path.join(HERE, "37_data", "compl_%s%s.json.gz" % (case, tag)), "wt") as fh:
        json.dump({"case": case, "stat": dict(stat), "rec": rec}, fh)


if __name__ == "__main__":
    main()
