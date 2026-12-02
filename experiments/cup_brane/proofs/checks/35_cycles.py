"""
35 -- step 5 (item 3): the 2-cycles through complement neighbours from the explicit maps of 35 §5, their identity
components, and Rule 32.8 ("D(T) = kernel of the identity components") at
  (W) whole types with at least one complement neighbour, and
  (C) complement types,
against R31's stored diagonal relation spaces D(T) (R31_data/rel_CASE.json.gz: R26b's klrw products, canonical arrows).

Maps (no KLRW product): for an arrow T -> U, Z_TU := G_T Phi_D G_U with D = the arrow coset of 35 §5 (rule ARROW below),
divided by kappa_TU := the scalar of that rule (so that Z_TU is the canonical arrow when the rule holds); G = the
complement idempotent of 35 Thm 35.2 (formula; identity on M for whole types).  Whole-whole arrows: Phi_{TU} (32 Finding
32.3, scalar 1) and, for inversion-free moves at whole T, the closed formula of 32 Prop. 32.4(c).
Identity component Id(z) := coefficient of the identity substitution of the operator of z on M_{x_T} (x_T the stored
state of T).  Certificate (32 / R32 §4): rank of (Id_U evaluated at integer points) == dim B_2(T,T), with
dim B_2(T,T) = [q^2]C'_TT (Gram series) -> then D(T) = kernel exactly.  If the rank stays below, the FULL operators
(all substitution components) are evaluated instead (still no KLRW product) and the same certificate is tried.
Controls: (n1) one 2-cycle multiplied by -1 (U in the support of D(T)); (n2) for a complement neighbour, the 2-cycle
with the complement idempotent omitted (Phi_D Phi_D' only).

ARROW rule: given by --rule (see 35 §5); default "lead": the delta = 1 coset of the leading term of the stored arrow is
NOT used (that would read stored data); instead the coset is chosen by the rule written in 35 §5 / the predictions.

    sage -python 35_cycles.py CASE [--types W|C|all] [--max N]
"""
import os
import sys
import json
import time
import random
import importlib
from collections import Counter, defaultdict
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
X = importlib.import_module("35_lib")
I = importlib.import_module("35_idem")
A = importlib.import_module("35_arrows")
RL = X.RL
T0 = time.time()


def log(*a):
    import resource
    print("[%7.1fs]" % (time.time() - T0), *a, "{%.2f GB}" % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30),
          flush=True)


def rank_and_kernel(cols):
    from sage.all import matrix, QQ
    if not cols:
        return 0, []
    M = matrix(QQ, [list(c) for c in cols]).transpose()
    K = M.right_kernel().basis()
    return M.rank(), [{i: Fraction(int(v[i].numerator()), int(v[i].denominator())) for i in range(len(v)) if v[i]} for v in K]


def same_space(Aa, Bb, n):
    from sage.all import matrix, QQ

    def mat(Z):
        return matrix(QQ, [[QQ(z.get(i, 0)) for i in range(n)] for z in Z]) if Z else matrix(QQ, 0, n)
    a, b = mat(Aa), mat(Bb)
    if a.rank() != b.rank():
        return False
    if a.nrows() == 0:
        return True
    return a.stack(b).rank() == a.rank()


def main():
    a = sys.argv[1:]
    case = a[0]
    which = a[a.index("--types") + 1] if "--types" in a else "all"
    F = X.Fam(case)
    dec = json.load(open(os.path.join(HERE, "35_data", "decomp_%s.json" % case)))
    rows = {r["U"]: r for r in dec["rows"]}
    rule = json.load(open(os.path.join(HERE, "35_data", "arrowrule_%s.json" % case)))   # coset choice per arrow
    O = X.Ops(case, len(F.state[0]), keep=False)
    R = O.rep
    G = I.build_all(O, F, rows)
    Cq = F.cartan(2)
    log("%s: idempotents built; C' to degree 2" % case)
    arrows = sorted(tuple(x) for x in F.P0["arrows"])
    aset = set(arrows)
    nb = defaultdict(list)
    for (p, q) in arrows:
        if (q, p) in aset:
            nb[p].append(q)
    rel = RL.jload(os.path.join(HERE, "R31_data", "rel_%s.json.gz" % case))
    todo = []
    for T in range(F.nT):
        if F.whole[T] and all(F.whole[U] for U in nb[T]):
            continue
        if which == "W" and not F.whole[T]:
            continue
        if which == "C" and F.whole[T]:
            continue
        todo.append(T)
    if "--max" in a:
        todo = sorted(random.Random(35).sample(todo, min(len(todo), int(a[a.index("--max") + 1]))))
    log("types to test: %d" % len(todo))

    def Gop(T):
        return G[T] if not F.whole[T] else None

    zc = {}

    def Z(T, U):
        if (T, U) not in zc:
            if len(zc) > 3000:
                zc.clear()
            zc[(T, U)] = Z0(T, U)
        return zc[(T, U)]

    def Z0(T, U):
        """the formula arrow T -> U (operator on M_{x_T}), normalised by the rule's scalar"""
        x1, x2 = F.state[T], F.state[U]
        k = rule["%d->%d" % (T, U)]
        cos = [c for c in X.cosets_upto(O.adj, x1, x2, 1) if c["delta"] == 1]
        z = O.phi_M(x1, x2, cos[k["coset"]]["d"])
        if not F.whole[T]:
            z = R.sym(R.comp(G[T], z), x1)
        if not F.whole[U]:
            z = R.sym(R.comp(z, G[U]), x1)
        c = R.F(Fraction(k["kappa"]).numerator) / R.F(Fraction(k["kappa"]).denominator)
        return {kk: v / c for kk, v in z.items()}, cos[k["coset"]]["d"]
    stat = Counter()
    ctl = Counter()
    rnd = random.Random(3535)
    out = []
    for T in todo:
        x = F.state[T]
        Us = sorted(nb[T])
        n = len(Us)
        dimB2 = int(Cq[T, T, 2])
        cyc, cyc_bad, cyc_wrong = [], [], []
        for U in Us:
            z1, d1 = Z(T, U)
            z2, d2 = Z(U, T)
            cy = R.sym(R.comp(z1, z2), x)
            cyc.append(cy)
            if not F.whole[U]:
                p1 = O.phi_M(x, F.state[U], d1)
                if not F.whole[T]:
                    p1 = R.sym(R.comp(G[T], p1), x)
                p2 = O.phi_M(F.state[U], x, d2)
                if not F.whole[T]:
                    p2 = R.comp(p2, G[T])
                cyc_bad.append((len(cyc) - 1, R.sym(R.comp(p1, p2), x)))
                # (n3) wrong summand: the idempotent of the first other summand W of P'_{x_U} in place of g_U
                Wv = rows[U]["source_summands"][0]["V"]
                epsW, _, _ = I.split_summand(O, F, F.state[U], Wv, G) if (F.whole[Wv] or Wv in G) else (None, 0, 0)
                if epsW is not None:
                    q1 = R.sym(R.comp(p1, epsW), x)
                    cyc_wrong.append((len(cyc) - 1, R.sym(R.comp(q1, p2), x)))
        m = n + 8
        pts = []
        ids = [c.get(R.ident, R.zero) for c in cyc]
        while len(pts) < m:
            p = [rnd.randint(-10 ** 6, 10 ** 6) for _ in range(len(x))]
            if all((not f) or f.denominator()(p) != 0 for f in ids):
                pts.append(p)
        cols = [[RL.qev(f, p) for p in pts] for f in ids]
        rid, ker = rank_and_kernel(cols)
        mode = "Id"
        if rid != dimB2:
            # full operators: all components at the points
            keys = sorted(set(k for c in cyc for k in c))
            pts2 = []
            while len(pts2) < m:
                p = [rnd.randint(-10 ** 6, 10 ** 6) for _ in range(len(x))]
                if all(c[k].denominator()(p) != 0 for c in cyc for k in c):
                    pts2.append(p)
            cols = [[RL.qev(c.get(k, R.zero), p) for k in keys for p in pts2] for c in cyc]
            rid, ker = rank_and_kernel(cols)
            mode = "full"
        cert = rid == dimB2
        tag = "whole T" if F.whole[T] else "complement T"
        stat["%s: certificate with %s components: %s" % (tag, mode, cert)] += 1
        key = "%d,%d" % (T, T)
        mids = rel["mids"].get(key, [])
        assert sorted(mids) == Us or (not mids and not Us), (T, mids, Us)
        D31 = [{Us.index(int(u)): Fraction(c) for u, c in row} for row in rel["rel"].get(key, [])]
        eq = same_space(ker, D31, n)
        stat["%s: kernel == D_R31(T): %s (certified %s)" % (tag, eq, cert)] += 1
        supp = sorted(set(i for row in D31 for i in row))
        if supp:
            cols2 = list(cols)
            cols2[supp[0]] = [-v for v in cols2[supp[0]]]
            _, k2 = rank_and_kernel(cols2)
            ctl["(n1) one 2-cycle negated: detected %s" % (not same_space(k2, D31, n))] += 1
        for i, bad in cyc_bad:
            if i not in supp:
                continue
            if mode == "Id":
                f = bad.get(R.ident, R.zero)
                if f and any(f.denominator()(p) == 0 for p in pts):
                    ctl["(n2) skipped (pole)"] += 1
                    break
                cols2 = list(cols)
                cols2[i] = [RL.qev(f, p) for p in pts]
                _, k2 = rank_and_kernel(cols2)
                ctl["(n2) complement idempotent omitted in one 2-cycle: detected %s" % (not same_space(k2, D31, n))] += 1
            break
        for i, bad in cyc_wrong:
            if i not in supp or mode != "Id":
                continue
            f = bad.get(R.ident, R.zero)
            if f and any(f.denominator()(p) == 0 for p in pts):
                ctl["(n3) skipped (pole)"] += 1
                break
            cols2 = list(cols)
            cols2[i] = [RL.qev(f, p) for p in pts]
            _, k2 = rank_and_kernel(cols2)
            ctl["(n3) wrong summand (eps_W of another summand of the neighbour's source in place of g_U): detected %s" % (
                not same_space(k2, D31, n))] += 1
            break
        out.append(dict(T=T, whole=F.whole[T], n=n, dimB2=dimB2, rank=rid, mode=mode, cert=cert, eq=eq))
        log("  T=%d (%s): |N(T)| = %d, dim B_2 = %d, rank(%s) = %d, certificate %s, kernel == D_R31 %s" % (
            T, "whole" if F.whole[T] else "complement", n, dimB2, mode, rid, cert, eq))
    for k, v in sorted(stat.items()):
        log("  %5d  %s" % (v, k))
    for k, v in sorted(ctl.items()):
        log("  %5d  control %s" % (v, k))
    json.dump(dict(case=case, rows=out, stats=dict(stat), controls=dict(ctl)),
              open(os.path.join(HERE, "35_data", "cycles_%s_%s.json" % (case, which)), "w"), indent=0)
    log("done")


if __name__ == "__main__":
    main()
