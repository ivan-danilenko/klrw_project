"""
39 -- the arrows of a case as explicit elements, by the states alone:
  * whole -> whole: the unique delta = 1 double coset (asserted: exactly one delta = 1 coset and min delta >= 1, i.e.
    (H-a), (H-b) at the arrow as a finite check on cosets), Phi_TU = g_T psi_d psi_{w^U} g_U (32 §1);
  * an end that is a complement type: Rule SHORT (35 §5.1; copy of 35_arrowrule.py's choice, SHA-256 f8b2a369...): among
    the delta = 1 cosets D: x_T -> x_U, in the order (l(d) - N_d, order of cosets_upto), the first with
    Z_D = G_T Phi_D G_U != 0; kappa = 1.
Checks: Z != 0 (a non-zero value mod P proves it), degree of the coset (delta = 1 by construction).
Stored cases (--compare): the ratio of Z to the stored canonical arrow (klrw json of the part files) -- must be the
constant 1 ((lambda) for whole arrows, Rule SHORT's kappa = 1 for complement arrows); and the coset chosen against front
35's table 35_data/arrowrule_CASE.json where it exists.
Output: 39_data/arrows_<case>[_<tag>].json.gz  {"T,U": [d, ncc, kind]}.

    sage -python 39_arrows.py CASE [--compare] [--part k M] [--max N]
"""
import os
import sys
import json
import importlib
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
X = importlib.import_module("39_lib")
I = importlib.import_module("39_idem")


def main():
    a = sys.argv[1:]
    case = a[0]
    compare = "--compare" in a
    if "--pred" in a:
        X.print_pred(a[a.index("--pred") + 1])
    C = X.Case(case)
    E = C.E
    Gget = I.Gstore(case)
    arrows = C.arrows
    tag = ""
    if "--part" in a:
        k, M = int(a[a.index("--part") + 1]), int(a[a.index("--part") + 2])
        arrows = [ar for i, ar in enumerate(arrows) if i % M == k]
        tag = "_p%dof%d" % (k, M)
    if "--max" in a:
        arrows = arrows[:int(a[a.index("--max") + 1])]
    X.log("%s: %d types (%d complements), %d arrows (source %s); doing %d" % (
        case, C.n, C.n - C.nW, len(C.arrows), os.path.basename(C.arrows_src), len(arrows)))
    P0 = None
    rule35 = None
    if compare:
        P0, wh = X.RL.load_case(case)
        assert wh == C.whole
        p35 = os.path.join(HERE, "35_data", "arrowrule_%s.json" % case)
        if not os.path.exists(p35):
            p35 = os.path.join(X.SCRATCH, "R35_parts", "mirror", "checks", "35_data", "arrowrule_%s.json" % case)
        if os.path.exists(p35):
            rule35 = json.load(open(p35))
            X.log("front 35's rule table: %s (%d arrows)" % (p35, len(rule35)))
    stat = Counter()
    out = {}
    for n, (T, U) in enumerate(arrows):
        x1, x2 = C.st[T], C.st[U]
        cos = X.cosets(E.adj, x1, x2)
        one = [c for c in cos if c["delta"] == 1]
        kind = ("C" if not C.whole[T] else "W") + ("C" if not C.whole[U] else "W")
        mind = min(c["delta"] for c in cos)
        if kind == "WW":
            ok = len(one) == 1 and mind >= 1
            stat["WW: exactly one delta=1 coset and min delta >= 1: %s" % ok] += 1
            assert ok, (T, U)
            ch = one[0]
            Z = X.arrow_op(C, T, U, ch["d"], Gget)
            stat["WW: Z != 0: %s" % bool(Z)] += 1
        else:
            stat["%s: number of delta=1 cosets %d" % (kind, len(one))] += 1
            order = sorted(range(len(one)), key=lambda i: (X.short_key(one[i]), i))
            ch = None
            for i in order:
                Z = X.arrow_op(C, T, U, one[i]["d"], Gget)
                if Z:
                    ch = one[i]
                    ich = i
                    break
            stat["%s: Rule SHORT defined (a non-zero sandwich): %s" % (kind, ch is not None)] += 1
            assert ch is not None, (T, U)
            stat["%s: min delta >= 0: %s" % (kind, mind >= 0)] += 1
            if rule35 is not None:
                r = rule35.get("%d->%d" % (T, U))
                if r is not None:
                    stat["%s: coset = front 35's table: %s" % (kind, r["coset"] == ich)] += 1
        ncc = X.ncc_of(x1, ch["d"])
        stat["%s: arrows with a same-colour inversion" % kind] += int(ncc > 0)
        out["%d,%d" % (T, U)] = [ch["d"], ncc, kind]
        if compare:
            alpha = E.sym(E.from_json(x1, P0["arrow_json"]["%d->%d" % (T, U)]), x1)
            rt = E.ratio(Z, alpha)
            stat["%s: Z / stored canonical arrow = %s" % (kind, X.ratrec(rt) if rt is not None else "NOT CONSTANT")] += 1
        if (n + 1) % 2000 == 0:
            X.log("  %d / %d arrows; %s" % (n + 1, len(arrows), dict(stat)))
    X.log("RESULT %s%s:" % (case, tag))
    for k, v in sorted(stat.items()):
        X.log("   %6d  %s" % (v, k))
    X.jdump(out, os.path.join(X.DATA, "arrows_%s%s.json.gz" % (case, tag)))
    X.log("wrote", os.path.join(X.DATA, "arrows_%s%s.json.gz" % (case, tag)))


if __name__ == "__main__":
    main()
