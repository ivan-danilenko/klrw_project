"""
R14 -- checks of two statements of 15 section 4.1 on my Rule A implementation (R14_ruleA.py):
 (1) "The monomial is always m(T) r_{c(pi2)} t_{c(pi2),c(z)} (divided by the dot x_z if T is dotted)";
 (2) which children have NO admissible monomial (degree principle has no non-negative integral solution);
     12's FullGen drops such terms silently, so the effective rule contains a degree filter.
    sage -python R14_ruleA_mono.py A 7 2 9
"""
import sys, os, importlib
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
R = importlib.import_module("R14_ruleA")
L = R.L
case = (sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
for i in [int(x) for x in sys.argv[4].split(",")]:
    step, how = R.make_step(case, i)
    g = R.RuleAGen(step, {"m3"})
    g.setup(list(step.S.vertices()))
    P = step.P
    stat = Counter()
    ex_fail = []
    for U in step.S.vertices():
        if step.p not in U:
            continue
        for rec in g.raw_terms(U):
            if not rec[0].startswith("A"):
                continue
            info = rec[6]
            par = info["prec"]
            dotted = par[3] is not None
            ch = g.term_element(U, rec, None)
            assert len(ch) == 1
            exc = ch[0][2]
            z = info["connector"]
            a2, b2 = info["pair"]
            pi2 = [d for d in g.pairs["R"] if d["a"] == a2 and d["b"] == b2][0]
            zrole = "z=zin(pi2)" if z == pi2["zin"] else "z=zout(pi2)"
            mrole = "z outer member" if info["outer"] else "z inner member"
            if exc is None:
                stat[("NO admissible monomial", "parent dotted" if dotted else "parent undotted", par[0], mrole, zrole)] += 1
                continue
            if dotted:
                dz = L.dot(step.S, U, z)
                pt = [t for t in g.term_element(U, par, None) if t[3] == dz]
                exp_ = pt[0][2]
            else:
                exp_ = g.term_element(U, par, None)[0][2]
            ratio = {k: exc.get(k, 0) - exp_.get(k, 0) for k in set(exc) | set(exp_)}
            ratio = tuple(sorted((k, v) for k, v in ratio.items() if v))
            rc, tc = "r_%d" % P.colour[a2], "t_%d_%d" % (P.colour[a2], P.colour[z])
            tz = "t_%d_%d" % (P.colour[z], P.colour[a2])
            if ratio == tuple(sorted(((rc, 1), (tc, 1)))):
                rr = "child/parent = r_c(pi2) t_c(pi2),c(z)"
            elif ratio == tuple(sorted(((rc, 1), (tc, 1), (tz, -1)))):
                rr = "child/parent-summand(x_z) = r_c(pi2) t_c(pi2),c(z) / t_c(z),c(pi2)"
            else:
                rr = "OTHER ratio %s" % (ratio,)
            stat[("admissible", "parent dotted" if dotted else "parent undotted", par[0], mrole, zrole, rr)] += 1
    print(case, "step", i, how, flush=True)
    for k, v in sorted(stat.items(), key=str):
        print("   %6d  %s" % (v, k), flush=True)
