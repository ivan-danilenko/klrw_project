"""
23, round 7 -- list the singular factors (local ideals at singular fixed points, split into variable-disjoint factors) that
neither the toric lemma 20.1, nor round 6's small resolutions, nor the blow-up recursion (Lemma 23.1) can treat; group them
by kind (number of variables, dimension, generator degrees) and print one representative of each kind with its weights.

    sage -python 23_badfactors.py CASE [--only-cells c1,c2] [--max-per-kind 2] [--out FILE]
"""
import sys
import os
import json
import importlib.util
from collections import Counter, defaultdict
from sage.all import GF, PolynomialRing

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("ipc", os.path.join(HERE, "23_ipcomp.py"))
IPC = importlib.util.module_from_spec(spec)
spec.loader.exec_module(IPC)
ER = IPC.ER


def main():
    a = sys.argv[1:]
    case = a[0]
    parts = case.split("_")
    geo = {"A": lambda: IPC.GeoA(int(parts[1]), int(parts[2])), "Dspin": lambda: IPC.GeoDspin(int(parts[1])),
           "Dq": lambda: IPC.GeoDq(int(parts[1]))}[parts[0]]()
    lam = IPC.lam_pair_factory(geo)
    only = a[a.index("--only-cells") + 1].split(",") if "--only-cells" in a else None
    mpk = int(a[a.index("--max-per-kind") + 1]) if "--max-per-kind" in a else 2
    kinds = Counter()
    reps = defaultdict(list)
    allbad = []
    for p in geo.pts:
        if only is not None and p not in only:
            continue
        f = geo.cellfile(p)
        if not os.path.exists(f):
            continue
        d = json.load(open(f))
        for ci, c in enumerate(d["comps"]):
            comp = dict(cell=p, anames=d["anames"], K=c["K"], dimK=int(c["dimK"]))
            Ra = PolynomialRing(GF(IPC.PR), comp["anames"], order="degrevlex")
            I = Ra.ideal([Ra(x) for x in comp["K"]])
            Pc = geo.coords(p, Ra)
            M = [q for q in geo.pts if I.reduce(Pc[q]) != 0]
            comp["fixed"] = M
            for q in M:
                adj = [r for r in M if r != q and geo.adjacent(q, r)]
                if len(adj) == comp["dimK"]:
                    continue
                bn, G, W = IPC.local_ideal(geo, comp, q, Pc)
                zero, free, facs = IPC.factors(bn, G)
                for x in facs:
                    try:
                        ER.eta_factor(x["vars"], x["gens"], W, lam)
                    except Exception as exc:
                        key = (len(x["vars"]), x["dim"], tuple(x["degrees"]))
                        kinds[key] += 1
                        allbad.append(dict(cell=p, comp=ci, point=q, dimK=comp["dimK"], vars=x["vars"], gens=x["gens"],
                                           weights={v: W[v] for v in x["vars"]}, err=str(exc)[:100]))
                        if len(reps[key]) < mpk:
                            reps[key].append((p, ci, q, x["vars"], x["gens"], [W[v] for v in x["vars"]], str(exc)[:100]))
    print("%s: untreated singular factors by kind (vars, dim, generator degrees): %s" % (case, dict(kinds)))
    for key, L in reps.items():
        print("kind %s:" % (key,))
        for (p, ci, q, vs, gs, ws, err) in L:
            print("   cell %s comp %d at %s: vars %s\n      weights %s\n      gens %s\n      (%s)" % (p, ci, q, vs, ws, gs, err))
    if "--out" in a:
        json.dump(allbad, open(a[a.index("--out") + 1], "w"), indent=0, default=int)


if __name__ == "__main__":
    main()
