"""
15 -- the "connector" statistics of the attached pair swaps in N-representatives (15_first records), on the
right stack: for every term t and every 2-cycle (a2, b2) of its bijection with both strands keeping their regions
and the pair in the TREE STATE at the source (inner member a2 down = BR, outer member b2 up = C; inner/outer by
depth), the PARENT (t without that swap: target U2 - a2 + b2, sigma o (a2 b2)) is looked up in N; the parent's
ACTIVE strands are its raised strands (B -> C), the members of its exchanged 2-cycles and its dotted strands; the
CONNECTORS are the active strands that are linkers of (a2, b2).  Tabulated: connector types and positions
(z_in / z_out by depth) -> sign of kappa(child)/kappa(parent) (kappa = coeff * strand_sign), and the monomial
ratio child/parent divided by r_{c2} t_{c2, c(connector)}.

    python3 15_connect.py 15_data/first_*.json [--examples]
"""
import os
import sys
import json
import glob
import importlib
from collections import defaultdict, Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
RO = importlib.import_module("15_roles")


def key_of(src, tgt, sig):
    return tuple(sorted(src.items())), tuple(sorted(tgt.items())), tuple(sorted(sig.items()))


def mono_div(a, b):
    out = {}
    for k in set(a) | set(b):
        v = a.get(k, 0) - b.get(k, 0)
        if v:
            out[k] = v
    return out


def mstr(d):
    return " ".join(k if v == 1 else "%s^%d" % (k, v) for k, v in sorted(d.items())) or "1"


def analyse(path, table, absent_tab, examples, cache):
    R = json.load(open(path))
    if "N_terms" not in R:
        return
    key = tuple(R.get("case") or ()) or R["tag"]
    if key not in cache:
        cache[key] = RO.load_step(R)[0]
    P0, _, step = RO.load_step(R) if True else None
    P = step.P
    T = step.T
    depth = {q: i + 1 for i, q in enumerate(T.right)}
    sideR = set(T.right)
    idx = defaultdict(list)
    for t in R["N_terms"]:
        idx[key_of(t["source"], t["target"], t["sigma"])].append(t)
    for t in R["N_terms"]:
        sig = t["sigma"]
        src = t["source"]
        for a2, b2 in [(x, y) for x, y in sig.items() if sig.get(y) == x]:
            if a2 not in sideR or b2 not in sideR or a2 == step.p or b2 == step.p:
                continue
            if depth[a2] > depth[b2]:
                continue                       # a2 = inner member
            if a2 in t["crossing"] or b2 in t["crossing"]:
                continue
            if not (src[a2] == "BR" and src[b2] == "C"):
                continue                       # tree state
            psig = dict(sig)
            psig[a2], psig[b2] = sig[b2], sig[a2]
            psig = {x: y for x, y in psig.items() if x != y}
            ptgt = dict(t["target"])
            ptgt[a2], ptgt[b2] = t["target"][b2], t["target"][a2]
            parents = idx.get(key_of(src, ptgt, psig), [])
            lo, hi = (a2, b2) if P.lt(a2, b2) else (b2, a2)
            lk = sorted(P.linkers(lo, hi), key=lambda z: depth.get(z, 99))
            pos = {z: ("zin" if i == 0 else "zout") for i, z in enumerate(lk)}
            if not parents:
                # which active strands of the child itself are linkers (for the record)
                act = set(t["crossing"]) | set(x for x, y in sig.items() if sig.get(y) == x and x not in (a2, b2)) | set(t["dots_on"])
                con = tuple(sorted("%s" % pos[z] for z in act if z in pos))
                absent_tab[(R["tag"], con, "child dotted" if t["dots_on"] else "child undotted")] += 1
                continue
            for pt in parents:
                raised = set(z for z, mv in pt["crossing"].items() if mv == "B>C")
                members = set(x for x, y in pt["sigma"].items() if pt["sigma"].get(y) == x)
                dotted = set(pt["dots_on"])
                cons = []
                for z in lk:
                    typ = []
                    if z in raised:
                        typ.append("raised")
                    if z in members:
                        typ.append("member")
                    if z in dotted:
                        typ.append("dotted")
                    if typ:
                        cons.append((pos[z] + ("/up" if src[z] in ("BL", "C") else "/down"), "+".join(typ), z))
                kc = int(t["coeff"]) * t["strand_sign"]
                kp = int(pt["coeff"]) * pt["strand_sign"]
                rr = kc / kp if kp else None
                mr = mono_div(t["params"], pt["params"])
                # expected factor r_{c2} t_{c2, c(connector)} for the (single) connector
                c2 = P.colour[a2]
                fac = None
                if len(cons) == 1:
                    z = cons[0][2]
                    exp = {"r_%d" % c2: 1, "t_%d_%d" % (c2, P.colour[z]): 1}
                    fac = mstr(mono_div(mr, exp))
                k = (tuple((c[0], c[1]) for c in cons), "child dotted" if t["dots_on"] else "child undotted",
                     "parent dotted" if pt["dots_on"] else "parent undotted")
                table[k][(str(rr), fac)] += 1
                if len(examples[k]) < 2:
                    examples[k].append((R["tag"], t["moves"], " ".join("%s=%s" % (q, src[q]) for q in sorted(src, key=lambda z: int(z[1:]))),
                                        t["coeff"], pt["coeff"], ",".join(pt["dots_on"]), ",".join(t["dots_on"])))


def main():
    files = []
    for a in sys.argv[1:]:
        if not a.startswith("--"):
            files += sorted(glob.glob(a))
    table = defaultdict(Counter)
    absent = Counter()
    ex = defaultdict(list)
    cache = {}
    for f in files:
        analyse(f, table, absent, ex, cache)
    print("files:", len(files))
    print("\n(connectors (position, type), child dots, parent dots) -> (kappa ratio, monomial ratio / (r_c2 t_c2,c(z))) : count")
    for k, c in sorted(table.items(), key=lambda kv: -sum(kv[1].values())):
        print("\n%5d  %s" % (sum(c.values()), k))
        for (rr, fac), n in c.most_common(8):
            print("          ratio %s, extra factor %s: %d" % (rr, fac, n))
        if "--examples" in sys.argv:
            for e in ex[k]:
                print("          e.g. %s | %s | %s | child %s parent %s (parent dots %s, child dots %s)" % e)
    print("\nchildren whose parent is absent (file, connectors among the child's own active strands, child dots):")
    for k, n in sorted(absent.items()):
        print("   %4d  %s" % (n, k))


if __name__ == "__main__":
    main()
