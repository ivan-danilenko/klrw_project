"""
15 -- "attached swaps": every term of an N-representative (15_first record) that contains a label swap of a
same-colour pair pi2 = (a2, b2) with both strands keeping their regions (the shape of a pair decoration of the
tree formula), compared with its PARENT = the same term without that swap (same source, sigma o (a2 b2),
target U2 - a2 + b2), looked up in the same N-representative.

    python3 15_attach.py 15_data/first_A5_w2_s0.json [...more files] [--side R] [--show 5]

For each attached swap: the parent's moving strands (region changes) and dotted strands, and which of them are
linkers / members of pi2; states of a2, b2 (down/up); the child's coefficient kappa (coeff * strand_sign) and
monomial relative to the parent's.  Output: a table of patterns with counts, the instances in which the parent
is ABSENT from N, and per pattern the multiset of (child kappa / parent kappa, monomial ratio).
"""
import os
import sys
import json
import importlib
from collections import defaultdict, Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
L = importlib.import_module("12_lib")
RO = importlib.import_module("15_roles")


def key_of(t):
    src = tuple(sorted(t["source"].items()))
    tgt = tuple(sorted(t["target"].items()))
    sig = tuple(sorted(t["sigma"].items()))
    return src, tgt, sig


def mono_ratio(a, b):
    out = {}
    for k in set(a) | set(b):
        v = a.get(k, 0) - b.get(k, 0)
        if v:
            out[k] = v
    return " ".join(k if v == 1 else "%s^%d" % (k, v) for k, v in sorted(out.items())) or "1"


UP = ("BL", "C")


def analyse(path, side="R", show=3, out=print):
    R = json.load(open(path))
    P, ctx, step = RO.load_step(R)
    p = step.p
    T = step.T
    stackT = {q: "L" for q in T.left}
    stackT.update({q: "R" for q in T.right})
    terms = R["N_terms"]
    index = defaultdict(list)
    for t in terms:
        index[key_of(t)].append(t)
    pats = Counter()
    ratios = defaultdict(Counter)
    absent = defaultdict(list)
    examples = defaultdict(list)
    for t in terms:
        sig = t["sigma"]
        if not sig:
            continue
        for a2, b2 in [(x, y) for x, y in sig.items() if sig.get(y) == x and P.index[x] < P.index[y]]:
            # both strands keep their regions
            if a2 in t["crossing"] or b2 in t["crossing"]:
                continue
            if stackT[a2] != side:
                continue
            lo, hi = (a2, b2) if P.lt(a2, b2) else (b2, a2)
            # parent: sigma o (a2 b2), target with a2, b2 states exchanged
            psig = dict(sig)
            psig[a2], psig[b2] = sig[b2], sig[a2]
            psig = {x: y for x, y in psig.items() if x != y}
            ptgt = dict(t["target"])
            ptgt[a2], ptgt[b2] = t["target"][b2], t["target"][a2]
            pk = (tuple(sorted(t["source"].items())), tuple(sorted(ptgt.items())), tuple(sorted(psig.items())))
            parents = index.get(pk, [])
            lk = P.linkers(lo, hi)
            st = t["source"]
            mov = sorted(t["crossing"])
            dots = sorted(t["dots_on"])
            role = lambda z: ("zlink" if z in lk else "member" if z in (a2, b2) else "p" if z == p else "other")
            par_desc = []
            if parents:
                pd = set()
                for pt in parents:
                    pd |= set(pt["dots_on"])
                par_desc = sorted(pd)
            pat = ("pair(%s,%s) lo=%s hi=%s" % ("u" if st[lo] in UP else "d", "u" if st[hi] in UP else "d", lo, hi),
                   "moving: " + ",".join("%s[%s]" % (z, role(z)) for z in mov),
                   "child dots: " + ",".join("%s[%s]" % (z, role(z)) for z in dots),
                   "parent: " + ("ABSENT" if not parents else "dots " + ",".join("%s[%s]" % (z, role(z)) for z in par_desc)),
                   "other exch: %d" % (len([1 for x, y in sig.items() if x not in (a2, b2)]) // 2))
            pats[pat] += 1
            if parents:
                for pt in parents:
                    rr = (int(t["coeff"]) * t["strand_sign"]) / (int(pt["coeff"]) * pt["strand_sign"]) if pt["strand_sign"] and t["strand_sign"] else None
                    ratios[pat][(str(rr), mono_ratio(t["params"], pt["params"]), ",".join(pt["dots_on"]))] += 1
            else:
                absent[pat].append(t)
            if len(examples[pat]) < show:
                examples[pat].append(t)
    out("\n######## %s (p = %s, side %s)" % (R["tag"], p, side))
    for pat, c in pats.most_common():
        out("\n%4d  %s" % (c, " | ".join(pat)))
        for (rr, mr, pd), n in ratios[pat].most_common(6):
            out("        child/parent kappa %s, monomial x %s (parent dots %s): %d" % (rr, mr, pd or "-", n))
        for t in examples[pat][:show]:
            out("        e.g. %s | %s | %s" % (" ".join("%s=%s" % (q, t["source"][q]) for q in sorted(t["source"], key=lambda z: int(z[1:]))),
                                         t["moves"], t["coeff"]))
    return pats


if __name__ == "__main__":
    files = [a for a in sys.argv[1:] if not a.startswith("--")]
    side = sys.argv[sys.argv.index("--side") + 1] if "--side" in sys.argv else "R"
    show = int(sys.argv[sys.argv.index("--show") + 1]) if "--show" in sys.argv else 2
    files = [f for f in files if f.endswith(".json")]
    for f in files:
        analyse(f, side, show)
