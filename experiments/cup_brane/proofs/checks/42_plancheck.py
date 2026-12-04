"""
42 -- sizes of the production chunks and a static check of a 42_prod.py plan (front-42 fixer, 2026-12-04; 42 §5.7).
Read-only: reads a plan root, 29_data (types, arrows) and 42_data (decompositions); writes nothing.

    python3 42_plancheck.py states  [ROOT]   states in the combinations of each cartan chunk (memory of 42_cartan.py)
    python3 42_plancheck.py density [ROOT]   per rel chunk: complement / multiplicity-2 first types, 2-paths (s1) and
                                             s2 = sum of k^2 over the blocks; the largest chunks
    python3 42_plancheck.py budget           (s1, s2) of the measured 50 first types 32300-32349, of 32300-32399 and of
                                             the pilot; how many rel chunks a split under that budget gives
    python3 42_plancheck.py check   [ROOT]   the plan covers every first type once, in order; each rel chunk lies in the
                                             cartan chunk its manifest names; sizes = manifest and within the budget;
                                             the idem lists cover the 10 170 complement types with K = 0 once
ROOT defaults to the production root CB/proofs/prod_D6_w6.  Exit code 0 (check: iff every check holds).
"""
import os
import sys
import json
import importlib
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("42_lib")
P = importlib.import_module("42_prod")


def adjacency():
    out = defaultdict(set)
    for T, U, c in L.jload(os.path.join(HERE, "29_data", "arrows_D6_w6.json.gz"))["arrows"]:
        out[T].add(U)
        out[U].add(T)
    return out


def load(root):
    man = json.load(open(os.path.join(root, "manifest.json")))
    rd = lambda nm: [int(x) for x in open(os.path.join(root, nm)).read().split()]
    return man, [rd(nm) for nm in man["cartan"]], [rd(nm) for nm in man["rel"]], [rd(nm) for nm in man["idem"]]


def states(root):
    W = importlib.import_module("26_whole")
    FM = importlib.import_module("29_fam")
    man, car, rel, idem = load(root)
    fam, kind = FM.load_canonfast(W.Case("D6_w6"), os.path.join(HERE, "29_data", "types_D6_w6.json.gz"))
    ns = []
    for j, types in enumerate(car):
        st = set()
        for T in types:
            st |= set(FM.as_laurent(fam[T]))
        ns.append((len(st), j, types[0], types[-1]))
    print("cartan chunks %d, states in all chunks %d" % (len(ns), sum(x[0] for x in ns)))
    for x in sorted(ns, reverse=True)[:12]:
        print("   chunk %4d (types %5d-%5d): %5d states" % (x[1], x[2], x[3], x[0]))
    srt = sorted(x[0] for x in ns)
    print("median %d, 90%% %d, max %d" % (srt[len(srt) // 2], srt[int(0.9 * len(srt))], srt[-1]))
    dense = sorted(x[1] for x in ns if x[0] > 3000)
    print("chunks with > 3000 states: %d, indices %s" % (len(dense), dense))


def density(root):
    man, car, rel, idem = load(root)
    out = adjacency()
    dec = L.jload(os.path.join(L.DATA, "decomp_D6_w6.json.gz"))["rows"]
    mult2 = set(int(T) for T, r in dec.items() if r["cls"] == "degree 0, a multiplicity >= 2")
    compl = set(int(T) for T in dec)
    rows = []
    for j, types in enumerate(rel):
        s = [P.sizes(out, T) for T in types]
        rows.append((j, types[0], types[-1], sum(T in compl for T in types), sum(T in mult2 for T in types),
                     sum(x[0] for x in s), sum(x[1] for x in s)))
    print("rel chunks %d; first types: complement %d, multiplicity 2 (K = 0) %d; s1 = 2-paths %d; s2 %d" % (
        len(rows), sum(r[3] for r in rows), sum(r[4] for r in rows), sum(r[5] for r in rows), sum(r[6] for r in rows)))
    for key, name in ((5, "s1 (2-paths)"), (6, "s2"), (4, "multiplicity-2 first types")):
        print("largest chunks by %s:" % name)
        for r in sorted(rows, key=lambda r: (-r[key], r[0]))[:8]:
            print("   chunk %4d (types %5d-%5d): complement %2d, mult-2 %2d, s1 %6d, s2 %7d" % r)


def budget():
    out = adjacency()
    s = [P.sizes(out, T) for T in range(P.NTYPES)]
    for name, types in (("32300-32349 (measured; the budget)", range(32300, 32350)),
                        ("32300-32399 (measured, 100 first types)", range(32300, 32400)),
                        ("the pilot's 100 first types", [int(x) for x in open(
                            os.path.join(L.DATA, "pilot_types_D6_w6.txt")).read().split()])):
        print("%s: s1 %d, s2 %d" % (name, sum(s[T][0] for T in types), sum(s[T][1] for T in types)))
    print("all first types: s1 %d, s2 %d; largest single first type: s1 %d, s2 %d" % (
        sum(x[0] for x in s), sum(x[1] for x in s), max(x[0] for x in s), max(x[1] for x in s)))


def check(root):
    man, car, rel, idem = load(root)
    out = adjacency()
    dec = L.jload(os.path.join(L.DATA, "decomp_D6_w6.json.gz"))["rows"]
    k0 = sorted(int(T) for T, r in dec.items() if int(r["K"]) == 0)
    firsts = list(range(P.NTYPES)) if man["production"] else sorted(set(P.read_list(man["types_file"])))
    B1, B2 = man["rel_budget"]
    sz = [(len(r), sum(P.sizes(out, T)[0] for T in r), sum(P.sizes(out, T)[1] for T in r)) for r in rel]
    ok = {"cartan lists cover the first types once, in order": sum(car, []) == firsts,
          "rel lists cover the first types once, in order": sum(rel, []) == firsts,
          "every rel list lies inside the cartan chunk of manifest.rel_cartan":
              all(set(r) <= set(car[man["rel_cartan"][j]]) for j, r in enumerate(rel)),
          "recomputed sizes = manifest.rel_size": [list(x) for x in sz] == man["rel_size"],
          "every rel chunk within the budget, or of one first type":
              all((x[1] <= B1 and x[2] <= B2) or x[0] == 1 for x in sz),
          "every rel chunk has at most rel_chunk first types": all(x[0] <= man["rel_chunk"] for x in sz)}
    if man["production"]:
        ok["idem lists cover the 10 170 complement types with K = 0 once"] = (sorted(sum(idem, [])) == k0
                                                                               and len(k0) == 10170)
    print("plan of %s at %s: %d cartan, %d rel, %d idem lists; budget s1 <= %d, s2 <= %d" % (
        man["created"], root, len(car), len(rel), len(idem), B1, B2))
    print("rel chunks: first types per chunk min %d, max %d (50: %d chunks, < 50: %d); s1 max %d; s2 max %d; above the "
          "budget (one first type): %d" % (min(x[0] for x in sz), max(x[0] for x in sz), sum(x[0] == 50 for x in sz),
                                          sum(x[0] < 50 for x in sz), max(x[1] for x in sz), max(x[2] for x in sz),
                                          sum(1 for x in sz if x[1] > B1 or x[2] > B2)))
    for k, v in ok.items():
        print("   %s: %s" % (k, v))
    print("ALL HOLD" if all(ok.values()) else "SOME CHECK FAILS")
    return all(ok.values())


def main():
    a = sys.argv[1:]
    root = os.path.abspath(a[1]) if len(a) > 1 else P.DEFAULT_ROOT
    if a[0] == "states":
        states(root)
    elif a[0] == "density":
        density(root)
    elif a[0] == "budget":
        budget()
    elif a[0] == "check":
        sys.exit(0 if check(root) else 1)
    else:
        raise SystemExit("unknown command %s" % a[0])


if __name__ == "__main__":
    main()
