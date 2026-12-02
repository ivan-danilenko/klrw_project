#!/usr/bin/env python3
"""
34 -- diagnostics of a (possibly incomplete) reconstruction of 34_prop.py: where does the propagation stall?
Products-free (reads 34_data/recon_CASE[_TAG].json.gz and the cartan / rule files only).
Reports: the unknown types (whole / complement, number of known neighbours, partial rule available), the connected
components of the unknown region in the arrow quiver, and the unpinned sign bits by the status of the four types of their
block (source T, target V, middle vertices U_i, U_0): all known / some unknown / some complement.

    python3 34_diag.py CASE [--tag TAG]
"""
import os
import sys
from collections import Counter, defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import importlib  # noqa: E402
L = importlib.import_module("34_lib")
log = L.log


def main():
    case = sys.argv[1]
    tag = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else ""
    rec = L.jload(os.path.join(HERE, "34_data", "recon_%s%s.json.gz" % (case, ("_" + tag) if tag else "")))
    C = L.Case(case)
    known = set(int(t) for t in rec["D"])
    unk = [T for T in range(C.n) if T not in known]
    log("%s%s: complete %s; unknown D: %d (complements %d, whole %d; whole with partial rule %d)" % (
        case, (" [%s]" % tag) if tag else "", rec["complete"], len(unk), sum(1 for T in unk if not C.whole[T]),
        sum(1 for T in unk if C.whole[T]), sum(1 for T in unk if T in C.partial)))
    if unk:
        kn = Counter(sum(1 for U in C.N[T] if U in known) for T in unk)
        log("   unknown types by number of known neighbours: %s" % sorted(kn.items()))
        parent = {T: T for T in unk}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        us = set(unk)
        for T in unk:
            for U in C.N[T]:
                if U in us:
                    parent[find(T)] = find(U)
        comp = defaultdict(list)
        for T in unk:
            comp[find(T)].append(T)
        sizes = sorted((len(c) for c in comp.values()), reverse=True)
        log("   connected components of the unknown region: %d; sizes %s" % (len(comp), sizes[:20]))
        for c in sorted(comp.values(), key=len, reverse=True)[:3]:
            log("     component of size %d: types %s ...; complements %d" % (
                len(c), sorted(c)[:15], sum(1 for T in c if not C.whole[T])))
    bits = rec["bits"]
    unp = [j for j in range(C.nb) if bits[j] == "?"]
    st = Counter()
    for j in unp:
        T, V, U, U0 = C.bits[j]
        four = (T, V, U, U0)
        k = "touches unknown D" if any(x not in known for x in four) else "all four types known"
        c = "touches complement" if any(not C.whole[x] for x in four) else "whole only"
        st[(k, c, C.shape[(T, V)][0])] += 1
    log("   unpinned bits: %d of %d; by block status: %s" % (len(unp), C.nb, sorted(st.items(), key=lambda x: -x[1])))
    log("   free dimension reported by 34_prop: %s" % rec.get("free_dim"))


if __name__ == "__main__":
    main()
