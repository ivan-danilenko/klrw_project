"""
08 -- does the intertwiner division of 06 produce the normal form N_T^mon?  (proofs/08_cyclic_normal_form.md, §8)

    sage -python 08_division.py TYPE RANK RED WORD [plus] [--nt 08_data/FILE.json]

Runs 06_divide.divide (one step: the last slot m, Phi_m, the homotopy of Conjecture H, or H+ with 'plus',
d' = the tree differential of the prefix; complete ansatz for the quotient F) and compares the quotient,
component by component (I -> K with m in I, m not in K), with the stored N_T^mon differential (default
file: 08_data/<TYPE><RANK>_W<RED>_<WORD>_mon_dotted_R3.json).  Reports: divisible?, number of components
of F that differ from N_T^mon, and the differences.
"""
import os
import sys
import json
import time
import importlib
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("06_lib")
DV = importlib.import_module("06_divide")
from sage.all import QQ  # noqa: E402


def main():
    args = [a for a in sys.argv[1:]]
    plus = "plus" in args
    if plus:
        args.remove("plus")
        L.SHARED = True
    nt = None
    if "--nt" in args:
        k = args.index("--nt")
        nt = args[k + 1]
        del args[k:k + 2]
    ct = [args[0], int(args[1])]
    red = int(args[2])
    word = tuple(int(c) for c in args[3])
    if nt is None:
        nt = os.path.join(HERE, "08_data", "%s%d_W%d_%s_mon_dotted_R3.json" % (ct[0], ct[1], red, args[3]))
    S = L.Setup(ct, red, word)
    m = S.m
    t0 = time.time()
    F, failures = DV.divide(S)
    print("%s%d red %d %s (%s): divisible in all components: %s (%d not divisible) [%.0fs]" % (
        ct[0], ct[1], red, args[3], "H+" if plus else "H", not failures, len(failures), time.time() - t0), flush=True)
    data = json.load(open(nt))
    stored = defaultdict(lambda: S.KLRW.zero())
    for src, tgt, sg, mono, c in data["terms"]:
        I, K = frozenset(src), frozenset(tgt)
        if m not in I or m in K:
            continue
        e = S.D(QQ(c))
        for nm, p in mono.items():
            e *= S.D(nm) ** p
        stored[I, K] += e * S.term_element(sorted(I), sorted(K), tuple(sg))
    diff = []
    keys = set(stored) | {(I, K) for I in F for K in F[I]}
    for I, K in keys:
        a = F.get(I, {}).get(K, S.KLRW.zero())
        b = stored.get((I, K), S.KLRW.zero())
        if not (a - b).is_zero():
            diff.append((I, K, a - b))
    print("  quotient vs N_T^mon (%s): %d of %d components differ" % (os.path.basename(nt), len(diff), len(keys)), flush=True)
    for I, K, x in diff[:12]:
        print("    %s -> %s :" % (L.fmt_set(I), L.fmt_set(K)))
        for sigma, w, coeff in L.terms_of(S, I, K, x):
            print("        quotient - N_T: sigma %-24s %s" % (L.cycles_str(sigma), coeff))
    return failures, diff


if __name__ == "__main__":
    main()
