"""
Print the comparison map G = Gamma^(1)...Gamma^(m) (formula H, or H+ with 'plus') in the labelled basis.

    sage -python 11_explore.py TYPE RANK RED WORD [plus] [check] [I=1,2,3]
"""
import sys, importlib, time
L11 = importlib.import_module("11_lib")

if __name__ == "__main__":
    args = sys.argv[1:]
    plus = "plus" in args
    check = "check" in args
    only = [a for a in args if a.startswith("I=")]
    args = [a for a in args if a not in ("plus", "check") and not a.startswith("I=")]
    ct = [args[0], int(args[1])]
    red, word = int(args[2]), tuple(int(c) for c in args[3])
    t0 = time.time()
    C = L11.Ctx(ct, red, word)
    G = C.G_composite(plus=plus)
    if check:
        bad = C.is_chain_map(G)
        print("chain map d_Phi G = G d_T:", not bad, len(bad), "[%.0fs]" % (time.time() - t0))
    for I in sorted(G, key=lambda I: (len(I), sorted(I))):
        if only and I != frozenset(int(x) for x in only[0][2:].split(",") if x):
            continue
        for J, el in sorted(G[I].items(), key=lambda kv: sorted(kv[0])):
            B = C.brackets(I, J, el)
            for tau, f in sorted(B.items()):
                print("  %-12s -> %-12s %-18s %s %s" % (L11.fmt(I), L11.fmt(J), L11.cyc(tau),
                      "" if L11.is_poly(f) else "NONPOLY", L11.poly_str(f)))
