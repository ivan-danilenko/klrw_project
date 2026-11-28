"""
Print G = Gamma^(1)...Gamma^(m) (formula H; 'plus' for H+) in the klrw basis: for every component the
slot bijection of each basis braid and its coefficient (dots at the source, klrw names x_c_k).

    sage -python 11_print_klrw.py TYPE RANK RED WORD [plus] [check]
"""
import sys, importlib, time
L11 = importlib.import_module("11_lib")
L6 = L11.L6

if __name__ == "__main__":
    args = sys.argv[1:]
    plus = "plus" in args; check = "check" in args
    args = [a for a in args if a not in ("plus", "check")]
    C = L11.Ctx([args[0], int(args[1])], int(args[2]), tuple(int(c) for c in args[3]))
    t0 = time.time()
    G = C.G_composite(plus=plus)
    if check:
        print("chain map:", not C.is_chain_map(G), "[%.0fs]" % (time.time() - t0))
    L6.print_map(C.S, G, skip_diagonal=False)
