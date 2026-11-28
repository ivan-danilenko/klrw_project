"""Failed idea (11 §6): a transport rule in the labelled basis, sigma -> sigma o (j m) with a factor depending only on (I, j).  Prints the ratios.  sage -python 11_br_transport.py TYPE RANK RED WORD [v]"""
import sys, os, importlib
sys.path.insert(0, os.getcwd())
L11 = importlib.import_module("11_lib"); L6 = L11.L6; TR = importlib.import_module("11_transport")
ct=[sys.argv[1], int(sys.argv[2])]; red=int(sys.argv[3]); word=tuple(int(c) for c in sys.argv[4])
C = L11.Ctx(ct, red, word); S = C.S; m = S.m; c = S.col(m)
same=[a for a in range(1,m) if S.col(a)==c]
Lb = C.Lb
nmatch = nun_h = nun_d = 0
ratios = {}
for I in L6.subsets(m):
    if m not in I: continue
    hrow = TR.transport_row(S, I)
    Bh = {}
    for J, el in hrow.items():
        if J == I: continue
        for tau, f in C.brackets(I, J, el).items():
            Bh[(J, tau)] = f
    used = set()
    for j in same:
        if j in I: continue
        V = (I - {m}) | {j}
        for K, el in S.d(V).items():
            if m in K: continue
            for tau, f in C.brackets(V, K, el).items():
                mov = [a for a in V if tau[a-1] not in K]
                if mov != [j]: continue
                t2 = list(tau); t2[m-1] = tau[j-1]; t2[j-1] = m
                t2 = tuple(t2); J = frozenset(t2[x-1] for x in I)
                sub = {Lb.x(j): Lb.x(m), Lb.x(m): Lb.x(j)}
                fd = Lb.F(f.numerator().subs(sub)) / Lb.F(f.denominator().subs(sub))
                if (J, t2) in Bh:
                    nmatch += 1; used.add((J, t2))
                    rat = Bh[(J, t2)] / fd
                    if len(sys.argv) > 5:
                        print(L11.fmt(I), "j=%d" % j, L11.fmt(K), "->", L11.fmt(J), L11.cyc(t2), "ratio", L11.poly_str(rat))
                    ratios.setdefault((tuple(sorted(I)), j), set()).add(str(rat.factor()))
                else:
                    nun_d += 1
                    if len(sys.argv) > 5: print("  d-term without h partner:", L11.fmt(V), L11.fmt(K), L11.cyc(tau), L11.poly_str(fd))
    for k, f in Bh.items():
        if k not in used:
            nun_h += 1
            if len(sys.argv) > 5: print("  h-term without d partner:", L11.fmt(I), L11.fmt(k[0]), L11.cyc(k[1]), L11.poly_str(f))
print("matched", nmatch, "unmatched d", nun_d, "unmatched h", nun_h)
multi = {k: v for k, v in ratios.items() if len(v) > 1}
print("(I, j) with a non-constant ratio:", len(multi), "of", len(ratios))
for k, v in list(ratios.items())[:12]:
    print(k, v)
