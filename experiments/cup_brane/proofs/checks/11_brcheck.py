"""Check of 11_br.py: d_Phi G = G d_T and G^{-1} d_Phi G = d_T in the labelled basis.  sage -python 11_brcheck.py RANK RED WORD [p] (type A)"""
import sys, importlib, os, time
sys.path.insert(0, os.getcwd())
L11 = importlib.import_module("11_lib"); BR = importlib.import_module("11_br")
ct, red, word = ["A", int(sys.argv[1])], int(sys.argv[2]), tuple(int(c) for c in sys.argv[3])
t0=time.time()
C = L11.Ctx(ct, red, word); B = BR.Br(C.Lb)
G = C.G_composite()
verts = list(G)
dT = C.S.full(C.S.d)
Gb = B.from_klrw(C, G); dTb = B.from_klrw(C, dT); dPb = B.dPhi(verts)
print("converted [%.0fs]" % (time.time()-t0))
lhs = B.compose(dPb, Gb); rhs = B.compose(Gb, dTb)
print("dPhi G = G dT in brackets:", B.is_zero(B.add(lhs, rhs, -1)), "[%.0fs]" % (time.time()-t0))
order = BR.colex_order(C.m)
Gi = B.inverse_triangular(Gb, order)
print("inverse [%.0fs]" % (time.time()-t0))
d = B.compose(Gi, lhs)
print("G^-1 dPhi G = dT:", B.is_zero(B.add(d, dTb, -1)), "[%.0fs]" % (time.time()-t0))
if len(sys.argv) > 4:
    for I in sorted(Gi, key=lambda I:(len(I), sorted(I))):
        for J, row in sorted(Gi[I].items(), key=lambda kv: sorted(kv[0])):
            for tau, f in sorted(row.items()):
                print("  %-10s -> %-10s %-16s %s" % (L11.fmt(I), L11.fmt(J), L11.cyc(tau), L11.poly_str(f)))
