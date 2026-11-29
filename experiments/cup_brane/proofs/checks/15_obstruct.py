"""
15 -- why N (Xin5) does not exist at a first-order step: on a piece (sources with <= K elements up, closed under d)
solve with strand-monotone only, and list the Xin5-violating coordinates that are RIGID (non-zero in every
monotone solution) -- each is a forced violation of the inner-free-linker convention.

    python3 15_obstruct.py D 5 5 0 2        (type rank node step K)
"""
import os, sys, random, importlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
F = importlib.import_module("15_lib"); L = F.L
SG = importlib.import_module("12_sigma"); SC = importlib.import_module("12_scale")
FI = importlib.import_module("15_first")
t, r, n, k, K = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
LK = tuple(sys.argv[6].split(",")) if len(sys.argv) > 6 else ("in", "src")
P = L.Poset.minuscule(t, r, n); ctx = L.Ctx(P)
J, p = P.adjacent_steps()[k]
step, how = SC.choose_chains(ctx, J, p, random.Random(0))
print("step", k, "p", p, "chains", step.chains, how, SC.config(step))
gr = F.Grad(ctx)
G0 = SG.SigmaGen(step).G
off, c0, e0 = FI.gen_offset(gr, step, G0)
src = [U for U in step.S.vertices() if len(U) <= K]
pb = F.Problem(ctx, step.S, step.T, {p}, 0, off, src, xin5=False, linker=LK)
k0 = pb.index_of(frozenset(), frozenset())
pb.assemble()
x, ker = F.solve_mod_p(len(pb.coords), pb.cols, fixed={k0: int(c0) % F.PRIME}, want_kernel=400)
Kb = getattr(F.solve_mod_p, "kernel_basis", [])
print("monotone solutions on the piece: kernel", ker, "basis vectors", len(Kb))
rigid = []
for i, c in enumerate(pb.coords):
    U, U2, sig, dots, e = c
    if not pb.xin5_violated(U, U2, dict(sig)):
        continue
    if x[i] and all(v[i] == 0 for v in Kb):
        rigid.append(i)
print("linker convention", LK, "- violating coordinates rigid in every monotone solution:", len(rigid))
for i in rigid[:12]:
    U, U2, sig, dots, e = pb.coords[i]
    print("   %s | source %s | dots %s | coefficient %s" % (L.describe(step.S, U, step.T, U2, dict(sig)), L.fmt_st(step.S, U), dots, F.lift(x[i])))
