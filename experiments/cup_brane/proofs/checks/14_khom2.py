"""
14 discovery: Conjecture R (rightward renormalisation, one stack) in a STRUCTURED ansatz, for words where
the complete ansatz is too big.

    Psi = zeta' R + d_L k - k d_R

Ansatz: a term of R (resp. k) goes from I in C_L to K in C_R with |K| = |I| + 1 (resp. + 2); its strand
bijection permutes only the slots of colour c(m) (m and Same), the states of the colour-c slots are
arbitrary, at most `nmove` other slots change state; klrw basis braid of the bijection; coefficient =
any monomial of the right degree with at most `maxdots` dots.

    python3 14_khom2.py TYPE RANK RED WORD [nmove=1] [maxdots=0] [Rdots=1]
"""
import os
import sys
import time
import itertools
import importlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L6 = importlib.import_module("06_lib")
O14 = importlib.import_module("14_onestack")
SV = importlib.import_module("14_solve")
KH = importlib.import_module("14_khom")
from fast import braid_for  # noqa: E402
log = O14.log


def dotdeg(mon):
    return sum(e for v, e in zip(mon.parent().gens(), mon.exponents()[0]) if str(v).startswith("x_"))


class SUnknown(SV.Unknown):
    def __init__(self, name, O, shapes, offset, maxdots=0):
        self.name = name
        S = O.S
        self.S = S
        self.basis = {}
        for (I, K, sigma) in shapes:
            _, _, braid = braid_for(S.cube, I, K, sigma)
            deg = S.deg(I) - S.deg(K) + offset - S.KLRW.braid_degree(braid)
            for mon in S.monomials_of_degree(deg):
                if dotdeg(mon) <= maxdots:
                    self.basis.setdefault((I, K), []).append(S.KLRW.term(braid, mon))
        self.index = [(IK, i) for IK, b in self.basis.items() for i in range(len(b))]
        self.n = len(self.index)


FANY = False    # exchanged pairs of other colours with arbitrary states (else: tree-formula states)
FPAIRS = 0      # number of exchanged pairs of other colours allowed (forests)


def shapes(O, I, extra, nmove):
    """(I, K, sigma) with |K| = |I| + extra, m in K, sigma permuting the colour-c slots (and, if FPAIRS > 0,
    exchanging up to FPAIRS pairs (a < b, a not in I, b in I) of other colours, which then also exchange
    their states as in the tree formula)"""
    S, m = O.S, O.m
    cs = O.same + [m]
    others = [s for s in range(1, m + 1) if s not in cs]
    fp = [()]
    if FPAIRS:
        prs = [(a, b) for a in others for b in others if a < b and S.col(a) == S.col(b) and (FANY or (a not in I and b in I))]
        for r in range(1, FPAIRS + 1):
            for comb in itertools.combinations(prs, r):
                used = [x for q in comb for x in q]
                if len(set(used)) == len(used):
                    fp.append(comb)
    out = []
    for perm, F in itertools.product(itertools.permutations(cs), fp):
        sig = list(range(1, m + 1))
        for a, b in zip(cs, perm):
            sig[a - 1] = b
        Ix = set(I)
        for a, b in F:
            sig[a - 1], sig[b - 1] = b, a
            if not FANY:
                Ix = (Ix - {b}) | {a}
        I_eff = frozenset(Ix)
        fslots = sorted({x for q in F for x in q}) if FANY else []
        for cst in itertools.product((0, 1), repeat=len(cs)):
            Kc = {a for a, e in zip(cs, cst) if e}
            if m not in Kc:
                continue
            for r in range(nmove + 1):
                for mv in itertools.combinations([o for o in others if o not in fslots], r):
                    Ko = {s for s in others if s not in fslots and (s in I_eff) != (s in mv)}
                    for fst in itertools.product((0, 1), repeat=len(fslots)):
                        K = frozenset(Kc | Ko | {s for s, e in zip(fslots, fst) if e})
                        if len(K) != len(I) + extra:
                            continue
                        out.append((I, K, tuple(sig)))
    return out


def Dpoly(O, I):
    """discriminant of the twins of m (prod over pairs a < a' in Same of (x_a - x_a')^2), labelled at I"""
    S = O.S
    lab = S.labels(I)
    dv = lambda s: S.dotvar(lab, list(lab).index(s) + 1)
    D = S.D.one()
    for i, a in enumerate(O.same):
        for b in O.same[i + 1:]:
            D *= (dv(a) - dv(b)) ** 2
    return D


def run(ct, red, word, nmove=1, maxdots=0, Rdots=1, Dmult=False):
    t0 = time.time()
    O, S, m, off_psi, zp, dz = KH.setup(ct, red, word)
    CL = O.CL()
    I00 = frozenset()
    dD = (Dpoly(O, I00) * O.eI(I00)).degree(check_if_homogeneous=True) if Dmult else None
    offR = off_psi - dz if dz is not None else off_psi
    shR = [x for I in CL for x in shapes(O, I, 1, nmove)]
    shk = [x for I in CL for x in shapes(O, I, 2, nmove)]
    R = SUnknown("R", O, shR, offR, Rdots)
    k = SUnknown("k", O, shk, off_psi + dD if Dmult else off_psi, maxdots)
    log("word %s red %d: Same=%s, structured unknowns R %d, k %d [%.1fs]" % ("".join(map(str, word)), red, O.same, R.n, k.n, time.time() - t0))
    sysm = SV.System([R, k])
    kb = {}
    for (V, K), b in k.basis.items():
        kb.setdefault(V, []).append((K, b))
    for I in CL:
        DI = Dpoly(O, I) if Dmult else S.D.one()
        zpI = zp * O.zeta(I) * DI
        for K, x in O.Psi(I).items():
            sysm.add_known((I, K), DI * x)
        for (I2, K), b in R.basis.items():
            if I2 == I:
                for i, el in enumerate(b):
                    sysm.add_var((I, K), sysm.var(R, (I, K), i), zpI * el, -1)
        for V, a in O.dL(I).items():
            for K, b in kb.get(V, []):
                for i, el in enumerate(b):
                    sysm.add_var((I, K), sysm.var(k, (V, K), i), a * el, -1)
        for V, b in kb.get(I, []):
            for K, a in O.dR(V).items():
                for i, el in enumerate(b):
                    sysm.add_var((I, K), sysm.var(k, (I, V), i), el * a, +1)
    x, A, bb = sysm.solve()
    log("  equations %d, solvable: %s [%.1fs]" % (len(sysm.keys), x is not None, time.time() - t0))
    if x is None:
        return None
    log("  kernel dim %d" % A.right_kernel_matrix().nrows())
    x = SV.sparsify(sysm, A, bb, x)
    km = sysm.assemble(k, x)
    Rm = sysm.assemble(R, x)
    for nm, mp in (("k", km), ("R", Rm)):
        log("  %s: %d components" % (nm, len(mp)))
        for (I, K), el in sorted(mp.items(), key=lambda t: (len(t[0][0]), sorted(t[0][0]), sorted(t[0][1]))):
            ds = KH.describe(S, I, K, el)
            if nm == "R" and all(d.endswith("[%d:d>u]" % m) and d.startswith("1 ") for d in ds):
                continue
            log("    %s %s -> %s:" % (nm, sorted(I), sorted(K)), "; ".join(ds))
    return O, km, Rm


if __name__ == "__main__":
    ct = [sys.argv[1], int(sys.argv[2])]
    red = int(sys.argv[3])
    word = [int(ch) for ch in sys.argv[4]]
    kw = dict(a.split("=") for a in sys.argv[5:] if "=" in a)
    FPAIRS = int(kw.get("fpairs", 0))
    FANY = kw.get("fany", "0") == "1"
    run(ct, red, word, nmove=int(kw.get("nmove", 1)), maxdots=int(kw.get("maxdots", 0)), Rdots=int(kw.get("Rdots", 1)), Dmult=kw.get("D", "0") == "1")
