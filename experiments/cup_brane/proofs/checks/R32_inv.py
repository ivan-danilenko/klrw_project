"""
R32 -- the inversion arrows (P32.3, P32.3'), own code.  For every arrow T -> U between whole types whose move has
same-colour inversions (ncc > 0), and for EVERY whole state s' of the class of U (26_data/iso) with an inversion-free
move from s_T:
    kappa(s') = Id(Phi_TU Phi_UT) / LR(s_T, s')        (LR = r^{f_T+f_U} pi^s_*(E/e^U_K) for the move s_T -> s')
(Phi_TU Phi_UT = the canonical 2-cycle where lambda = 1, checked in R32_prop).  Reports kappa by ncc, whether kappa
depends on the choice of s', and explicit examples.

    sage -python R32_inv.py CASE [--params] [--max N] [--examples K]
"""
import os
import sys
import time
from collections import Counter, defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R32_lib as L  # noqa: E402

T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


def main():
    case = sys.argv[1]
    keep = "--params" in sys.argv
    mx = int(sys.argv[sys.argv.index("--max") + 1]) if "--max" in sys.argv else None
    nex = int(sys.argv[sys.argv.index("--examples") + 1]) if "--examples" in sys.argv else 3
    P0, whole = L.load_case(case)
    st = [L.parse_state(x) for x in P0["states"]]
    arrows = sorted(tuple(a) for a in P0["arrows"] if whole[a[0]] and whole[a[1]])
    iso = L.jload(os.path.join(HERE, "26_data", "iso_%s.json.gz" % case))
    cls = {}
    for i, c in enumerate(iso["classes"]):
        for m in c:
            cls[m] = i
    R = L.Rep(case, len(st[0]), keep=keep)
    gop = {}

    def G(X):
        if X not in gop:
            gop[X] = R.from_json(st[X], P0["g_json"][X])
        return gop[X]

    def Phi(T, U, M):
        opd, _ = R.word(st[T], L.bubble(M.d))
        opw, _ = R.word(st[U], L.bubble(M.wU))
        return R.comp(R.comp(G(T), opd), R.comp(opw, G(U)))
    out = Counter()
    first = Counter()
    dep = Counter()
    ex = defaultdict(list)
    n = 0
    for (T, U) in arrows:
        s, t = st[T], st[U]
        M = L.Move(R, s, t)
        if not M.ncc:
            continue
        alts = []
        for m in iso["classes"][cls[L.state_text(t)]]:
            s2 = L.parse_state(m)
            M2 = L.Move(R, s, s2)
            if M2.ok and not M2.ncc:
                alts.append((m, M2))
        if not alts:
            out["ncc=%d: no inversion-free alternative state" % M.ncc] += 1
            continue
        n += 1
        if mx and n > mx:
            break
        MU = L.Move(R, t, s)
        cyc = R.sym(R.comp(Phi(T, U, M), Phi(U, T, MU)), s)
        idc = cyc.get(R.ident, R.zero)
        ks = []
        for m, M2 in alts:
            lr = M2.id_formula()
            if not lr or not idc:
                ks.append("zero(data %s, LR %s)" % (bool(idc), bool(lr)))
                continue
            k = idc / lr
            ys = set(R.R.gens()[:R.L])
            ks.append(str(k) if not (set(k.numerator().variables()) & ys or set(k.denominator().variables()) & ys) else "non-constant")
        first["ncc=%d, kappa(first alternative) = %s" % (M.ncc, ks[0])] += 1
        for k in ks:
            out["ncc=%d, kappa = %s" % (M.ncc, k)] += 1
        if len(alts) > 1:
            dep["ncc=%d, %d alternatives: kappa %s" % (M.ncc, len(alts), "the same for all" if len(set(ks)) == 1 else "DEPENDS on the alternative")] += 1
        key = ("ncc%d" % M.ncc, ks[0])
        if len(ex[key]) < nex:
            ex[key].append(dict(T=T, U=U, sT=L.state_text(s), sU=L.state_text(t), alts=[m for m, _ in alts], kappas=ks,
                                d=M.d, Id=str(idc.factor()) if idc else "0",
                                LR=str(alts[0][1].id_formula().factor()) if alts[0][1].id_formula() else "0"))
    log("%s (%s): inversion arrows between whole types" % (case, "parameters kept" if keep else "parameters 1"))
    for k, v in sorted(out.items()):
        log("   over all alternatives: %s: %d" % (k, v))
    for k, v in sorted(first.items()):
        log("   first alternative of the iso list: %s: %d" % (k, v))
    for k, v in sorted(dep.items()):
        log("   %s: %d" % (k, v))
    for key, lst in sorted(ex.items(), key=str):
        for e in lst:
            log("   example %s: %s" % (key, e))


if __name__ == "__main__":
    main()
