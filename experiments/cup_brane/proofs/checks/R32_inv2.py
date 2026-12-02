"""
R32 -- fast cross-check of R32_inv.py: the same constants kappa(s') = Id(c_TU) / LR(s_T, s') for every inversion arrow and
EVERY inversion-free alternative whole state s' of the class of U, but with Id(c_TU) read from the STORED 2-cycle (R26b's
klrw product of the rep arrows) divided by the rep/canonical scalars c_TU c_UT of R31 (R31_data/rel_CASE.json.gz,
"canon_scalar": rep = c x canonical, at parameters 1).  Parameters 1.

    sage -python R32_inv2.py CASE [--examples K]
"""
import os
import sys
import time
import pickle
from fractions import Fraction
from collections import Counter, defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R32_lib as L  # noqa: E402

T0 = time.time()


def main():
    case = sys.argv[1]
    nex = int(sys.argv[sys.argv.index("--examples") + 1]) if "--examples" in sys.argv else 3
    P0, whole = L.load_case(case)
    st = [L.parse_state(x) for x in P0["states"]]
    adj = L.edges(L.CT[case])
    arrows = sorted(tuple(a) for a in P0["arrows"] if whole[a[0]] and whole[a[1]])
    iso = L.jload(os.path.join(HERE, "26_data", "iso_%s.json.gz" % case))
    cls = {}
    for i, c in enumerate(iso["classes"]):
        for m in c:
            cls[m] = i
    rel = L.jload(os.path.join(HERE, "R31_data", "rel_%s.json.gz" % case))
    cs = {tuple(int(x) for x in k.split(",")): Fraction(v) for k, v in rel["canon_scalar"].items()}
    R = L.Rep(case, len(st[0]), keep=False)
    todo = []
    for (T, U) in arrows:
        M = L.Move(R, st[T], st[U])
        if M.ncc:
            alts = []
            for m in iso["classes"][cls[L.state_text(st[U])]]:
                M2 = L.Move(R, st[T], L.parse_state(m))
                if M2.ok and not M2.ncc:
                    alts.append((m, M2))
            if alts:
                todo.append((T, U, M, alts))
    want = set((T, U, T) for (T, U, _, _) in todo)
    pref, nch = L.R26B[case]
    prods = {}
    PN = None
    for ch in range(nch):
        z = pickle.load(open(os.path.join(L.SCRATCH, "R26b_full", "%s_chunk_%03d_of_%03d.pkl" % (pref, ch, nch)), "rb"))
        PN = z["PN"]
        for k in want & set(z["res"]):
            prods[k] = z["res"][k]
        del z
    from alg import Alg
    A = Alg(list(L.CT[case]), L.state_text(st[0]))
    DN = [str(g) for g in A.D.gens() if str(g).startswith("x_")]
    out = Counter()
    dep = Counter()
    first = Counter()
    ex = defaultdict(list)
    for (T, U, M, alts) in todo:
        s = st[T]
        op = R.sym(R.from_r26b(s, prods[(T, U, T)], DN, PN), s)
        sc = cs[(T, U)] * cs[(U, T)]
        idc = op.get(R.ident, R.zero) / R.F(sc.numerator) * R.F(sc.denominator)
        ks = []
        for m, M2 in alts:
            lr = M2.id_formula()
            if not lr or not idc:
                ks.append("zero(data %s, LR %s)" % (bool(idc), bool(lr)))
                continue
            k = idc / lr
            ks.append(str(k) if (k.numerator().is_constant() and k.denominator().is_constant()) else "non-constant")
        for k in ks:
            out["ncc=%d, kappa = %s" % (M.ncc, k)] += 1
        out["ncc=%d, %d alternative(s): kappas %s" % (M.ncc, len(alts), sorted(ks))] += 1
        first["ncc=%d, kappa(first alternative) = %s" % (M.ncc, ks[0])] += 1
        if len(alts) > 1:
            dep["ncc=%d, %d alternatives: kappa %s" % (M.ncc, len(alts), "the same for all" if len(set(ks)) == 1 else "DEPENDS on the alternative")] += 1
            if len(set(ks)) > 1 and len(ex["dep"]) < nex:
                ex["dep"].append(dict(T=T, U=U, sT=L.state_text(s), sU=L.state_text(st[U]), alts=[m for m, _ in alts], kappas=ks))
        key = ("ncc%d" % M.ncc, ks[0])
        if len(ex[key]) < nex:
            ex[key].append(dict(T=T, U=U, sT=L.state_text(s), sU=L.state_text(st[U]), alts=[m for m, _ in alts], kappas=ks,
                                Id=str(idc.factor()) if idc else "0"))
    print("[%6.1fs] %s: %d inversion arrows between whole types with an inversion-free alternative state" % (
        time.time() - T0, case, len(todo)))
    for k, v in sorted(out.items()):
        print("   over all alternatives: %s: %d" % (k, v))
    for k, v in sorted(first.items()):
        print("   first alternative (26_data/iso order): %s: %d" % (k, v))
    for k, v in sorted(dep.items()):
        print("   %s: %d" % (k, v))
    for key, lst in sorted(ex.items(), key=str):
        for e in lst:
            print("   example %s: %s" % (key, e))


if __name__ == "__main__":
    main()
