"""
R32 -- injectivity of the identity component on B_2(T,T) at whole types (P32.2 beyond the covered types), from the STORED
2-cycles (R26b's klrw products of the rep arrows, read-only; scalars irrelevant for ranks).  For every whole type T (or the
listed ones): identity components of all 2-cycles at T on M_{s_T}; exact evaluation at m random integer points (several
seeds); rank vs dim B_2(T,T) (Lemma 32.0, own count) and vs the rank of the 2-cycles (|N(T)| - dim D_R31(T)); for a type
where the identity components lose rank: the rank of the FULL operators (all coset components) and the kernel vector(s)
of the identity components (which combination of 2-cycles has zero identity component).

    sage -python R32_inj.py CASE [--types T1,T2,...] [--complement-nb-only] [--part i/m]
"""
import os
import sys
import time
import random
import pickle
from fractions import Fraction
from collections import Counter, defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R32_lib as L  # noqa: E402
from R32_rule import rank_and_kernel, lemma320  # noqa: E402

T0 = time.time()


def ev(f, p):
    return L.qev(f, p)


def main():
    case = sys.argv[1]
    P0, whole = L.load_case(case)
    st = [L.parse_state(x) for x in P0["states"]]
    aset = set(tuple(a) for a in P0["arrows"])
    nb = defaultdict(list)
    for (a, b) in sorted(aset):
        if (b, a) in aset:
            nb[a].append(b)
    rel = L.jload(os.path.join(HERE, "R31_data", "rel_%s.json.gz" % case))
    Ts = [T for T in range(len(st)) if whole[T]]
    if "--complement-nb-only" in sys.argv:
        Ts = [T for T in Ts if not all(whole[U] for U in nb[T])]
    if "--part" in sys.argv:
        i, m = (int(x) for x in sys.argv[sys.argv.index("--part") + 1].split("/"))
        Ts = Ts[i::m]
    if "--types" in sys.argv:
        Ts = [int(x) for x in sys.argv[sys.argv.index("--types") + 1].split(",")]
    want = set((T, U, T) for T in Ts for U in nb[T])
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
    R = L.Rep(case, len(st[0]), keep=False)
    c = Counter()
    bad = []
    for T in Ts:
        s = st[T]
        Us = sorted(nb[T])
        ops = [R.sym(R.from_r26b(s, prods[(T, U, T)], DN, PN), s) for U in Us]
        ids = [op.get(R.ident, R.zero) for op in ops]
        dimB2, _, _ = lemma320(R.adj, s)
        rk2 = len(Us) - len(rel["rel"].get("%d,%d" % (T, T), []))
        best = -1
        for seed in (1, 2, 3):
            rnd = random.Random(1000 * T + seed)
            pts = []
            while len(pts) < len(Us) + 8:
                p = [rnd.randint(-10 ** 6, 10 ** 6) for _ in range(len(s))]
                if all(f.denominator()(p) != 0 for f in ids if f):
                    pts.append(p)
            r, ker = rank_and_kernel([[ev(f, p) for p in pts] for f in ids])
            best = max(best, r)
            if best >= rk2:
                break
        tag = "covered" if all(whole[U] for U in Us) else "complement neighbours"
        c["%s: rank(Id) %s dim B_2(T,T)" % (tag, "=" if best == dimB2 else "<")] += 1
        c["%s: rank(2-cycles) [R31] %s dim B_2(T,T)" % (tag, "=" if rk2 == dimB2 else "!=")] += 1
        if best != dimB2 or best != rk2:
            # R31's relations (canonical normalisation) applied to the stored rep 2-cycles, rescaled: zero as operators?
            cs = {tuple(int(x) for x in k.split(",")): Fraction(v) for k, v in rel["canon_scalar"].items()}
            chk = []
            for row in rel["rel"].get("%d,%d" % (T, T), []):
                comb = R.lin(*[(R.F(Fraction(cc).numerator) / R.F(Fraction(cc).denominator)
                                / R.F((cs[(T, int(u))] * cs[(int(u), T)]).numerator)
                                * R.F((cs[(T, int(u))] * cs[(int(u), T)]).denominator), ops[Us.index(int(u))])
                               for u, cc in row])
                chk.append("zero" if not comb else "NON-ZERO (%d components)" % len(comb))
            print("   T=%d (%s): rank(Id) at points = %d, dim B_2 = %d, rank(2-cycles, R31) = %d; R31 relations on my operators: %s" % (
                T, L.state_text(s), best, dimB2, rk2, chk), flush=True)
        if best < rk2:
            pts = [p for p in pts if all(f.denominator()(p) != 0 for op in ops for f in op.values())]
            keys = sorted(set(k for op in ops for k in op))
            rf, _ = rank_and_kernel([sum([[ev(op.get(k, R.zero), p) for p in pts] for k in keys], []) for op in ops])
            info = dict(T=T, s=L.state_text(s), N=len(Us), dimB2=dimB2, rank_2cycles_R31=rk2, rank_Id=best,
                        rank_full_ops=rf, complement_nbrs=[U for U in Us if not whole[U]],
                        kernel_of_Id=[{Us[i]: str(v) for i, v in k.items()} for k in ker])
            # which components does the kernel combination have?
            if ker:
                comb = R.lin(*[(R.F(k_.numerator) / R.F(k_.denominator), ops[i]) for i, k_ in ker[0].items()])
                info["kernel combination: components"] = {str(k): str(v.factor()) for k, v in list(comb.items())[:4]}
            bad.append(info)
    print("[%6.1fs] %s: %d whole types" % (time.time() - T0, case, len(Ts)))
    for k, v in sorted(c.items()):
        print("   %s: %d" % (k, v))
    for b in bad:
        print("   IDENTITY COMPONENT NOT INJECTIVE:", b)


if __name__ == "__main__":
    main()
