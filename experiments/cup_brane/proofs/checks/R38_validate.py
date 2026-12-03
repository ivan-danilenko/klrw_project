"""
R38 -- validation of the referee's own numeric polynomial representation (R38_lib.op_at) against klrw products.

For random states of a case and random products of generators (crossings, including bigons and braid triples, and
dots), the product is computed in klrw (alg.py, one generator at a time, base QQ, all parameters kept as variables of
klrw's base ring), expanded in klrw's basis (coefficient * dots of the LEFT state * canonical braid word), and the
operator of that expansion (R38_lib, at random rational parameter values and a random point) is compared with the
operator of the original generator sequence (R38_lib).  Exact over Q.
Negative controls: (n1) the representation with t_ab <-> t_ba exchanged; (n2) with r -> -r.  Each must disagree on
some products.

    sage -python R38_validate.py CASE NPROD [--seed S]
"""
import os
import sys
import time
import random
from fractions import Fraction
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R38_lib as L  # noqa: E402
from alg import Alg  # noqa: E402
from sage.all import QQ  # noqa: E402
T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


def main():
    name, K = sys.argv[1], int(sys.argv[2])
    seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 38
    rnd = random.Random(seed)
    cs = L.case(name)
    letters = []
    for c, m in sorted(cs.content.items()):
        letters += [c] * m
    letters += list(cs.reds)
    ct = [cs.typ, cs.n]
    st = Counter()
    A = None
    for it in range(K):
        s = list(letters)
        rnd.shuffle(s)
        # reds in order: left red W_k before W_k*
        rp = [p for p, a in enumerate(s) if a < 0]
        s[rp[0]], s[rp[1]] = cs.reds
        s = tuple(s)
        if A is None:
            A = Alg(ct, L.text(s), base=QQ)
            names = [str(g) for g in A.D.gens()]
        # random generator sequence of length 4..9, crossings biased to repeat (bigons) and triples
        gens = []
        cur = s
        for _ in range(rnd.randint(4, 9)):
            if rnd.random() < 0.25:
                blacks = [p for p, a in enumerate(cur) if a > 0]
                gens.append(("x", rnd.choice(blacks)))
                continue
            if gens and gens[-1][0] == "psi" and rnd.random() < 0.3:
                j = gens[-1][1]
            else:
                j = rnd.randrange(len(cur) - 1)
            if cur[j] < 0 and cur[j + 1] < 0:
                continue
            gens.append(("psi", j))
            cur = L.apply_word(cur, [j])
        # klrw product
        el = A.e(L.text(s))
        c = s
        for g in gens:
            if g[0] == "x":
                el = el * A.dot(L.text(c), g[1] + 1)
            else:
                el = el * A.word(L.text(c), (g[1] + 1,))
                c = L.apply_word(c, [g[1]])
        par = L.Params(cs, rnd)
        P = L.rand_point(len(s), rnd)
        # dot names of the left state
        cnt = Counter()
        dpos = {}
        for p, a in enumerate(s):
            if a > 0:
                cnt[a] += 1
                dpos["x_%d_%d" % (a, cnt[a])] = p

        def pval(nm):
            if nm.startswith("r_"):
                return par.r[int(nm[2:])]
            if nm.startswith("u_"):
                return par.u[int(nm[2:])]
            a, b = nm[2:].split("_")
            return par.t[(int(a), int(b))]

        def expansion_op(parx):
            tot = {}
            for b, poly in el:
                word = [i - 1 for i in b.word()]
                for exp, cf in poly.dict().items():
                    sc = Fraction(int(QQ(cf).numerator()), int(QQ(cf).denominator()))
                    dg = []
                    for nm, e in zip(names, exp):
                        if not e:
                            continue
                        if nm.startswith("x_"):
                            dg += [("x", dpos[nm])] * int(e)
                        else:
                            sc *= pval_x(parx, nm) ** int(e)
                    op = L.op_at(s, dg + [("psi", j) for j in word], P, parx, sc)
                    for k, v in op.items():
                        tot[k] = tot.get(k, 0) + v
            return {k: v for k, v in tot.items() if v}

        def pval_x(parx, nm):
            if nm.startswith("r_"):
                return parx.r[int(nm[2:])]
            if nm.startswith("u_"):
                return parx.u[int(nm[2:])]
            a, b = nm[2:].split("_")
            return parx.t[(int(a), int(b))]

        mine = L.op_at(s, gens, P, par)
        ref = expansion_op(par)
        ok = (mine == ref)
        st["products"] += 1
        st["op(klrw expansion) == op(generator sequence): %s" % ("yes" if ok else "NO")] += 1
        if not ok and st["printed"] < 5:
            st["printed"] += 1
            log("MISMATCH", L.text(s), gens)
        if not mine:
            st["zero products"] += 1
            continue
        # controls: a wrong representation applied to the same generator sequence
        bad1 = L.Params(cs, random.Random(0))
        bad1.r, bad1.u = dict(par.r), dict(par.u)
        bad1.t = {(a, b): par.t[(b, a)] for (a, b) in par.t}
        bad2 = L.Params(cs, random.Random(0))
        bad2.r = {c: -v for c, v in par.r.items()}
        bad2.u, bad2.t = dict(par.u), dict(par.t)
        for nm, bp in (("(n1) t_ab <-> t_ba", bad1), ("(n2) r -> -r", bad2)):
            diff = (L.op_at(s, gens, P, bp) != ref)
            st["control %s: %s" % (nm, "detected" if diff else "not detected")] += 1
        if (it + 1) % 50 == 0:
            log("%d products" % (it + 1))
    log("RESULT %s" % name)
    for k, v in sorted(st.items()):
        print("   %s: %d" % (k, v))


if __name__ == "__main__":
    main()
