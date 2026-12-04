"""
41 -- the exact engine against klrw (exact over Q[params^{+-1}], read at parameters 1), on a handful of blocks:
for each sampled block (T, V) every 2-path product Z_TU Z_UV is computed in klrw (39_klrw.K, read-only import: the
explicit elements built generator by generator, complement idempotents from the recorded cosets and scalars), converted
to an operator on V_{x_T} by the exact engine's from_json at the integer points of 41_cert.py, and compared EXACTLY with
the exact engine's own value of the product (off-diagonal: all classes at the base point of the Q1 value set, via
comp_base; diagonal: all classes at all points of the QD orbits, via the full composition).  Also: every stored
relation row holds exactly in klrw, and rank_Q of the klrw products = n - #rows (= b when the certificate holds).
Control: one product scaled by 2 must be detected.

    sage -python 41_klrwtest.py CASE NBLOCKS [--seed S]
"""
import os
import sys
import random
import importlib
from fractions import Fraction
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("41_lib")
CE = importlib.import_module("41_cert")
X39 = importlib.import_module("39_lib")
KL = importlib.import_module("39_klrw")
from sage.all import QQ, matrix  # noqa: E402


def main():
    a = sys.argv[1:]
    case = a[0]
    nb = int(a[1])
    seed = int(a[a.index("--seed") + 1]) if "--seed" in a else 41
    maxdiag = int(a[a.index("--maxdiag") + 1]) if "--maxdiag" in a else 8     # most middles of a sampled diagonal block
    rnd = random.Random(seed)
    C = L.CaseData(case)
    C39 = X39.Case(case, Q=1)
    arr = L.load_arrow_table(case)
    idem = {r["T"]: r for r in L.jload(os.path.join(L.DATA39, "idem_%s.json.gz" % case))["rows"]} if C.n > C.nW else {}
    rel = L.jload(os.path.join(L.DATA39, "rel_%s.json.gz" % case))
    V1, VD = CE.points(C, 1, 8)
    E1 = L.XEng(case, C.cc, V1)
    ED = L.XEng(case, C.cc, VD)
    G1 = CE.Gstore(E1, C, "A1", idem)
    GD = CE.Gstore(ED, C, "B8", idem)
    Kx = KL.K(C39, idem)
    blocks = [tuple(int(x) for x in k.split(",")) for k, v in rel["mids"].items()
              if 1 <= len(v) <= (maxdiag if k.split(",")[0] == k.split(",")[1] else 5)]
    off_w = [k for k in blocks if k[0] != k[1] and C.whole[k[0]] and C.whole[k[1]]]
    off_c = [k for k in blocks if k[0] != k[1] and not (C.whole[k[0]] and C.whole[k[1]])]
    diag = [k for k in blocks if k[0] == k[1]]
    diag_c = [k for k in diag if not C.whole[k[0]]]
    diag_w = [k for k in diag if C.whole[k[0]]]
    q = max(1, nb // 5)
    pick = rnd.sample(off_w, min(2 * q, len(off_w))) + rnd.sample(off_c, min(q, len(off_c))) + \
        rnd.sample(diag_w, min(q, len(diag_w))) + rnd.sample(diag_c, min(nb - 4 * q, len(diag_c)))
    st = Counter()
    ctl = False
    for (T, V) in pick:
        key = "%d,%d" % (T, V)
        Us = [int(u) for u in rel["mids"][key]]
        s = C.st[T]
        kind = ("diag " if T == V else "") + ("whole" if all(C.whole[x] for x in [T, V] + Us) else "with complement")
        prods = {}
        for U in Us:
            z = Kx.L.mul(Kx.Z(T, U, arr[(T, U)][0]), Kx.Z(U, V, arr[(U, V)][0]))
            prods[U] = z
            js = Kx.to_json(Kx.L.lin((1, z)))
            if T != V:
                opk = E1.base(E1.sym(E1.from_json(s, js), s))
                mine = E1.comp_base(L.arrow_op(E1, C, T, U, arr[(T, U)][0], G1),
                                    E1.base(L.arrow_op(E1, C, U, V, arr[(U, V)][0], G1)), s)
                eq = E1.equal(opk, mine)
                if not ctl and mine:
                    st["control (product doubled) detected: %s" % (not E1.equal(E1.add((2, opk)), mine))] += 1
                    ctl = True
            else:
                opk = ED.sym(ED.from_json(s, js), s)
                mine = ED.sym(ED.comp(L.arrow_op(ED, C, T, U, arr[(T, U)][0], GD),
                                      L.arrow_op(ED, C, U, V, arr[(U, V)][0], GD)), s)
                eq = ED.equal(opk, mine)
            st["%s: exact engine product = klrw product (exactly, at the points): %s" % (kind, eq)] += 1
        at1 = {U: Kx.at_one(z) for U, z in prods.items()}
        rows = rel["rel"].get(key, [])
        for row in rows:
            acc = defaultdict(lambda: QQ(0))
            for U, c in row:
                for k, v in at1[U].items():
                    acc[k] += QQ(Fraction(c)) * v
            st["%s: stored relation holds exactly in klrw: %s" % (kind, not any(acc.values()))] += 1
        keys = sorted(set(k for p in at1.values() for k in p), key=str)
        ki = {k: i for i, k in enumerate(keys)}
        M = matrix(QQ, len(Us), len(keys), {(i, ki[k]): c for i, U in enumerate(Us) for k, c in at1[U].items()},
                   sparse=True)
        b = C.c2.get((T, V), 0)
        st["%s: rank_Q of the klrw products = b = n - #rows: %s" % (kind, M.rank() == b == len(Us) - len(rows))] += 1
        Kx.L.pc.clear()
        Kx.L.clear_klrw()
    L.log("RESULT %s klrw test (%d blocks, seed %d):" % (case, len(pick), seed))
    for k, v in sorted(st.items()):
        L.log("   %5d  %s" % (v, k))
    L.log("ALL KLRW COMPARISONS PASSED: %s" % (not any(k.endswith("False") for k in st if "control" not in k)))


if __name__ == "__main__":
    main()
