"""
41 -- negative controls for the certificate that need their own code (the in-run controls --ctl-flip / --ctl-plusP are
in 41_cert.py):
  (deg) a DEGENERATE integer point, where the evaluation loses rank: at every off-diagonal block with b > 0 of a range of
        first types, the exact matrix M(y0) of the 2-paths at the base point of the degenerate point; where
        rank_Q M(y0) < b (exact rank over Q), a vector v of the exact left kernel of M(y0) outside the row space of the
        stored relations is constructed: v passes the vanishing test v M(y0) = 0 EXACTLY, but is NOT a relation (its
        value at the good point of 41_cert.py is non-zero, exactly -- a non-zero value at one point proves v P != 0),
        and the certificate rejects the block because condition (a) rank >= b fails.  This is why (a) is needed.
  (p)   at a few blocks: a relation with one coefficient changed by P = 2^31 - 1 (the prime of 39's evaluation form):
        its residue mod P vanishes at the point (it passes modulo that prime), the exact value does not.

    python3 41_controls.py CASE --types a:b [--maxdeg K]
"""
import os
import sys
import random
import importlib
from fractions import Fraction
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("41_lib")
CE = importlib.import_module("41_cert")


def degenerate_points(C):
    """one value set with values centred at 0: colour with 1 strand -> [0], 2 -> [0, -1], 3 -> [1, 0, -1]: dots at red
    strands and many adjacent-colour factors y + y' vanish"""
    vc = {}
    for c in sorted(C.cc):
        n = C.cc[c]
        vc[c] = [[0], [0, -1], [1, 0, -1]][n - 1]
    return [vc]


def left_kernel_exact(rows):
    """basis of {v in Q^n : v M = 0} for integer rows (Fractions, exact)"""
    n = len(rows)
    m = len(rows[0]) if rows else 0
    M = [[Fraction(x) for x in r] + [Fraction(int(i == j)) for j in range(n)] for i, r in enumerate(rows)]
    r = 0
    for c in range(m):
        pr = next((i for i in range(r, n) if M[i][c] != 0), None)
        if pr is None:
            continue
        M[r], M[pr] = M[pr], M[r]
        iv = 1 / M[r][c]
        M[r] = [x * iv for x in M[r]]
        for i in range(n):
            if i != r and M[i][c] != 0:
                f = M[i][c]
                M[i] = [x - f * y for x, y in zip(M[i], M[r])]
        r += 1
    return r, [row[m:] for row in M[r:]]


def main():
    a = sys.argv[1:]
    case = a[0]
    lo, hi = (int(x) for x in a[a.index("--types") + 1].split(":"))
    maxdeg = int(a[a.index("--maxdeg") + 1]) if "--maxdeg" in a else 20
    C = L.CaseData(case)
    arr = L.load_arrow_table(case)
    idem = {r["T"]: r for r in L.jload(os.path.join(L.DATA39, "idem_%s.json.gz" % case))["rows"]} if C.n > C.nW else {}
    rel = L.jload(os.path.join(L.DATA39, "rel_%s.json.gz" % case))
    V1, _ = CE.points(C, 1, 8)
    Vz = degenerate_points(C)
    E1 = L.XEng(case, C.cc, V1)
    Ez = L.XEng(case, C.cc, Vz)
    L.log("%s: good point %s; degenerate point %s" % (case, V1, Vz))
    G1 = CE.Gstore(E1, C, "A1", idem)
    Gz = CE.Gstore(Ez, C, "Z1", idem)
    st = Counter()
    shown = 0
    for T in range(lo, min(hi, C.n)):
        s = C.st[T]
        A1 = {U: L.arrow_op(E1, C, T, U, arr[(T, U)][0], G1) for U in C.out[T]}
        try:
            Az = {U: L.arrow_op(Ez, C, T, U, arr[(T, U)][0], Gz) for U in C.out[T]}
        except AssertionError as ex:
            st["degenerate point: idempotent construction fails there (skipped type)"] += 1
            continue
        mids = defaultdict(list)
        for U in C.out[T]:
            for V in C.out[U]:
                mids[V].append(U)
        for V in sorted(mids):
            if V == T:
                continue
            Us = sorted(mids[V])
            b = C.c2.get((T, V), 0)
            if b == 0 or len(Us) > maxdeg:
                continue
            key = "%d,%d" % (T, V)
            relrows = [[(int(U), Fraction(c)) for U, c in row] for row in rel["rel"].get(key, [])]
            opz = [Ez.comp_base(Az[U], Ez.base(L.arrow_op(Ez, C, U, V, arr[(U, V)][0], Gz)), s) for U in Us]
            rowsz, densz = CE.rows_of(opz)
            rkz, ker = left_kernel_exact([[Fraction(x, d) for x in r] for r, d in zip(rowsz, densz)])
            st["(deg) off-diagonal blocks with b > 0 examined"] += 1
            if rkz >= b:
                continue
            st["(deg) blocks where rank_Q M(y0) < b at the degenerate point (certificate (a) fails there)"] += 1
            # a kernel vector outside the row space of R~
            n = len(Us)
            ui = {U: i for i, U in enumerate(Us)}
            Rt = [[Fraction(0)] * n for _ in relrows]
            for i, row in enumerate(relrows):
                for U, c in row:
                    Rt[i][ui[U]] = c
            rR = L.rank_frac(Rt) if Rt else 0
            v = next((kv for kv in ker if L.rank_frac(Rt + [kv]) > rR), None)
            if v is None:
                st["(deg) NO kernel vector outside R~ (unexpected)"] += 1
                continue
            # v passes at the degenerate point (exactly), fails at the good point (exactly)
            vz = CE.vanish_exact(rowsz, densz, Us, [[(U, v[ui[U]]) for U in Us if v[ui[U]] != 0]])[0]
            op1 = [E1.comp_base(A1[U], E1.base(L.arrow_op(E1, C, U, V, arr[(U, V)][0], G1)), s) for U in Us]
            rows1, dens1 = CE.rows_of(op1)
            v1 = CE.vanish_exact(rows1, dens1, Us, [[(U, v[ui[U]]) for U in Us if v[ui[U]] != 0]])[0]
            rk1 = L.rank_mod(rows1)
            st["(deg) wrong relation v (outside R~) vanishes exactly at the degenerate point: %s" % vz] += 1
            st["(deg) ... and is non-zero at the good point (so v is not a relation): %s" % (not v1)] += 1
            st["(deg) ... and at the good point the certificate holds for R~ (rank >= b): %s" % (rk1 >= b)] += 1
            if shown < 5:
                shown += 1
                L.log("  (deg) block %s: n %d, b %d, rank at the degenerate point %d; wrong relation %s passes there: %s;"
                      " non-zero at the good point: %s" % (key, n, b, rkz, [str(x) for x in v], vz, not v1))
            # (p) a coefficient changed by P = 2^31 - 1, at the good point
            if relrows and st["(p) examined"] < 20:
                row = relrows[0]
                U0, c0 = row[0]
                bad = [(U0, c0 + L.P31)] + row[1:]
                ex = CE.vanish_exact(rows1, dens1, Us, [bad])[0]
                # residue mod P31 of the same combination
                acc = np.zeros(len(rows1[0]), dtype=object)
                for U, c in bad:
                    i = ui[U]
                    acc = acc + np.array(rows1[i], dtype=object) * (c.numerator * pow(c.denominator * dens1[i], -1, L.P31))
                modzero = all(int(x) % L.P31 == 0 for x in acc)
                st["(p) examined"] += 1
                st["(p) coefficient + P: passes modulo P = 2^31 - 1: %s; rejected by the exact test: %s" % (
                    modzero, not ex)] += 1
    L.log("RESULT %s controls types %d..%d:" % (case, lo, hi))
    for k, v in sorted(st.items()):
        L.log("   %6d  %s" % (v, k))


if __name__ == "__main__":
    main()
