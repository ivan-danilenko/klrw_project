"""
R41 -- negative controls of my own design for the exact certificate (own engine; nothing from 39_/41_ imported).
(deg) A DEGENERATE point: every colour takes values in {-1, 0, 1} (n = 1: [0]; n = 2: [1, -1]; n = 3: [-1, 0, 1]), so
      that many bigon factors y_i + y_{i+1} and red-bigon factors y vanish.  At sampled off-diagonal blocks with b >= 1:
      the exact rank of the 2-paths' pull-backs there; where it is < b, a vector v of the exact left kernel at the
      degenerate point that is NOT in the row space of R~ is exhibited; v M_deg = 0 exactly, but v M_good != 0 at my
      good base point (where the rank is b), so v is not a relation -- the certificate must (and does) reject the
      degenerate point by its rank condition (a).
(b-1) The rank condition with a WRONG b: with b - 1 in place of b, (a) passes at the degenerate blocks of rank b - 1,
      and then the left kernel there (dimension n - b + 1) would be "certified" -- it contains the non-relation v.
      This shows that the certificate's soundness rests on b being an upper bound for dim B_2 (41 §2.5(3)).

    python3 R41_controls.py CASE SAMPLEFILE NBLOCKS
"""
import os
import sys
from fractions import Fraction
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R41_eng as E  # noqa: E402
import random  # noqa: E402


def evalrows(C, Ps, zs):
    rows_d = []
    for P in Ps:
        rd = {}
        for z in zs:
            for zp, w in C.eng.pb(P, {z: Fraction(1)}).items():
                rd[(z, zp)] = w
        rows_d.append(rd)
    cols = sorted(set(k for rd in rows_d for k in rd), key=repr)
    return rows_d, cols


def muM(rows_d, mu):
    acc = {}
    for i, rd in enumerate(rows_d):
        if mu[i]:
            for c, w in rd.items():
                acc[c] = acc.get(c, Fraction(0)) + mu[i] * w
    return {c: w for c, w in acc.items() if w}


def main():
    case, sp, nb = sys.argv[1], sys.argv[2], int(sys.argv[3])
    samp = E.jload(sp)
    C = E.Case(case)
    rel = E.jload(os.path.join(HERE, "39_data", "rel_%s.json.gz" % case))
    cc = E.colours(C.st[0])
    deg = {c: {1: [0], 2: [1, -1], 3: [-1, 0, 1]}[n] for c, n in cc.items()}
    good = E.value_sets(cc, 1, random.Random(4141041))[0]
    E.log("degenerate values %s; good values %s" % (deg, good))
    st = Counter()
    blocks = [tuple(b) for b in samp["blocks"] if b[0] != b[1]]
    done = 0
    for (T, V) in blocks:
        b = C.c2.get((T, V), 0)
        if b < 1:
            continue
        key = "%d,%d" % (T, V)
        Us = sorted(U for U in C.out[T] if V in C.out[U])
        n = len(Us)
        ui = {U: i for i, U in enumerate(Us)}
        dense = []
        for row in rel["rel"].get(key, []):
            r = [Fraction(0)] * n
            for U, c in row:
                r[ui[int(U)]] = Fraction(c)
            dense.append(r)
        Ps = [E.prod(C.Z(T, U), C.Z(U, V)) for U in Us]
        xV = C.st[V]
        rd_deg, cols_deg = evalrows(C, Ps, [E.point(xV, deg)])
        rd_good, cols_good = evalrows(C, Ps, [E.point(xV, good)])
        rows_deg = [[rd.get(c, Fraction(0)) for c in cols_deg] for rd in rd_deg]
        rk_deg = len(E.rref([list(x) for x in zip(*rows_deg)], n)) if cols_deg else 0      # exact rank over Q
        rows_good = [[rd.get(c, Fraction(0)) for c in cols_good] for rd in rd_good]
        rk_good = len(E.rref([list(x) for x in zip(*rows_good)], n)) if cols_good else 0
        done += 1
        st["blocks tried (b >= 1)"] += 1
        st["rank at my good base point = b"] += int(rk_good == b)
        if rk_deg < b:
            st["rank at the degenerate point < b"] += 1
            K = E.left_kernel(rows_deg, n, list(range(len(cols_deg)))) if cols_deg else [[Fraction(int(i == j)) for j in range(n)] for i in range(n)]
            Rr = E.rref(dense, n) if dense else []
            v = None
            for k in K:
                if len(E.rref(Rr + [k], n)) > len(Rr):
                    v = k
                    break
            if v is not None:
                st["  a vector v outside R~ with v M_deg = 0 exactly"] += int(not muM(rd_deg, v))
                st["  ... and v M_good != 0 (v is not a relation)"] += int(bool(muM(rd_good, v)))
                st["  certificate at the degenerate point rejects it: rank < b"] += 1
                if rk_deg == b - 1:
                    st["  (b-1) with b - 1 claimed, (a) would pass and the non-relation v would be 'certified'"] += 1
            else:
                st["  no vector outside R~ in the degenerate kernel"] += 1
        if done >= nb:
            break
    E.log("RESULT negative controls (degenerate point; wrong b) on %d off-diagonal blocks with b >= 1:" % done)
    for k, v in sorted(st.items()):
        E.log("   %6d  %s" % (v, k))


if __name__ == "__main__":
    main()
