"""
38 -- test of Lemma 38.10 (statement (e)): squares of two moves on separated segments.

For whole types T != V and two middles U1, U2 (arrows T->U1->V, T->U2->V stored), with stored states s, u1, u2, v, the
square is SEPARATED at a cut c if  s = A.B, u1 = A'.B, u2 = A.B', v = A'.B'  (A, A' of length c), no run of any of the
four states straddles the cut, and the run-minimal representatives of the four delta = 1 cosets (s->u1, u2->v on A;
s->u2, u1->v on B) preserve the segments.  Lemma 38.10: then Phi_{TU1}Phi_{U1V} = Phi_{TU2}Phi_{U2V} != 0, so in the
canonical normalisation (lambda = 1 at the four arrows, 32 Finding 32.3) the relation p_{U1} - p_{U2} = 0 lies in R(T,V).
Checked against R31's relation spaces (R31_data/rel_CASE.json.gz, from R26b's klrw products, canonical normalisation;
read-only).  Control: p_{U1} + p_{U2} must NOT lie in R(T,V).  Pure python3.

    python3 38_test_e.py CASE
"""
import os
import sys
import time
from fractions import Fraction
from collections import Counter, defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R32_lib as L  # noqa: E402
T0 = time.time()


def in_span(rows, vec):
    """is vec (dict index -> Fraction) in the span of rows (list of dicts)?  exact Gaussian elimination"""
    keys = sorted(set(k for r in rows for k in r) | set(vec))
    M = [[Fraction(r.get(k, 0)) for k in keys] for r in rows]
    v = [Fraction(vec.get(k, 0)) for k in keys]

    def rank(A):
        A = [list(x) for x in A]
        rk, col = 0, 0
        ncol = len(keys)
        while rk < len(A) and col < ncol:
            piv = next((i for i in range(rk, len(A)) if A[i][col] != 0), None)
            if piv is None:
                col += 1
                continue
            A[rk], A[piv] = A[piv], A[rk]
            for i in range(len(A)):
                if i != rk and A[i][col] != 0:
                    f = A[i][col] / A[rk][col]
                    A[i] = [a - f * b for a, b in zip(A[i], A[rk])]
            rk += 1
            col += 1
        return rk
    return rank(M) == rank(M + [v])


def straddles(z, c):
    return z[c - 1] > 0 and z[c - 1] == z[c]


def main():
    case = sys.argv[1]
    P0, whole = L.load_case(case)
    st = [L.parse_state(x) for x in P0["states"]]
    adj = L.edges(L.CT[case])
    rel = L.jload(os.path.join(HERE, "R31_data", "rel_%s.json.gz" % case))
    n = len(st[0])
    cos1 = {}

    def move(a, b):
        if (a, b) not in cos1:
            one = [x for x in L.double_cosets(adj, st[a], st[b]) if x["delta"] == 1]
            cos1[(a, b)] = one[0]["d"] if len(one) == 1 else None
        return cos1[(a, b)]
    c = Counter()
    for key, mids in rel["mids"].items():
        T, V = (int(x) for x in key.split(","))
        if T == V or not (whole[T] and whole[V]):
            continue
        rows = [{int(u): Fraction(co) for u, co in row} for row in rel["rel"].get(key, [])]
        mids = [int(u) for u in mids if whole[int(u)]]
        for i in range(len(mids)):
            for j in range(i + 1, len(mids)):
                U1, U2 = mids[i], mids[j]
                s, v = st[T], st[V]
                found = False
                for (a, b) in ((U1, U2), (U2, U1)):
                    u1, u2 = st[a], st[b]
                    for cut in range(1, n):
                        if not (s[:cut] == u2[:cut] and u1[:cut] == v[:cut] and s[cut:] == u1[cut:]
                                and u2[cut:] == v[cut:] and s[:cut] != u1[:cut] and s[cut:] != u2[cut:]):
                            continue
                        if any(straddles(z, cut) for z in (s, u1, u2, v)):
                            continue
                        ds = [move(T, a), move(b, V), move(T, b), move(a, V)]
                        if any(d is None for d in ds):
                            continue
                        if all(all((d[p] < cut) == (p < cut) for p in range(n)) for d in ds):
                            found = True
                            break
                    if found:
                        break
                if not found:
                    continue
                c["separated squares"] += 1
                c["separated squares at pairs with k = %d 2-paths" % len(rel["mids"][key])] += 1
                # Cor. 38.11(b): all delta = 2 cosets s -> v preserve the segments  =>  b = 1
                d2 = [x["d"] for x in L.double_cosets(adj, s, v) if x["delta"] == 2]
                pres = all(all((d[p] < cut) == (p < cut) for p in range(n)) for d in d2)
                c["Cor 38.11(b) hypothesis (every delta=2 coset s->v preserves the cut): %s; b = %d" % (
                    "holds" if pres else "fails", len(d2))] += 1
                ok = in_span(rows, {U1: Fraction(1), U2: Fraction(-1)})
                c["p_U1 - p_U2 in R(T,V): %s" % ("yes" if ok else "NO")] += 1
                ctl = in_span(rows, {U1: Fraction(1), U2: Fraction(1)})
                c["control p_U1 + p_U2 in R(T,V): %s" % ("yes (NOT detected)" if ctl else "no (detected)")] += 1
    print("[%7.1fs] RESULT %s" % (time.time() - T0, case))
    for k, v in sorted(c.items()):
        print("   %s: %d" % (k, v))


if __name__ == "__main__":
    main()
