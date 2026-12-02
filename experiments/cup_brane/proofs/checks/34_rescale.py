"""
34 -- uniqueness of the +-1 normalisation from the SHAPES alone (R31 §1.2 computed it in the five all-whole cases with its
own code; not for sl_6 w3, D_5 w5).  The system "every off-diagonal coefficient ratio has absolute value 1" in the
unknowns x_a = log|lambda_a| has one equation per sign bit (34_lib): x(T,U_i) + x(U_i,V) - x(T,U_0) - x(U_0,V) = 0, i.e.
its matrix M (bits x arrows) has entries +1, +1, -1, -1.  M contains in its kernel the vertex rescalings
x(T,U) = m_T - m_U and the common scalar (dimension #types on a connected quiver), so rank_Q M <= #arrows - #types;
equality <=> the normalisation is unique up to vertex rescaling, a common scalar and signs.
Here: rank of M modulo 2 (= dimension of the image of ALL arrow sign changes on the bits), by echelon reduction of python
int bitsets.  rank_2 <= rank_Q <= #arrows - #types, so rank_2 = #arrows - #types PROVES uniqueness.
Products-free (34_data/cartan only).

    python3 34_rescale.py CASE
"""
import os
import sys
import time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import importlib  # noqa: E402
L = importlib.import_module("34_lib")


def main():
    case = sys.argv[1]
    C = L.Case(case, use_rule=False)
    na, n = len(C.arrows), C.n
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for (a, b) in C.arrows:
        parent[find(a)] = find(b)
    ncomp = len(set(find(x) for x in range(n)))
    L.log("%s: %d arrows, %d types, %d connected component(s); %d equations (one per sign bit)" % (
        case, na, n, ncomp, C.nb))
    t0 = time.time()
    # rank mod 2 of M = rank of the arrow -> bits incidence (columns of M as bitsets over the bits)
    cols = [[] for _ in range(na)]
    for j, arr in enumerate(C.bitarrows):
        for a in arr:
            cols[a].append(j)
    piv = {}
    for a in range(na):
        ba = bytearray((C.nb + 8) // 8)
        for j in cols[a]:
            ba[j >> 3] ^= 1 << (j & 7)
        v = int.from_bytes(bytes(ba), "little")
        while v:
            h = v.bit_length() - 1
            if h in piv:
                v ^= piv[h]
            else:
                piv[h] = v
                break
    r2 = len(piv)
    bound = na - n
    L.log("RESULT %s: rank of M mod 2 = %d; bound #arrows - #types = %d; connected: %s -> %s (%.0f s)" % (
        case, r2, bound, ncomp == 1,
        "UNIQUE up to vertex rescaling, a common scalar and signs [rank_2 <= rank_Q <= bound]" if (
            ncomp == 1 and r2 == bound) else "not decided by the mod-2 rank", time.time() - t0))


if __name__ == "__main__":
    main()
