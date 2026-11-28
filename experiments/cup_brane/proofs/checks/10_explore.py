"""
10 -- exploration of one step: homotopy images, rigid terms, candidate normal forms.

    sage -python 10_explore.py CASE STEP [l1|klrw]

Earlier steps: the klrw representative (default) or the l1-minimal one; the codomain is the full C_{<k}.
"""
import sys
import os
import importlib
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("10_lib")
from sage.all import QQ, vector, matrix  # noqa: E402


def rdeg(key):
    return sum(e for n, e in key[4] if n.startswith("r_"))


def main(case, k, earlier="klrw"):
    C = L.Case(case)
    gl = L.Glued.start(C, 0)
    for j in range(1, k):
        st = L.Step(C, j, gl, verbose=False)
        v = st.ext_rep()
        if earlier == "l1" and st.dimB:
            v = L.l1_min(st, v)
        gl = gl.cone(j, st.element(v))
    st = L.Step(C, k, gl)
    v = st.ext_rep()
    B = st.Bmod.basis()
    touched = set(i for b in B for i in b.dict())
    rigid = [i for i, c in v.dict().items() if c and i not in touched]
    print("rigid coordinates (same coefficient in every representative of the class):", len(rigid))
    print(st.table(vector(QQ, {i: v[i] for i in rigid}, sparse=True) if rigid else vector(QQ, len(st.keys)),
                   title="rigid part"))
    print("\ncoordinates touched by homotopies:", len(touched))
    for j, hk in enumerate(st.hkeys):
        im = st.homotopy_image(j)
        ch, s = C.describe(k, hk[2], hk[0], hk[1], hk[3])[:2]
        print("\nhomotopy h%d: ->S%d [%s] %s dots %s | %s   (d h + h d: %d terms)" % (
            j, hk[0], ch, L.mono_str(hk[4]), L.mono_str(hk[5]), s, len(im)))
        print(st.table(st.vec_of(im)))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else "klrw")
