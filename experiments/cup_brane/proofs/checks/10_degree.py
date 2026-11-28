"""
10 -- degree principle for gluing maps: in the space M of graded maps of the right degree, is the
parameter monomial of a coordinate determined by (component, basis braid, dot monomial)?
(If yes, every coefficient of a gluing map is +-(integer) x (the unique monomial of its degree).)

    sage -python 10_degree.py CASE [last_step]
"""
import sys, os, importlib
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("10_lib")

if __name__ == "__main__":
    case = sys.argv[1]
    C = L.Case(case)
    last = int(sys.argv[2]) if len(sys.argv) > 2 else C.nenv - 1
    gl = L.Glued.start(C, 0)
    for k in range(1, last + 1):
        st = L.Step(C, k, gl, verbose=False)
        mons = defaultdict(set)
        for kk in st.keys:
            mons[(kk[0], kk[1], kk[2], kk[3], kk[5])].add(kk[4])
        multi = {a: b for a, b in mons.items() if len(b) > 1}
        hm = defaultdict(set)
        for kk in st.hkeys:
            hm[(kk[0], kk[1], kk[2], kk[3], kk[5])].add(kk[4])
        hmulti = {a: b for a, b in hm.items() if len(b) > 1}
        print("step %d: %d map coordinates, %d (component, braid, dots) with several monomials; homotopies: %d, %d"
              % (k, len(st.keys), len(multi), len(st.hkeys), len(hmulti)), flush=True)
        for a, b in list(multi.items())[:3]:
            print("    ", st.desc(next(kk for kk in st.keys if (kk[0], kk[1], kk[2], kk[3], kk[5]) == a)), [L.mono_str(m) for m in b])
        if k < C.nenv - 1:
            gl = gl.cone(k, st.element(st.ext_rep()))
