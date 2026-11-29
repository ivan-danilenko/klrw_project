"""
17 -- Task A: the ideal of normalisations of the rightward edge (complete homogeneous ansatz).

For a stack word w (last slot m), the set
    Nrm(w) = { monomials nu in r, t, u : there is an anti-chain R : C_L -> C_R of degree o_R + deg(nu)
               with coefficient 1 on nu * (bare move empty -> {m}) }
is a monomial ideal (multiply R by a parameter).  We test every monomial of total degree <= maxdeg in the parameters
(those dividing `bound` if given), skipping multiples of monomials already found, and print the minimal generators
and dim Z/B at each tested degree.

    python3 17_edge_scan.py TYPE RANK RED WORD [maxdeg=3] [params=r_1,t_1_2,...] [bound=<monomial>]
"""
import os
import sys
import time
import itertools
import importlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("17_lib")
log = L.log


def monomials(names, maxdeg, bound=None, D=None):
    out = []
    for d in range(0, maxdeg + 1):
        for comb in itertools.combinations_with_replacement(names, d):
            mono = "*".join(comb) if comb else "1"
            if bound is not None and D is not None:
                if not (D(bound) % D(mono)).is_zero() and D(mono) != 1:
                    # divisibility test in the polynomial ring
                    q, r = D(bound).quo_rem(D(mono))
                    if not r.is_zero():
                        continue
            out.append(mono)
    # dedupe (combinations_with_replacement already unique)
    return out


def main(ct, red, word, maxdeg=3, params=None, bound=None, dims=True):
    t0 = time.time()
    st = L.Stack(ct, red, word)
    D = st.S.D
    names = [n for n in D.variable_names() if not n.startswith("x_")] if params is None else params
    log("scan %s red %d: N = %d, Same = %s, params %s, maxdeg %d, bound %s [%.1fs]" % (
        L.wstr(word), red, st.N, st.same, names, maxdeg, bound, time.time() - t0))
    found = []
    tested = []
    for mono in monomials(names, maxdeg, bound, D):
        md = D(mono)
        if any(md.quo_rem(D(f))[1].is_zero() for f in found):
            continue
        res = st.edge_test(mono, dims=dims, want_solution=False, verbose=True)
        tested.append(res)
        if res.get("exists"):
            found.append(mono)
    log("MINIMAL NORMALISATIONS %s red %d (degree <= %d%s): %s [%.1fs]" % (
        L.wstr(word), red, maxdeg, ", dividing %s" % bound if bound else "", found, time.time() - t0))
    return found, tested


if __name__ == "__main__":
    ct = [sys.argv[1], int(sys.argv[2])]
    red = int(sys.argv[3])
    word = [int(ch) for ch in sys.argv[4]]
    kw = dict(a.split("=", 1) for a in sys.argv[5:] if "=" in a)
    main(ct, red, word, maxdeg=int(kw.get("maxdeg", 3)), params=kw["params"].split(",") if "params" in kw else None,
         bound=kw.get("bound"), dims="--nodims" not in sys.argv)
