"""
Factor structure of the bracket coefficients of G = Gamma^(1)...Gamma^(m) (formula H or H+).

    sage -python 11_scan.py TYPE RANK RED WORD [RED WORD ...] [plus] [save] [nocheck]

For every word: chain-map check d_Phi G = G d_T (unless nocheck), number of bracket terms, number of
non-polynomial coefficients, and whether every coefficient is (unit) * r,t-monomial * product of
linear factors (x_a - x_b) (equal colours) and bigon polynomials Q (adjacent colours), with
integer exponents (negative allowed).  'save' writes 11_data/G_<type><rank>_W<red>_<word>.jsonl.
"""
import sys, os, importlib, time
from collections import Counter
L11 = importlib.import_module("11_lib")


def classify_factor(C, fac):
    """'lin(a,b)' for x_a - x_b (same colour), 'Q(a,b)' for t x_a + t' x_b, 'par' for a parameter, else 'other'."""
    Lb = C.Lb
    vs = [v for v in fac.variables()]
    xs = [v for v in vs if str(v).startswith("x")]
    ps = [v for v in vs if not str(v).startswith("x")]
    if not xs:
        return "par"
    if fac.degree() == 1 and len(xs) == 2 and not ps:
        a, b = sorted(int(str(v)[1:]) for v in xs)
        if C.col(a) == C.col(b) and fac.monomial_coefficient(Lb.x(a)) == -fac.monomial_coefficient(Lb.x(b)):
            return "lin"
    if fac.total_degree() == 2 and len(xs) == 2 and len(ps) == 2:
        a, b = sorted(int(str(v)[1:]) for v in xs)
        if C.Lb.adj(C.col(a), C.col(b)):
            return "Q"
    if len(xs) == 1 and fac.total_degree() == 2 and len(ps) == 1 and str(ps[0]).startswith("u"):
        return "u"
    return "other"


def scan(ct, red, word, plus=False, save=False, check=True):
    t0 = time.time()
    C = L11.Ctx(ct, red, word)
    G = C.G_composite(plus=plus)
    ok = None
    if check:
        ok = not C.is_chain_map(G)
    BF = C.bracket_form(G)
    n = nonpoly = other = 0
    kinds = Counter()
    for I, lst in BF.items():
        for J, tau, f in lst:
            n += 1
            if not L11.is_poly(f):
                nonpoly += 1
            fl = f.numerator().factor()
            bad = False
            for fac, e in list(fl) + list(f.denominator().factor()):
                k = classify_factor(C, fac)
                kinds[k] += 1
                bad |= k == "other"
            other += bad
            if bad and other <= 6:
                print("   non-product:", L11.fmt(I), "->", L11.fmt(J), L11.cyc(tau), L11.poly_str(f))
    print("{}{} red {} word {}: chain map {}, terms {}, non-polynomial {}, not of product form {}, factor kinds {}  [{:.0f}s]".format(
        ct[0], ct[1], red, "".join(map(str, word)), ok, n, nonpoly, other, dict(kinds), time.time() - t0), flush=True)
    if save:
        path = os.path.join(L11.DATA, "G_%s%d_W%d_%s%s.jsonl" % (ct[0], ct[1], red, "".join(map(str, word)), "_plus" if plus else ""))
        L11.save_bracket_form(path, C, BF, extra={"source": "composite H" + ("+" if plus else ""), "chain_map": ok})
    return C, G, BF


if __name__ == "__main__":
    args = sys.argv[1:]
    plus = "plus" in args; save = "save" in args; check = "nocheck" not in args
    args = [a for a in args if a not in ("plus", "save", "nocheck")]
    ct = [args[0], int(args[1])]
    rest = args[2:]
    for red, w in zip(rest[0::2], rest[1::2]):
        scan(ct, int(red), tuple(int(c) for c in w), plus=plus, save=save, check=check)
