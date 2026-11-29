"""
Local test of the division at the last step (06 Prop. 5.2) on a piece of a big stack:

    zeta_m F(I -> K) = Phi_m(I)[K = I - m] + sum_{J in C_R} d_w(I -> J) h(J -> K) - sum_{J in C_L} h(I -> J) d_w(J -> K),

d_w = tree formula (the prefix is cycle-free), h = formula H (default) or H+ ('plus').  Only the
components needed for the sources I with m in I of the piece are built.  The quotient is compared
with the stored N_T of 08 on the piece (08_data/*_piece_*_mon.json), component by component.

    sage -python 11_local.py PIECEFILE [plus] [print] [max=N]
"""
import sys, os, json, time, importlib
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L6 = importlib.import_module("06_lib")
D11 = importlib.import_module("11_divide")


def poly_of_diag(S, el):
    """element = p * (identity braid) -> p."""
    terms = list(el)
    assert len(terms) == 1
    braid, coeff = terms[0]
    assert len(braid.word()) == 0
    return coeff


def divide_el(S, el, z):
    """el = z * q in the klrw basis (dots at the left)?  returns q or None."""
    out = S.KLRW.zero()
    for braid, coeff in el:
        q, r = coeff.quo_rem(z)
        if r != 0:
            return None
        out += S.KLRW.term(braid, q)
    return out


def extended_prefix(S, path):
    """the differential d' of the prefix w' (08 json format, prefix word) extended to the cube of w:
    -iota_R(d') on C_R (strand m added at the far right), iota_L(d') on C_L (at the far left)."""
    data = json.load(open(path))
    m = S.m
    assert tuple(data["word"]) == S.word[:-1], (data["word"], S.word)
    cm = S.word[-1]
    out = defaultdict(lambda: defaultdict(lambda: S.KLRW.zero()))
    for src, tgt, sg, mono, c in data["terms"]:
        I, J = frozenset(src), frozenset(tgt)
        sig = tuple(sg) + (m,)
        for side in ("R", "L"):
            if side == "R":
                I2, J2, sgn, mono2 = I | {m}, J | {m}, -1, dict(mono)
            else:
                I2, J2, sgn, mono2 = I, J, 1, {}
                for nm, p in mono.items():
                    if nm.startswith("x_%d_" % cm):
                        k = int(nm.split("_")[2])
                        mono2["x_%d_%d" % (cm, k + 1)] = p
                    else:
                        mono2[nm] = p
            e = S.D(int(c) * sgn)
            for nm, p in mono2.items():
                e *= S.D(nm) ** p
            out[I2][J2] += e * S.term_element(I2, J2, sig)
    return {I: {J: el for J, el in row.items() if not el.is_zero()} for I, row in out.items()}


def main(path, plus=False, show=False, maxn=None, prefix=None):
    t0 = time.time()
    data = json.load(open(path))
    ct = data["cartan_type"]; red = data["red"]; word = tuple(data["word"])
    S = L6.Setup(ct, red, word)
    m = S.m
    L6.SHARED = plus
    piece = defaultdict(lambda: defaultdict(lambda: S.KLRW.zero()))
    for src, tgt, sg, mono, c in data["terms"]:
        I, J = frozenset(src), frozenset(tgt)
        e = S.D(int(c))
        for nm, p in mono.items():
            e *= S.D(nm) ** p
        piece[I][J] += e * S.term_element(I, J, tuple(sg))
    sources = sorted([I for I in piece if m in I], key=lambda I: (-len(I), sorted(I)))
    if maxn:
        sources = sources[:maxn]
    print("{} red {} word {} ({} slots): piece {} sources, {} with m in I; formula {}  [{:.0f}s]".format(
        "".join(map(str, ct)), red, "".join(map(str, word)), m, len(piece), len(sources), "H+" if plus else "H", time.time() - t0), flush=True)
    hcache, dcache = {}, {}

    def h(I):
        if I not in hcache:
            hcache[I] = L6.step_formula_row(S, I, m)
        return hcache[I]

    if prefix is not None:
        dpre = extended_prefix(S, prefix)
        print("prefix differential from", os.path.basename(prefix), flush=True)

    def d(I):
        if I not in dcache:
            dcache[I] = S.d(I) if prefix is None else dpre.get(I, {})
        return dcache[I]

    n_ok = n_bad = n_nondiv = 0
    for I in sources:
        z = poly_of_diag(S, h(I)[I])
        R = defaultdict(lambda: S.KLRW.zero())
        R[I - {m}] += S.Phi(I, m)
        for J, a in d(I).items():
            if m in J:
                for K, g in h(J).items():
                    if m not in K:
                        R[K] += a * g
        for J, g in h(I).items():
            if J == I:
                continue
            for K, b in d(J).items():
                R[K] -= g * b
        targets = set(K for K in R if not R[K].is_zero()) | set(K for K in piece[I] if m not in K)
        for K in sorted(targets, key=sorted):
            F = divide_el(S, R[K], z)
            if F is None:
                n_nondiv += 1
                print("   NOT DIVISIBLE  {} -> {}".format(L6.fmt_set(I), L6.fmt_set(K)), flush=True)
                continue
            ref = piece[I].get(K, S.KLRW.zero())
            if (F - ref).is_zero():
                n_ok += 1
            else:
                n_bad += 1
                print("   differs from N_T  {} -> {}".format(L6.fmt_set(I), L6.fmt_set(K)), flush=True)
                if show:
                    for sigma, w, coeff in L6.terms_of(S, I, K, F - ref):
                        print("        quotient - N_T: sigma {:<30} len {:2d}  {}".format(L6.cycles_str(sigma), len(w), coeff.factor()))
        print("   source {} done: ok {}, differ {}, not divisible {}  [{:.0f}s]".format(L6.fmt_set(I), n_ok, n_bad, n_nondiv, time.time() - t0), flush=True)
    print("RESULT {}: components equal to N_T {}, different {}, not divisible {}  [{:.0f}s]".format(
        os.path.basename(path), n_ok, n_bad, n_nondiv, time.time() - t0), flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    plus = "plus" in args
    show = "print" in args
    maxn = [int(a[4:]) for a in args if a.startswith("max=")]
    pre = [a[7:] for a in args if a.startswith("prefix=")]
    args = [a for a in args if a not in ("plus", "print") and not a.startswith("max=") and not a.startswith("prefix=")]
    main(args[0], plus, show, maxn[0] if maxn else None, pre[0] if pre else None)
