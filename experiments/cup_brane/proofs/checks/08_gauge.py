"""
08 -- gauge equivalence of two stored differentials (proofs/08_cyclic_normal_form.md, §4).

    sage -python 08_gauge.py 08_data/A.json 08_data/B.json [--dotfree-h] [--save NAME]

Finds all h (homological degree 0, homogeneous, every coefficient divisible by some r_c; dots allowed
unless --dotfree-h) with
        (1 + h) d_A = d_B (1 + h)        <=>       h d_A - d_B h = d_B - d_A,
a LINEAR system in h (exact, over QQ).  g = 1 + h is then invertible (h is nilpotent: r-degrees are
bounded in every component), so d_B = g d_A g^{-1}.  Prints the solution space and a particular h.
Both files: terms [src, tgt, sigma, {name: power}, coeff] in the klrw basis.
"""
import os
import sys
import json
import time
import importlib
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
A8 = importlib.import_module("08_alg")
C8 = importlib.import_module("08_comb")
D8 = importlib.import_module("08_dotted")
from sage.all import QQ  # noqa: E402


def load_map(C, path):
    data = json.load(open(path))
    d = defaultdict(lambda: defaultdict(lambda: C.K.zero()))
    for src, tgt, sg, mono, c in data["terms"]:
        I, J = frozenset(src), frozenset(tgt)
        e = C.D(QQ(c))
        for nm, p in mono.items():
            e *= C.D(nm) ** p
        d[I][J] += e * C.basis(I, J, tuple(sg))
    return {I: dict(r) for I, r in d.items()}, data


def _col(G, i):
    C, dA, dB, els = G["C"], G["dA"], G["dB"], G["els"]
    I, J, el = els[i]
    out = {}
    for K, y in dA.get(J, {}).items():
        A8.vec_elem(C, I, K, el * y, out)
    for Ip, row in dB.items():
        x = row.get(I)
        if x is not None:
            A8.vec_elem(C, Ip, J, x * el, out, mult=-1)
    return {k: v for k, v in out.items() if v}


def main(pa, pb, dotfree_h=False, procs=12):
    t0 = time.time()
    data = json.load(open(pa))
    C = A8.Ctx(data["cartan_type"], data["red"], data["word"])
    dA, _ = load_map(C, pa)
    dB, _ = load_map(C, pb)
    W = C.W
    cands = []
    for (I, J, s, mono, a) in W.candidates(0, rmin=1, dots=True):
        if dotfree_h and a:
            continue
        for dm in D8.dot_monomials(C, I, a):
            cands.append((I, J, s, mono, dm))
    els = [(c[0], c[1], D8.element(C, c)) for c in cands]
    print("%s red %d %s: gauge candidates (hom. degree 0, r >= 1%s): %d, by r-degree %s [%.0fs]" % (
        W.ct, W.red, "".join(map(str, W.col)), "" if not dotfree_h else ", dot-free", len(cands),
        dict(sorted(Counter(C8.rdeg(c[3]) for c in cands).items())), time.time() - t0), flush=True)
    A8._G.clear()
    A8._G.update(C=C, dA=dA, dB=dB, els=els)
    cols = A8.par_map(_col, range(len(els)), procs=procs)
    rhs = A8.vec_map(C, A8.add_maps(C, dB, dA, coeffs=[1, -1]))
    res = A8.solve_affine(cols, rhs)
    if res is None:
        print("  NOT gauge-equivalent by any g = 1 + h of this form [%.0fs]" % (time.time() - t0))
        return None
    y0, kb = res
    h = [(cands[i], v) for i, v in enumerate(y0) if v]
    print("  gauge-equivalent: particular h has %d terms; solution space dimension %d [%.0fs]" % (len(h), len(kb), time.time() - t0))
    for cnd, v in h:
        I, J, s, mono, dm = cnd
        LR = [x for x in W.slots if x not in I and s[x - 1] in J]
        print("    h: %+s %-26s dots %-8s {%s} -> {%s}  sigma %-22s %s%s" % (
            v, C8.mono_str(mono), C8.mono_str(dm) if dm else "-", ",".join(map(str, sorted(I))), ",".join(map(str, sorted(J))),
            W.cycle_str(s), W.describe(I, J, s), "  NON-MONOTONE" if LR else ""))
    # independent re-check: (1+h) d_A (1+h)^{-1} == d_B exactly
    hm = defaultdict(lambda: defaultdict(lambda: C.K.zero()))
    for (I, J, s, mono, dm), v in h:
        hm[I][J] += C.D(v) * D8.element(C, (I, J, s, mono, dm))
    hm = {I: dict(r) for I, r in hm.items()}
    lhs = A8.add_maps(C, A8.compose(C, hm, dA), dA)
    rhs2 = A8.add_maps(C, A8.compose(C, dB, hm), dB)
    diff = A8.add_maps(C, lhs, rhs2, coeffs=[1, -1])
    print("  re-check (1+h) d_A = d_B (1+h) exactly: %s" % A8.is_zero_map(diff))
    return h, kb


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], dotfree_h="--dotfree-h" in sys.argv)
