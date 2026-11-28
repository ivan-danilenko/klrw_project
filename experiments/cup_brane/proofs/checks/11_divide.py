"""
d := G^{-1} d_Phi G by iterated exact division (06_divide_all.divide_step), G = Gamma^(1)...Gamma^(m)
with the one-step formula H (default) or H+ ('plus'), and comparison of the result with
(a) the tree formula, (b) 08's normal form N_T (08_data/<T><n>_W<red>_<word>[_mon]_dotted_R3.json),
(c) 06's stored solver differential if present.

    sage -python 11_divide.py TYPE RANK RED WORD [RED WORD ...] [plus] [print] [save]

'save' writes the quotient differential to 11_data/d_<T><n>_W<red>_<word>_<H|Hplus>.json (08 format:
terms [src, tgt, sigma, {name: power}, coeff], klrw basis braid of sigma, dots at the left end).
"""
import sys, os, json, time, importlib
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L6 = importlib.import_module("06_lib")
DA = importlib.import_module("06_divide_all")
from cyclefree import find_cycle   # noqa: E402
DATA8 = os.path.join(HERE, "08_data")
DATA11 = os.path.join(HERE, "11_data")


def load08(S, path):
    data = json.load(open(path))
    d = defaultdict(lambda: defaultdict(lambda: S.KLRW.zero()))
    for src, tgt, sg, mono, c in data["terms"]:
        I, J = frozenset(src), frozenset(tgt)
        e = S.D(int(c)) if float(c).is_integer() else S.D(c)
        for nm, p in mono.items():
            e *= S.D(nm) ** p
        d[I][J] += e * S.term_element(I, J, tuple(sg))
    return {I: dict(r) for I, r in d.items()}


def diff_components(S, A, B):
    out = []
    for I in L6.subsets(S.m):
        a, b = A.get(I, {}), B.get(I, {})
        for K in set(a) | set(b):
            if not (a.get(K, S.KLRW.zero()) - b.get(K, S.KLRW.zero())).is_zero():
                out.append((I, K))
    return out


def to_terms(S, d):
    """klrw map -> list [src, tgt, sigma, {name: power}, coeff] (one per basis element)."""
    names = list(S.D.variable_names())
    out = []
    for I in sorted(d, key=lambda I: (len(I), sorted(I))):
        for K in sorted(d[I], key=sorted):
            for sigma, word, coeff in L6.terms_of(S, I, K, d[I][K]):
                for e, c in coeff.dict().items():
                    out.append([sorted(I), sorted(K), list(sigma), {names[i]: int(p) for i, p in enumerate(e) if p}, int(c)])
    return out


def divide(S, formula="H"):
    old = L6.SHARED
    L6.SHARED = formula == "H+"
    try:
        d = S.dPhi
        bad = []
        for k in range(1, S.m + 1):
            d, failures = DA.divide_step(S, d, k)
            if failures:
                bad.append((k, failures))
    finally:
        L6.SHARED = old
    return S.full(d), bad


def run(ct, red, word, formula="H", show=False, save=False):
    t0 = time.time()
    S = L6.Setup(ct, red, word)
    cyc = find_cycle(S.stack, max_pairs=4) is not None
    dd, bad = divide(S, formula)
    sq = S.compose(dd, dd)
    d2 = all(not r for r in sq.values())
    tree = S.full(S.d)
    dt = diff_components(S, dd, tree)
    res = {"cyclic": cyc, "nondivisible": [(k, len(f)) for k, f in bad], "d2": d2, "diff_tree": len(dt)}
    w = "".join(map(str, word))
    for tag in ("_mon_dotted_R3", "_dotted_R3"):
        path = os.path.join(DATA8, "%s%d_W%d_%s%s.json" % (ct[0], ct[1], red, w, tag))
        if os.path.exists(path):
            NT = load08(S, path)
            res["diff_NT" + tag] = len(diff_components(S, dd, NT))
    print("{}{} red {} word {} [{}]: cyclic {}; non-divisible (step, #components): {}; d^2=0: {}; "
          "components != tree: {}; {}  [{:.0f}s]".format(
              ct[0], ct[1], red, w, formula, cyc, res["nondivisible"] or "none", d2, len(dt),
              ", ".join("components != N_T%s: %d" % (k[7:], v) for k, v in res.items() if k.startswith("diff_NT")),
              time.time() - t0), flush=True)
    if show:
        for I, K in dt:
            print("  d[{} -> {}] - tree:".format(L6.fmt_set(I), L6.fmt_set(K)))
            for sigma, wd, coeff in L6.terms_of(S, I, K, dd[I].get(K, S.KLRW.zero()) - tree[I].get(K, S.KLRW.zero())):
                print("      sigma {:<22} len {:2d}  {}".format(L6.cycles_str(sigma), len(wd), coeff.factor()))
    if save and not bad:
        path = os.path.join(DATA11, "d_%s%d_W%d_%s_%s.json" % (ct[0], ct[1], red, w, formula.replace("+", "plus")))
        json.dump(dict(cartan_type=ct, red=red, word=list(word), formula=formula,
                       basis="klrw basis braid of sigma (fast.braid_for), dots at the left end; terms [src, tgt, sigma, {name: power}, coeff]",
                       **res, terms=to_terms(S, dd)), open(path, "w"), indent=0)
    return res


if __name__ == "__main__":
    args = sys.argv[1:]
    formula = "H+" if "plus" in args else "H"
    show = "print" in args
    save = "save" in args
    args = [a for a in args if a not in ("plus", "print", "save")]
    ct = [args[0], int(args[1])]
    for r, w in zip(args[2::2], args[3::2]):
        run(ct, int(r), tuple(int(c) for c in w), formula, show, save)
