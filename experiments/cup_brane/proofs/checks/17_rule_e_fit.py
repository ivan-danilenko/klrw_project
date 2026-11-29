"""
17 -- Task B: coefficients and signs of the canonical edge in the role ansatz (17_rule_e), across many words.

For every term of R: its shape (pattern of 17_rule_e.patterns, raised role t), the ratio of its coefficient to the
predicted monomial of the shape, and its sign; the sign is fitted by eps * prod of at most two role factors
    kappa(I; p, q) = (-1)^{#{i in I : p < i < q}}   (p < q in the role slots, 0, m+1)
Output: one line per (word, shape): the monomial ratio (must be +-1) and the fitted sign rule.

    python3 17_rule_e_fit.py words TYPE RANK LEN N [max=<n>]
    python3 17_rule_e_fit.py word TYPE RANK RED WORD
"""
import os
import sys
import math
import json
import time
import itertools
import importlib
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("17_lib")
RE = importlib.import_module("17_rule_e")
T = importlib.import_module("16_lib")
L6 = importlib.import_module("06_lib")
WS = importlib.import_module("17_words")
log = L.log


def lc(B, j):
    P = B.P(j)
    return P.coefficient({B.X[j]: P.degree(B.X[j])})


def predicted_coeffs(st, rl):
    """shape name -> predicted coefficient (up to sign), as a polynomial in the Bigons ring"""
    B = st.B
    Rg = B.Rg
    c = st.c
    rc = Rg("r_%d" % c)
    m, a, z, z0, y = rl["m"], rl["a"], rl["z"], rl["z0"], rl["y"]
    d = st.S.col(z)
    rd = Rg("r_%d" % d)
    nu = Rg(rl["nu"])
    X = rc * lc(B, a)
    out = {"S0": nu, "S1": X}
    if y is not None:
        tdy = Rg("t_%d_%d" % (d, st.S.col(y)))
        out.update({"S2": X * rd * tdy, "S3": X * rd * tdy})
        out.update({"S4": X * rd * lc(B, z0), "S5": X * rd * lc(B, z0), "S6": X * rd * lc(B, z0)})
    if "a1" in rl:
        a1 = rl["a1"]
        out["S7"] = nu * rc * lc(B, a1)
        c3 = Rg(nu * lc(B, a) / lc(B, a1))
        for nm in ("C+a1", "C+m", "C-a1", "C-m"):
            out[nm] = c3
        if rl.get("z1"):
            c3z = Rg(nu * lc(B, a) / Rg("t_%d_%d" % (c, st.S.col(rl["z1"]))))
            for nm in ("C+z1", "C-z1"):
                out[nm] = c3z
    return out


def shape_name(rl, I, sig, K):
    m, a, z, z0, y = rl["m"], rl["a"], rl["z"], rl["z0"], rl["y"]
    img = frozenset(sig[s - 1] for s in I)
    t = next(iter(K - img))
    mv = {s: sig[s - 1] for s in range(1, len(sig) + 1) if sig[s - 1] != s}
    if not mv:
        return "S0"
    if mv == {a: m, m: a}:
        return "S1"
    if mv == {a: m, m: a, z0: z, z: z0}:
        if t == y:
            return {(False, False): "S4", (True, False): "S5", (True, True): "S6"}.get((z0 in I, z in I), "S?y")
        if t == z0:
            return "S2"
        if t == z:
            return "S3"
    if "a1" in rl:
        a1, z1 = rl["a1"], rl["z1"]
        if mv == {a1: m, m: a1}:
            return "S7"
        if mv == {a1: a, a: m, m: a1}:
            return "C+" + ("z1" if t == z1 else ("a1" if t == a1 else "m"))
        if mv == {a1: m, a: a1, m: a}:
            return "C-" + ("z1" if t == z1 else ("a1" if t == a1 else "m"))
    return "other"


def fit_sign(entries, pts):
    ivs = [(p, q) for p in pts for q in pts if q > p + 1]
    val = lambda I, iv: (-1) ** sum(1 for i in I if iv[0] < i < iv[1])
    for n in range(0, 3):
        for comb in itertools.combinations(ivs, n):
            for eps in (1, -1):
                if all(eps * math.prod(val(I, iv) for iv in comb) == s for I, s in entries):
                    return eps, comb
    return None


def analyse(ct, red, word, label=""):
    ok, ker, rl, path = RE.run(ct, red, word, store=True)
    if not ok:
        log("%s %s: role ansatz NOT solvable" % (label, L.wstr(word)))
        return None
    raw = json.load(open(path))
    st = L.Stack(ct, red, word)
    S, B = st.S, st.B
    R = T.map_from_json(st.O, raw["R"])
    names = {v: k for k, v in rl.items() if isinstance(v, int) and k != "m"}
    pts = sorted(set([0, st.m + 1] + [v for k, v in rl.items() if isinstance(v, int) and v]))
    by = defaultdict(list)
    for I, row in R.items():
        for K, el in row.items():
            for sigma, wd, coeff in L6.terms_of(S, I, K, el):
                by[shape_name(rl, I, sigma, K)].append((I, coeff))
    pred = predicted_coeffs(st, rl)
    res = {}
    for sh in sorted(by):
        lst = by[sh]
        base = lst[0][1]
        ent, const = [], True
        for I, cf in lst:
            if cf == base:
                ent.append((I, 1))
            elif cf == -base:
                ent.append((I, -1))
            else:
                const = False
        p = pred.get(sh)
        ratio = None
        if p is not None:
            pD = B.to_dot(B.Rg(p), S, S.labels(lst[0][0])) if B.Rg(p) == p else None
            try:
                ratio = S.D(base) / S.D(str(p))
            except Exception:
                ratio = None
        f = fit_sign(ent, pts) if const else None
        rule = None
        if f:
            eps, comb = f
            rule = "%+d%s" % (eps * (int(ratio) if ratio in (1, -1) else 1), "".join(
                " k(%s,%s)" % (names.get(p_, p_), names.get(q_, q_)) for p_, q_ in comb))
        res[sh] = (len(lst), str(base.factor()) if hasattr(base, "factor") else str(base), ratio, rule)
    log("%s %s red %d N=%d roles %s kernel %d:" % (label, L.wstr(word), red, st.N, rl, ker))
    for sh, (n, b, ratio, rule) in res.items():
        log("     %-6s [%3d] coeff %-55s ratio to predicted %-4s sign rule (coeff/predicted) %s" % (sh, n, b, ratio, rule))
    return res


if __name__ == "__main__":
    if sys.argv[1] == "word":
        analyse([sys.argv[2], int(sys.argv[3])], int(sys.argv[4]), [int(c) for c in sys.argv[5]])
    else:
        ct = [sys.argv[2], int(sys.argv[3])]
        kw = dict(a.split("=", 1) for a in sys.argv[6:] if "=" in a)
        words = WS.scan(tuple(ct), int(sys.argv[4]), int(sys.argv[5]), allpair=True)
        for i, (red, w, same, ar) in enumerate(words[:int(kw.get("max", len(words)))]):
            analyse(ct, red, [int(c) for c in w], "[%d/%d]" % (i + 1, len(words)))
