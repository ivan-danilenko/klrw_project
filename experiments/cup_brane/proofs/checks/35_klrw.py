"""
35 -- element-level check of Theorem 35.2 with klrw products (ground truth; no polynomial representation), over
Q[params^{+-1}] through R26b's Laurent wrapper R26b_d2.Lau over alg.py (read-only):
for a sample of complement types U whose source state x has only WHOLE other summands V:
    a_V = g_x psi_d psi_{w^t} g_t,  b_V = g_t psi_{d^-1} psi_{w^x} g_x      (one generator at a time; bubble-sort words)
    b_V a_V = lambda_V g_t  (checked as elements; lambda_V read off, a signed Laurent monomial?)
    g_U := g_x - sum_V lambda_V^{-1} a_V b_V   ==  stored g_U (g_json)   exactly?
g_x, g_t: products of the divided-power idempotents of the runs (26_koszul.nh_idempotent's normalisation), built here
from the letters.  Control: one lambda_V replaced by -lambda_V -> must differ from the stored g_U.

    sage -python 35_klrw.py CASE K [--seed S]
"""
import os
import sys
import time
import json
import random
import importlib
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
X = importlib.import_module("35_lib")
RL = X.RL
from R26b_d2 import Lau  # noqa: E402
T0 = time.time()


def log(*a):
    import resource
    print("[%7.1fs]" % (time.time() - T0), *a, "{%.2f GB}" % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30),
          flush=True)


def main():
    a = sys.argv[1:]
    case, K = a[0], int(a[1])
    seed = int(a[a.index("--seed") + 1]) if "--seed" in a else 3535
    F = X.Fam(case)
    dec = json.load(open(os.path.join(HERE, "35_data", "decomp_%s.json" % case)))
    rows = {r["U"]: r for r in dec["rows"]}
    adj = RL.edges(RL.CT[case])
    cand = [U for U in range(F.nW, F.nT) if all(e["whole"] for e in rows[U]["source_summands"])]
    sample = sorted(random.Random(seed).sample(cand, min(K, len(cand))))
    log("%s: %d complements with only whole summands; sample %s" % (case, len(cand), sample))
    E = Lau(list(RL.CT[case]), RL.state_text(F.state[0]))
    PN = E.PN

    def elem(terms):
        return E.parse(terms)

    def dotname(s, p):
        c = s[p]
        k = sum(1 for q in range(p + 1) if s[q] == c)
        return "x_%d_%d" % (c, k)

    def gdiv(s):
        x = elem([{"right_state": RL.state_text(s), "word": [], "dots": {}, "coeff": "1", "laurent": {}}])
        for (c, p0, ln) in RL.runs(s):
            if ln == 1:
                continue
            if ln == 2:
                dots, word = {dotname(s, p0): 1}, [p0 + 1]
            else:
                dots, word = {dotname(s, p0): 2, dotname(s, p0 + 1): 1}, [p0 + 1, p0 + 2, p0 + 1]
            f = elem([{"right_state": RL.state_text(s), "word": word, "dots": dots, "coeff": "1",
                       "laurent": {"r_%d" % c: -(ln * (ln - 1) // 2)}}])
            x = E.mul(x, f)
        return x

    def letters(s, word, x):
        for i in word:
            t = RL.apply_word_state(s, [i])
            x = E.mul(x, elem([{"right_state": RL.state_text(t), "word": [i], "dots": {}, "coeff": "1", "laurent": {}}]))
            s = t
        return x, s

    def pushpull(s, t, d):
        x, s1 = letters(s, RL.bubble(d), gdiv(s))
        assert s1 == t
        x, s2 = letters(t, RL.bubble(RL.block_reversal(t, d, s)), x)
        assert s2 == t
        return E.mul(x, gdiv(t))

    def scale(x, lam_pe, lam_c, inv=True):
        out = {}
        for k, P in x.items():
            out[k] = {tuple(p - l for p, l in zip(pe, lam_pe)) if inv else tuple(p + l for p, l in zip(pe, lam_pe)):
                      (c / lam_c if inv else c * lam_c) for pe, c in P.items()}
        return out

    def add(x, y, sgn=1):
        out = {k: dict(v) for k, v in x.items()}
        for k, P in y.items():
            Q = out.setdefault(k, {})
            for pe, c in P.items():
                Q[pe] = Q.get(pe, 0) + sgn * c
        return E.clean(out)

    stat = Counter()
    lams = Counter()
    for U in sample:
        x = F.state[U]
        gx = gdiv(x)
        eps_parts = []
        for e in rows[U]["source_summands"]:
            V = e["V"]
            t = F.state[V]
            c0 = [c for c in X.cosets_upto(adj, x, t, 0) if c["delta"] == 0]
            assert len(c0) == 1
            d = c0[0]["d"]
            av = pushpull(x, t, d)
            bv = pushpull(t, x, X.inverse(d))
            ba = E.mul(bv, av)
            gt = gdiv(t)
            # ba = lambda g_t ?  lambda = (pe, c) monomial
            ref = next(k for k, P in gt.items() if len(P) == 1)
            (p0, c0_), = gt[ref].items()
            if ref not in ba or len(ba[ref]) != 1:
                stat["b a not a monomial multiple of g_t"] += 1
                continue
            (p1, c1), = ba[ref].items()
            lam_pe = tuple(i - j for i, j in zip(p1, p0))
            lam_c = c1 / c0_
            ok = (ba == scale(gt, lam_pe, lam_c, inv=False))
            stat["b a == lambda g_t (lambda a signed Laurent monomial): %s" % ok] += 1
            lams["%s * %s" % (lam_c, "*".join("%s^%d" % (nm, k) for nm, k in zip(PN, lam_pe) if k) or "1")] += 1
            eps_parts.append(scale(E.mul(av, bv), lam_pe, lam_c))
            E.pc.clear()
        gU = gx
        for ep in eps_parts:
            gU = add(gU, ep, -1)
        stored = E.parse(F.P0["g_json"][U])
        eq = (gU == stored)
        stat["g_U (formula, klrw elements) == stored g_U: %s" % eq] += 1
        if eps_parts:
            bad = add(gU, eps_parts[0], -2)          # first eps with the wrong sign
            stat["control (one eps with the wrong sign) detected: %s" % (bad != stored)] += 1
        log("U=%d x=%s: %d summands, == stored: %s" % (U, X.fmt(x), len(eps_parts), eq))
        E.pc.clear()
        E.clear_klrw()
    for k, v in sorted(stat.items()):
        log("  %5d  %s" % (v, k))
    log("lambda values (with parameters):")
    for k, v in sorted(lams.items(), key=lambda kv: -kv[1]):
        log("  %5d  %s" % (v, k))


if __name__ == "__main__":
    main()
