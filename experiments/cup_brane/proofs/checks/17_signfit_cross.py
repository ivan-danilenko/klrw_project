"""
17 -- Task B: one sign rule per shape for ALL words at once.  Input: the canonical role-ansatz edges stored by
17_rule_e (17_data/rolee_*.json, unique in the ansatz: kernel 0).  For each shape (17_rule_e_fit.shape_name) the sign
of coefficient / predicted coefficient is fitted by eps * prod of at most `nf` factors from
    kappa(I; p, q)            (-1)^{#{i in I : p < i < q}}      p, q role names (or 0, end), ordered numerically per word
    kappa_C(I; p, q)          the same counting only slots of a colour class C in {= c(y), ~ d, ~ c, = d, = c}
Prints every rule that fits all words (shortest first).

    python3 17_signfit_cross.py GLOB [nf=2]
"""
import os
import sys
import glob
import math
import json
import itertools
import importlib
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("17_lib")
T = importlib.import_module("16_lib")
L6 = importlib.import_module("06_lib")
REF = importlib.import_module("17_rule_e_fit")
log = L.log


def main(pattern, nf=2):
    data = defaultdict(list)          # shape -> list of (word-info, I, sign)
    for path in sorted(glob.glob(pattern)):
        raw = json.load(open(path))
        st = L.Stack(raw["ct"], raw["red"], [int(c) for c in raw["word"]])
        rl = raw["roles"]
        rl = {k: v for k, v in rl.items()}
        S, B = st.S, st.B
        R = T.map_from_json(st.O, raw["R"])
        pred = REF.predicted_coeffs(st, rl)
        info = dict(word=raw["word"], rl=rl, S=S, m=st.m, c=st.c)
        for I, row in R.items():
            for K, el in row.items():
                for sigma, wd, coeff in L6.terms_of(S, I, K, el):
                    sh = REF.shape_name(rl, I, sigma, K)
                    p = pred.get(sh)
                    if p is None:
                        continue
                    q = S.D(coeff) / S.D(str(p))
                    if q not in (1, -1):
                        data[sh].append((info, I, None))
                        continue
                    data[sh].append((info, I, int(q)))
    names = ["0", "z0", "y", "a", "z", "m", "a1", "z1", "end"]

    def pos(info, nm):
        if nm == "0":
            return 0
        if nm == "end":
            return info["m"] + 1
        return info["rl"].get(nm)

    def colclass(info, C, s):
        S = info["S"]
        d = S.col(info["rl"]["z"])
        cy = S.col(info["rl"]["y"]) if info["rl"].get("y") else None
        cs = S.col(s)
        if C == "all":
            return True
        if C == "=cy":
            return cs == cy
        if C == "~d":
            return L6.adjacent(S, cs, d)
        if C == "~c":
            return L6.adjacent(S, cs, info["c"])
        if C == "=d":
            return cs == d
        if C == "=c":
            return cs == info["c"]
        if C == "~cy":
            return cy is not None and L6.adjacent(S, cs, cy)
    classes = ["all", "=cy", "~d", "~c", "=d", "=c", "~cy"]
    factors = []
    for p, q in itertools.combinations(names, 2):
        for C in classes:
            factors.append((p, q, C))

    def fval(info, I, f):
        p, q, C = f
        a, b = pos(info, p), pos(info, q)
        if a is None or b is None:
            return None
        lo, hi = min(a, b), max(a, b)
        return (-1) ** sum(1 for i in I if lo < i < hi and colclass(info, C, i))
    for sh in sorted(data):
        ent = data[sh]
        bad = [e for e in ent if e[2] is None]
        words = sorted(set(e[0]["word"] for e in ent))
        if bad:
            log("  %-8s %d terms in %d words: coefficient not +-predicted in %d terms" % (sh, len(ent), len(words), len(bad)))
            continue
        found = []
        for n in range(0, nf + 1):
            for comb in itertools.combinations(factors, n):
                for eps in (1, -1):
                    okk = True
                    for info, I, s in ent:
                        v = eps
                        for f in comb:
                            x = fval(info, I, f)
                            if x is None:
                                okk = False
                                break
                            v *= x
                        if not okk or v != s:
                            okk = False
                            break
                    if okk:
                        found.append("%+d%s" % (eps, "".join(" k_%s(%s,%s)" % (C, p, q) for p, q, C in comb)))
            if found:
                break
        log("  %-8s %4d terms in %2d words: %s" % (sh, len(ent), len(words), "; ".join(found[:6]) if found else "NO uniform rule with <= %d factors" % nf))


if __name__ == "__main__":
    kw = dict(a.split("=", 1) for a in sys.argv[2:] if "=" in a)
    main(sys.argv[1], int(kw.get("nf", 2)))
