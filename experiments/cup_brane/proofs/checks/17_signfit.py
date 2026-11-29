"""
17 -- discovery: for every shape of a stored one-stack map (17_shapes), the coefficient up to sign is checked to be
constant (a monomial times a fixed dot polynomial), and the sign is fitted as  eps * prod (-1)^{#{i in I : lo < i < hi}}
over at most two intervals (lo, hi) with lo < hi in {0, slots, m+1}; prints the simplest fitting sign rule per shape.

    python3 17_signfit.py FILE.json R|k
"""
import os
import sys
import json
import itertools
import importlib
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("17_lib")
T = importlib.import_module("16_lib")
L6 = importlib.import_module("06_lib")
SHP = importlib.import_module("17_shapes")
log = L.log


def fit(entries, m):
    """entries: list of (I, sign); returns the simplest (eps, intervals) with sign = eps * prod kappa(I; lo, hi)"""
    pts = list(range(0, m + 2))
    ivs = [(lo, hi) for lo in pts for hi in pts if hi > lo + 1]
    def val(I, iv):
        return (-1) ** sum(1 for i in I if iv[0] < i < iv[1])
    for n in range(0, 3):
        for comb in itertools.combinations(ivs, n):
            for eps in (1, -1):
                if all(eps * (1 if not comb else __import__("math").prod(val(I, iv) for iv in comb)) == s for I, s in entries):
                    return eps, comb
    return None


def main(path, which):
    raw = json.load(open(path))
    st = L.Stack(raw["ct"], raw["red"], [int(c) for c in raw["word"]])
    M = T.map_from_json(st.O, raw[which])
    S = st.S
    by = defaultdict(list)
    for I, row in M.items():
        for K, el in row.items():
            for sigma, word, coeff in L6.terms_of(S, I, K, el):
                by[SHP.shape_of(S, I, K, sigma)].append((I, coeff))
    log("%s (%s of %s red %d, nu=%s):" % (path, which, raw["word"], raw["red"], raw.get("nu")))
    for sh in sorted(by, key=lambda x: (len(x.split()), x)):
        lst = by[sh]
        base = lst[0][1]
        entries, const = [], True
        for I, c in lst:
            if c == base:
                entries.append((I, 1))
            elif c == -base:
                entries.append((I, -1))
            else:
                const = False
        if not const:
            log("  %-58s [%3d] coefficient not constant up to sign (e.g. %s, %s)" % (sh, len(lst), base, lst[-1][1]))
            continue
        f = fit(entries, st.m)
        log("  %-58s [%3d] coeff %s ; sign: %s" % (sh, len(lst), base.factor() if hasattr(base, "factor") else base,
                                                   "eps=%+d * kappa%s" % (f[0], list(f[1])) if f else "NO FIT"))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "R")
