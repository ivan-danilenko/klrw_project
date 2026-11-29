"""
17 -- term census of a one-stack map (R or k) by SHAPE: for every term I -> K with strand bijection sigma, the set of
slots whose strand changes slot or state, written with the moves of 14_khom.describe ("s:u>u(t)" = the strand starting
in slot s, up, ends in slot t, up); the shape ignores the states of the slots that do not move.  Prints, per shape, the
number of terms, the sources at which it occurs (by the states of the role slots) and the coefficients.

    python3 17_shapes.py FILE.json [R|k] [roles=a:3,z:5,...]
"""
import os
import sys
import json
import importlib
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("17_lib")
T = importlib.import_module("16_lib")
L6 = importlib.import_module("06_lib")
log = L.log


def shape_of(S, I, K, sigma):
    mv = []
    for s in range(1, S.m + 1):
        st0 = "u" if s in I else "d"
        st1 = "u" if sigma[s - 1] in K else "d"
        if sigma[s - 1] != s or st0 != st1:
            mv.append("%d:%s>%s%s" % (s, st0, st1, "" if sigma[s - 1] == s else "(%d)" % sigma[s - 1]))
    return " ".join(mv)


def census(st, M, maxshow=4, roles=None):
    S = st.S
    by = defaultdict(list)
    for I, row in M.items():
        for K, el in row.items():
            for sigma, word, coeff in L6.terms_of(S, I, K, el):
                by[shape_of(S, I, K, sigma)].append((I, K, coeff))
    for sh in sorted(by, key=lambda x: (len(x.split()), x)):
        lst = by[sh]
        cs = Counter()
        for I, K, c in lst:
            try:
                cs[str(c.factor())] += 1
            except Exception:
                cs[str(c)] += 1
        log("  [%3d] %-60s coefficients: %s" % (len(lst), sh, "; ".join("%s (x%d)" % (c, n) for c, n in cs.most_common(maxshow))))
        if roles:
            st_cnt = Counter()
            for I, K, c in lst:
                st_cnt[" ".join("%s%s" % (nm, "u" if s in I else "d") for nm, s in roles)] += 1
            log("        sources by role states: %s" % dict(st_cnt))
    return by


if __name__ == "__main__":
    path = sys.argv[1]
    which = sys.argv[2] if len(sys.argv) > 2 else "R"
    kw = dict(a.split("=", 1) for a in sys.argv[3:] if "=" in a)
    raw = json.load(open(path))
    st = L.Stack(raw["ct"], raw["red"], [int(c) for c in raw["word"]])
    M = T.map_from_json(st.O, raw[which])
    roles = [(x.split(":")[0], int(x.split(":")[1])) for x in kw["roles"].split(",")] if "roles" in kw else None
    log("%s: %s of %s red %d nu=%s" % (path, which, raw["word"], raw["red"], raw.get("nu")))
    census(st, M, roles=roles)
