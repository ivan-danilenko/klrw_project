"""
17 -- the stored true rightward edges with two twins (16_data: sl_6 omega_3 step 0, right stack 345234123;
D_5 omega_5 step 1 piece, 435234123): term census by the permutation of the colour-c strands, the denominators of
R~/mu0, the content (gcd of all coefficients) of R~.

    python3 17_edge_data.py 16_data/onestack_first_A5_w3_s0.json [Y]
"""
import os
import sys
import json
import time
import importlib
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
T = importlib.import_module("16_lib")
SH = importlib.import_module("16_show")
L6 = importlib.import_module("06_lib")
log = T.log


def perm_of_colour(S, I, K, sigma, c):
    """restriction of the slot bijection to the slots of colour c, as a tuple of (slot -> slot) pairs that move"""
    return tuple((s, sigma[s - 1]) for s in range(1, S.m + 1) if S.col(s) == c and sigma[s - 1] != s)


def moves(S, I, K, sigma):
    out = []
    for s in range(1, S.m + 1):
        st0 = "u" if s in I else "d"
        st1 = "u" if sigma[s - 1] in K else "d"
        if sigma[s - 1] != s or st0 != st1:
            out.append("%d:%s>%s%s" % (s, st0, st1, "" if sigma[s - 1] == s else "(%d)" % sigma[s - 1]))
    return " ".join(out)


def census(O, R, mu0, label=""):
    S = O.S
    D = S.D
    c = O.c
    mu = D(mu0)
    cnt = Counter()
    nondiv = Counter()
    dens = []
    from sage.arith.misc import gcd
    content = None
    examples = defaultdict(list)
    for I, row in R.items():
        for K, el in row.items():
            for sigma, word, coeff in L6.terms_of(S, I, K, el):
                pc = perm_of_colour(S, I, K, sigma, c)
                oth = tuple(s for s in range(1, S.m + 1) if S.col(s) != c and (sigma[s - 1] != s or ((s in I) != (sigma[s - 1] in K))))
                key = (pc, len(oth))
                cnt[key] += 1
                q = coeff / mu
                content = coeff if content is None else gcd(content, coeff)
                if q.denominator() != 1:
                    nondiv[key] += 1
                    dens.append(q.denominator())
                    if len(examples[key]) < 2:
                        examples[key].append((sorted(I), sorted(K), moves(S, I, K, sigma), str(coeff.factor())))
    log("%s census of R~ (key: moved colour-%d slots, number of other strands moving):" % (label, c))
    for key in sorted(cnt, key=lambda k: (len(k[0]), k)):
        log("   %-40s terms %4d   not divisible by mu0: %4d" % (key, cnt[key], nondiv[key]))
        for ex in examples[key]:
            log("        e.g. %s -> %s  [%s]  %s" % ex)
    from sage.arith.functions import lcm
    L = lcm(dens) if dens else 1
    log("  lcm of the denominators of R~/mu0: %s" % (L.factor() if L != 1 else 1))
    log("  content (gcd of all coefficients of R~): %s" % (content.factor() if content is not None else None))
    return cnt, nondiv, L, content


if __name__ == "__main__":
    path = sys.argv[1]
    side = sys.argv[2] if len(sys.argv) > 2 else "Y"
    t0 = time.time()
    for rec, s, O, R, H in SH.load_side(path, None, side):
        if s.get("N", 0) < 2:
            continue
        log("%s side %s: word %s red %s N=%s mu0=%s b=%s [%.1fs]" % (rec["tag"], side, s["word"], s["red"], s["N"], s["mu0"], s.get("b"), time.time() - t0))
        census(O, R, s["mu0"], rec["tag"])
