"""
R42 -- the run-sum part of the D blocks of D_6 w6 (42 §4.3), for ALL 22 764 whole states, with my own code (numpy, mod
P = 2^31 - 1; no 42_* import).  A D block (T = V whole) solves the run-sum coordinates from the identity components at
points (g, q): the column of the run R is (g, q) |-> sum_{p in R} V_q(c)_{g_c(k_p)} (k_p = index of the strand at p among
the strands of its colour).  The solve needs these #runs columns to be linearly independent on the points used.
Theory (42 §4.3, made exact here): the runs of one colour cover all its strands, so the colour sum s_c lies in the span
and its column depends on q only; the 6 colour columns live in a Q-dimensional space, so the rank is at most
#runs - max(0, #colours - Q); conversely the standard parts are separated by the points g.
Here: for each whole state and Q in {4, 5, 6, 8}, the same number of points as 42_rel.py
(1 + ceil(max(3 #runs + 8, 2 k + 8, 40)/Q) - 1 start points g including e, k = number of middles = out-degree of T),
random g and random value sets (my seed); rank of the (points x Q) x #runs matrix mod P, compared with the prediction
#runs - max(0, 6 - Q).

    python3 R42_runsum.py SEED
"""
import os
import sys
import gzip
import json
import random
import hashlib
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
P = 2147483647


def jload(p):
    op = gzip.open if p.endswith(".gz") else open
    with op(p, "rt") as f:
        return json.load(f)


def parse(t):
    return tuple(-int(x[1:]) if x[0] == "W" else int(x) for x in t.split())


def runs(s):
    out, i = [], 0
    while i < len(s):
        if s[i] < 0:
            i += 1
            continue
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        out.append((s[i], i, j - i + 1))
        i = j + 1
    return out


def rank_mod(M):
    M = [list(map(int, r)) for r in M]
    r = 0
    nc = len(M[0]) if M else 0
    for c in range(nc):
        p = next((i for i in range(r, len(M)) if M[i][c] % P), None)
        if p is None:
            continue
        M[r], M[p] = M[p], M[r]
        iv = pow(M[r][c], P - 2, P)
        M[r] = [(x * iv) % P for x in M[r]]
        for i in range(len(M)):
            if i != r and M[i][c] % P:
                f = M[i][c]
                M[i] = [(x - f * y) % P for x, y in zip(M[i], M[r])]
        r += 1
    return r


def main():
    seed = int(sys.argv[1])
    pred = os.path.join(HERE, "R42_data", "pred_R42.txt")
    print("prediction file SHA-256 %s" % hashlib.sha256(open(pred, "rb").read()).hexdigest())
    rnd = random.Random(seed)
    ty = jload(os.path.join(HERE, "29_data", "types_D6_w6.json.gz"))
    whole = [parse(s) for s in ty["whole"]]
    ar = jload(os.path.join(HERE, "29_data", "arrows_D6_w6.json.gz"))["arrows"]
    deg = Counter()
    for x, y, _ in ar:
        deg[x] += 1
        deg[y] += 1
    cols = sorted(set(a for a in whole[0] if a > 0))
    ncol = Counter(a for a in whole[0] if a > 0)
    print("colours", dict(ncol), "number of colours", len(cols))
    st = Counter()
    for Q in (4, 5, 6, 8):
        V = [{c: [rnd.randrange(2, P - 1) for _ in range(ncol[c])] for c in cols} for _ in range(Q)]
        for T, s in enumerate(whole):
            R = runs(s)
            k = deg[T]
            need = max(3 * len(R) + 8, 2 * k + 8, 40)
            ng = -(-need // Q)
            gs = [{c: list(range(ncol[c])) for c in cols}]
            for _ in range(ng - 1):
                g = {}
                for c in cols:
                    p = list(range(ncol[c]))
                    rnd.shuffle(p)
                    g[c] = p
                gs.append(g)
            idx = {}
            cnt = defaultdict(int)
            for p, a in enumerate(s):
                if a > 0:
                    idx[p] = cnt[a]
                    cnt[a] += 1
            M = []
            for g in gs:
                for q in range(Q):
                    M.append([sum(V[q][c][g[c][idx[p]]] for p in range(p0, p0 + ln)) % P for (c, p0, ln) in R])
            r = rank_mod(M)
            predr = len(R) - max(0, len(cols) - Q)
            st["Q = %d: rank = #runs - max(0, 6 - Q): %s" % (Q, r == predr)] += 1
            st["Q = %d: full column rank (solve possible): %s" % (Q, r == len(R))] += 1
        print("Q = %d done" % Q, flush=True)
    print("RESULT run-sum columns at all %d whole states:" % len(whole))
    for k_, v in sorted(st.items()):
        print("   %8d  %s" % (v, k_))


if __name__ == "__main__":
    main()
