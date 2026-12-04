"""
R42 -- own comparison of 42's relation outputs with stored relation spaces (no 42_* import, no 39/R39 import): for an
output file of 42_rel.py ({"meta": {"types": first types, ...}, "res": {"T,V": {"m": middles, "r": rows}}}) and a
stored file ({"mids": {"T,V": middles}, "rel": {"T,V": [[U, c], ...] rows}}, R31_data / 36_data), block by block:
  * the set of blocks: every stored block whose first type T is among 42's first types must be in 42's output, and no
    output block may be absent from the stored file;
  * middles equal;
  * row spaces equal over Q: reduced row echelon forms with Fractions (my own elimination) compared exactly;
  * control: in a random 2 % of the blocks with 0 < #rows < k (at most 300), one stored coefficient + 1 -> must differ.
Blocks whose 42 record has an "rmod" (rows only mod P) are compared mod P = 2^31 - 1 (counted separately).

    python3 R42_stage1.py OUTPUT42 STORED [--seed S]
"""
import os
import sys
import gzip
import json
import random
import hashlib
from fractions import Fraction
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
P = 2147483647


def jload(p):
    op = gzip.open if p.endswith(".gz") else open
    with op(p, "rt") as f:
        return json.load(f)


def ech(rows, k, mod=None):
    """canonical reduced row echelon form (tuple of tuples) of the row space"""
    if mod:
        M = [[int(x) % mod for x in r] for r in rows]
    else:
        M = [[Fraction(x) for x in r] for r in rows]
    out_r = 0
    for c in range(k):
        piv = None
        for i in range(out_r, len(M)):
            if M[i][c] != 0:
                piv = i
                break
        if piv is None:
            continue
        M[out_r], M[piv] = M[piv], M[out_r]
        if mod:
            iv = pow(M[out_r][c], mod - 2, mod)
            M[out_r] = [(x * iv) % mod for x in M[out_r]]
        else:
            iv = 1 / M[out_r][c]
            M[out_r] = [x * iv for x in M[out_r]]
        for i in range(len(M)):
            if i != out_r and M[i][c] != 0:
                f = M[i][c]
                if mod:
                    M[i] = [(x - f * y) % mod for x, y in zip(M[i], M[out_r])]
                else:
                    M[i] = [x - f * y for x, y in zip(M[i], M[out_r])]
        out_r += 1
    return tuple(tuple(r) for r in M[:out_r])


def parse(v):
    return json.loads(v) if isinstance(v, str) else v


def main():
    a = sys.argv[1:]
    outp, stp = a[0], a[1]
    seed = int(a[a.index("--seed") + 1]) if "--seed" in a else 4242
    pred = os.path.join(HERE, "R42_data", "pred_R42.txt")
    print("prediction file SHA-256 %s" % hashlib.sha256(open(pred, "rb").read()).hexdigest())
    rnd = random.Random(seed)
    O = jload(outp)
    S = jload(stp)
    firsts = set(int(t) for t in O["meta"]["types"])
    res = O["res"]
    smids = {k: parse(v) for k, v in S["mids"].items()}
    srel = {k: parse(v) for k, v in S["rel"].items()}
    skeys = set(smids) | set(srel)
    want = set(k for k in skeys if int(k.split(",")[0]) in firsts)
    st = Counter()
    st["stored blocks with first type in 42's list"] = len(want)
    st["42 output blocks"] = len(res)
    st["stored blocks MISSING from 42's output"] = len(want - set(res))
    st["42 output blocks NOT in the stored file"] = len(set(res) - skeys)
    nctl = 0
    for key in sorted(want & set(res), key=lambda x: tuple(int(y) for y in x.split(","))):
        rec = res[key]
        Us = sorted(int(u) for u in smids.get(key, []))
        if sorted(int(u) for u in rec["m"]) != Us:
            st["middles DIFFER"] += 1
            continue
        k = len(Us)
        pos = {U: i for i, U in enumerate(Us)}
        stored = []
        for row in srel.get(key, []):
            v = [Fraction(0)] * k
            for U, c in row:
                v[pos[int(U)]] = Fraction(c)
            stored.append(v)
        # 42's rows are dense in the order of rec["m"]
        order = [pos[int(u)] for u in rec["m"]]
        mine = []
        for r in rec["r"]:
            v = [Fraction(0)] * k
            for j, c in zip(order, r):
                v[j] = Fraction(c)
            mine.append(v)
        kind = rec.get("k")
        if rec.get("rmod"):
            mm = []
            for r in rec["rmod"]:
                v = [0] * k
                for j, c in zip(order, r):
                    v[j] = int(c)
                mm.append(v)
            eq = ech(mm, k, P) == ech([[x.numerator * pow(x.denominator, P - 2, P) % P for x in r] for r in stored], k, P)
            st["kind %s: equal MOD P only (rows not reconstructed): %s" % (kind, eq)] += 1
            continue
        E = ech(mine, k)
        eq = E == ech(stored, k)
        st["kind %s: row spaces equal over Q: %s" % (kind, eq)] += 1
        if 0 < len(stored) < k and nctl < 300 and rnd.random() < 0.02:
            ctl = [list(r) for r in stored]
            j = next(j for j in range(k) if ctl[0][j] != 0)
            ctl[0][j] += 1
            st["control (one stored coefficient + 1) detected: %s" % (ech(ctl, k) != E)] += 1
            nctl += 1
    print("RESULT %s vs %s:" % (os.path.basename(outp), os.path.basename(stp)))
    for k_, v in sorted(st.items()):
        print("   %8d  %s" % (v, k_))


if __name__ == "__main__":
    main()
