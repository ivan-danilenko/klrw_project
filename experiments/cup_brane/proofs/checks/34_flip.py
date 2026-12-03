#!/usr/bin/env python3
"""
34 -- negative control on a reconstruction R' (products-free: 34_data/recon_CASE.json.gz + cartan): is a single wrong
sign / a single wrong diagonal space DETECTED by the degree-3 numbers, by direct exact rank computations (independent of
the GF(2) solver of 34_prop)?
  * bit flips: for a random sample of sign bits (and every bit of the blocks through complement types if --compl), flip
    the bit of R' and recompute dim A_3 at every pair whose rows contain it;
  * 2-cycle sign flips: for a random sample of types T with D(T) != 0 (all D's derived by the certificate if --derived),
    flip the sign of one 2-cycle in D'(T) (one whose flip changes the space) and recompute dim A_3 at the pairs (T,W),
    (X,T).
Detected = some pair has dim A_3 != [q^3]C'.

    python3 34_flip.py CASE [--tag TAG] [--nbits 400] [--ntypes 200] [--derived] [--seed 34]
"""
import os
import sys
import random
from fractions import Fraction
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import importlib  # noqa: E402
L = importlib.import_module("34_lib")
log = L.log


def main():
    case = sys.argv[1]
    a = sys.argv
    nbits = int(a[a.index("--nbits") + 1]) if "--nbits" in a else 400
    ntypes = int(a[a.index("--ntypes") + 1]) if "--ntypes" in a else 200
    seed = int(a[a.index("--seed") + 1]) if "--seed" in a else 34
    rng = random.Random(seed)
    tag = a[a.index("--tag") + 1] if "--tag" in a else ""
    rec = L.jload(os.path.join(HERE, "34_data", "recon_%s%s.json.gz" % (case, ("_" + tag) if tag else "")))
    assert rec["complete"]
    C = L.Case(case, use_rule=False)
    for Ts, rows in rec["D"].items():
        C.D[int(Ts)] = [{int(U): Fraction(c) for U, c in r} for r in rows]
    bits = [int(x) for x in rec["bits"]]
    # pairs containing each bit: block (T,V) appears in pairs (T,W), W in out(V), and (X,V), X in inn(T)
    def pairs_of_bit(j):
        T, V, U, U0 = C.bits[j]
        return sorted(set([(T, W) for W in C.out[V]] + [(X, V) for X in C.inn[T]]))

    def dimA3_ok(T, W):
        p = C.pair(T, W)
        rows = [dict(r) for r in p.rows]
        for j, ents in p.ent.items():
            if bits[j]:
                for (i, k) in ents:
                    rows[i][k] = -rows[i][k]
        return L.qrank(rows) == p.r0
    st = Counter()
    # unperturbed control at a few pairs
    sample = rng.sample(range(C.nb), min(nbits, C.nb))
    compl = [j for j in range(C.nb) if not all(C.whole[x] for x in (C.bits[j][0], C.bits[j][1], C.bits[j][2], C.bits[j][3]))]
    log("%s: %d bits, %d of them in blocks touching a complement type; sample %d random bits + %d complement bits" % (
        case, C.nb, len(compl), len(sample), min(len(compl), nbits)))
    for kind, js in (("random bit", sample), ("complement-block bit", rng.sample(compl, min(len(compl), nbits)))):
        for j in js:
            prs = pairs_of_bit(j)
            assert all(dimA3_ok(*pr) for pr in prs[:3]), "unperturbed R' fails"
            bits[j] ^= 1
            det = any(not dimA3_ok(*pr) for pr in prs)
            bits[j] ^= 1
            st["%s flipped: %s" % (kind, "detected" if det else "UNDETECTED")] += 1
    log("bit flips: %s" % dict(st))
    st2 = Counter()
    der = [T for T in range(C.n) if C.D[T] and not (rec["Dsrc"].get(str(T)) or "").startswith(("rule", "dim"))]
    cand = der if "--derived" in a else [T for T in range(C.n) if C.D[T]]
    for T in rng.sample(cand, min(ntypes, len(cand))):
        D0 = C.D[T]
        dD = len(D0)
        sup = sorted(set(u for r in D0 for u in r))
        rng.shuffle(sup)
        for U in sup:
            D2 = [{u: (-c if u == U else c) for u, c in r.items()} for r in D0]
            if L.qrank(D2 + D0) > dD:
                break
        else:
            st2["no single 2-cycle sign changes D(T)"] += 1
            continue
        C.D[T] = D2
        prs = [(T, W) for W in C.N[T]] + [(X, T) for X in C.N[T]]
        det = any(not dimA3_ok(*pr) for pr in prs)
        C.D[T] = D0
        src = rec["Dsrc"].get(str(T)) or "?"
        st2["%s: 2-cycle sign flipped: %s" % (src.split(",")[0].split(" (")[0], "detected" if det else "UNDETECTED")] += 1
    log("RESULT %s: bit flips %s; diagonal 2-cycle sign flips %s" % (case, dict(st), dict(st2)))


if __name__ == "__main__":
    main()
