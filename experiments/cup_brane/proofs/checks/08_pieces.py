"""
08 -- local pieces of the minuscule thresholds in the normal form N_T^mon (+ gauge condition G)
(proofs/08_cyclic_normal_form.md, §10).

    sage -python 08_pieces.py NAME TYPE RANK RED WORD [NTOPS] [SEED]

For every inclusion-minimal cyclic configuration (j, F) of WORD (03_lib) the tops I0 = {j} u {b_p} and
NTOPS-1 random vertices I0 u S (S a random set of 1-2 unaffected slots); for each top the closed piece
(08_local.closure), N_T^mon on it (tree terms with <= 2 pairs, complete dotted monotone ansatz at r >= 3,
gauge condition G if the kernel is non-zero), saved as 08_data/pieces08/<NAME>__<top>.json with its vertex set,
and compared with the generator 08_gen.
"""
import os
import sys
import json
import time
import random
import importlib
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
A8 = importlib.import_module("08_alg")
C8 = importlib.import_module("08_comb")
S8 = importlib.import_module("08_solve")
D8 = importlib.import_module("08_dotted")
LO = importlib.import_module("08_local")
G8 = importlib.import_module("08_gen")
from sage.all import QQ  # noqa: E402

OUT = os.path.join(HERE, "08_data", "pieces08")


def solve_piece(C, P, procs=4):
    W = C.W
    base = []
    for I in P:
        for J, sigma, mono, sign in W.tree_terms(I):
            if C8.rdeg(mono) <= 2:
                base.append((I, J, sigma, mono, sign))
    cands = []
    for (I, J, s, mono, a) in W.candidates(-1, sources=list(P), rmin=3, dots=True, monotone=True):
        for dm in D8.dot_monomials(C, I, a):
            cands.append((I, J, s, mono, dm))
    els = [(c[0], c[1], D8.element(C, c)) for c in cands]
    rdegs = [C8.rdeg(c[3]) for c in cands]
    res = S8.complete(C, None, base, verbose=False, procs=procs, els=els, rdegs=rdegs, start=3)
    gauge = None
    if res["status"] == "solved" and res["K"]:
        res["p"], gauge = D8.gauge_fix(res["p"], res["K"])
    return res, base, cands, gauge


def main(name, ct, red, word, ntops=3, seed=0, given_tops=None):
    rng = random.Random(seed)
    os.makedirs(OUT, exist_ok=True)
    C = A8.Ctx(ct, red, word)
    W = C.W
    G = G8.Gen(ct, red, word)
    tops = []
    for top, j, F in (given_tops or []):
        tops.append((j, F, frozenset(top)))
    for j, F in ([] if given_tops else W.minimal_cyclic()):
        I0 = frozenset({j} | {b for a, b in F})
        tops.append((j, F, I0))
        others = [s for s in W.slots if s not in I0 and s not in {a for a, b in F}]
        for k in range(ntops - 1):
            S = set(rng.sample(others, rng.choice([1, 1, 2])))
            tops.append((j, F, frozenset(I0 | S)))
    seen = set()
    for j, F, top in tops:
        if top in seen:
            continue
        seen.add(top)
        t0 = time.time()
        P = LO.closure(W, [top])
        res, base, cands, gauge = solve_piece(C, P)
        line = "%s top %s (config mover %d, %s): %d vertices, %d candidates; %s, kernel %d%s" % (
            name, sorted(top), j, [list(p) for p in F], len(P), len(cands), res["status"], len(res["K"]),
            " (gauge G)" if gauge else "")
        if res["status"] != "solved":
            print(line, flush=True)
            continue
        full = {}
        for (I, J, s, mono, sign) in base:
            k = (I, J, s, mono, ())
            full[k] = full.get(k, QQ(0)) + sign
        for i, v in res["p"].items():
            k = cands[i]
            full[k] = full.get(k, QQ(0)) + v
        terms = []
        for (I, J, s, mono, dm), v in full.items():
            if v:
                md = dict(mono)
                md.update(dict(dm))
                terms.append([sorted(I), sorted(J), list(s), md, int(v) if QQ(v).denominator() == 1 else str(v)])
        path = os.path.join(OUT, "%s__%s.json" % (name, "-".join(map(str, sorted(top)))))
        json.dump(dict(cartan_type=list(ct), red=red, word=list(word), piece_tops=[sorted(top)], vertices=[sorted(v) for v in P],
                       kernel_dim=len(res["K"]), gauge_condition=gauge, n_terms=len(terms), terms=terms,
                       basis="klrw basis braid (fast.braid_for), dots at the left end, klrw names x_c_k; terms [src, tgt, sigma, {name: power}, coeff]",
                       what="N_T^mon on a closed local piece (tree terms with <= 2 pairs + complete monotone dotted ansatz at r >= 3)"),
                  open(path, "w"), indent=0)
        # generator comparison
        stored = {}
        for src, tgt, sg, mono, c in terms:
            I, J = frozenset(src), frozenset(tgt)
            e = C.D(2 * QQ(c))
            for nm, p in mono.items():
                e *= C.D(nm) ** p
            stored[I, J] = stored.get((I, J), C.K.zero()) + e * C.basis(I, J, tuple(sg))
        nd = 0
        for I in P:
            row = G.full_row(I)
            for J in set(row) | {J for (I2, J) in stored if I2 == I}:
                if J not in P:
                    continue
                if not (row.get(J, C.K.zero()) - stored.get((I, J), C.K.zero())).is_zero():
                    nd += 1
        print(line + "; generator differs in %d components [%.0fs]" % (nd, time.time() - t0), flush=True)


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "list":
        import re
        for line in open(a[2]):
            if not line.strip():
                continue
            body, comment = line.split("#", 1)
            t, r, red, w, top = body.split()
            mm = re.search(r"(\S+) mover (\d+) pairs (\[.*\])", comment)
            typ, j, F = mm.group(1), int(mm.group(2)), tuple(tuple(p) for p in eval(mm.group(3)))
            name = "%s_%s%s_W%s_%s" % (typ, t, r, red, w)
            main(name, [t, int(r)], int(red), [int(c) for c in w], given_tops=[([int(x) for x in top.split(",")], j, F)])
        sys.exit(0)
    main(a[1], [a[2], int(a[3])], int(a[4]), [int(c) for c in a[5]], int(a[6]) if len(a) > 6 else 3, int(a[7]) if len(a) > 7 else 0)
