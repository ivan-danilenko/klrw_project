"""
21 -- all indecomposable projectives (types) of the block of a stored brane: decompose the projective of EVERY state
of the block (all orderings of the strands with W_L before W_R) and identify the summands up to shift.

    sage -python 21_block.py 15_data/brane_A3_w2.json

Reports the number of states, of summands, of types, and how many of the types occur in the cup's minimal resolution.
"""
import os
import sys
import random
import itertools
import importlib
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
TOP = importlib.import_module("21_top")
log = TOP.log
from sage.all import matrix  # noqa: E402


def main(path, seed=11, p=2147483629, rho=4):
    R = TOP.run(path, seed=seed, p=p)
    Lx, types0, result = R["Lx"], R["types"], R["result"]
    F = Lx.F
    ctx = Lx.ctx
    used = set(T for (T, a) in result)
    # all states of the block
    st0 = R["st_of"][R["verts"][0]]
    nodes = list(st0)
    reds = [i for i, x in enumerate(nodes) if repr(x)[0] == "W"]
    states = set()
    for perm in set(itertools.permutations(nodes)):
        rpos = [i for i, x in enumerate(perm) if repr(x)[0] == "W"]
        # the two red strands keep their order (W_L before W_R): compare colours
        if [repr(perm[i]) for i in rpos] != [repr(nodes[i]) for i in reds]:
            continue
        states.add(perm)
    log("  states in the block: %d" % len(states))
    rnd = random.Random(seed + 7)
    types = [(s, g) for (s, g) in types0]          # start with the brane's types (same indices)
    nsum = 0

    def coeff(T, y):
        sT, gT = types[T]
        for a, b in zip(y, gT):
            if b:
                lam = a / b
                break
        assert [lam * b for b in gT] == list(y)
        return lam

    for tup in sorted(states, key=repr):
        s = ctx.KLRW.state(tup)
        idem = TOP.primitive_idempotents(Lx, s, rnd)
        for g in idem:
            nsum += 1
            found = False
            for T, (sT, gT) in enumerate(types):
                for r in range(-rho, rho + 1):
                    X = Lx.basis(sT, s, r)[0]
                    Y = Lx.basis(s, sT, -r)[0]
                    if not X or not Y:
                        continue
                    Xv = []
                    for j in range(len(X)):
                        ej = [F(0)] * len(X); ej[j] = F(1)
                        Xv.append(Lx.mul(Lx.mul(gT, ej, sT, sT, s, 0, r), g, sT, s, s, r, 0))
                    Yv = []
                    for j in range(len(Y)):
                        ej = [F(0)] * len(Y); ej[j] = F(1)
                        Yv.append(Lx.mul(Lx.mul(g, ej, s, s, sT, 0, -r), gT, s, sT, sT, -r, 0))
                    for x in Xv:
                        if not any(x):
                            continue
                        for y in Yv:
                            if any(y):
                                z = Lx.mul(x, y, sT, s, sT, r, -r)
                                if any(z) and coeff(T, z):
                                    found = True
                                    break
                        if found:
                            break
                    if found:
                        break
                if found:
                    break
            if not found:
                types.append((s, g))
    log("  summands over all states: %d; types in the block: %d; of these occur in the cup's minimal resolution: %d" % (
        nsum, len(types), len(used)))


if __name__ == "__main__":
    main(sys.argv[1])
