"""
12 section 2.5: where do the exchange residues of the reverse moves cancel?  For a unique-colour
step, compute for each piece of the generator (lam rho^X, mu rho^Y, each chain term) its contribution
d_{J'} G_piece + G_piece d_J, and print the off-diagonal parts (components where an element other
than p changes state or labels are exchanged), grouped by move description.

    python3 12_residual.py A 4 2 5     # sl_5 omega_2, unique-colour step number 5 (J = p1..p4, p = p5)
"""
import sys
import os
import importlib
from collections import defaultdict, Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
L = importlib.import_module("12_lib")
U12 = importlib.import_module("12_unique")
log = L.log


def piece_maps(step, pr):
    S, T, p = step.S, step.T, step.p
    names = ["i", "ii"] + list(pr["chX"]) + list(pr["chY"])
    out = {}
    for nm in names:
        cache = {}

        def G(U, nm=nm, cache=cache):
            if U in cache:
                return cache[U]
            st = S.st(U)
            res = {}
            if nm == "i" and st[p] == "A":
                res[U] = L.element(S, U, T, U, L.ext_sign(S, U, T, U) * pr["lam"])
            elif nm == "ii" and st[p] == "BL":
                res[U] = L.element(S, U, T, U, L.ext_sign(S, U, T, U) * pr["mu"])
            elif nm in pr["chX"] and st[p] == "BL" and st[nm] == "A":
                i = pr["chX"].index(nm)
                U2 = (U - {p}) | {nm}
                res[U2] = L.element(S, U, T, U2, L.ext_sign(S, U, T, U2, {p: nm}) * (-1) ** i * pr["cX"][i])
            elif nm in pr["chY"] and st[p] == "BL" and st[nm] == "BR":
                i = pr["chY"].index(nm)
                U2 = (U - {p}) | {nm}
                res[U2] = L.element(S, U, T, U2, -L.ext_sign(S, U, T, U2, {p: nm}) * (-1) ** i * pr["cY"][i])
            cache[U] = res
            return res
        out[nm] = G
    return out


if __name__ == "__main__":
    t, rank, node, idx = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    P = L.Poset.minuscule(t, rank, node)
    ctx = L.Ctx(P)
    J, p = U12.unique_steps(P)[idx]
    step = L.StepData(ctx, J, p)
    pr = U12.predicted(step)
    log("step J=%s p=%s chX=%s chY=%s" % (sorted(J), p, pr["chX"], pr["chY"]))
    pm = piece_maps(step, pr)
    total = defaultdict(lambda: defaultdict(lambda: ctx.zero))
    for nm, G in pm.items():
        off = Counter()
        diag = Counter()
        for U in step.S.vertices():
            for w, x in L.anti_chain_defect(step, G, U).items():
                total[U][w] += x
                for mv, cf in L.show_element(step, U, w, x):
                    others = [m for m in mv.split() if not m.startswith(p + ":")]
                    if others:
                        off[(mv, str(cf))] += 1
                    else:
                        diag[(mv, str(cf))] += 1
        log("piece %s: diagonal parts %d, off-diagonal %d" % (nm, sum(diag.values()), sum(off.values())))
        for (mv, cf), c in sorted(off.items())[:12]:
            log("     off  [%s] %s  x%d" % (mv, cf, c))
    left = sum(1 for U, row in total.items() for w, x in row.items() if not x.is_zero())
    log("sum of all pieces: %d non-zero components" % left)
