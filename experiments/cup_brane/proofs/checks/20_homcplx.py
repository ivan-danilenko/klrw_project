"""
20 -- Task D: homology of the Hom complexes Hom(S_k, S_m) of a stored brane in the internal degree c_km = pi_k - pi_m
of the brane, at "raise" j (components U -> U2 with |U2| = |U| + j), j = n-2 (obstruction group of the order-n
component), n-1 (ambiguity group), n = |J_k - J_m|; for n = 1, j = 0 is Hom_K(S_k, S_m) in the gluing degree.

    sage -python 20_homcplx.py 15_data/brane_A3_w2.json [--modes formal,one] [--pairs 4->1,5->0] [--exact]

Differential on raise j (total degree t = j - n in the twisted complex):  delta(f) = d_k f - (-1)^t f d_m  (so
delta(g) = d g + g d for the components g (t = -1), delta(h) = d h - h d for gauge parameters (t = 0)).
dim H_j = n_j - rank(delta_j) - rank(delta_{j+1}); ranks mod p (then dim H_j(mod p) >= dim H_j(Q), so a vanishing
mod p is a vanishing over Q); with --exact also over Q (sage sparse rank) when the matrices are small.
Coordinates: complete homogeneous pieces (20_modmaps.Space; formal = polynomial parameters, one = parameters 1).
"""
import os
import sys
import json
import time
import importlib
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("20_lib")
MM = importlib.import_module("20_modmaps")
F = importlib.import_module("15_lib")
log = L.log


class HomComplex:
    def __init__(self, B, k, m):
        self.B, self.k, self.m = B, k, m
        self.Sk, self.Sm = B.env[k], B.env[m]
        self.n = len(B.ideal[k] - B.ideal[m]) if B.ideal[m] <= B.ideal[k] else None
        self.c = None
        self._X = {}
        self._inc = F.incoming(self.Sk)

    def X(self, j, c):
        key = (j, tuple(c))
        if key in self._X:
            return self._X[key]
        B = self.B
        out = []
        Vk = list(self.Sk.vertices())
        Vm = list(self.Sm.vertices())
        for U in Vk:
            for U2 in Vm:
                if len(U2) != len(U) + j:
                    continue
                R = F.vadd(F.vsub(B.D(self.k, U), B.D(self.m, U2)), c)
                for a in B.sp.piece(self.Sk.state(U), self.Sm.state(U2), R):
                    out.append((U, U2, a))
        self._X[key] = out
        return out

    def delta_cols(self, j, c, t):
        """columns (dicts row -> int) of delta on X_j"""
        sgn = -1 if t % 2 == 0 else 1
        B = self.B
        rowid = {}
        cols = []
        for (U, U2, a) in self.X(j, c):
            col = defaultdict(int)
            for (Up, y) in self._inc.get(U, ()):
                for kk, v in B.sp.coords(y * a).items():
                    key = (Up, U2, kk)
                    r = rowid.setdefault(key, len(rowid))
                    col[r] += v
            for w, y in self.Sm.d(U2).items():
                for kk, v in B.sp.coords(a * y).items():
                    key = (U, w, kk)
                    r = rowid.setdefault(key, len(rowid))
                    col[r] += sgn * v
            cols.append({r: v for r, v in col.items() if v})
        return rowid, cols


def rank_mod_p(cols):
    n = len(cols)
    if n == 0:
        return 0
    p = F.PRIME

    def red(v):
        return int(v.numerator()) * pow(int(v.denominator()), p - 2, p) % p

    sol, ker = F.solve_mod_p(n, [{r: red(v) for r, v in cl.items()} for cl in cols], verbose=False)
    return n - ker


def rank_exact(cols, nrows):
    from sage.all import matrix, QQ
    if not cols:
        return 0
    M = matrix(QQ, len(cols), max(nrows, 1), sparse=True)
    for i, cl in enumerate(cols):
        for r, v in cl.items():
            M[i, r] = v
    return M.rank()


def homology(HC, j, c, exact=False):
    n = HC.n
    t = j - n
    _, cj = HC.delta_cols(j, c, t)
    rj = rank_mod_p(cj)
    r2, c2 = HC.delta_cols(j + 1, c, t + 1)
    rj1 = rank_mod_p(c2)
    nj = len(HC.X(j, c))
    res = dict(j=j, t=t, dimX=nj, rank_out=rj, rank_in=rj1, dimH_modp=nj - rj - rj1)
    if exact and res["dimH_modp"] and nj < 3000 and len(c2) < 3000:
        r1, _ = HC.delta_cols(j, c, t)
        res["dimH_Q"] = nj - rank_exact(cj, len(r1)) - rank_exact(c2, len(r2))
    return res


if __name__ == "__main__":
    path = sys.argv[1]
    args = sys.argv[2:]
    modes = ["formal", "one"]
    only = None
    exact = "--exact" in args
    for i, a in enumerate(args):
        if a == "--modes":
            modes = args[i + 1].split(",")
        if a == "--pairs":
            only = [tuple(int(x) for x in p.split("->")) for p in args[i + 1].split(",")]
    tag = os.path.basename(path).replace(".json", "").replace("brane_", "")
    out = dict(case=tag)
    for mode in modes:
        t0 = time.time()
        B = MM.BraneModules(path, mode)
        pl, pot, bad = B.placement()
        assert not bad
        pairs = sorted((k, m) for k in B.ideal for m in B.ideal if B.ideal[m] < B.ideal[k])
        if only:
            pairs = [p for p in pairs if p in only]
        res = {}
        for (k, m) in pairs:
            HC = HomComplex(B, k, m)
            n = HC.n
            c = F.vsub(pot[k], pot[m])
            stored = (k, m) in B.g
            js = [0] if n == 1 else [n - 2, n - 1]
            rr = dict(order=n, stored_nonzero=stored, root=B.raw["components"].get("%d->%d" % (k, m), {}).get("root"))
            for j in js:
                h = homology(HC, j, c, exact)
                rr["H_%d" % j] = h
            res["%d->%d" % (k, m)] = rr
            log("  [%s] S_%d -> S_%d (order %d, stored %s): %s [%.0fs]" % (
                mode, k, m, n, "non-zero" if stored else "zero",
                "; ".join("raise %d (t = %d): dim X %d, H %d%s" % (h["j"], h["t"], h["dimX"], h["dimH_modp"],
                                                                     "" if "dimH_Q" not in h else " (Q: %d)" % h["dimH_Q"])
                          for h in [rr["H_%d" % j] for j in js]), time.time() - t0))
        out[mode] = res
        json.dump(out, open(os.path.join(HERE, "20_data", "homcplx_%s.json" % tag), "w"), indent=1, default=str)
        nz = [(p, r["H_%d" % (r["order"] - 1 if r["order"] > 1 else 0)]["dimH_modp"]) for p, r in res.items()]
        log("SUMMARY %s [%s]: ambiguity/Hom dims %s; obstruction groups non-zero at %s [%.0fs]" % (
            tag, mode, nz, [p for p, r in res.items() if r["order"] > 1 and r["H_%d" % (r["order"] - 2)]["dimH_modp"]],
            time.time() - t0))
    log("DONE")
