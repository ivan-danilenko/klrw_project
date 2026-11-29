"""
R20 -- referee's own Hom computations on a stored brane (15_load for envelopes and components; R20_lib pieces):

  A. placement: every term U -> U2 of g_km has |U2| - |U| = order - 1 and one degree offset c_km = pi_k - pi_m;
  C. Hom(Delta_k, Delta_m) in degree pi_k - pi_m for all ordered pairs (formal = R_pol exact multidegree; one = the
     Laurent class, parameters 1); G_km(0 -> 0): one term?, module map?, non-zero mod image?, lambda minimal?;
     composites of order-2 pairs mod image;
  D. Hom-complex homology H_j(Hom(S_k, S_m)) in degree pi_k - pi_m, exact ranks over QQ, j = 0 (n = 1),
     j = n-2, n-1 (n >= 2), and (--extra) j = n (one step beyond) and the degrees pi_k - pi_m +- (small shifts).

    sage -python R20_hom.py 15_data/brane_A3_w2.json [--modes formal,one] [--skip-D]
"""
import os
import sys
import json
import time
import importlib
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R20_lib as R  # noqa: E402
from sage.all import QQ, matrix  # noqa: E402
LD = importlib.import_module("15_load")
log = R.log


class B:
    def __init__(self, path, mode):
        br = LD.load_brane(path)
        self.br = br
        self.ctx, self.env, self.g, self.ideal = br["ctx"], br["env"], br["g"], br["ideal"]
        self.K = self.ctx.KLRW
        self.P = R.Pieces(self.K, mode)
        self.gr = self.P.gr
        self.mode = mode
        self._D = {}
        self.inc = {}
        for k, S in self.env.items():
            inc = defaultdict(list)
            for U in S.vertices():
                for U2, y in S.d(U).items():
                    inc[U2].append((U, y))
            self.inc[k] = inc

    def D(self, k, U):
        key = (k, U)
        if key in self._D:
            return self._D[key]
        if not U:
            v = (0,) * self.gr.dim
        else:
            v = None
            for U2, x in self.env[k].d(U).items():
                if len(U2) == len(U) - 1:
                    v = R.add(self.D(k, U2), self.gr.vec(x.degree(check_if_homogeneous=True)))
                    break
        self._D[key] = v
        return v

    def placement(self):
        offs = {}
        bad = []
        for (k, m), G in self.g.items():
            n = len(self.ideal[k] - self.ideal[m])
            cs = set()
            for U, row in G.items():
                for U2, x in row.items():
                    if len(U2) - len(U) != n - 1:
                        bad.append(("hdeg", k, m, U, U2))
                    for b, cf in x:
                        dg = self.gr.vec(self.K.term(b, cf).degree(check_if_homogeneous=True))
                        cs.add(R.sub(R.add(dg, self.D(m, U2)), self.D(k, U)))
            if len(cs) != 1:
                bad.append(("offset", k, m, len(cs)))
            offs[(k, m)] = cs.pop()
        root = min(self.ideal, key=lambda k: len(self.ideal[k]))
        pot = {root: (0,) * self.gr.dim}
        first = [km for km in offs if len(self.ideal[km[0]] - self.ideal[km[1]]) == 1]
        ch = True
        while ch:
            ch = False
            for (k, m) in first:
                if k in pot and m not in pot:
                    pot[m] = R.sub(pot[k], offs[(k, m)]); ch = True
                elif m in pot and k not in pot:
                    pot[k] = R.add(pot[m], offs[(k, m)]); ch = True
        for km, c in offs.items():
            if c != R.sub(pot[km[0]], pot[km[1]]):
                bad.append(("potential", km))
        return offs, pot, bad

    # ---------------------------------------------------------------- Hom between the Delta's
    def image_rows(self, s, m, c):
        rows = []
        for w in self.env[m].vertices():
            if len(w) != 1:
                continue
            dw = self.env[m].d(w).get(frozenset())
            if dw is None:
                continue
            for a in self.P.piece(s, self.env[m].state(w), R.sub(c, self.D(m, w))):
                cc = self.P.coords(a * dw)
                if cc:
                    rows.append(cc)
        return rows

    def hom(self, k, m, c, gen=None):
        s0 = self.env[k].state(frozenset())
        t0 = self.env[m].state(frozenset())
        V0 = self.P.piece(s0, t0, c)
        res = dict(dimV0=len(V0))
        if not V0:
            res.update(dimHom=0, dimI0=0)
            if gen is not None:
                res.update(gen_in_piece=False)
            return res
        V0c = [self.P.coords(v) for v in V0]
        Mv, keys0 = R.qmat(V0c)
        assert Mv.rank() == len(V0)
        I0 = self.image_rows(s0, m, c)
        for r in I0:
            assert all(kk in keys0 for kk in r), "image outside the enumerated piece"
        MI0 = R.qmat(I0, dict(keys0))[0] if I0 else None
        rI0 = MI0.rank() if I0 else 0
        # the module-map conditions
        cond = []
        for wp in self.env[k].vertices():
            if len(wp) != 1:
                continue
            y = self.env[k].d(wp).get(frozenset())
            if y is None:
                continue
            s1 = self.env[k].state(wp)
            c1 = R.add(c, self.D(k, wp))
            I1 = self.image_rows(s1, m, c1)
            Y = [self.P.coords(y * v) for v in V0]
            keys1 = {}
            R.qmat(Y + I1, keys1)
            MY = R.qmat(Y, dict(keys1))[0]
            if I1:
                MB = R.qmat(I1, dict(keys1))[0]
                N = MB.right_kernel_matrix()
                cond.append(MY * N.transpose())
            else:
                cond.append(MY)
        if cond:
            big = cond[0]
            for x in cond[1:]:
                big = big.augment(x)
            Ker = big.left_kernel_matrix()
        else:
            Ker = matrix.identity(QQ, len(V0))
        # basis of V0 = one-hot keys (each V0 element is one basis monomial), so V0 coords = keys0 order
        order = sorted(keys0, key=keys0.get)
        Mv_inv = Mv.solve_left  # V0 coords -> combination
        dimKer = Ker.rank()
        res.update(dimI0=rI0, dimKer=dimKer, dimHom=dimKer - rI0)
        if gen is not None:
            gc = self.P.coords(gen)
            inp = all(kk in keys0 for kk in gc)
            res["gen_in_piece"] = inp
            if inp:
                from sage.all import vector
                gv = vector(QQ, [gc.get(kk, 0) for kk in order])
                xs = Mv.solve_left(gv)
                res["gen_is_map"] = Ker.stack(matrix(QQ, [xs])).rank() == Ker.rank()
                res["gen_nonzero_mod_image"] = (MI0.stack(matrix(QQ, [gv])).rank() > rI0) if I0 else (gv != 0)
        return res

    def in_image(self, k, m, x):
        """is x (an element of e_0^k A e_0^m, homogeneous) in the image I0?"""
        cs = self.P.coords(x)
        if not cs:
            return True
        degs = {self.gr.vec(self.K.term(b, cf).degree(check_if_homogeneous=True)) for b, cf in x}
        assert len(degs) == 1
        c = degs.pop()
        I0 = self.image_rows(self.env[k].state(frozenset()), m, c)
        if not I0:
            return False
        M, keys = R.qmat(I0)
        M2, _ = R.qmat(I0 + [cs], dict(keys))
        return M2.rank() == M.rank()

    # ---------------------------------------------------------------- Hom complex
    def X(self, k, m, j, c):
        out = []
        for U in self.env[k].vertices():
            for U2 in self.env[m].vertices():
                if len(U2) != len(U) + j:
                    continue
                for a in self.P.piece(self.env[k].state(U), self.env[m].state(U2),
                                      R.add(R.sub(self.D(k, U), self.D(m, U2)), c)):
                    out.append((U, U2, a))
        return out

    def delta_rank(self, k, m, j, c, t):
        """rank of delta on X_j: f -> d_k f - (-1)^t f d_m (first-then products)"""
        sgn = -1 if t % 2 == 0 else 1
        rows = []
        for (U, U2, a) in self.X(k, m, j, c):
            r = defaultdict(lambda: QQ(0))
            for (Up, y) in self.inc[k].get(U, ()):
                for kk, v in self.P.coords(y * a).items():
                    r[(Up, U2, kk)] += v
            for w, y in self.env[m].d(U2).items():
                for kk, v in self.P.coords(a * y).items():
                    r[(U, w, kk)] += sgn * v
            rows.append({kk: v for kk, v in r.items() if v})
        if not rows:
            return 0, 0
        return R.qmat(rows)[0].rank(), len(rows)

    def homology(self, k, m, j, c):
        n = len(self.ideal[k] - self.ideal[m])
        t = j - n
        r_out, nj = self.delta_rank(k, m, j, c, t)
        r_in, _ = self.delta_rank(k, m, j + 1, c, t + 1)
        return dict(j=j, dimX=nj, rank_out=r_out, rank_in=r_in, H=nj - r_out - r_in)


def main():
    path = sys.argv[1]
    args = sys.argv[2:]
    modes = ["formal", "one"]
    skipD = "--skip-D" in args
    skipC = "--skip-C" in args
    extra = "--extra" in args
    only = None
    fast = "--fast" in args
    for i, a in enumerate(args):
        if a == "--modes":
            modes = args[i + 1].split(",")
        if a == "--pairs":
            only = [tuple(int(x) for x in p.split("->")) for p in args[i + 1].split(",")]
    tag = os.path.basename(path).replace(".json", "").replace("brane_", "")
    out = {}
    for mode in modes:
        t0 = time.time()
        Bm = B(path, mode)
        if fast:
            Bm.P = R.Pieces(Bm.K, mode, fast=True)
        offs, pot, bad = Bm.placement()
        log("== %s [%s]: %d components; placement violations: %s" % (tag, mode, len(Bm.g), bad))
        ks = sorted(Bm.ideal)
        res = {}
        for k in ks:
            for m in ks:
                if k == m or skipC:
                    continue
                n = len(Bm.ideal[k] - Bm.ideal[m]) if Bm.ideal[m] <= Bm.ideal[k] else None
                first = n == 1
                gen = Bm.g[(k, m)][frozenset()][frozenset()] if first else None
                c = R.sub(pot[k], pot[m])
                r = Bm.hom(k, m, c, gen)
                rel = ("adjacent" if first else "below%d" % n) if n else ("above" if Bm.ideal[k] < Bm.ideal[m] else "incomparable")
                r["rel"] = rel
                if first:
                    r["gen_terms"] = len(list(gen))
                    (b, cf), = list(gen)[:1]
                    r["gen"] = "%s * psi%s" % (cf, tuple(b.word()))
                    # minimality: gen / v for each parameter v dividing the coefficient
                    mins = {}
                    if mode == "formal" and len(list(gen)) == 1:
                        for e, cc in cf.iterator_exp_coeff():
                            for nme, a in zip(Bm.gr.names, e):
                                if a and not nme.startswith("x_"):
                                    v = Bm.K.base()(nme)
                                    g2 = Bm.K.term(b, cf // v)
                                    c2 = R.sub(c, Bm.gr.pdeg[nme])
                                    r2 = Bm.hom(k, m, c2, g2)
                                    mins[nme] = (r2.get("gen_is_map"), r2.get("dimHom"))
                    r["divisions"] = mins
                res["%d->%d" % (k, m)] = r
                if r["dimHom"] or first:
                    log("   Hom(D_%d, D_%d) [%s]: dim V0 %d, image %d, Hom %d%s" % (
                        k, m, rel, r["dimV0"], r["dimI0"], r["dimHom"],
                        "" if not first else "; G(0->0) = %s (%d term): map %s, non-zero %s; gen/v is a module map: %s" % (
                            r["gen"], r["gen_terms"], r.get("gen_is_map"), r.get("gen_nonzero_mod_image"),
                            {a: b[0] for a, b in r["divisions"].items()})))
        cnt = Counter((r["rel"], r["dimHom"]) for r in res.values())
        log("SUMMARY Hom [%s]: %s" % (mode, dict(sorted(cnt.items()))))
        # composites
        comp = {}
        for k in ks:
            for m in ks:
                if skipC or not (Bm.ideal[m] < Bm.ideal[k] and len(Bm.ideal[k] - Bm.ideal[m]) == 2):
                    continue
                mids = [l for l in ks if Bm.ideal[m] < Bm.ideal[l] < Bm.ideal[k]]
                xs = [Bm.g[(k, l)][frozenset()][frozenset()] * Bm.g[(l, m)][frozenset()][frozenset()] for l in mids]
                single = [not Bm.in_image(k, m, x) for x in xs]
                tot = sum(xs[1:], xs[0])
                comp["%d->%d" % (k, m)] = dict(mids=mids, each_nonzero=single, sum_zero_mod_image=Bm.in_image(k, m, tot),
                                               sum_zero_exactly=tot.is_zero())
                log("   composite %d->%d via %s: each non-zero mod image %s; sum zero mod image %s; sum zero exactly %s" % (
                    k, m, mids, single, comp["%d->%d" % (k, m)]["sum_zero_mod_image"], tot.is_zero()))
        hc = {}
        if not skipD:
            pairs = sorted((k, m) for k in ks for m in ks if Bm.ideal[m] < Bm.ideal[k])
            if only:
                pairs = [p for p in pairs if p in only]
            for (k, m) in pairs:
                n = len(Bm.ideal[k] - Bm.ideal[m])
                c = R.sub(pot[k], pot[m])
                js = [0] if n == 1 else [n - 2, n - 1]
                if extra:
                    js = js + [n]
                rr = {j: Bm.homology(k, m, j, c) for j in js}
                hc["%d->%d" % (k, m)] = dict(order=n, stored=(k, m) in Bm.g, H={j: v["H"] for j, v in rr.items()},
                                             dims={j: v["dimX"] for j, v in rr.items()})
                log("   Hom complex S_%d -> S_%d (order %d, stored %s): %s" % (
                    k, m, n, (k, m) in Bm.g, "; ".join("raise %d: dim X %d, H %d" % (j, v["dimX"], v["H"]) for j, v in rr.items())))
        out[mode] = dict(hom=res, composites=comp, homcplx=hc, seconds=round(time.time() - t0))
        json.dump(out, open(os.path.join(HERE, "R20_logs", "hom_%s%s.json" % (tag, "_pairs" if only else "")), "w"), indent=1, default=str)
        log("[%s done in %.0fs]" % (mode, time.time() - t0))
    log("DONE")


if __name__ == "__main__":
    main()
