"""
15 -- the WHOLE cup brane in the normal form N (all orders), with one fixed chain per envelope, by the
degree-principle builder of 15_lib: first-order components (chain-map condition), signs fixed on the
incomparable squares, then the higher components from the Massey equation
        d_k g_km + g_km d_m = - sum_{J_m < J_l < J_k} g_kl g_lm          (direct products, exact check)
in increasing order.  Root support (09 Obs. 6.2) checked on every nested pair.

    python3 15_brane.py A3_w2            (chains of 10's data via 12_data.CaseInfo: A3_w2, D4_w1, A4_w2, D4_w3)
    python3 15_brane.py A 5 2            (canonical chains: left = J by index, right = P - J by decreasing index)
    options: --maxorder K (default all), --tag NAME

Output: 15_data/brane_<tag>.json: components {"k->m": record}; 15_logs/ (stdout).
"""
import os
import sys
import json
import time
import random
import importlib
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
F = importlib.import_module("15_lib")
L = F.L
FG = importlib.import_module("12_full")
U12 = importlib.import_module("12_unique")
log = L.log
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "15_data")


def is_positive_root(ct, P, elems):
    from sage.all import RootSystem
    R = RootSystem(ct).root_lattice()
    al = R.simple_roots()
    v = sum((al[P.colour[q]] for q in elems), R.zero())
    return v in set(R.positive_roots())


class Brane:
    def __init__(self, args):
        if len(args) == 1:
            DA = importlib.import_module("12_data")
            ci = DA.CaseInfo(args[0])
            self.P = ci.P
            self.ideal = dict(ci.ideal)
            self.chain = {k: (list(ci.chain[k][0][:ci.chain[k][1]]), list(reversed(ci.chain[k][0][ci.chain[k][1]:])))
                          for k in ci.chain}
            self.name = args[0]
        else:
            t, rank, node = args[0], int(args[1]), int(args[2])
            P = L.Poset.minuscule(t, rank, node)
            self.P = P
            ideals = sorted(P.ideals(), key=lambda J: (len(J), sorted(P.index[q] for q in J)))
            self.ideal = {i: J for i, J in enumerate(ideals)}
            self.chain = {i: (P.linext(J), list(reversed(P.linext(frozenset(P.elems) - J)))) for i, J in self.ideal.items()}
            self.name = "%s%d_w%d" % (t, rank, node)
        self.ctx = L.Ctx(self.P)
        self.gr = F.Grad(self.ctx)
        self.env = {k: L.Env(self.ctx, *self.chain[k]) for k in self.ideal}
        self.vdeg = {k: F.VDeg(self.env[k], self.gr) for k in self.ideal}
        self.g = {}           # (k, m) -> map dict U -> {U2: element}
        self.off = {}         # (k, m) -> offset vector
        self.info = {}
        self.linker = ("in", "src")
        self.conventions = ["in,src", "in,sigma", "in,src,avail", "out,src", "out,sigma", "mono", "none"]

    def first_offset(self, k, m):
        """offset of the first-order component S_k -> S_m from the (i) monomial of 12's normalisation
        (FullGen with the default chains of the step); returns (offset, lambda exponent dict)"""
        P, ctx = self.P, self.ctx
        (p,) = tuple(self.ideal[k] - self.ideal[m])
        st = L.StepData(ctx, self.ideal[m], p)
        g = FG.FullGen(st)
        srcs = list(st.S.vertices())
        g.setup(srcs if len(srcs) <= 256 else random.Random(1).sample(srcs, 256))
        lam = U12.predicted(st)["lam"] if g.unique_colour else g.lam_mu()[0]
        for n, v in g.norm.items():
            lam *= ctx.D(n) ** v
        S, T = self.env[k], self.env[m]
        U0 = frozenset()
        b0 = L.braid(S, U0, T, U0, None)
        el = ctx.KLRW.term(b0, lam)
        off = self.gr.vec(el.degree(check_if_homogeneous=True))
        return off, lam

    def solve_first(self, k, m):
        P = self.P
        (p,) = tuple(self.ideal[k] - self.ideal[m])
        S, T = self.env[k], self.env[m]
        off, lam = self.first_offset(k, m)
        t0 = time.time()
        pb = F.Problem(self.ctx, S, T, {p}, 0, off, gr=self.gr, degS=self.vdeg[k], degT=self.vdeg[m], verbose=False,
                       linker=self.linker)
        k0 = pb.index_of(frozenset(), frozenset())
        pb.assemble()
        x, ker = F.solve_mod_p(len(pb.coords), pb.cols, fixed={k0: 1}, verbose=False)
        if x is None:
            log("S_%d -> S_%d (p=%s): NO N-representative with (i) monomial %s" % (k, m, p, lam))
            return None
        xq = [F.lift(v) for v in x]
        M = F.to_map(pb, xq)
        n, fails = L.check_all(Two(S, T), lambda U: M.get(U, {}))
        self.g[(k, m)] = M
        self.off[(k, m)] = off
        nt = sum(1 for _ in F.map_coords(lambda U: M.get(U, {}), S.vertices()))
        self.info[(k, m)] = dict(order=1, movers=[p], coords=len(pb.coords), kernel=ker, terms=nt,
                                 exact="%d/%d" % (n - len(fails), n), lam=str(lam), seconds=round(time.time() - t0, 1))
        log("S_%d -> S_%d (p=%s): M_N %d, kernel %d, %d terms, exact %d/%d [%.1fs]" % (
            k, m, p, len(pb.coords), ker, nt, n - len(fails), n, time.time() - t0))
        return M

    def product(self, A, B, srcs):
        out = {}
        for U in srcs:
            acc = {}
            for u, a in A.get(U, {}).items():
                for w, b in B.get(u, {}).items():
                    x = a * b
                    acc[w] = acc[w] + x if w in acc else x
            acc = {w: x for w, x in acc.items() if not x.is_zero()}
            if acc:
                out[U] = acc
        return out

    def fix_signs(self):
        """incomparable squares k -> l1 -> m, k -> l2 -> m: g g + g g = 0 up to component signs"""
        rows = []
        var = {}

        def v(key):
            if key not in var:
                var[key] = len(var)
            return var[key]
        sq = []
        for (k, m) in self.pairs_of_order(2):
            mids = [l for l in self.ideal if self.ideal[m] < self.ideal[l] < self.ideal[k]]
            if len(mids) != 2:
                continue
            l1, l2 = mids
            S = self.env[k]
            P1 = self.product(self.g[(k, l1)], self.g[(l1, m)], S.vertices())
            P2 = self.product(self.g[(k, l2)], self.g[(l2, m)], S.vertices())
            r = ratio_maps(P1, P2)
            how = "proportional"
            if r not in (1, -1):
                # not proportional: decide the relative sign by solvability of d g + g d = -(P1 -/+ P2)
                # in the full polynomial hom space of the degree
                ok = {}
                for sgn in (1, -1):
                    X = add_maps(P1, P2, sgn)
                    ok[sgn] = self.solvable(k, m, X, F.vadd(self.off[(k, l1)], self.off[(l1, m)]))
                how = "by solvability %s" % ok
                if ok[1] and not ok[-1]:
                    r = -1
                elif ok[-1] and not ok[1]:
                    r = 1
            sq.append(((k, l1, l2, m), r, how))
            if r in (1, -1):
                rows.append(([v((k, l1)), v((l1, m)), v((k, l2)), v((l2, m))], 0 if r == -1 else 1))
        log("incomparable squares: %s" % [(s_, str(r), h) for s_, r, h in sq])
        if not rows:
            return sq
        from sage.all import GF, matrix, vector
        A = matrix(GF(2), len(rows), len(var), {(i, c): 1 for i, (cs, _) in enumerate(rows) for c in cs}, sparse=True)
        b = vector(GF(2), [r for _, r in rows])
        sol = A.solve_right(b)
        flips = [key for key, i in var.items() if sol[i] == 1]
        for key in flips:
            self.g[key] = {U: {w: -x for w, x in row.items()} for U, row in self.g[key].items()}
        log("component signs flipped: %s" % flips)
        return sq

    def solvable(self, k, m, X, off):
        movers = self.ideal[k] - self.ideal[m]
        S, T = self.env[k], self.env[m]
        pb = F.Problem(self.ctx, S, T, movers, len(movers) - 1, off, gr=self.gr, degS=self.vdeg[k], degT=self.vdeg[m],
                       verbose=False, mono=False, xin5=False)
        pb.assemble()
        rhs = pb.rhs_vector(X)
        x, ker = F.solve_mod_p(len(pb.coords), pb.cols, rhs={r: (-int(v)) % F.PRIME for r, v in rhs.items()}, verbose=False)
        return x is not None

    def pairs_of_order(self, o):
        out = []
        for k in self.ideal:
            for m in self.ideal:
                if self.ideal[m] < self.ideal[k] and len(self.ideal[k] - self.ideal[m]) == o:
                    out.append((k, m))
        return sorted(out)

    def solve_higher(self, k, m):
        P = self.P
        movers = self.ideal[k] - self.ideal[m]
        o = len(movers)
        S, T = self.env[k], self.env[m]
        mids = [l for l in self.ideal if self.ideal[m] < self.ideal[l] < self.ideal[k]
                and (k, l) in self.g and (l, m) in self.g]
        t0 = time.time()
        X = {}
        offs = set()
        for l in mids:
            Pl = self.product(self.g[(k, l)], self.g[(l, m)], S.vertices())
            if Pl:
                offs.add(F.vadd(self.off[(k, l)], self.off[(l, m)]))
            for U, row in Pl.items():
                for w, x in row.items():
                    X.setdefault(U, {})
                    X[U][w] = X[U][w] + x if w in X[U] else x
        X = {U: {w: x for w, x in row.items() if not x.is_zero()} for U, row in X.items()}
        X = {U: row for U, row in X.items() if row}
        root = is_positive_root(P.ct, P, movers)
        rec = dict(order=o, movers=sorted(movers, key=lambda z: int(z[1:])), mids=mids, root=root,
                   rhs_terms=sum(1 for _ in F.map_coords(lambda U: X.get(U, {}), S.vertices())))
        if not X:
            rec.update(zero=True, note="sum of lower products vanishes")
            self.info[(k, m)] = rec
            log("order %d S_%d -> S_%d movers %s root %s: lower products vanish -> g = 0" % (o, k, m, rec["movers"], root))
            return None
        assert len(offs) == 1, offs
        off = offs.pop()
        tried = []
        best = None
        for conv in self.conventions:
            kw = dict(mono=conv != "none", xin5=conv not in ("mono", "none"),
                      linker=tuple(conv.split(",")) if conv not in ("mono", "none") else ("in", "src"))
            pb = F.Problem(self.ctx, S, T, movers, o - 1, off, gr=self.gr, degS=self.vdeg[k], degT=self.vdeg[m],
                           verbose=False, **kw)
            pb.assemble()
            rhs = pb.rhs_vector(X)
            x, ker = F.solve_mod_p(len(pb.coords), pb.cols, rhs={r: (-int(v)) % F.PRIME for r, v in rhs.items()}, verbose=False)
            tried.append((conv, len(pb.coords), None if x is None else ker))
            if x is not None and (best is None or (best[2] > 0 and ker == 0)):
                best = (conv, pb, ker, x)
            if x is not None and ker == 0:
                break
        rec.update(conventions_tried=tried)
        if best is not None:
            conv, pb, ker, x = best
            rec.update(convention=conv)
        else:
            ker = None
        rec.update(coords=len(pb.coords), kernel=ker)
        if best is None:
            rec.update(solution=None)
            self.info[(k, m)] = rec
            log("order %d S_%d -> S_%d movers %s root %s: NO solution in M_N (%d coords) [%.1fs]" % (
                o, k, m, rec["movers"], root, len(pb.coords), time.time() - t0))
            return None
        xq = [F.lift(v) for v in x]
        M = F.to_map(pb, xq)
        # exact check of the Massey equation
        bad = 0
        for U in S.vertices():
            acc = defaultdict(lambda: self.ctx.zero)
            for u, a in S.d(U).items():
                for w, b in M.get(u, {}).items():
                    acc[w] += a * b
            for u, a in M.get(U, {}).items():
                for w, b in T.d(u).items():
                    acc[w] += a * b
            for w, x_ in X.get(U, {}).items():
                acc[w] += x_
            bad += any(not y.is_zero() for y in acc.values())
        nt = sum(1 for _ in F.map_coords(lambda U: M.get(U, {}), S.vertices()))
        rec.update(terms=nt, exact_fail_sources=bad, seconds=round(time.time() - t0, 1))
        self.info[(k, m)] = rec
        if nt:
            self.g[(k, m)] = M
            self.off[(k, m)] = off
        log("order %d S_%d -> S_%d movers %s root %s: convention %s (tried %s), kernel %d, %d terms, Massey exact fails at %d sources [%.1fs]" % (
            o, k, m, rec["movers"], root, rec["convention"], tried, ker, nt, bad, time.time() - t0))
        return M


class Two:
    def __init__(self, S, T):
        self.S, self.T = S, T
        self.ctx = S.ctx


def add_maps(A, B, sgn=1):
    out = {}
    for U in set(A) | set(B):
        row = dict(A.get(U, {}))
        for w, x in B.get(U, {}).items():
            row[w] = row[w] + sgn * x if w in row else sgn * x
        row = {w: x for w, x in row.items() if not x.is_zero()}
        if row:
            out[U] = row
    return out


def ratio_maps(A, B):
    ca = F.map_coords(lambda U: A.get(U, {}), set(A) | set(B))
    cb = F.map_coords(lambda U: B.get(U, {}), set(A) | set(B))
    if not ca and not cb:
        return 0
    if set(ca) != set(cb):
        return None
    rs = set(ca[k] / cb[k] for k in ca)
    return rs.pop() if len(rs) == 1 else None


def main():
    opts = sys.argv[1:]
    valued = {"--maxorder", "--tag", "--linker"}
    args = [a for i, a in enumerate(opts) if not a.startswith("--") and not (i and opts[i - 1] in valued)]
    maxo = int(opts[opts.index("--maxorder") + 1]) if "--maxorder" in opts else 99
    B = Brane(args)
    if "--linker" in opts:
        B.linker = tuple(opts[opts.index("--linker") + 1].split(","))
    tag = opts[opts.index("--tag") + 1] if "--tag" in opts else B.name
    P = B.P
    log("== brane %s: %s; kL %d kR %d; %d envelopes" % (tag, " ".join("%s:c%d" % (q, P.colour[q]) for q in P.elems), P.kL, P.kR, len(B.ideal)))
    for k in sorted(B.ideal):
        log("   S_%d: J = %s, chains %s" % (k, sorted(B.ideal[k], key=lambda z: int(z[1:])), B.chain[k]))
    for (k, m) in B.pairs_of_order(1):
        B.solve_first(k, m)
    sq = B.fix_signs()
    maxord = max(len(J) for J in B.ideal.values())
    for o in range(2, min(maxo, maxord) + 1):
        for (k, m) in B.pairs_of_order(o):
            B.solve_higher(k, m)
    # output
    comps = {}
    for (k, m), rec in sorted(B.info.items()):
        r = dict(rec)
        r["k"], r["m"] = k, m
        if (k, m) in B.g:
            S, T = B.env[k], B.env[m]
            G = B.g[(k, m)]
            r["terms_list"] = F.map_records(B.ctx, S, T, lambda U: G.get(U, {}), S.vertices(), B.ideal[k] - B.ideal[m])
        comps["%d->%d" % (k, m)] = r
    out = dict(format="15_brane v1 (see proofs/15_gluing_data.md section 1)", tag=tag, case=B.name,
               cartan=P.ct, kL=P.kL, kR=P.kR, elements=[[q, P.colour[q]] for q in P.elems],
               less=sorted([list(x) for x in P.less]), ideals={str(k): sorted(J) for k, J in B.ideal.items()},
               chains={str(k): [B.chain[k][0], B.chain[k][1]] for k in B.chain},
               squares=[[list(s_), str(r), h] for s_, r, h in sq], linker=list(B.linker), components=comps)
    path = os.path.join(OUT, "brane_%s.json" % tag)
    with open(path, "w") as f:
        json.dump(out, f, default=str)
    log("saved %s" % path)
    # summary: support vs roots
    cnt = Counter()
    for (k, m), rec in B.info.items():
        if rec["order"] < 2:
            continue
        nz = (k, m) in B.g
        cnt[(rec["order"], "root" if rec["root"] else "non-root", "nonzero" if nz else "zero")] += 1
    log("SUPPORT (order, root?, zero?): %s" % dict(cnt))


if __name__ == "__main__":
    main()
