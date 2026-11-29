"""
20 -- Tasks A and C: placement of the pieces of a stored brane, the module maps Delta_k -> Delta_m induced by the
first-order components, Hom(Delta_k, Delta_m) in the degree of the brane for ALL pairs, composites.

    sage -python 20_modmaps.py 15_data/brane_A3_w2.json [--modes formal,one] [--pairs all|adjacent]

Conventions (12_lib / 15): a component U -> U2 is an element of e_U A e_U2 (first-then); for an envelope,
D(U) := D(U) - D(empty) with deg d(U -> U2) = D(U) - D(U2) (20_lib.TwoStack.shift).
Delta_k = H_0(S_k) = A e_0 / sum_{|w|=1} A e_w d_k(w -> 0); e(s) Delta_k = e(s) A e_0 / sum e(s) A e_w d_k(w -> 0).
Hom(Delta_k, Delta_m)_c = { a in (e_0^k Delta_m)_c : d_k(w' -> 0) a = 0 in e_{w'}^k Delta_m for all |w'| = 1 }.
Modes: "formal" = polynomial parameters, exact multidegree c (finite-dim over Q);
       "one"    = parameters 1 (= any non-zero values = the Laurent ring in multidegree c, 20 Lemma 1.1):
                  coordinates (braid, dots); a basis element (braid, dots) is in degree c iff
                  c - deg(braid) - deg(dots) lies in the lattice of parameter degrees (any sign).
"""
import os
import sys
import json
import time
import itertools
import importlib
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("20_lib")
LD = importlib.import_module("15_load")
L12 = importlib.import_module("12_lib")
F = importlib.import_module("15_lib")
log = L.log

from sage.all import matrix, QQ, vector  # noqa: E402


class Space:
    """graded pieces of e(s) A e(t) and coordinates of elements, for one mode"""

    def __init__(self, ctx, mode, max_dots=10):
        self.ctx, self.mode = ctx, mode
        self.K = ctx.KLRW
        self.D = ctx.D
        self.gr = F.Grad(ctx)
        self.max_dots = max_dots
        self.gens = [str(g) for g in self.D.gens()]
        self.pidx = [i for i, g in enumerate(self.gens) if not g.startswith("x_")]
        self._piece = {}
        self._braids = {}

    def vec(self, g):
        if isinstance(g, int) or (hasattr(g, "is_zero") and not hasattr(g, "_vector_")):
            assert g == 0
            return (0,) * self.gr.dim
        return self.gr.vec(g)

    def braids(self, s, t):
        """all klrw basis braids from the state s to the state t (colour-preserving bijections; reduced words of
        braid_from_marked_state, as in 12_lib.braid) -- avoids klrw's braids_by_states, which enumerates every
        braid out of s and is too costly beyond 9 strands"""
        key = (str(s), str(t))
        if key in self._braids:
            return self._braids[key]
        sl = [(x.node, x.is_framing()) for x in s]
        tl = [(x.node, x.is_framing()) for x in t]
        # target labels: position index; source labellings: all colour-preserving matchings
        by = defaultdict(list)
        for i, x in enumerate(tl):
            by[x].append(i)
        groups = defaultdict(list)
        for i, x in enumerate(sl):
            groups[x].append(i)
        assert sorted(by) == sorted(groups) and all(len(by[x]) == len(groups[x]) for x in by)
        out = []
        keys = sorted(groups)
        for choice in itertools.product(*[list(itertools.permutations(by[x])) if not x[1] else [tuple(by[x])] for x in keys]):
            lab = [None] * len(sl)
            for x, perm in zip(keys, choice):
                for i, j in zip(groups[x], perm):
                    lab[i] = j
            word = L.braid_from_marked_state(tuple(lab), tuple(range(len(tl))))
            b = self.K.KLRWBraid._element_constructor_(t, word)
            assert b.left_state() == s
            out.append(b)
        self._braids[key] = out
        return out

    def piece(self, s, t, R):
        """basis of the degree-R part of e(s) A e(t) (R an integer vector), as klrw elements"""
        key = (str(s), str(t), tuple(R))
        if key in self._piece:
            return self._piece[key]
        gr, D = self.gr, self.D
        out = []
        for b in self.braids(s, t):
            Rb = F.vsub(tuple(R), self.vec(self.K.braid_degree(b)))
            if Rb[gr.qi] % 2:
                continue
            nd = Rb[gr.qi] // 2
            if nd < 0:
                continue
            if nd > self.max_dots:
                # never silently truncate a degree piece (completeness of every ansatz of front 20)
                raise RuntimeError("degree piece needs %d dots > max_dots = %d" % (nd, self.max_dots))
            for cm in itertools.combinations_with_replacement(sorted(gr.mult), nd):
                Rp = Rb
                for c in cm:
                    Rp = F.vsub(Rp, gr.ddeg[c])
                e = gr.solve(Rp)
                if e is None:
                    continue
                if self.mode == "formal" and any(x < 0 for x in e):
                    continue
                per = Counter(cm)
                lists = []
                for c, k in sorted(per.items()):
                    vs = ["x_%d_%d" % (c, i + 1) for i in range(gr.mult[c])]
                    lists.append(list(itertools.combinations_with_replacement(vs, k)))
                for combo in itertools.product(*lists):
                    m = gr.pmono(e) if self.mode == "formal" else D.one()
                    for tup in combo:
                        for v in tup:
                            m = m * D(v)
                    out.append(self.K.term(b, m))
        self._piece[key] = out
        return out

    def coords(self, x):
        """dict key -> rational coefficient; mode one: parameters evaluated at 1"""
        out = defaultdict(lambda: QQ(0))
        for b, cf in x:
            w = tuple(b.word())
            for e, c in cf.iterator_exp_coeff():
                if self.mode == "one":
                    e = tuple(a for i, a in enumerate(e) if i not in self.pidx)
                out[(w, tuple(e))] += QQ(c)
        return {k: v for k, v in out.items() if v}


def span_matrix(rows_list, keyidx):
    """list of coordinate dicts -> matrix over QQ (rows), extending keyidx"""
    for r in rows_list:
        for k in r:
            if k not in keyidx:
                keyidx[k] = len(keyidx)
    M = matrix(QQ, len(rows_list), max(len(keyidx), 1), sparse=True)
    for i, r in enumerate(rows_list):
        for k, v in r.items():
            M[i, keyidx[k]] = v
    return M


class BraneModules:
    def __init__(self, path, mode):
        self.br = LD.load_brane(path)
        self.raw = self.br["raw"]
        self.ctx = self.br["ctx"]
        self.env = self.br["env"]
        self.g = self.br["g"]
        self.ideal = self.br["ideal"]
        self.mode = mode
        self.sp = Space(self.ctx, mode)
        self.C = {k: L.TwoStack(e) for k, e in self.env.items()}
        self.ones = {k: [U for U in e.vertices() if len(U) == 1] for k, e in self.env.items()}

    @classmethod
    def from_envs(cls, ctx, envs, mode, sp=None):
        """the same machinery on given envelopes {key: Env} (e.g. one step: {1: S_J', 0: S_J})"""
        self = cls.__new__(cls)
        self.br, self.raw, self.ctx, self.env, self.g, self.ideal = None, None, ctx, dict(envs), {}, {}
        self.mode = mode
        self.sp = sp or Space(ctx, mode)
        self.C = {k: L.TwoStack(e) for k, e in self.env.items()}
        self.ones = {k: [U for U in e.vertices() if len(U) == 1] for k, e in self.env.items()}
        return self

    def D(self, k, U):
        return self.sp.vec(self.C[k].shift(U))

    # ---------------------------------------------------------------- Task A
    def placement(self):
        """for every component and term: |U2| - |U| - (order - 1), and deg(term) - D_k(U) + D_m(U2) (must be one
        constant c_km per component); then consistency of c_km with potentials deg_k"""
        out = {}
        for (k, m), G in sorted(self.g.items()):
            order = len(self.ideal[k] - self.ideal[m])
            hd = Counter()
            cs = set()
            for U, row in G.items():
                for U2, x in row.items():
                    hd[len(U2) - len(U) - (order - 1)] += 1
                    for b, cf in x:
                        el = self.ctx.KLRW.term(b, cf)
                        dg = self.sp.vec(el.degree(check_if_homogeneous=True))
                        cs.add(F.vsub(F.vadd(dg, self.D(m, U2)), self.D(k, U)))
            out[(k, m)] = dict(order=order, hdev=dict(hd), consts=cs)
        # potentials from the first-order components
        pot = {}
        first = [(k, m) for (k, m), r in out.items() if r["order"] == 1]
        root = min(self.ideal, key=lambda k: len(self.ideal[k]))
        pot[root] = (0,) * self.sp.gr.dim
        changed = True
        while changed:
            changed = False
            for (k, m) in first:
                c = next(iter(out[(k, m)]["consts"]))
                if k in pot and m not in pot:
                    pot[m] = F.vsub(pot[k], c)
                    changed = True
                elif m in pot and k not in pot:
                    pot[k] = F.vadd(pot[m], c)
                    changed = True
        bad = []
        for (k, m), r in out.items():
            if len(r["consts"]) != 1 or next(iter(r["consts"])) != F.vsub(pot[k], pot[m]):
                bad.append((k, m))
        return out, pot, bad

    # ---------------------------------------------------------------- H_0 pieces
    def image(self, s, m, R):
        """coordinate dicts spanning sum_{|w|=1} (e(s) A e_w^m)_{R - D_m(w)} d_m(w -> 0)"""
        rows = []
        for w in self.ones[m]:
            dw = self.env[m].d(w).get(frozenset())
            if dw is None:
                continue
            for a in self.sp.piece(s, self.env[m].state(w), F.vsub(R, self.D(m, w))):
                c = self.sp.coords(a * dw)
                if c:
                    rows.append(c)
        return rows

    def hom(self, k, m, c, gen=None):
        """dim Hom(Delta_k, Delta_m) in degree c; if gen (an element of e_0^k A e_0^m) is given, also whether it
        is a module map and whether it is non-zero modulo the image"""
        s0 = self.env[k].state(frozenset())
        t0 = self.env[m].state(frozenset())
        V0 = self.sp.piece(s0, t0, c)
        res = dict(dimV0=len(V0))
        if not V0:
            res.update(dimI0=0, dimHom=0, nV0=0)
            if gen is not None:
                res["gen_in_V0"] = False
            return res
        key0 = {}
        Mv = span_matrix([self.sp.coords(v) for v in V0], key0)
        nkey = len(key0)
        I0 = self.image(s0, m, c)
        for r in I0:
            assert all(kk in key0 for kk in r), "image leaves the enumerated piece (raise max_dots?)"
        rV = Mv.rank()
        rI = span_matrix(I0, dict(key0)).rank() if I0 else 0
        res.update(dimI0=rI, rankV0=rV)
        # the conditions: for each w', y v mod I1(w')
        blocks = []
        for wp in self.ones[k]:
            y = self.env[k].d(wp).get(frozenset())
            if y is None:
                continue
            s1 = self.env[k].state(wp)
            R1 = F.vadd(c, self.D(k, wp))
            key1 = {}
            imgs = [self.sp.coords(y * v) for v in V0]
            I1 = self.image(s1, m, R1)
            span_matrix(imgs + I1, key1)
            A = span_matrix(imgs, dict(key1)) if imgs else None
            B = span_matrix(I1, dict(key1)) if I1 else None
            blocks.append((A, B, len(key1)))
        # kernel of V0 -> prod (V1 / I1): x with x*A in rowspace(B) for all blocks
        # = projection to the first |V0| coordinates of the kernel of [A | B]^T stacked
        if rV != len(V0):
            raise RuntimeError("piece basis not independent")
        nV = len(V0)
        total_extra = sum((B.nrows() if B is not None else 0) for A, B, _ in blocks)
        # unknowns: x (nV) and z_b (rows of each B); equations: x A_b - z_b B_b = 0
        neq = sum(nk for _, _, nk in blocks)
        Mbig = matrix(QQ, nV + total_extra, max(neq, 1), sparse=True)
        eo = 0
        zo = nV
        for A, B, nk in blocks:
            if A is not None:
                for (i, j), v in A.dict().items():
                    Mbig[i, eo + j] = v
            if B is not None:
                for (i, j), v in B.dict().items():
                    Mbig[zo + i, eo + j] = -v
                zo += B.nrows()
            eo += nk
        Kb = Mbig.left_kernel().basis_matrix()
        Kx = Kb.matrix_from_columns(range(nV)) if Kb.nrows() else matrix(QQ, 0, nV)
        dimker = Kx.rank()
        res["dimKer"] = dimker
        res["dimHom"] = dimker - rI
        if gen is not None:
            gc = self.sp.coords(gen)
            # coordinates of gen in the basis V0 (V0 spans its keys)
            inV0 = all(kk in key0 for kk in gc)
            res["gen_in_V0"] = inV0
            if inV0:
                Mv2 = span_matrix([self.sp.coords(v) for v in V0], key0)
                gv = vector(QQ, [gc.get(kk, 0) for kk in sorted(key0, key=key0.get)])
                xs = Mv2.solve_left(gv)
                # module map: xs in span(Kx)
                res["gen_is_map"] = (Kx.stack(matrix(QQ, [xs])).rank() == Kx.rank()) if Kx.nrows() else (xs == 0)
                if I0:
                    MI2 = span_matrix(I0, dict(key0))
                    res["gen_nonzero_mod_image"] = MI2.stack(matrix(QQ, [gv])).rank() > MI2.rank()
                else:
                    res["gen_nonzero_mod_image"] = (gv != 0)
        return res

    def class_mod_image(self, k, m, x):
        """is the element x of e_0^k A e_0^m in the image I0 (degree read from x)?"""
        cs = self.sp.coords(x)
        if not cs:
            return True, 0
        el = None
        degs = set()
        for b, cf in x:
            degs.add(self.sp.vec(self.ctx.KLRW.term(b, cf).degree(check_if_homogeneous=True)))
        assert len(degs) == 1
        c = degs.pop()
        s0 = self.env[k].state(frozenset())
        I0 = self.image(s0, m, c)
        key = {}
        MI = span_matrix(I0 + [cs], key)
        rI = span_matrix(I0, dict(key)).rank() if I0 else 0
        return MI.rank() == rI, len(I0)


def fmt_el(sp, x):
    out = []
    for b, cf in x:
        out.append("%s*psi%s" % (cf, tuple(b.word())))
    return " + ".join(out)


if __name__ == "__main__":
    path = sys.argv[1]
    args = sys.argv[2:]
    modes = ["formal", "one"]
    pairs = "all"
    for i, a in enumerate(args):
        if a == "--modes":
            modes = args[i + 1].split(",")
        if a == "--pairs":
            pairs = args[i + 1]
    tag = os.path.basename(path).replace(".json", "").replace("brane_", "")
    summary = dict(case=tag)
    for mode in modes:
        t0 = time.time()
        B = BraneModules(path, mode)
        log("== %s, mode %s: %d envelopes, %d stored components" % (tag, mode, len(B.env), len(B.g)))
        if mode == modes[0]:
            pl, pot, bad = B.placement()
            nterms_bad = sum(sum(v for d, v in r["hdev"].items() if d != 0) for r in pl.values())
            log("TASK A: homological placement |U2| - |U| = order - 1 violated by %d terms; components with "
                "non-constant or inconsistent degree offset: %s" % (nterms_bad, bad))
            for (k, m), r in sorted(pl.items()):
                log("   S_%d -> S_%d  order %d  |J_k| = %d -> |J_m| = %d  hdev %s  one offset: %s" % (
                    k, m, r["order"], len(B.ideal[k]), len(B.ideal[m]), r["hdev"], len(r["consts"]) == 1))
            summary["placement"] = dict(terms_violating=nterms_bad, inconsistent=[list(x) for x in bad],
                                        potentials={str(k): list(v) for k, v in pot.items()})
        else:
            pl, pot, bad = B.placement()
        res = {}
        ks = sorted(B.ideal)
        for k in ks:
            for m in ks:
                if k == m:
                    continue
                first = (k, m) in B.g and len(B.ideal[k] - B.ideal[m]) == 1
                if pairs == "adjacent" and not first:
                    continue
                c = F.vsub(pot[k], pot[m])
                gen = B.g[(k, m)].get(frozenset(), {}).get(frozenset()) if first else None
                r = B.hom(k, m, c, gen)
                rel = "adjacent" if first else ("below" if B.ideal[m] < B.ideal[k] else ("above" if B.ideal[k] < B.ideal[m] else "incomparable"))
                r.update(rel=rel, dl=len(B.ideal[k]) - len(B.ideal[m]))
                if gen is not None:
                    r["gen"] = fmt_el(B.sp, gen)
                res["%d->%d" % (k, m)] = r
                if r["dimHom"] or first:
                    log("   Hom(D_%d, D_%d) [%s, dl = %d]: dim V0 %d, image %d, Hom %d%s" % (
                        k, m, rel, r["dl"], r["dimV0"], r["dimI0"], r["dimHom"],
                        "" if gen is None else "; G(0->0) = %s: module map %s, non-zero mod image %s" % (
                            r["gen"], r.get("gen_is_map"), r.get("gen_nonzero_mod_image"))))
        # composites (Task C(2)): order-2 pairs
        comp = {}
        for (k, m) in [(k, m) for k in ks for m in ks if B.ideal[m] < B.ideal[k] and len(B.ideal[k] - B.ideal[m]) == 2]:
            mids = [l for l in ks if B.ideal[m] < B.ideal[l] < B.ideal[k]]
            tot = None
            single = []
            for l in mids:
                a = B.g[(k, l)][frozenset()][frozenset()]
                b = B.g[(l, m)][frozenset()][frozenset()]
                x = a * b
                z, nI = B.class_mod_image(k, m, x)
                single.append(not z)
                tot = x if tot is None else tot + x
            ztot, nI = B.class_mod_image(k, m, tot)
            comp["%d->%d" % (k, m)] = dict(mids=mids, single_nonzero_mod_image=single, sum_zero_mod_image=ztot,
                                          sum_zero_exactly=tot.is_zero(), image_size=nI)
            log("   composites S_%d -> S_%d via %s: each non-zero mod image %s; sum = 0 mod image %s; sum = 0 exactly %s" % (
                k, m, mids, single, ztot, tot.is_zero()))
        summary[mode] = dict(hom=res, composites=comp, seconds=round(time.time() - t0))
        nz = Counter((r["rel"], r["dl"], r["dimHom"]) for r in res.values())
        log("SUMMARY %s mode %s: (relation, l_k - l_m, dim Hom) -> number of pairs: %s [%.0fs]" % (
            tag, mode, dict(sorted(nz.items())), time.time() - t0))
        json.dump(summary, open(os.path.join(HERE, "20_data", "modmaps_%s.json" % tag), "w"), indent=1, default=str)
    log("DONE")
