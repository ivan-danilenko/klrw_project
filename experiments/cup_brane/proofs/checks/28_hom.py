"""
28 -- derived functors computed from a stored complex of projectives with idempotents (28_load.MinRes), directly:

    RHom(L, M)      = H( Hom_A(P_., M) ),       Hom_A(A g, M) = g M,  differential  m |-> a m   (a = entry src -> tgt)
    N (x)^L_A L     = H( N (x)_A P_. ),         N (x)_A A g = N g,    differential  n |-> n a

for M = the cup / cap L (klrw's own E-brane module, klrw.simple_module: e_s L spanned by klrw's basis braid s -> cover,
dots acting by 0) and M = A e_u (left projective), N = e_u A (right projective), degree by degree in the internal grading.
All linear algebra exact over Q at a point of (Q^x)^params (parameters 1 = klrw's convention for E-branes; or a random
rational point).  The same code runs on a 22 brane (all g trivial), which is how the minimal resolution is compared with
the brane.  Also: klrw's OWN Hom to an E-brane (KLRWPerfectComplexToEbrane_Homset) applied to the exported state complex
P^st = P (+) Q (28_load.state_complex), minus the contribution of Q -- the adapter of 28_using_minres.md section 1.

    sage -python 28_hom.py FILE [--brane] ebrane [--seed S]                  # Hom(P, L): chain ranks, homology by (t, q)
    sage -python 28_hom.py FILE klrw_ebrane                                  # the same through klrw's interface + adapter
    sage -python 28_hom.py FILE [--brane] proj "W2 2 1 3 2 W2" [--jmin a --jmax b] [--seed S]   # Ext^*(L, A e_u)
    sage -python 28_hom.py FILE [--brane] tor  "W2 2 1 3 2 W2" [--jmin a --jmax b]              # Tor_*(e_u A, L)

Grading conventions (klrw's, 22_load / klrw.simple_module): summand i sits in homological degree h_i with equivariant
degree eq_i (28_load.gradings: cover = 0, entries of degree eq(tgt) - eq(src)); P(s, eq) has x in A e_s in internal
degree deg(x) - eq.  Hom(P_i, M)_j = (g_i M)_{j - eq_i};  (N (x) P_i)_j = (N g_i)_{j + eq_i}.  klrw's link-homology
bigrading of a Hom-to-E-brane class from summand i: (t, q) = (h_i + eq_i, eq_i) (KLRWPerfectComplexToEbrane_Homset).
"""
import os
import sys
import json
import time
import itertools
import importlib
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
LD = importlib.import_module("28_load")
log = LD.log

from sage.all import QQ, ZZ, matrix, RootSystem, LaurentPolynomialRing  # noqa: E402


def rank(rows, ncols):
    """rank over Q of a sparse matrix given as {(r, c): v}"""
    if not rows:
        return 0
    nr = 1 + max(r for r, _ in rows)
    M = matrix(QQ, nr, ncols, rows, sparse=True)
    return M.rank()


# ---------------------------------------------------------------------------------------------------------------------
# the cup / cap L as klrw's E-brane
# ---------------------------------------------------------------------------------------------------------------------

class EBraneModule:
    """klrw's E-brane L = EBrane(omega) of the block: basis braid b_s: s -> cover for each cover state s (klrw's own
    choice, KLRWProjectivesToEBrane_Homset._basis_braids_), the action of a in e_s A e_t on e_t L: the coefficient of
    (b_s, no dots) in a * b_t (klrw's _functor_on_morphism_betweem_projectives_), here over the Laurent ring and then
    evaluated at a point (klrw: parameters 1)."""

    def __init__(self, R):
        from klrw.simple_module import EBrane, KLRWProjectivesToEBrane_Homset
        self.R = R
        C = R.ctx
        Phi = RootSystem(R.cartan)
        lam = Phi.weight_lattice().fundamental_weight(R.node)
        self.ebrane = EBrane(lam)
        H = KLRWProjectivesToEBrane_Homset(C.K, self.ebrane)
        self.basis = dict(H._basis_braids_)   # left state -> braid (right state = klrw's fixed cover)
        self.cover_states = set(self.basis)

    def act(self, a, s, t, pt):
        """a in e_s A e_t (Laurent) acting e_t L -> e_s L: a scalar at the point pt (0 if s or t is not a cover state)"""
        if s not in self.basis or t not in self.basis:
            return QQ(0)
        C = self.R.ctx
        y = C.mul(a, C.basis_el(self.basis[t], C.zero_d))
        v = C.at(y, pt)
        return v.get((self.basis[s], C.zero_d), QQ(0))


def hom_to_ebrane(R, pt, E=None, verbose=True):
    """the complex Hom_A(P_., L) = (+)_i g_i e_{s_i} L; returns chain ranks and homology by (t, q), plus the list of
    summands i at cover states with the scalar by which g_i acts (0 or 1) -- the 'junk' of the state complex."""
    E = E or EBraneModule(R)
    S = R.summands
    rel = [i for i, s in enumerate(S) if s["state"] in E.cover_states]
    gscal = {}
    for i in rel:
        gscal[i] = QQ(1) if S[i]["g"] is None else E.act(S[i]["g"], S[i]["state"], S[i]["state"], pt)
        assert gscal[i] in (0, 1), "g acts on the one-dimensional e_s L by %s, not 0 or 1" % gscal[i]
    live = [i for i in rel if gscal[i] == 1]
    bideg = {i: (S[i]["h"] + S[i]["eq"], S[i]["eq"]) for i in rel}
    chain = defaultdict(int)
    for i in live:
        chain[bideg[i]] += 1
    # differential: entry src (h) -> tgt (h-1) gives Hom(P_tgt, L) -> Hom(P_src, L), m |-> a m
    nonzero = []
    D = defaultdict(dict)
    pos = {}
    for i in live:
        pos[i] = len([k for k in pos if bideg[k] == bideg[i]])
    liveset = set(live)
    for (s, t) in R.raw_entries:
        if s in liveset and t in liveset:
            v = E.act(R.entry(s, t), S[s]["state"], S[t]["state"], pt)
            if v:
                nonzero.append((s, t, v))
                D[(bideg[t], bideg[s])][(pos[s], pos[t])] = v
    # homology by bidegree (the differential raises t by one, keeps q)
    hom = {}
    for bd, n in chain.items():
        out_rank = 0
        in_rank = 0
        nxt = (bd[0] + 1, bd[1])
        prv = (bd[0] - 1, bd[1])
        if (bd, nxt) in D:
            out_rank = rank(D[(bd, nxt)], n)
        if (prv, bd) in D:
            in_rank = rank(D[(prv, bd)], chain[prv])
        hom[bd] = n - out_rank - in_rank
    hom = {k: v for k, v in hom.items() if v}
    return dict(chain=dict(chain), homology=hom, nonzero_differential=len(nonzero), relevant=len(rel),
                junk={i: bideg[i] for i in rel if gscal[i] == 0}, gscal=gscal, by_type=_cover_types(R, live))


def _cover_types(R, live):
    return sorted(set(str(R.summands[i]["type"]) for i in live))


def poly(d):
    Rg = LaurentPolynomialRing(ZZ, 2, ["t", "q"])
    t, q = Rg.gens()
    return sum((n * t ** a * q ** b for (a, b), n in d.items()), Rg.zero())


def klrw_hom_to_ebrane(R, pt=None):
    """klrw's own interface: KLRWPerfectComplexToEbrane_Homset(P^st, EBrane(omega)).homology(); then the adapter:
    subtract the classes of Q = (+)_i A(e_i - g_i)[h_i] (zero differential), i.e. the summands at cover states on
    which g_i acts by 0 on the one-dimensional e_{s_i} L."""
    from klrw.simple_module import KLRWPerfectComplexToEbrane_Homset
    cx, posn, mdeg = R.state_complex()
    E = EBraneModule(R)
    H = KLRWPerfectComplexToEbrane_Homset(cx, E.ebrane)
    hom = H.homology(base_ring=QQ)
    raw = {(int(gr[0]), int(gr[1])): g.ngens() for gr, g in hom.items() if g.ngens()}
    chain = {(int(gr[0]), int(gr[1])): len(rk) for gr, rk in H._relevant_indices_.items()}
    direct = hom_to_ebrane(R, pt or R.ctx.point(), E)
    junk = defaultdict(int)
    for i, bd in direct["junk"].items():
        junk[bd] += 1
    corrected = {k: raw.get(k, 0) - junk.get(k, 0) for k in set(raw) | set(junk)}
    return dict(klrw_chain=chain, klrw_homology=raw, junk=dict(junk),
                corrected={k: v for k, v in corrected.items() if v}, direct=direct["homology"])


# ---------------------------------------------------------------------------------------------------------------------
# A e_u and e_u A, degree by degree
# ---------------------------------------------------------------------------------------------------------------------

class GradedHom:
    """bases of e_s A e_u (left = s) by internal degree: klrw basis braids (one per colour-preserving bijection, klrw's
    canonical reduced word) times dot monomials at the left state"""

    def __init__(self, ctx):
        self.C = ctx
        self._braids = {}
        self._basis = {}
        self.bs = ctx.K.braid_set()

    def braids(self, s, u):
        key = (s, u)
        if key not in self._braids:
            S, U = list(s), list(u)
            groups = defaultdict(lambda: ([], []))
            for i, nd in enumerate(S):
                groups[nd][0].append(i)
            for j, nd in enumerate(U):
                groups[nd][1].append(j)
            fixed, free = {}, []
            for nd, (a, b) in groups.items():
                assert len(a) == len(b), "states of different content"
                if nd.is_framing():
                    fixed.update(zip(a, b))      # red strands never cross
                else:
                    free.append((a, b))
            out = []
            for perms in itertools.product(*[itertools.permutations(b) for a, b in free]):
                mp = dict(fixed)
                for (a, _), pb in zip(free, perms):
                    mp.update(zip(a, pb))
                br = self.bs.braid_by_extending_permutation(u, mp)
                assert br.left_state() == s and br.right_state() == u
                out.append(br)
            self._braids[key] = out
        return self._braids[key]

    def basis(self, s, u, d):
        """list of keys (braid, dexp) of degree d in e_s A e_u"""
        key = (s, u, d)
        if key not in self._basis:
            C = self.C
            out = []
            n = len(C.DN)
            for b in self.braids(s, u):
                r = d - int(C.braid_degree(b).ordinary_grading())
                if r < 0 or r % 2:
                    continue
                for comb in itertools.combinations_with_replacement(range(n), r // 2):
                    de = [0] * n
                    for c in comb:
                        de[c] += 1
                    out.append((b, tuple(de)))
            self._basis[key] = out
        return self._basis[key]


ADAPTER = {}


def ext_to_projective(R, u_text, jmin, jmax, pt, side="left", verbose=True):
    """side = 'left':  H^h( Hom_A(P_., A e_u) )_j  = Ext^h(L, A e_u)_j   (Hom(P_i, A e_u)_j = (g_i A e_u)_{j - eq_i});
       side = 'right': H_h( e_u A (x)_A P_. )_j    = Tor_h(e_u A, L)_j    ((e_u A g_i)_{j + eq_i}).
    Returns {j: {h: dim}} (only non-zero), and the chain dimensions."""
    C = R.ctx
    u = C.state(u_text)
    GH = GradedHom(C)
    S = R.summands
    out = {}
    chains = {}
    for j in range(jmin, jmax + 1):
        t0 = time.time()
        sp = {}
        for i, s in enumerate(S):
            if side == "left":
                d = j - s["eq"]
                sp[i] = GH.basis(s["state"], u, d)
            else:
                d = j + s["eq"]
                sp[i] = GH.basis(u, s["state"], d)
        idx = {i: {k: n for n, k in enumerate(sp[i])} for i in sp}
        offs = {}
        amb = {}
        for h in sorted(R.by_h):
            o = 0
            for i in R.by_h[h]:
                offs[i] = o
                o += len(sp[i])
            amb[h] = o
        # G_h: block diagonal matrix of the idempotents (identity blocks for g = e) on the ambient C^h = (+) e_s A e_u
        Grows = defaultdict(dict)
        for i, s in enumerate(S):
            if not sp[i]:
                continue
            for c, key in enumerate(sp[i]):
                if s["g"] is None:
                    Grows[s["h"]][(offs[i] + c, offs[i] + c)] = QQ(1)
                    continue
                y = C.basis_el(*key)
                z = C.at(C.mul(s["g"], y) if side == "left" else C.mul(y, s["g"]), pt)
                for k, v in z.items():
                    assert k in idx[i], "product leaves the enumerated basis: %s" % (k,)
                    Grows[s["h"]][(offs[i] + idx[i][k], offs[i] + c)] = v
        # Delta: the ambient differential on basis vectors (left: Hom(P_tgt) -> Hom(P_src), y |-> a y;
        # right: e_u P_src -> e_u P_tgt, y |-> y a), indexed by the homological degree of the domain
        Drows = defaultdict(dict)
        for (s, t) in R.raw_entries:
            dom, cod = (t, s) if side == "left" else (s, t)
            if not sp[dom] or not sp[cod]:
                continue
            a = R.entry(s, t)
            hd = S[dom]["h"]
            for c, key in enumerate(sp[dom]):
                y = C.basis_el(*key)
                z = C.at(C.mul(a, y) if side == "left" else C.mul(y, a), pt)
                for k, v in z.items():
                    assert k in idx[cod], "product leaves the enumerated basis: %s" % (k,)
                    kk = (offs[cod] + idx[cod][k], offs[dom] + c)
                    Drows[hd][kk] = Drows[hd].get(kk, QQ(0)) + v
        hs = sorted(R.by_h)
        step = 1 if side == "left" else -1      # degree of the codomain of Delta_h is h + step
        Gm = {h: matrix(QQ, amb[h], amb[h], Grows[h], sparse=True) for h in hs}
        Dm = {h: matrix(QQ, amb.get(h + step, 0), amb[h], {k: v for k, v in Drows[h].items() if v}, sparse=True)
              for h in hs}
        rG = {h: Gm[h].rank() if amb[h] else 0 for h in hs}
        rDG = {h: (Dm[h] * Gm[h]).rank() if amb[h] and amb.get(h + step, 0) else 0 for h in hs}
        rD = {h: Dm[h].rank() if amb[h] and amb.get(h + step, 0) else 0 for h in hs}
        # consistency: Delta maps im G into im G and kills ker G (entries lie in g_src A g_tgt): G Delta G = Delta G,
        # Delta (1 - G) = 0
        for h in hs:
            if amb[h] and amb.get(h + step, 0):
                assert Gm[h + step] * Dm[h] * Gm[h] == Dm[h] * Gm[h]
                assert Dm[h] * Gm[h] == Dm[h], "the differential does not vanish on ker g"
            if amb.get(h + step, 0) and amb.get(h + 2 * step, 0) and amb[h]:
                assert (Dm[h + step] * Dm[h]).is_zero(), "d^2 != 0 on the Hom complex"
        dims, dims_st, junk = {}, {}, {}
        for h in hs:
            dims[h] = rG[h] - rDG[h] - rDG.get(h - step, 0)
            dims_st[h] = amb[h] - rD[h] - rD.get(h - step, 0)
            junk[h] = amb[h] - rG[h]
        chains[j] = {h: rG[h] for h in hs if rG[h]}
        nz = {h: v for h, v in dims.items() if v}
        nz_st = {h: v for h, v in dims_st.items() if v}
        nz_junk = {h: v for h, v in junk.items() if v}
        assert all(v >= 0 for v in dims.values())
        adapter_ok = all(dims_st[h] == dims[h] + junk[h] for h in hs)
        ADAPTER[j] = dict(state_complex=nz_st, junk=nz_junk, ok=adapter_ok)
        if nz:
            out[j] = nz
        if verbose:
            log("  j = %3d: chain dims %s -> homology %s | state complex P^st: %s = P %s + Q %s: %s [%.1fs, %d products]" % (
                j, chains[j], nz, nz_st, nz, nz_junk, "OK" if adapter_ok else "MISMATCH", time.time() - t0, C.nprod))
        if C.nprod > 150000:
            C.clear_caches()
    return out, chains


if __name__ == "__main__":
    path = sys.argv[1]
    args = sys.argv[2:]
    brane = "--brane" in args
    seed = int(args[args.index("--seed") + 1]) if "--seed" in args else None
    R = LD.load(path, brane=brane)
    log("%s: %s" % (os.path.basename(path), json.dumps(R.stats())))
    gr = R.gradings()
    assert not (gr["inhomogeneous"] or gr["missing"] or gr["inconsistent"] or gr["linearity_violations"] or gr["brane_eq_mismatch"]), gr
    pt = R.ctx.point(seed=seed)
    log("parameter point: %s" % ("all 1" if seed is None else dict(zip(R.ctx.PN, [str(x) for x in pt]))))
    mode = [a for a in args if a in ("ebrane", "klrw_ebrane", "proj", "tor")][0]
    if mode == "ebrane":
        t0 = time.time()
        res = hom_to_ebrane(R, pt)
        log("Hom(P, L) [L = klrw E-brane]: %d summands at cover states, %d with g L != 0 (types %s); chain ranks by (t,q) %s; "
            "non-zero differential entries %d; homology %s = %s [%.1fs]" % (
                res["relevant"], sum(res["chain"].values()), res["by_type"], dict(sorted(res["chain"].items())),
                res["nonzero_differential"], dict(sorted(res["homology"].items())), poly(res["homology"]), time.time() - t0))
        log("summands at cover states killed by g (junk of the state complex): %d" % len(res["junk"]))
    elif mode == "klrw_ebrane":
        t0 = time.time()
        res = klrw_hom_to_ebrane(R)
        log("klrw KLRWPerfectComplexToEbrane_Homset on P^st: chain ranks %s, homology %s = %s" % (
            dict(sorted(res["klrw_chain"].items())), dict(sorted(res["klrw_homology"].items())), poly(res["klrw_homology"])))
        log("adapter: classes of Q (g acts by 0 at a cover state) %s; corrected %s = %s; direct Hom(P, L) %s; equal: %s [%.1fs]" % (
            dict(sorted(res["junk"].items())), dict(sorted(res["corrected"].items())), poly(res["corrected"]),
            poly(res["direct"]), res["corrected"] == res["direct"], time.time() - t0))
    else:
        u = args[args.index(mode) + 1]
        jmin = int(args[args.index("--jmin") + 1]) if "--jmin" in args else None
        jmax = int(args[args.index("--jmax") + 1]) if "--jmax" in args else None
        N = R.length() // 2
        if jmin is None:
            jmin = -2 * N - 4 if mode == "proj" else -4
        if jmax is None:
            jmax = -2 * N + 4 if mode == "proj" else 4
        t0 = time.time()
        res, chains = ext_to_projective(R, u, jmin, jmax, pt, side="left" if mode == "proj" else "right")
        log("%s at u = %s, j in [%d, %d]: non-zero only at %s; total chain dimension %d; adapter P^st = P + Q at every j: "
            "%s [%.1fs, %d klrw products]" % (
                "Ext^h(L, A e_u)_j" if mode == "proj" else "Tor_h(e_u A, L)_j", u, jmin, jmax,
                {j: v for j, v in res.items()}, sum(sum(c.values()) for c in chains.values()),
                all(a["ok"] for a in ADAPTER.values()), time.time() - t0, R.ctx.nprod))
        if "--json" in args:
            outp = args[args.index("--json") + 1]
            rec = dict(file=path, kind=R.kind, mode=mode, u=u, jmin=jmin, jmax=jmax, point=[str(x) for x in pt],
                       homology={str(j): v for j, v in res.items()}, chains={str(j): c for j, c in chains.items()},
                       adapter={str(j): dict(a, state_complex={str(h): v for h, v in a["state_complex"].items()},
                                             junk={str(h): v for h, v in a["junk"].items()}) for j, a in ADAPTER.items()},
                       seconds=time.time() - t0, klrw_products=R.ctx.nprod)
            with open(outp, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
