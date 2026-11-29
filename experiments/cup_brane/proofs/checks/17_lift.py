"""
17 -- the rightward edge by LOCAL LIFTING (any number of twins, with or without free linker).

An anti-chain map R : C_L -> C_R (d_L R + R d_R = 0, components I -> K, |K| = |I| + 1) is built source by source in
increasing |I|: at the source I the unknowns are the components R(I -> K) and the equations are the components I -> L
(|L| = |I|) of  d_L R + R d_R = 0, whose d_L R part is known from the lower sources.  Levels 0..joint are solved
jointly (this decides the normalisation: the bare move empty -> {m} has the fixed coefficient nu), the higher levels one
source at a time (a local linear system: the lifting property of a resolution; if C_R were not exact there, the local
system would be inconsistent and the script says so).

Ansatz per component (local, complete in its class): every colour-preserving STRAND-MONOTONE bijection (a strand that is
up at the source stays up), the klrw basis braid of the bijection (fast.braid_for), every monomial of the degree
(06_lib.monomials_of_degree), optional cap on the number of dots.  Solutions: mod-p search with sparsification
(17_sparse), exact rational re-solve on the support; the final R is re-checked over QQ by direct composition.

    python3 17_lift.py TYPE RANK RED WORD nu=<monomial> [joint=1] [maxdots=3] [--store] [sample=<n>]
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
L = importlib.import_module("17_lib")
SP = importlib.import_module("17_sparse")
T = importlib.import_module("16_lib")
L6 = importlib.import_module("06_lib")
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from fast import braid_for          # noqa: E402
log = L.log


def coords(el):
    out = {}
    for braid, coeff in el:
        for exp, c in coeff.iterator_exp_coeff():
            out[(braid.word(), exp)] = c
    return out


def dotdeg(mon):
    return sum(e for v, e in zip(mon.parent().gens(), mon.exponents()[0]) if str(v).startswith("x_"))


class Lifter:
    def __init__(self, st, nu="1", maxdots=3, monotone=True, moving=None, allowed=None):
        """moving: if given, a set of slots; only bijections fixing every other slot are allowed (structured ansatz)"""
        self.st = st
        self.S = st.S
        self.nu = nu
        self.maxdots = maxdots
        self.monotone = monotone
        self.moving = None if moving is None else set(moving)
        self.allowed = allowed           # optional filter (I, sigma, K) -> bool (role ansatz)
        self.kernel = 0                  # total kernel dimension of the local systems (mod p)
        self.off = st.o_R + st.mdeg(nu)
        m = st.m
        S = self.S
        self.classes = defaultdict(list)
        for s in range(1, m + 1):
            self.classes[S.col(s)].append(s)
        self.R = {}
        self._bij = None

    def bijections(self):
        if self._bij is None:
            cls = list(self.classes.values())
            out = []
            for perms in itertools.product(*[itertools.permutations(c) for c in cls]):
                sig = [0] * self.st.m
                for c, p in zip(cls, perms):
                    for a, b in zip(c, p):
                        sig[a - 1] = b
                if self.moving is not None and any(sig[s - 1] != s for s in range(1, self.st.m + 1) if s not in self.moving):
                    continue
                out.append(tuple(sig))
            self._bij = out
        return self._bij

    def unknowns(self, I):
        """list of (K, element) for the source I"""
        S, st, m = self.S, self.st, self.st.m
        out = []
        n = len(I)
        for sig in self.bijections():
            img = frozenset(sig[s - 1] for s in I)
            if self.monotone:
                rest = [t for t in range(1, m + 1) if t not in img]
                Ks = [img | {t} for t in rest]
            else:
                Ks = [frozenset(c) for c in itertools.combinations(range(1, m + 1), n + 1)]
            for K in Ks:
                if m not in K:
                    continue
                if self.allowed is not None and not self.allowed(frozenset(I), sig, K):
                    continue
                _, _, braid = braid_for(S.cube, frozenset(I), K, sig)
                deg = S.deg(I) - S.deg(K) + self.off - S.KLRW.braid_degree(braid)
                for mon in S.monomials_of_degree(deg):
                    if dotdeg(mon) <= self.maxdots:
                        out.append((K, S.KLRW.term(braid, mon)))
        return out

    def known_part(self, I):
        """sum_j d_L(I -> I - j) R(I - j -> L): dict L -> element"""
        O = self.st.O
        acc = defaultdict(lambda: O.zero)
        for J, a in O.dL(I).items():
            for Lv, b in self.R.get(J, {}).items():
                acc[Lv] += a * b
        return acc

    def build(self, sources, fix_bare=False):
        """the linear system for the unknowns at `sources` (jointly), given R at the lower sources"""
        st, S, O = self.st, self.S, self.st.O
        var = []          # (I, K, element)
        for I in sources:
            for K, el in self.unknowns(I):
                var.append((I, K, el))
        cols = [dict() for _ in var]
        rhs = defaultdict(int)
        srcset = set(sources)
        # equations: components I -> L of d_L R + R d_R for I in sources
        for j, (I, K, el) in enumerate(var):
            for Lv, b in O.dR(K).items():
                for key, c in coords(el * b).items():
                    cols[j][(I, Lv, key)] = cols[j].get((I, Lv, key), 0) + c
        # d_L R with R at another source of the same joint block: I2 -> I (d_L) then R(I -> K)
        for j, (I, K, el) in enumerate(var):
            for I2 in sources:
                pass
        pred = defaultdict(list)
        for I2 in sources:
            for J, a in O.dL(I2).items():
                if J in srcset:
                    pred[J].append((I2, a))
        for j, (I, K, el) in enumerate(var):
            for I2, a in pred.get(I, []):
                for key, c in coords(a * el).items():
                    cols[j][(I2, K, key)] = cols[j].get((I2, K, key), 0) + c
        for I in sources:
            for Lv, x in self.known_part(I).items():
                for key, c in coords(x).items():
                    rhs[(I, Lv, key)] -= c
        fixed = {}
        if fix_bare:
            bb = st.bare_braid(st.I0)
            nuD = S.D(self.nu)
            for j, (I, K, el) in enumerate(var):
                if I == st.I0 and K == st.Im:
                    (br, f), = list(el)
                    if br == bb and f == nuD:
                        fixed[j] = 1
            if not fixed:
                return var, cols, rhs, None
        # move fixed columns to the right-hand side
        for j, v in fixed.items():
            for key, c in cols[j].items():
                rhs[key] -= v * c
        rhs = {k: v for k, v in rhs.items() if v}
        return var, cols, rhs, fixed

    def solve_block(self, sources, fix_bare=False, sparse=True):
        var, cols, rhs, fixed = self.build(sources, fix_bare)
        if fixed is None:
            return False, "bare move not in the ansatz"
        n = len(var)
        free = [j for j in range(n) if j not in fixed]
        cols2 = [dict() if j in fixed else cols[j] for j in range(n)]
        cx = lambda j: (len(list(var[j][2])[0][0].word()), dotdeg(list(var[j][2])[0][1]))
        s0 = SP.solve_mod_p(n, cols2, rhs, zero=set(fixed or {}))
        if s0 is not None:
            self.kernel += SP.solve_mod_p.nfree - SP.solve_mod_p.npivots
        if sparse:
            order = sorted(free, key=cx, reverse=True)
            keep, sol = SP.sparsify(n, cols2, rhs, order, priority=lambda j: cx(j))
            if keep is None:
                return False, "inconsistent (mod p) at %d sources, %d unknowns" % (len(sources), n)
            support = keep
        else:
            sol = SP.solve_mod_p(n, cols2, rhs)
            if sol is None:
                return False, "inconsistent (mod p)"
            support = [j for j in free if sol[j]]
        x = SP.exact_on_support(None, cols2, rhs, support) if support else {}
        if x is None:
            return False, "exact re-solve failed"
        x = dict(x)
        for j, v in (fixed or {}).items():
            x[j] = v
        for j, v in x.items():
            I, K, el = var[j]
            row = self.R.setdefault(I, {})
            row[K] = row[K] + v * el if K in row else v * el
        for I in sources:
            self.R.setdefault(I, {})
            self.R[I] = {K: y for K, y in self.R[I].items() if not y.is_zero()}
        return True, "%d unknowns, %d kept" % (n, len(x))

    def run(self, joint=1, verbose=True, sources=None):
        t0 = time.time()
        st = self.st
        CL = sorted(st.CL(), key=lambda I: (len(I), sorted(I)))
        if sources is not None:
            CL = [I for I in CL if I in sources]
        block = [I for I in CL if len(I) <= joint]
        ok, msg = self.solve_block(block, fix_bare=True)
        if verbose:
            log("  lift %s red %d nu=%s: levels 0..%d jointly (%d sources): %s, %s [%.1fs]" % (
                L.wstr(st.word), st.red, self.nu, joint, len(block), "solvable" if ok else "NOT SOLVABLE", msg, time.time() - t0))
        if not ok:
            return False
        for I in CL:
            if len(I) <= joint:
                continue
            ok, msg = self.solve_block([I])
            if not ok:
                if verbose:
                    log("  lift: local system at %s not solvable (%s) [%.1fs]" % (sorted(I), msg, time.time() - t0))
                return False
        if verbose:
            log("  lift: all %d sources solved [%.1fs]" % (len(CL), time.time() - t0))
        return True


def run(ct, red, word, nu, joint=1, maxdots=3, store=False, check=True, verbose=True, sample=None):
    t0 = time.time()
    st = L.Stack(ct, red, word)
    Lf = Lifter(st, nu, maxdots)
    srcs = None
    ok = Lf.run(joint=joint, verbose=verbose, sources=srcs)
    res = dict(word=L.wstr(word), red=red, nu=nu, ok=ok)
    if ok and check:
        bad = st.anti_chain_defects(Lf.R)
        nterms = sum(len(list(e)) for r in Lf.R.values() for e in r.values())
        log("  exact re-check (direct composition): anti-chain defects %d of %d sources; R has %d terms [%.1fs]" % (
            len(bad), len(st.CL()), nterms, time.time() - t0))
        res.update(bad=len(bad), nterms=nterms)
    if ok and store:
        path = os.path.join(HERE, "17_data", "lift_%s_%s_red%d_nu%s.json" % (
            "".join(map(str, ct)), L.wstr(word), red, nu.replace("*", "").replace("^", "")))
        json.dump(dict(ct=ct, red=red, word=L.wstr(word), nu=nu, R=T.map_to_json(Lf.R)), open(path, "w"))
        log("  stored %s" % path)
    return st, Lf, res


if __name__ == "__main__":
    ct = [sys.argv[1], int(sys.argv[2])]
    red = int(sys.argv[3])
    word = [int(ch) for ch in sys.argv[4]]
    kw = dict(a.split("=", 1) for a in sys.argv[5:] if "=" in a)
    run(ct, red, word, kw.get("nu", "1"), joint=int(kw.get("joint", 1)), maxdots=int(kw.get("maxdots", 3)),
        store="--store" in sys.argv)


def h0_test(st, nu, joint=1, maxdots=3, exact=True):
    """levels 0..joint jointly, bare coefficient nu fixed: solvable?  (exact over QQ when exact=True)"""
    Lf = Lifter(st, nu, maxdots)
    CL = sorted(st.CL(), key=lambda I: (len(I), sorted(I)))
    block = [I for I in CL if len(I) <= joint]
    var, cols, rhs, fixed = Lf.build(block, fix_bare=True)
    if fixed is None:
        return False, "bare not in ansatz", 0
    n = len(var)
    cols2 = [dict() if j in fixed else cols[j] for j in range(n)]
    if not exact:
        sol = SP.solve_mod_p(n, cols2, rhs)
        return sol is not None, "mod p", n
    free = [j for j in range(n) if j not in fixed]
    x = SP.exact_on_support(None, cols2, rhs, free)
    return x is not None, "exact over QQ", n


def scan_h0(ct, red, word, nus, joint=1):
    st = L.Stack(ct, red, word)
    out = {}
    for nu in nus:
        t0 = time.time()
        ok, how, n = h0_test(st, nu, joint)
        log("  h0 %s red %d nu=%-28s levels <= %d: %s (%s, %d unknowns) [%.1fs]" % (
            L.wstr(word), red, nu, joint, "SOLVABLE" if ok else "not solvable", how, n, time.time() - t0))
        out[nu] = ok
    return st, out


# ------------------------------------------------------------------------------------------ general local lifting
class GenLifter:
    """X : sources -> targets (components I -> K, |K| = |I| + s), solving  dsrc X + sgn X dtgt = rhs  source by source
    (increasing |I|; the dsrc X part at I only involves X at lower sources).  The ansatz at each component: every
    colour-preserving bijection (monotone=True: strands up at the source stay up), klrw basis braid, every monomial of
    the degree deg(I) - deg(K) + offset.  rhs: function I -> dict L -> element."""

    def __init__(self, st, src_verts, tgt_verts, s, offset, dsrc, dtgt, sgn, rhs, monotone=True, maxdots=12, sparse=True):
        self.st, self.S = st, st.S
        self.src = sorted(src_verts, key=lambda I: (len(I), sorted(I)))
        self.tgt = set(tgt_verts)
        self.s, self.off = s, offset
        self.dsrc, self.dtgt, self.sgn, self.rhs = dsrc, dtgt, sgn, rhs
        self.monotone, self.maxdots, self.sparse = monotone, maxdots, sparse
        self.X = {}
        self.base = Lifter(st, "1", maxdots)

    def unknowns(self, I):
        S, m = self.S, self.st.m
        out = []
        n = len(I)
        for sig in self.base.bijections():
            img = frozenset(sig[t - 1] for t in I)
            if self.monotone:
                rest = [t for t in range(1, m + 1) if t not in img]
                Ks = [img | frozenset(c) for c in itertools.combinations(rest, self.s)]
            else:
                Ks = [frozenset(c) for c in itertools.combinations(range(1, m + 1), n + self.s)]
            for K in Ks:
                if K not in self.tgt:
                    continue
                _, _, braid = braid_for(S.cube, frozenset(I), K, sig)
                deg = S.deg(I) - S.deg(K) + self.off - S.KLRW.braid_degree(braid)
                for mon in S.monomials_of_degree(deg):
                    if dotdeg(mon) <= self.maxdots:
                        out.append((K, S.KLRW.term(braid, mon)))
        return out

    def solve_source(self, I):
        S, O = self.S, self.st.O
        var = self.unknowns(I)
        n = len(var)
        cols = [dict() for _ in var]
        for j, (K, el) in enumerate(var):
            for Lv, b in self.dtgt(K).items():
                for key, c in coords(el * b).items():
                    kk = (Lv, key)
                    cols[j][kk] = cols[j].get(kk, 0) + self.sgn * c
        rhs = defaultdict(int)
        for Lv, x in self.rhs(I).items():
            for key, c in coords(x).items():
                rhs[(Lv, key)] += c
        for J, a in self.dsrc(I).items():
            for Lv, b in self.X.get(J, {}).items():
                for key, c in coords(a * b).items():
                    rhs[(Lv, key)] -= c
        rhs = {k: v for k, v in rhs.items() if v}
        if not rhs:
            self.X[I] = {}
            return True, 0
        if not n:
            return False, 0
        cx = lambda j: (len(list(var[j][1])[0][0].word()), dotdeg(list(var[j][1])[0][1]))
        if self.sparse:
            keep, sol = SP.sparsify(n, cols, rhs, sorted(range(n), key=cx, reverse=True), priority=cx)
            if keep is None:
                return False, n
            support = keep
        else:
            sol = SP.solve_mod_p(n, cols, rhs)
            if sol is None:
                return False, n
            support = [j for j in range(n) if sol[j]]
        x = SP.exact_on_support(None, cols, rhs, support)
        if x is None:
            return False, n
        row = {}
        for j, v in x.items():
            K, el = var[j]
            row[K] = row[K] + v * el if K in row else v * el
        self.X[I] = {K: y for K, y in row.items() if not y.is_zero()}
        return True, n

    def run(self, verbose=True, label=""):
        t0 = time.time()
        for i, I in enumerate(self.src):
            ok, n = self.solve_source(I)
            if not ok:
                if verbose:
                    log("  %s: local system at %s NOT solvable (%d unknowns) [%.1fs]" % (label, sorted(I), n, time.time() - t0))
                return False
        if verbose:
            log("  %s: all %d sources solved [%.1fs]" % (label, len(self.src), time.time() - t0))
        return True


def lift_k(st, R, nu, verbose=True):
    """k : C_L -> C_R (|K| = |I| + 2) with  d_L k - k d_R = nu Psi - zeta' R  (local lifting)"""
    O, S = st.O, st.S
    nuD = S.D(nu)
    zp = lambda I: (-1) ** st.N * O.zeta(I)

    def rhs(I):
        out = defaultdict(lambda: O.zero)
        for K, x in O.Psi(I).items():
            out[K] += nuD * x
        for K, x in R.get(I, {}).items():
            out[K] -= zp(I) * x
        return {K: x for K, x in out.items() if not x.is_zero()}
    G = GenLifter(st, st.CL(), st.CR(), 2, st.off_psi + st.mdeg(nu), st.dL, st.dR, -1, rhs)
    ok = G.run(verbose, "lift k %s nu=%s" % (L.wstr(st.word), nu))
    return ok, G.X
