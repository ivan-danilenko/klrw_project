"""
22 -- PRODUCTION PIPELINE: an explicit projective resolution of the cup brane (I-brane) for a simply-laced type and a
minuscule fundamental weight, verified, saved in a machine-readable format (proofs/22_pipeline.md).

    sage -python 22_brane.py TYPE RANK NODE [options]          e.g.  sage -python 22_brane.py A 3 2

Stages (each fails LOUDLY with the stage and the hypothesis that was violated; nothing is dropped silently):
  1. poset P of the minuscule representation, its order ideals J_k (one envelope S_k per weight), chains
     (left word = J_k, right word = P - J_k), the envelopes S_k with the tree-formula differential (12_lib.Env);
     the regime of every stack word is reported (multiplicity <= 2: proved; one colour 3x: proved; other cycle-free
     words: conjectural C1'; cyclic: refused, see --help);
  2. module maps: for every adjacent pair J_k = J_m + {p} the generator  G_km(0 -> 0) = c_km * rho_p
     (rho_p = klrw basis braid of the identity bijection between the base states e_0), checked non-zero on H_0;
     potentials pi_k (degrees); scalars c_km fixed so that every incomparable square commutes on H_0;
  3. lift to all orders by the per-vertex algorithm of 20 section 6 at parameters 1 (= generic = Laurent ring,
     20 Lemma 1.1): one exact linear system over Q per (pair, source vertex); any particular solution;
  4. restore the Laurent monomial forced by the degree of every term, rescale the envelopes by monomials
     (difference constraints per parameter: f = 0 on the top level, the largest feasible f_m below, i.e. the gluing
     exponents as small as the constraints allow, then a common shift to f >= 0) -> every coefficient polynomial;
  5. verify D^2 = 0 EXACTLY over Q[r, t, u] (klrw products, no specialisation) at every source (or a stated sample),
     with negative controls; optional H_0 test in Singular (--h0);
  6. save 22_data/brane_<tag>.json.gz (format: 22_load.py docstring) and a summary 22_data/summary_<tag>.json.

Options
  --chains canonical | FILE      chains (and envelope numbering) canonical (default) or taken from a stored brane
                                 file of 15 (15_data/brane_*.json)
  --tag NAME                     output tag (default <T><rank>_w<node>)
  --check all | N                D^2 check at all sources (default if every cube has <= 512 vertices) or at N random
                                 sources per envelope (always including the empty and the one-element vertices)
  --piece H                      only the truncation {(k, U) : |J_k| + |U| <= H} (closed under D)
  --h0 none | module | whole     Singular test of H_0 at parameters 1 (default none)
  --negctrl                      run the negative controls (corrupted module map, wrong square sign, corrupted term)
  --corrupt KIND                 (negative control) KIND = dot:k->m (generator x * rho_p), braid:k->m (another braid),
                                 sign:k->m (flip c_km), zero:k->m (generator 0)
  --bound M                      first try the restricted ansatz: target vertices reached by the right-hand side and
                                 Laurent exponents >= -M*n (n = order); on failure the complete ansatz (default 0: off)
  --formal SRC                   lift directly over Q[r,t,u] (formal parameters, exact multidegree) from lambda*rho_p, the
                                 lambdas read from SRC = a 22 file (its polynomial generators) or a 15 brane file (12's
                                 lambda); SRC = min:FILE first descends (greedily, single divisions) to a MINIMAL
                                 admissible divisor on every edge (the least one only where the admissible set is
                                 principal).
                                 Over Q[r,t,u] success is NOT guaranteed (torsion); a failure is reported, not hidden
  --max-order N                  only the components of order <= N (D^2 checked on those)
  --edges k->m,k'->m'            only these first-order components (implies --max-order 1)
  --h0-classes N|all             number of state classes besides the class of L in the H_0 test (default 4)
  --levels a:b                   only the envelopes with a <= |J_k| <= b (a convex set: D restricted to it is a
                                 twisted complex); squares partly outside the interval do not constrain the scalars
  --workers W                    forked worker processes (pairs of one order in parallel; verification by envelope)
  --worker-mem-gb G              a worker clears its caches above G GB resident (default 2; the parent: 6)
  --lead                         first try the leading-term ansatz (tier L, Round 2): only the braids b whose strand
                                 bijection followed by that of a term of d_m(U2 -> w) is that of a term of the
                                 right-hand side at w; on failure the tiers of --bound, then the complete ansatz
  --cache-entries N              clear klrw's product caches above N entries (checked at every vertex; default 300000)
  --vertex-log FILE              one JSON line per source vertex of the lift
  --verify-workers N             workers of the D^2 check (default: --workers); with --checkpoint the source blocks
                                 that passed are recorded in DIR/verify_passed_<fingerprint>.jsonl and skipped by a rerun
  --checkpoint DIR               write every finished component g_km (parameters 1) to DIR/g_k_m.json.gz and reuse
                                 the ones found there (a rerun resumes; a checkpoint of another construction is refused)
  --exact-solver                 solve every local system with Sage's exact sparse solver over QQ (default: sparse
                                 elimination mod p, 15_lib.solve_mod_p, lifted and checked exactly over QQ; Sage's
                                 solver as fallback, and to confirm before the complete ansatz is declared unsolvable)
  --stop-after STAGE             setup | envelopes | modmaps | lift
  --no-save                      do not write the brane file
  --ckpt-any-code                (after R22) accept checkpoints written by another version of this file (or by the
                                 old format 22-ckpt-v1, which recorded neither code, --piece nor --levels); default:
                                 refuse them

Recorded since R22 (22_pipeline.md, revision notes): every summary, brane file (key "code") and checkpoint header
carries the code version (sha256 of this file, git HEAD), the solver (mod p / exact) and the ansatz options; the
checkpoint header also --piece and --levels; the fingerprint of the verification checkpoints covers the code version
and the serialised polynomial brane; the H_0 test needs a verdict for every degree, the complex check (CPLX) of every
square, and no Singular error; with --negctrl and --h0 module the H_0 test is also run with one first-order generator
replaced by 0 (must fail).  The round-1 files (22_data/brane_A3_w2.json.gz, *_stored, A4_w2_*, A5_w2, D5_w1,
*_formal_min) were made with Sage's exact solver: reproduce them with --exact-solver.
"""
import os
import sys
import json
import gzip
import time
import random
import resource
import importlib
import itertools
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
for _p in (ROOT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

L12 = importlib.import_module("12_lib")
MM = importlib.import_module("20_modmaps")
F = importlib.import_module("15_lib")
L20 = importlib.import_module("20_lib")
from formula import Stack  # noqa: E402
from cyclefree import find_cycle  # noqa: E402
from sage.all import matrix, vector, QQ  # noqa: E402

FORMAT = "22-brane-v1"


def log(*a):
    print(*a, flush=True)


def peak_gb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1024.0 ** 3 if sys.platform == "darwin" else r / 1024.0 ** 2


_CODE = None


def code_version():
    """(after R22, E3/G3/G4) the version of the code that produced a result: sha256 of this file (first 16 hex digits)
    and the git HEAD of the repository (None if git is not available; the working tree may differ from HEAD, the
    file hash is the precise record)"""
    global _CODE
    if _CODE is None:
        import hashlib
        import subprocess
        with open(os.path.abspath(__file__), "rb") as fh:
            sha = hashlib.sha256(fh.read()).hexdigest()[:16]
        try:
            git = subprocess.run(["git", "-C", os.path.dirname(os.path.abspath(__file__)), "rev-parse", "--short", "HEAD"],
                                 capture_output=True, text=True, timeout=20).stdout.strip() or None
        except Exception:
            git = None
        _CODE = {"22_brane.py sha256": sha, "git HEAD": git}
    return dict(_CODE)


class PipelineError(RuntimeError):
    """a hypothesis of the pipeline is violated: stage, hypothesis, details (never caught silently)"""

    def __init__(self, stage, hypothesis, msg, data=None):
        self.stage, self.hypothesis, self.data, self.msg = stage, hypothesis, data or {}, msg
        RuntimeError.__init__(self, "[stage %s] hypothesis violated: %s -- %s" % (stage, hypothesis, msg))

    def __reduce__(self):          # picklable (raised inside a forked worker)
        return (PipelineError, (self.stage, self.hypothesis, self.msg, self.data))


_BR = None          # the Brane object, inherited by forked workers


class _Lines(list):
    """a vertex log kept in memory by a forked worker (returned to the parent, which writes it)"""

    def write(self, x):
        self.append(x)

    def flush(self):
        pass


def _w_lift(km):
    B = _BR
    B.vlog = _Lines() if B.vlog is not None else None      # the vertex log is written by the parent only
    k, m = km
    before = dict(B.stats)
    t0 = time.time()
    G = B._lift_pair(k, m, B.order(k, m))
    delta = {a: v - before.get(a, 0) for a, v in B.stats.items() if not a.startswith("max_") and not a.startswith("_")}
    mx = {a: v for a, v in B.stats.items() if a.startswith("max_")}
    return km, B._ser(G), delta, mx, time.time() - t0, list(B.vlog or [])


def _w_vertices(chunk):
    B = _BR
    B.vlog = _Lines() if B.vlog is not None else None
    k, m, n, G, mids = B._cur
    before = dict(B.stats)
    rows = []
    for i, U in enumerate(chunk):
        if i % 16 == 15:
            B._memory_guard()
        row = B._vertex(k, m, n, U, G, mids)
        if row:
            rows.append((tuple(sorted(U)), B._ser({U: row})[0][1]))
    delta = {a: v - before.get(a, 0) for a, v in B.stats.items() if not a.startswith("max_") and not a.startswith("_")}
    mx = {a: v for a, v in B.stats.items() if a.startswith("max_")}
    return rows, delta, mx, list(B.vlog or [])


def _w_verify(job):
    B = _BR
    k, i, srcs = job
    return k, i, len(srcs), [(sorted(U), len(d)) for U in srcs for d in [B.dsq_at(k, U)] if d]


# ============================================================================================ stage 1
def stack_regime(ct, word):
    """(regime, proved) of the tree formula for one stack word (a list of colours)"""
    if not word:
        return "empty", True
    cnt = sorted(Counter(word).values(), reverse=True)
    if cnt[0] <= 2:
        return "multiplicity<=2 (tree formula a differential: PROOFS Thm 9, proved)", True
    if cnt[0] == 3 and (len(cnt) == 1 or cnt[1] <= 1):
        return "one colour 3x, others once (PROOFS Thm 11, proved)", True
    cyc = find_cycle(Stack(list(ct), list(word)))
    if cyc is None:
        return "cycle-free, multiplicity %d (tree formula: Conjecture C1', computed only)" % cnt[0], False
    return "CYCLIC (the tree formula is not a differential)", False


class Brane:
    def __init__(self, t, rank, node, chains="canonical", tag=None, levels=None):
        self.case = [t, int(rank), int(node)]
        self.tag = tag or "%s%d_w%d" % (t, int(rank), int(node))
        if chains == "canonical":
            self.P = L12.Poset.minuscule(t, int(rank), int(node))
            P = self.P
            ideals = sorted(P.ideals(), key=lambda J: (len(J), sorted(P.index[q] for q in J)))
            self.ideal = {k: frozenset(J) for k, J in enumerate(ideals)}
            self.chains = {k: (P.linext(J), list(reversed(P.linext(frozenset(P.elems) - J)))) for k, J in self.ideal.items()}
            self.chain_source = "canonical"
        else:
            LD = importlib.import_module("15_load")
            raw = json.load(open(chains))
            self.P = LD.poset_of(raw)
            P = self.P
            assert [P.ct[0], P.ct[1]] == [t, int(rank)] and P.kL == int(node), "the chain file is another case"
            self.ideal = {int(k): frozenset(v) for k, v in raw["ideals"].items()}
            self.chains = {int(k): (list(v[0]), list(v[1])) for k, v in raw["chains"].items()}
            self.chain_source = os.path.basename(chains)
            assert set(self.ideal.values()) == set(frozenset(J) for J in P.ideals()), "the chain file does not list all ideals"
        P = self.P
        self.N = len(P.elems)
        self.levels = levels
        if levels is not None:
            # a convex set of envelopes (an interval of levels): D restricted to it is a twisted complex (a subquotient)
            a, b = levels
            self.ideal = {k: J for k, J in self.ideal.items() if a <= len(J) <= b}
            self.chains = {k: v for k, v in self.chains.items() if k in self.ideal}
        self.level = {k: len(J) for k, J in self.ideal.items()}
        for k, (l, r) in self.chains.items():
            assert set(l) == self.ideal[k] and set(r) == set(P.elems) - self.ideal[k], "chain %d is not J_k / P - J_k" % k
            # chains must be linear extensions: left innermost = minimal first; right innermost = maximal first
            for i, a in enumerate(l):
                assert not any(P.lt(b, a) for b in l[i + 1:]), "left chain of S_%d is not a linear extension" % k
            for i, a in enumerate(r):
                assert not any(P.lt(a, b) for b in r[i + 1:]), "right chain of S_%d is not a reversed linear extension" % k
        self.ctx = L12.Ctx(P)
        self.K = self.ctx.KLRW
        self.Dalg = self.ctx.D
        self.env = {k: L12.Env(self.ctx, *self.chains[k]) for k in self.ideal}
        self.sp = MM.Space(self.ctx, "one")
        self.gr = self.sp.gr
        self.B = MM.BraneModules.from_envs(self.ctx, self.env, "one", sp=self.sp)
        self.B.ideal = dict(self.ideal)
        self.regime = {}
        for k, (l, r) in self.chains.items():
            self.regime[k] = (stack_regime(P.ct, [P.colour[q] for q in l]), stack_regime(P.ct, [P.colour[q] for q in r]))
        # adjacency
        self.edges = []          # (k, m, p): J_k = J_m + {p}
        for k, J in self.ideal.items():
            for m, J2 in self.ideal.items():
                if J2 < J and len(J - J2) == 1:
                    (p,) = tuple(J - J2)
                    self.edges.append((k, m, p))
        self.edges.sort(key=lambda e: (self.level[e[0]], e[0], e[1]))
        self.pairs = sorted(((k, m) for k in self.ideal for m in self.ideal if self.ideal[m] < self.ideal[k]),
                            key=lambda km: (self.level[km[0]] - self.level[km[1]], self.level[km[0]], km[0], km[1]))
        self.stats = defaultdict(int)
        self.timing = {}
        self.piece = None
        self.max_order = None
        self.only_edges = None
        self._Dc = {}
        self._vby = {}
        self._colcache = {}
        self._bpiece = {}
        self.bound = 0
        self.mem_limit_gb = 6.0
        # Round 2 (22_pipeline.md): klrw's product caches are bounded by their number of entries (checked at every
        # vertex); the leading-term ansatz ("tier L") is tried first when self.lead is set
        self.cache_entries = 300000
        self.lead = False
        self.lead_rounds = 3
        self._blab = {}
        self._cposc = {}
        self._dn = None
        self._bpiece_n = 0
        self._pindex = {}
        self._pindex_n = 0
        self._bword = {}
        self.vlog = None
        self._last_keys = {}
        self.dump_dir, self.dump_min = None, 10 ** 9      # diagnostics: save the large local systems (22_profile.py)
        self.exact_solver = False      # True: Sage's exact sparse solver over QQ for every local system (the old way)
        self.ckpt_dir = None           # --checkpoint DIR: every finished component is written there and reused
        self.ckpt_any_code = False     # --ckpt-any-code: accept checkpoints of another code version / old format
        self.verify_parallel_min = 1000    # the D^2 check uses worker processes (and verify_passed) above this many sources

    def run_info(self):
        """(after R22, E3) what a result depends on besides the input: code version, solver, ansatz options"""
        return dict(code=code_version(),
                    solver="exact (Sage solve_right over QQ)" if self.exact_solver else
                    "modp (15_lib.solve_mod_p, lifted, checked exactly over QQ; Sage's solver as fallback)",
                    ansatz=dict(bound=self.bound, lead=self.lead, lead_rounds=self.lead_rounds))

    def order(self, k, m):
        return self.level[k] - self.level[m]

    def selected(self, k, m):
        if self.only_edges is not None:
            return (k, m) in self.only_edges
        return self.max_order is None or self.order(k, m) <= self.max_order

    def selected_pairs(self):
        return [km for km in self.pairs if self.selected(*km)]

    def D(self, k, U):
        key = (k, U)
        v = self._Dc.get(key)
        if v is None:
            v = self._Dc[key] = self.B.D(k, U)
        return v

    def verts_of_size(self, m, h):
        key = (m, h)
        if key not in self._vby:
            self._vby[key] = [U for U in self.env[m].vertices() if len(U) == h]
        return self._vby[key]

    def sources(self, k):
        """vertices of S_k in the (possibly truncated) brane, by increasing |U|"""
        vs = sorted(self.env[k].vertices(), key=lambda U: (len(U), sorted(self.P.index[q] for q in U)))
        if self.piece is not None:
            vs = [U for U in vs if self.level[k] + len(U) <= self.piece]
        return vs

    # ----------------------------------------------------------------------------------- stage 1 report
    def report_setup(self):
        P = self.P
        log("== %s: cartan %s, kL = %d, kR = %d, %d elements, %d weights (envelopes), %d adjacent pairs, %d pairs "
            "J_m < J_k, 2^%d = %d vertices per envelope; chains: %s" % (
                self.tag, P.ct, P.kL, P.kR, self.N, len(self.ideal), len(self.edges), len(self.pairs), self.N,
                2 ** self.N, self.chain_source))
        log("   poset: %s" % " ".join("%s(%d)" % (q, P.colour[q]) for q in P.elems))
        regs = Counter()
        bad = []
        for k in sorted(self.ideal):
            (rl, pl), (rr, pr) = self.regime[k]
            regs[rl] += 1
            regs[rr] += 1
            if "CYCLIC" in rl or "CYCLIC" in rr:
                bad.append(k)
        log("   stack-word regimes (2 per envelope): %s" % dict(regs))
        return bad

    def check_regimes(self, allow_cyclic=False):
        bad = [k for k in self.ideal if any("CYCLIC" in r for r, _ in self.regime[k])]
        if bad and not allow_cyclic:
            for k in bad:
                log("   S_%d: left %s %s; right %s %s" % (k, self.chains[k][0], self.regime[k][0][0],
                                                          self.chains[k][1], self.regime[k][1][0]))
            raise PipelineError("envelopes", "every stack word cycle-free (tree formula applicable)",
                                "%d envelopes have a cyclic stack word: %s. The tree formula is not a differential "
                                "there; 13's recursion (proofs/13) is implemented for one-stack cubes only and is not "
                                "wired into two-stack envelopes in this pipeline" % (len(bad), bad))

    # ----------------------------------------------------------------------------------- stage 1b
    def check_envelopes(self, nsample=None, seed=1):
        """d_k^2 = 0 on the sub-cubes U <= left word and U <= right word (complete for the envelope by PROOFS
        Prop. 6 (two punctures), given that the envelope differential is the Koszul product of the two stack
        differentials) and on a sample of mixed vertices"""
        t0 = time.time()
        K = self.K
        nsrc = nbad = 0
        rng = random.Random(seed)
        for k in sorted(self.ideal):
            env = self.env[k]
            left, right = set(env.left), set(env.right)
            vs = [U for U in self.sources(k) if U <= left or U <= right]
            mixed = [U for U in self.sources(k) if not (U <= left or U <= right)]
            if nsample is not None and len(mixed) > nsample:
                mixed = rng.sample(mixed, nsample)
            for U in vs + mixed:
                self._bound_caches()
                acc = defaultdict(lambda: K.zero())
                for U1, a in env.d(U).items():
                    for U2, b in env.d(U1).items():
                        acc[U2] += a * b
                nsrc += 1
                if any(not x.is_zero() for x in acc.values()):
                    nbad += 1
                    raise PipelineError("envelopes", "d_k^2 = 0 (tree formula)", "S_%d at %s: d^2 != 0 (%s)" % (
                        k, sorted(U), self.regime[k]))
        self.timing["envelopes"] = time.time() - t0
        self._bound_caches(force=True)     # the d^2 products are not needed later (forked workers start lean)
        log("   envelopes: d_k^2 = 0 at %d sources (all one-stack sub-cubes, %s mixed) [%.0fs]" % (
            nsrc, "all" if nsample is None else "%d sampled" % nsample, time.time() - t0))
        return nsrc

    # ============================================================================================ stage 2
    def rho(self, k, m):
        b = L12.braid(self.env[k], frozenset(), self.env[m], frozenset())
        return b

    def module_maps(self, corrupt=None):
        """generators c_km rho_p, potentials, square scalars; H_0 non-degeneracy"""
        t0 = time.time()
        K, sp, gr = self.K, self.sp, self.gr
        E = self.map_edges()
        self.gen = {}
        self.rho_b = {}
        degs = {}
        lam = getattr(self, "lam", None)
        for (k, m, p) in E:
            b = self.rho(k, m)
            self.rho_b[(k, m)] = b
            degs[(k, m)] = sp.vec(K.braid_degree(b))
            if lam is not None:
                degs[(k, m)] = sp.vec(K.term(b, lam[(k, m)]).degree(check_if_homogeneous=True))
        # potentials: BFS from the empty ideal along edges; consistency modulo the parameter lattice
        touched = sorted(set(z for e in E for z in e[:2])) or sorted(self.ideal)
        bottom = min(touched, key=lambda k: (self.level[k], k))
        pot = {bottom: (0,) * gr.dim}
        changed = True
        while changed:
            changed = False
            for (k, m, p) in E:
                if m in pot and k not in pot:
                    pot[k] = F.vadd(pot[m], degs[(k, m)])
                    changed = True
                elif k in pot and m not in pot:
                    pot[m] = F.vsub(pot[k], degs[(k, m)])
                    changed = True
        if len(E) == len(self.edges):
            assert len(pot) == len(self.ideal)
        for k in self.ideal:
            pot.setdefault(k, (0,) * gr.dim)      # envelopes not touched by a restricted formal run
        self.pot = pot
        self.offset = {}
        for (k, m, p) in E:
            diff = F.vsub(degs[(k, m)], F.vsub(pot[k], pot[m]))
            e = gr.solve(diff)
            if lam is not None and any(diff):
                raise PipelineError("modmaps", "over Q[r,t,u]: deg(lambda rho_p) = pi_k - pi_m exactly on every edge "
                                    "(the normalisations lambda are consistent around every cycle of J(P))",
                                    "edge S_%d -> S_%d: lambda = %s is off by the Laurent monomial %s" % (
                                        k, m, lam[(k, m)], e))
            if e is None:
                raise PipelineError("modmaps", "deg(rho_p) = pi_k - pi_m modulo the parameter lattice",
                                    "edge S_%d -> S_%d: degree %s not in the class of pi_k - pi_m" % (k, m, diff))
            self.offset[(k, m)] = e        # Laurent monomial with deg = deg(rho) - (pi_k - pi_m)
        # non-degeneracy on H_0 (rho_p non-zero modulo the image of d_m at e_0 of S_k), parameters 1
        self.h0info = {}
        for (k, m, p) in E:
            x = K.term(self.rho_b[(k, m)], self.Dalg.one() if lam is None else lam[(k, m)])
            if corrupt and corrupt[1] == (k, m) and corrupt[0] in ("dot", "zero", "braid"):
                x = self._corrupted(corrupt[0], k, m)
            zero, nI = self.zero_mod_image(k, m, x, F.vsub(pot[k], pot[m]))
            self.h0info[(k, m)] = dict(p=p, nonzero_mod_image=not zero, image_rows=nI)
            if zero:
                raise PipelineError("modmaps", "the module map rho_p is non-zero on H_0 (20 (H-mod)(c))",
                                    "edge S_%d -> S_%d (p = %s): the generator lies in the image of d_m at e_0" % (k, m, p))
            self.gen[(k, m)] = x
        # scalars on squares
        self.scal = {}
        self.squares = []
        by_src = defaultdict(list)
        for (k, m, p) in E:
            by_src[k].append((m, p))
        mm = {(k, p): m for (k, m, p) in E}
        for k in sorted(self.ideal, key=lambda k: self.level[k]):
            outs = by_src.get(k, [])
            if not outs:
                continue
            m0, p0 = outs[0]
            self.scal[(k, m0)] = QQ(1)
            for (mi, pi) in outs[1:]:
                if (m0, pi) not in mm:
                    # the square lies partly outside the interval of levels: no constraint inside it
                    self.scal[(k, mi)] = QQ(1)
                    self.stats["scalars_free_outside_interval"] += 1
                    continue
                n = mm[(m0, pi)]
                assert mm[(mi, p0)] == n
                xa = self.gen[(k, m0)] * self.gen[(m0, n)]
                xb = self.gen[(k, mi)] * self.gen[(mi, n)]
                a = self.ratio(k, n, xa, self.scal[(m0, n)], xb, self.scal[(mi, n)])
                self.scal[(k, mi)] = a
            # all squares out of k (consistency, cubes)
            for (ma, pa), (mb, pb) in itertools.combinations(outs, 2):
                if (ma, pb) not in mm:
                    continue
                n = mm[(ma, pb)]
                xa = self.gen[(k, ma)] * self.gen[(ma, n)]
                xb = self.gen[(k, mb)] * self.gen[(mb, n)]
                ca = self.scal[(k, ma)] * self.scal[(ma, n)]
                cb = self.scal[(k, mb)] * self.scal[(mb, n)]
                tot = ca * xa + cb * xb
                ok, how = self.square_ok(k, n, tot)
                za, _ = self.zero_mod_image(k, n, xa, None)
                zb, _ = self.zero_mod_image(k, n, xb, None)
                if za or zb:
                    raise PipelineError("modmaps", "each path of every square is non-zero on H_0 (otherwise the relative "
                                        "scalar of the square is not fixed)", "square S_%d -> {S_%d, S_%d} -> S_%d: path "
                                        "via S_%d is zero on H_0" % (k, ma, mb, n, ma if za else mb))
                self.squares.append(dict(top=k, mids=[ma, mb], bottom=n, elements=[pa, pb], how=how,
                                         paths_nonzero_on_H0=True,
                                         inv=str(self.scal[(k, ma)] * self.scal[(ma, n)] / (self.scal[(k, mb)] * self.scal[(mb, n)]))))
                if not ok:
                    raise PipelineError("modmaps", "the module composites of every square cancel on H_0 (consistency of the scalars)",
                                        "square S_%d -> {S_%d, S_%d} -> S_%d does not commute on H_0 with the propagated scalars" % (k, ma, mb, n))
        if corrupt and corrupt[0] == "sign":
            (k, m) = corrupt[1]
            self.scal[(k, m)] = -self.scal[(k, m)]
            log("   NEGATIVE CONTROL: scalar of S_%d -> S_%d flipped" % (k, m))
        for (k, m, p) in E:
            self.gen[(k, m)] = self.scal[(k, m)] * self.gen[(k, m)]
        self._bound_caches(force=True)
        self.timing["modmaps"] = time.time() - t0
        log("   module maps: %d generators c*rho_p, all non-zero on H_0; %d squares commute on H_0 (%s); scalars %s [%.0fs]" % (
            len(E), len(self.squares), dict(Counter(s["how"] for s in self.squares)),
            dict(Counter(str(c) for c in self.scal.values())), time.time() - t0))

    def map_edges(self):
        """the adjacent pairs whose module maps are built: all, except in a formal run restricted to some edges"""
        if self.only_edges and getattr(self, "formal", False):
            return [e for e in self.edges if e[:2] in self.only_edges]
        return self.edges

    def lambdas_from(self, path):
        """the normalisation monomials lambda (with sign) of the generators G(0->0) = lambda rho_p of a 22 brane file
        (parameter-1 run, rescaled) or of a stored 15 brane; the braid must be rho_p"""
        D = self.Dalg
        out = {}
        if path.endswith(".gz"):
            raw = json.load(gzip.open(path, "rt"))
            for key, mmap in raw["module_maps"].items():
                k, m = [int(z) for z in key.split("->")]
                (word, mono, cf), = mmap["polynomial_generator"]
                assert tuple(word) == tuple(self.rho(k, m).word()), "generator of %s is not rho_p" % key
                lam = D(QQ(cf))
                for v, e in mono.items():
                    lam *= D(v) ** e
                out[(k, m)] = lam
        else:
            LD = importlib.import_module("15_load")
            br = LD.load_brane(path)
            for (k, m, p) in self.map_edges():
                rec = br["raw"]["components"]["%d->%d" % (k, m)]
                G = LD.build_map(self.ctx, self.env[k], self.env[m], rec["terms_list"])
                (b, cf), = list(G[frozenset()][frozenset()])
                assert b == self.rho(k, m), "stored generator of %d->%d is not rho_p" % (k, m)
                out[(k, m)] = cf
        missing = [e[:2] for e in self.map_edges() if e[:2] not in out]
        assert not missing, "no normalisation for %s" % missing
        return out

    def admissible(self, k, m, lam):
        """is lam * rho_p a module map Delta_k -> Delta_m over Q[r,t,u]?  = solvability of the order-1 systems at the
        one-element vertices with the complete ansatz in the exact multidegree (formal mode)"""
        assert self.sp.mode == "formal"
        x = self.K.term(self.rho_b[(k, m)] if hasattr(self, "rho_b") and (k, m) in self.rho_b else self.rho(k, m), lam)
        save_pot, save_gen = getattr(self, "pot", None), getattr(self, "gen", None)
        self.pot = {k: self.sp.vec(x.degree(check_if_homogeneous=True)), m: (0,) * self.gr.dim}
        self.gen = {(k, m): x}
        ok = True
        try:
            G = {frozenset(): {frozenset(): x}}
            for U in self.verts_of_size(k, 1):
                self._vertex(k, m, 1, U, G, [])
        except PipelineError:
            ok = False
        finally:
            self.pot, self.gen = save_pot, save_gen
        return ok

    def lambda_min(self, lam0):
        """per edge, the least admissible divisor of lam0[(k, m)] (descent through single divisions; the admissible set
        is an up-set because the parameters are central, R20 B.5)"""
        t0 = time.time()
        D = self.Dalg
        out = {}
        for (k, m, p) in self.map_edges():
            lam = lam0[(k, m)]
            assert self.admissible(k, m, lam), "the starting normalisation of S_%d -> S_%d is not admissible" % (k, m)
            changed = True
            while changed:
                changed = False
                for v in [g for g in D.gens() if not str(g).startswith("x_")]:
                    if lam.degree(v) > 0 and self.admissible(k, m, lam // v):
                        lam = lam // v
                        changed = True
                        break
            out[(k, m)] = lam
            log("   lambda_min(S_%d -> S_%d) = %s  (start %s)" % (k, m, lam, lam0[(k, m)]))
        self.timing["lambda_min"] = time.time() - t0
        return out

    def _corrupted(self, kind, k, m):
        K = self.K
        b = self.rho_b[(k, m)]
        if kind == "dot":
            (p,) = tuple(self.ideal[k] - self.ideal[m])
            x = K.term(b, L12.dot(self.env[m], frozenset(), p))
            log("   NEGATIVE CONTROL: generator of S_%d -> S_%d replaced by x_p * rho_p (zero on H_0)" % (k, m))
            return x
        if kind == "zero":
            log("   NEGATIVE CONTROL: generator of S_%d -> S_%d replaced by 0" % (k, m))
            return K.zero()
        if kind == "braid":
            # another basis braid e_0^k -> e_0^m in the same degree class (if any), else rho with a dot
            s, t = self.env[k].state(frozenset()), self.env[m].state(frozenset())
            R = F.vsub(self.pot[k], self.pot[m])
            cands = [a for a in self.sp.piece(s, t, R) if list(a)[0][0] != b]
            if not cands:
                raise PipelineError("negctrl", "a different braid exists", "no other basis element in the degree piece")
            log("   NEGATIVE CONTROL: generator of S_%d -> S_%d replaced by %s" % (k, m, MM.fmt_el(self.sp, cands[0])))
            return cands[0]
        raise ValueError(kind)

    def zero_mod_image(self, k, m, x, R):
        """is x (an element of e_0^k A e_0^m, degree class R) zero in e_0^k Delta_m at parameters 1?"""
        cs = self.sp.coords(x)
        if not cs:
            return True, 0
        R = self.sp.vec(x.degree(check_if_homogeneous=True))     # the degree of x itself (a corrupted x may differ)
        s0 = self.env[k].state(frozenset())
        I0 = self.B.image(s0, m, R)
        key = {}
        Mx = MM.span_matrix(I0 + [cs], key)
        rI = MM.span_matrix(I0, dict(key)).rank() if I0 else 0
        return Mx.rank() == rI, len(I0)

    def ratio(self, k, n, xa, ca, xb, cb):
        """the scalar c with  ca*xa + c*cb*xb = 0  in e_0^k Delta_n (parameters 1)"""
        va, vb = self.sp.coords(xa), self.sp.coords(xb)
        if not vb:
            raise PipelineError("modmaps", "each path of a square is non-zero (20 section 3.3)", "S_%d -> S_%d: a path is 0" % (k, n))
        # exact proportionality first (the observed case: the two composites cancel as elements)
        kk = next(iter(vb))
        a = va.get(kk, 0) / vb[kk]
        if a and set(va) == set(vb) and all(va[z] == a * vb[z] for z in vb):
            return -ca * a / cb
        # otherwise modulo the image
        R = F.vsub(self.pot[k], self.pot[n])
        s0 = self.env[k].state(frozenset())
        I0 = self.B.image(s0, n, R)
        key = {}
        M = MM.span_matrix([vb] + I0 + [va], key)
        A = M.matrix_from_rows(range(len(I0) + 1))
        rhs = -M.row(len(I0) + 1)
        rA = MM.span_matrix(I0, dict(key)).rank() if I0 else 0
        if A.rank() == rA:
            raise PipelineError("modmaps", "each path of a square is non-zero on H_0 (20 section 3.3)",
                                "square S_%d -> S_%d: a path vanishes modulo the image" % (k, n))
        try:
            sol = A.solve_left(rhs)
        except ValueError:
            raise PipelineError("modmaps", "the two module composites of a square are proportional on H_0",
                                "square S_%d -> S_%d: not proportional" % (k, n))
        return sol[0] * ca / cb

    def square_ok(self, k, n, tot):
        cs = self.sp.coords(tot)
        if not cs:
            return True, "cancel exactly"
        zero, _ = self.zero_mod_image(k, n, tot, F.vsub(self.pot[k], self.pot[n]))
        return zero, "cancel modulo the image"

    # ============================================================================================ stage 3
    def _ser(self, G):
        """a map at parameters 1 as plain data (for the forked workers)"""
        return [(tuple(sorted(U)), [(tuple(sorted(U2)), [(tuple(b.word()), [(tuple(e), str(c)) for e, c in cf.iterator_exp_coeff()])
                                                        for b, cf in x]) for U2, x in r.items()]) for U, r in G.items()]

    def _deser(self, k, m, S):
        K, D, Br = self.K, self.Dalg, self.K.KLRWBraid
        G = {}
        for U, row in S:
            U = frozenset(U)
            r = {}
            for U2, terms in row:
                U2 = frozenset(U2)
                st = self.env[m].state(U2)
                x = K.zero()
                for word, cfs in terms:
                    c = D.zero()
                    for e, q in cfs:
                        c += QQ(q) * D.monomial(*e)
                    x += K.term(Br._element_constructor_(st, word), c)
                r[U2] = x
            G[U] = r
        return G

    def precompute(self):
        """envelope differentials and shifts at every source (shared by forked workers)"""
        t0 = time.time()
        for k in self.ideal:
            for U in self.sources(k):
                self.env[k].d(U)
                self.D(k, U)
        log("   precomputed the envelope differentials at %d sources [%.0fs, peak %.2f GB]" % (
            sum(len(self.sources(k)) for k in self.ideal), time.time() - t0, peak_gb()))

    def lift(self, workers=1):
        """per-vertex lift at parameters 1 (20 section 6), all pairs, all orders; pairs of one order in parallel"""
        global _BR
        t0 = time.time()
        K, sp = self.K, self.sp
        self.g = {}
        tl = time.time()
        by_n = defaultdict(list)
        for km in self.selected_pairs():
            by_n[self.order(*km)].append(km)
        if workers > 1:
            self.precompute()
        for n in sorted(by_n):
            todo = by_n[n]
            if self.ckpt_dir:
                rest = []
                for km in todo:
                    G = self._ckpt_load(*km)
                    if G is None:
                        rest.append(km)
                        continue
                    if G:
                        self.g[km] = G
                    self.stats["terms_order%d" % n] += sum(len(list(x)) for r in G.values() for x in r.values())
                    self.stats["ckpt_loaded"] += 1
                if len(rest) < len(todo):
                    log("   order %d: %d of %d pairs read from the checkpoint %s" % (n, len(todo) - len(rest), len(todo),
                                                                                   self.ckpt_dir))
                todo = rest
            if workers > 1 and len(todo) >= workers:
                import multiprocessing as mp
                _BR = self
                todo = sorted(todo, key=lambda km: -len(self.sources(km[0])))
                lim = self.mem_limit_gb
                self.mem_limit_gb = getattr(self, "worker_mem_gb", 2.0)
                with mp.get_context("fork").Pool(min(workers, len(todo)), maxtasksperchild=1) as pool:
                    for km, S, delta, mx, dt, vl in pool.imap_unordered(_w_lift, todo):
                        if self.vlog is not None:
                            for line in vl:
                                self.vlog.write(line)
                            self.vlog.flush()
                        for a, v in delta.items():
                            self.stats[a] += v
                        for a, v in mx.items():
                            self.stats[a] = max(self.stats[a], v)
                        G = self._deser(km[0], km[1], S)
                        if G:
                            self.g[km] = G
                        if self.ckpt_dir:
                            self._ckpt_save(km[0], km[1], S)
                        nt = sum(len(list(x)) for r in G.values() for x in r.values())
                        self.stats["terms_order%d" % n] += nt
                        if time.time() - tl > 30 or self.ckpt_dir:
                            log("   lift S_%d -> S_%d (order %d): %d terms [%.0fs in the worker]; systems so far %d, max "
                                "unknowns %d [%.0fs, peak %.2f GB]" % (km[0], km[1], n, nt, dt, self.stats["systems"],
                                                                      self.stats["max_unknowns"], time.time() - t0, peak_gb()))
                            tl = time.time()
                _BR = None
                self.mem_limit_gb = lim
                log("   order %d done: %d pairs [%.0fs]" % (n, len(todo), time.time() - t0))
                continue
            for (k, m) in todo:
                G = self._lift_pair(k, m, n, workers if (workers > 1 and len(todo) < workers) else 1)
                if G:
                    self.g[(k, m)] = G
                if self.ckpt_dir:
                    self._ckpt_save(k, m, self._ser(G))
                nt = sum(len(list(x)) for r in G.values() for x in r.values())
                self.stats["terms_order%d" % n] += nt
                if time.time() - tl > 30 or n <= 1 and len(self.pairs) < 40:
                    log("   lift S_%d -> S_%d (order %d): %d terms; systems so far %d, max unknowns %d [%.0fs, peak %.2f GB]" % (
                        k, m, n, nt, self.stats["systems"], self.stats["max_unknowns"], time.time() - t0, peak_gb()))
                    tl = time.time()
        self.timing["lift"] = time.time() - t0
        log("   lift: %d components non-zero of %d pairs; %d local systems (%d skipped: zero right-hand side), "
            "max unknowns %d, max equations %d [%.0fs, peak %.2f GB]" % (
                len(self.g), len(self.selected_pairs()), self.stats["systems"], self.stats["zero_rhs"], self.stats["max_unknowns"],
                self.stats["max_rows"], time.time() - t0, peak_gb()))

    # ----------------------------------------------------------------------------------- checkpoints (Round 2)
    _CKPT_KEYS = ("case", "chains", "gens", "mode", "piece", "levels")      # must match (code too, unless --ckpt-any-code)

    def _ckpt_header(self):
        """what a checkpointed component depends on: case, chains, generators and scalars, mode, and (after R22, G3)
        --piece, --levels and the code version; solver and ansatz are recorded for information (any solution of a
        local system is admissible, so components of different solvers may be combined)"""
        info = self.run_info()
        return dict(format="22-ckpt-v2", case=list(self.case), chains={str(k): [list(l), list(r)] for k, (l, r) in
                                                                       sorted(self.chains.items())},
                    gens={"%d->%d" % km: [list(self.rho_b[km].word()), str(self.scal[km]), str(self.gen[km])]
                          for km in sorted(self.rho_b)}, mode=self.sp.mode,
                    piece=self.piece, levels=None if self.levels is None else list(self.levels),
                    code=info["code"]["22_brane.py sha256"], solver=info["solver"], ansatz=info["ansatz"])

    def _ckpt_path(self, k, m):
        return os.path.join(self.ckpt_dir, "g_%d_%d.json.gz" % (k, m))

    def _ckpt_save(self, k, m, S):
        os.makedirs(self.ckpt_dir, exist_ok=True)
        path = self._ckpt_path(k, m)
        with gzip.open(path + ".tmp", "wt") as fh:
            json.dump(dict(header=self._ckpt_header(), pair=[k, m], rows=S), fh, separators=(",", ":"))
        os.replace(path + ".tmp", path)

    def _ckpt_load(self, k, m):
        """the component g_km at parameters 1 from the checkpoint directory, or None; refuses a checkpoint written by
        a run with other chains / generators / scalars"""
        path = self._ckpt_path(k, m)
        if not os.path.exists(path):
            return None
        rec = json.load(gzip.open(path, "rt"))
        mine = json.loads(json.dumps(self._ckpt_header()))
        theirs = rec["header"]
        old = theirs.get("format") == "22-ckpt-v1"
        if old and not self.ckpt_any_code:
            raise PipelineError("lift", "the checkpoint records code version, --piece and --levels (format 22-ckpt-v2)",
                                "%s is of the old format 22-ckpt-v1 (use --ckpt-any-code to accept it)" % path)
        keys = ("case", "chains", "gens", "mode") if old else self._CKPT_KEYS
        bad = [a for a in keys if theirs.get(a) != mine[a]]
        if not old and theirs.get("code") != mine["code"] and not self.ckpt_any_code:
            bad.append("code")
        if bad:
            raise PipelineError("lift", "the checkpoint was written by the same construction (case, chains, generators, "
                                "mode, piece, levels, code version)", "%s does not match this run in %s" % (path, bad))
        if old or theirs.get("code") != mine["code"]:
            log("   WARNING: checkpoint %s accepted with --ckpt-any-code (written by code %s)" % (
                path, "of format 22-ckpt-v1" if old else theirs.get("code")))
        return self._deser(k, m, [(U, [(U2, [(tuple(w), [(tuple(e), q) for e, q in cfs]) for w, cfs in terms])
                                       for U2, terms in row]) for U, row in rec["rows"]])

    def _lift_pair(self, k, m, n, workers=1):
        """the component g_km, source by source in increasing |U|; with workers > 1 the sources of one size are
        solved in parallel (forked processes; they only read the rows of smaller |U|)"""
        global _BR
        mids = [l for l in self.ideal if self.ideal[m] < self.ideal[l] < self.ideal[k]
                and (k, l) in self.g and (l, m) in self.g]
        G = {}
        srcs = self.sources(k)
        if workers <= 1:
            tl = time.time()
            for iU, U in enumerate(srcs):
                if iU % 32 == 31:
                    self._memory_guard()
                row = self._vertex(k, m, n, U, G, mids)
                if row:
                    G[U] = row
                if time.time() - tl > 120:
                    log("      S_%d -> S_%d: %d of %d sources done (|U| = %d); systems so far %d, max unknowns %d, "
                        "klrw cache clears %d [peak %.2f GB]" % (k, m, iU + 1, len(srcs), len(U), self.stats["systems"],
                                                               self.stats["max_unknowns"], self.stats["klrw_cache_clears"],
                                                               peak_gb()))
                    tl = time.time()
            return G
        import multiprocessing as mp
        by_size = defaultdict(list)
        for U in srcs:
            by_size[len(U)].append(U)
        for h in sorted(by_size):
            todo = by_size[h]
            if len(todo) < 2 * workers:
                for U in todo:
                    row = self._vertex(k, m, n, U, G, mids)
                    if row:
                        G[U] = row
                continue
            self._cur = (k, m, n, G, mids)
            _BR = self
            chunks = [todo[i::workers * 4] for i in range(workers * 4)]
            lim = self.mem_limit_gb
            self.mem_limit_gb = getattr(self, "worker_mem_gb", 2.0)
            with mp.get_context("fork").Pool(workers, maxtasksperchild=2) as pool:
                for rows, delta, mx, vl in pool.imap_unordered(_w_vertices, [c for c in chunks if c]):
                    if self.vlog is not None:
                        for line in vl:
                            self.vlog.write(line)
                        self.vlog.flush()
                    for a, v in delta.items():
                        self.stats[a] += v
                    for a, v in mx.items():
                        self.stats[a] = max(self.stats[a], v)
                    for U, S in rows:
                        G[frozenset(U)] = self._deser(k, m, [(U, S)])[frozenset(U)]
            self.mem_limit_gb = lim
            _BR = None
            self._cur = None
        return G

    def _vertex(self, k, m, n, U, G, mids):
        """the row g_km(U -> .) (parameters 1), given the rows at the vertices below U; with --vertex-log one JSON line
        per source (time, winning tier, unknowns of the successful system, terms of the row)"""
        if self.vlog is None:
            return self._vertex0(k, m, n, U, G, mids)
        t0 = time.time()
        before = {a: v for a, v in self.stats.items() if a.startswith("tier") or a == "zero_rhs"}
        row = self._vertex0(k, m, n, U, G, mids)
        won = [a for a, v in self.stats.items() if (a.startswith("tier") or a == "zero_rhs") and v != before.get(a, 0)]
        self.vlog.write(json.dumps(dict(pair=[k, m], U=sorted(U), h=len(U), secs=round(time.time() - t0, 2),
                                        tier=won[0] if won else None, unknowns=self.stats.get("_last_unknowns", 0),
                                        terms=sum(len(list(x)) for x in (row or {}).values()),
                                        peak=round(peak_gb(), 3))) + "\n")
        self.vlog.flush()
        return row

    def _vertex0(self, k, m, n, U, G, mids):
        K, sp = self.K, self.sp
        Sk, Sm = self.env[k], self.env[m]
        if n == 1 and not U:
            return {frozenset(): self.gen[(k, m)]} if not self.gen[(k, m)].is_zero() else None
        self._bound_caches()
        _t = time.time()
        rhs = defaultdict(lambda: QQ(0))
        for Up, y in Sk.d(U).items():
            for w, z in G.get(Up, {}).items():
                for kk, v in sp.coords(y * z).items():
                    rhs[(w, kk)] -= v
        for l in mids:
            for Upp, y in self.g[(k, l)].get(U, {}).items():
                for w, z in self.g[(l, m)].get(Upp, {}).items():
                    for kk, v in sp.coords(y * z).items():
                        rhs[(w, kk)] -= v
        rhs = {a: v for a, v in rhs.items() if v}
        self.stats["t_rhs"] += time.time() - _t
        if not rhs:
            self.stats["zero_rhs"] += 1
            return None
        hU = len(U) + n - 1
        allU2 = self.verts_of_size(m, hU)
        # tier 0: target vertices U2 whose differential reaches the support of the right-hand side, Laurent exponents
        # >= -bound*n; tier 1: those U2, complete pieces; tier 2: all U2, complete pieces (the guarantee)
        Wr = set(w for (w, _) in rhs)
        near = [U2 for U2 in allU2 if any(w in Wr for w in Sm.d(U2))]
        res = None
        if self.lead and near:
            res = self._lead_tiers(k, m, n, U, rhs, near, allU2)
        if res is None and self.bound and near and self.sp.mode == "one":
            res = self._solve_at(k, m, n, U, rhs, near, low=-self.bound * n)
            if res is not None:
                self.stats["tier0"] += 1
        if res is None and near and len(near) < len(allU2):
            res = self._solve_at(k, m, n, U, rhs, near)
            if res is not None:
                self.stats["tier1"] += 1
        if res is None:
            res = self._solve_at(k, m, n, U, rhs, allU2, final=True)
            if res is None:
                nu = self.stats.get("_last_unknowns", 0)
                raise PipelineError("lift", self._hyp(n, U), "S_%d -> S_%d (order %d) at the source U = %s (|U| = %d, "
                                    "state %s): the right-hand side is not in the image (complete ansatz, %d unknowns)" % (
                                        k, m, n, sorted(U), len(U), Sk.state(U), nu),
                                    dict(pair=[k, m], order=n, U=sorted(U), unknowns=nu))
            self.stats["tier2"] += 1
        return res or None

    def bounded_piece(self, s, t, R, low, max_dots=8):
        """the part of the parameter-1 degree piece of e(s) A e(t) whose forced Laurent exponents are all >= low
        (a coordinate subspace of 20_modmaps.Space.piece; used only as a first, restricted ansatz)"""
        key = (str(s), str(t), tuple(R), low)
        hit = self._bpiece.get(key)
        if hit is not None:
            return hit
        sp, gr, D, K = self.sp, self.gr, self.Dalg, self.K
        out = []
        for b in sp.braids(s, t):
            Rb = F.vsub(tuple(R), sp.vec(K.braid_degree(b)))
            if Rb[gr.qi] % 2 or Rb[gr.qi] < 0:
                continue
            nd = Rb[gr.qi] // 2
            if nd > max_dots:
                continue
            for cm in itertools.combinations_with_replacement(sorted(gr.mult), nd):
                Rp = Rb
                for c in cm:
                    Rp = F.vsub(Rp, gr.ddeg[c])
                e = gr.solve(Rp)
                if e is None or min(e) < low:
                    continue
                per = Counter(cm)
                lists = []
                for c, kk in sorted(per.items()):
                    vs = ["x_%d_%d" % (c, i + 1) for i in range(gr.mult[c])]
                    lists.append(list(itertools.combinations_with_replacement(vs, kk)))
                for combo in itertools.product(*lists):
                    mon = D.one()
                    for tup in combo:
                        for v in tup:
                            mon = mon * D(v)
                    out.append(K.term(b, mon))
        if len(self._bpiece) > 50000 or self._bpiece_n > 2 * self.cache_entries:
            self._bpiece.clear()
            self._bpiece_n = 0
        self._bpiece[key] = out
        self._bpiece_n += len(out)
        return out

    @staticmethod
    def _lab(word, n):
        """strand bijection of a braid word on n strands: lab[j] = source position of the strand ending at j"""
        lab = list(range(n))
        for l in word:
            lab[l - 1], lab[l] = lab[l], lab[l - 1]
        return tuple(lab)

    def _braids_by_lab(self, s, t):
        key = (str(s), str(t))
        v = self._blab.get(key)
        if v is None:
            n = len(s)
            v = self._blab[key] = {self._lab(b.word(), n): tuple(b.word()) for b in self.sp.braids(s, t)}
        return v

    def _cpos(self, s):
        """for a state: position -> (colour, index among the strands of that colour from the left) or None (red), and
        the inverse map"""
        key = str(s)
        v = self._cposc.get(key)
        if v is None:
            cnt = Counter()
            fw = []
            for x in s:
                if x.is_framing():
                    fw.append(None)
                else:
                    cnt[x.node] += 1
                    fw.append((x.node, cnt[x.node]))
            v = self._cposc[key] = (fw, {ci: j for j, ci in enumerate(fw) if ci is not None})
        return v

    def _dotvars(self):
        """(colour, index) of the dot exponents in the coordinate tuples of mode "one", and the inverse"""
        if self._dn is None:
            dn = [g for i, g in enumerate(self.sp.gens) if i not in self.sp.pidx]
            assert all(g.startswith("x_") for g in dn)
            self._dn = [(int(g.split("_")[1]), int(g.split("_")[2])) for g in dn]
            self._dpos = {ci: i for i, ci in enumerate(self._dn)}
        return self._dn, self._dpos

    def _lead_braids(self, U, sU, Sm, keys, U2s, dots=True):
        """{U2: {braid word: set of dot exponent tuples, or None = all}}: the basis elements x^alpha psi_b of
        e(s_U) A e(s_U2) whose product with a term x^beta psi_tau of d_m(U2 -> w) has the TOP term of a coordinate
        (w, word_r, gamma) in `keys`: lab(word_r) = lab(b) o lab(tau) and gamma = alpha + (beta carried through b)
        (Round 2).  dots=False: only the braid condition (all dot monomials of those braids)."""
        _t = time.time()
        out = self._lead_braids0(U, sU, Sm, keys, U2s, dots)
        self.stats["t_lead"] += time.time() - _t
        return out

    def _lead_braids0(self, U, sU, Sm, keys, U2s, dots):
        n = len(sU)
        dots = dots and self.sp.mode == "one"
        if dots:
            dn, dpos = self._dotvars()
            cpU = self._cpos(sU)[0]
        byw = defaultdict(list)
        for (w, (word, e)) in keys:
            byw[w].append((self._lab(word, n), e))
        out = {}
        for U2 in U2s:
            cand = {}
            sU2 = Sm.state(U2)
            bm = None
            for w, y in Sm.d(U2).items():
                lr = byw.get(w)
                if not lr:
                    continue
                if bm is None:
                    bm = self._braids_by_lab(sU, sU2)
                    inv2 = self._cpos(sU2)[1]
                for tb, cf in y:
                    lt = self._lab(tb.word(), n)
                    inv = [0] * n
                    for j, i in enumerate(lt):
                        inv[i] = j
                    if dots:
                        betas = set(tuple(x for i, x in enumerate(e) if i not in self.sp.pidx)
                                    for e, c in cf.iterator_exp_coeff())
                    for r, gam in lr:
                        lb = tuple(r[inv[i]] for i in range(n))
                        word = bm.get(lb)
                        if word is None:
                            continue
                        if not dots:
                            cand[word] = None
                            continue
                        st = cand.setdefault(word, set())
                        if st is None:
                            continue
                        for beta in betas:
                            al = list(gam)
                            for idx, ex in enumerate(beta):
                                if ex:
                                    j0 = lb[inv2[dn[idx]]]        # source position of that strand
                                    al[dpos[cpU[j0]]] -= ex
                            if min(al) >= 0:
                                st.add(tuple(al))
            cand = {wd: v for wd, v in cand.items() if v is None or v}
            if cand:
                out[U2] = cand
        return out

    @staticmethod
    def _merge_allowed(A, B):
        grew = False
        for U2, d in B.items():
            old = A.setdefault(U2, {})
            for wd, als in d.items():
                if wd not in old:
                    old[wd] = None if als is None else set(als)
                    grew = True
                elif old[wd] is not None:
                    if als is None:
                        old[wd] = None
                        grew = True
                    elif not als <= old[wd]:
                        old[wd] |= als
                        grew = True
        return grew

    def _lead_tiers(self, k, m, n, U, rhs, near, allU2):
        """tier L (Round 2): unknowns = the basis elements of _lead_braids (leading-term match with the right-hand
        side); if the system is not solvable, saturate: add the elements whose top terms match the coordinates
        produced by the current columns (not matched before), at most self.lead_rounds times; then once with all dot monomials of the braids found (exponents bounded as in
        tier 0 if --bound).  None if no round solves (the caller falls back to tiers 0-2)"""
        Sm = self.env[m]
        sU = self.env[k].state(U)
        low = -self.bound * n if (self.bound and self.sp.mode == "one") else None
        allowed = self._lead_braids(U, sU, Sm, rhs, near)
        seen = set(rhs)
        for rnd in range(self.lead_rounds + 1):
            tgt = [U2 for U2 in allU2 if U2 in allowed]
            if tgt:
                res = self._solve_at(k, m, n, U, rhs, tgt, low=low, allowed=allowed)
                if res is not None:
                    self.stats["tierL%d" % rnd] += 1
                    return res
            if rnd == self.lead_rounds:
                break
            # saturation: elements whose top term is a coordinate produced by the current columns (not yet matched);
            # they may be needed to cancel the lower terms of the current unknowns.  (Matching only the residual,
            # rhs modulo the span of the columns, was tried: more fallbacks on sl_4 w2 and D_4 w1.)
            new = set(self._last_keys) - seen
            seen |= new
            if not self._merge_allowed(allowed, self._lead_braids(U, sU, Sm, new, allU2)):
                break
        if self.sp.mode == "one":
            allb = {U2: {wd: None for wd in d} for U2, d in allowed.items()}
            tgt = [U2 for U2 in allU2 if U2 in allb]
            res = self._solve_at(k, m, n, U, rhs, tgt, low=low, allowed=allb)
            if res is not None:
                self.stats["tierLb"] += 1
                return res
        self.stats["lead_fallback"] += 1
        return None

    def _named_elements(self, s, t, R, low, ok):
        """the basis elements x^alpha psi_b (b given by its word, alpha a dot exponent tuple in the coordinate format of
        mode "one") listed in ok = {word: set of alpha} that lie in the parameter-1 degree piece R of e(s) A e(t) --
        with low, in its bounded part -- exactly the elements bounded_piece / Space.piece would list (same membership
        test: q-degree, colour content solvable in the parameter lattice, exponents >= low, at most 8 resp.
        Space.max_dots dots); Round 2"""
        gr, sp, K, D = self.gr, self.sp, self.K, self.Dalg
        key = (str(s), str(t))
        bw = self._bword.get(key)
        if bw is None:
            bw = self._bword[key] = {tuple(b.word()): (b, sp.vec(K.braid_degree(b))) for b in sp.braids(s, t)}
        dn, _ = self._dotvars()
        dpos = [i for i in range(len(sp.gens)) if i not in sp.pidx]
        maxd = 8 if low is not None else sp.max_dots
        out = []
        for wd, als in ok.items():
            hit = bw.get(wd)
            if hit is None:
                continue
            b, db = hit
            Rb = F.vsub(tuple(R), db)
            if Rb[gr.qi] % 2 or Rb[gr.qi] < 0:
                continue
            nd = Rb[gr.qi] // 2
            if nd > maxd:
                continue
            for al in als:
                if sum(al) != nd:
                    continue
                Rp = Rb
                for i, a in enumerate(al):
                    for _ in range(a):
                        Rp = F.vsub(Rp, gr.ddeg[dn[i][0]])
                e = gr.solve(Rp)
                if e is None or (low is not None and min(e) < low):
                    continue
                full = [0] * len(sp.gens)
                for i, a in zip(dpos, al):
                    full[i] = a
                out.append(K.term(b, D.monomial(*full)))
        return out

    def _piece_index(self, s, t, R, low):
        """{braid word: {dot exponent tuple (coordinate format of the mode): basis element}} of the (bounded) piece"""
        key = (str(s), str(t), tuple(R), low)
        hit = self._pindex.get(key)
        if hit is not None:
            return hit
        sp = self.sp
        pc = sp.piece(s, t, R) if low is None else self.bounded_piece(s, t, R, low)
        out = defaultdict(dict)
        for a in pc:
            (b, mon), = list(a)
            (e,) = mon.exponents()
            e = tuple(x for i, x in enumerate(e) if i not in sp.pidx) if sp.mode == "one" else tuple(e)
            out[tuple(b.word())][e] = a
        out = dict(out)
        if self._pindex_n > 2 * self.cache_entries:
            self._pindex.clear()
            self._pindex_n = 0
        self._pindex[key] = out
        self._pindex_n += len(pc)
        return out

    def _bound_caches(self, force=False):
        """klrw's product caches (KLRW.product_on_basis, the dot action's _act_on_bases_, braid_degree) grow without
        bound (about 2 KB per entry, 22_pipeline.md Round 2): clear them when their number of entries exceeds
        self.cache_entries, or always with force (caches only; results do not change)"""
        K = self.K
        try:
            pc, ac = K.product_on_basis.cache, K.right_base_action._act_on_bases_.cache
            if force or len(pc) + len(ac) > self.cache_entries:
                K.product_on_basis.clear_cache()
                K.right_base_action._act_on_bases_.clear_cache()
                self.stats["klrw_cache_clears"] += 1
            if len(K.braid_degree.cache) > self.cache_entries:
                K.braid_degree.clear_cache()
        except AttributeError:
            pass
        if len(self._colcache) > 4 * self.cache_entries // 10:
            self._colcache.clear()
        if len(self.sp._piece) > self.cache_entries // 60:      # complete degree pieces (20_modmaps.Space)
            self.sp._piece.clear()
        if len(self._bword) > self.cache_entries // 30:
            self._bword.clear()

    def _solve_modp(self, cols, bidx):
        """a particular solution of sum_j x_j cols[j] = b (cols: dicts row -> QQ) by 15_lib.solve_mod_p (sparse
        Gaussian elimination over GF(p), free unknowns 0), lifted to QQ (small integers or rational reconstruction) and
        CHECKED exactly over QQ.  None: inconsistent mod p; "retry": the lift is not an exact solution"""
        p = F.PRIME

        def red(v):
            d = v.denominator()
            return int(v.numerator()) % p if d == 1 else int(v.numerator()) * pow(int(d), p - 2, p) % p

        cp = [{i: red(v) for i, v in c.items() if v} for c in cols]
        bp = {i: red(v) for i, v in bidx.items()}
        xs, _ = F.solve_mod_p(len(cols), cp, rhs=bp, verbose=False)
        if xs is None:
            return None
        xq = [F.lift(v) if v else QQ(0) for v in xs]
        acc = defaultdict(lambda: QQ(0))
        for j, xj in enumerate(xq):
            if xj:
                for i, v in cols[j].items():
                    acc[i] += xj * v
        if {i: v for i, v in acc.items() if v} != {i: v for i, v in bidx.items() if v}:
            return "retry"
        return xq

    def _solve_at(self, k, m, n, U, rhs, U2s, low=None, allowed=None, final=False):
        """the local system at the source U with unknowns the complete degree pieces of e_U A e_U2, U2 in U2s (or,
        with low, their bounded part; with allowed = {U2: braid words}, only those braids); returns the row
        {U2: element} of a particular solution, or None if the system has no solution"""
        K, sp = self.K, self.sp
        Sk, Sm = self.env[k], self.env[m]
        c = F.vsub(self.pot[k], self.pot[m])
        _t = time.time()
        sU = Sk.state(U)
        unknowns = []
        for U2 in U2s:
            R = F.vadd(F.vsub(self.D(k, U), self.D(m, U2)), c)
            if allowed is not None:
                okU2 = allowed.get(U2) or {}
                if sp.mode == "one" and all(als is not None for als in okU2.values()):
                    # only named elements x^alpha psi_b: test their degree directly (no enumeration of the piece)
                    unknowns.extend((U2, a) for a in self._named_elements(sU, Sm.state(U2), R, low, okU2))
                    continue
                # indexed piece: braid word -> dot exponents -> basis element (built once per piece, then dict lookups)
                idx = self._piece_index(sU, Sm.state(U2), R, low)
                for wd, als in okU2.items():
                    d = idx.get(wd)
                    if not d:
                        continue
                    if als is None:
                        unknowns.extend((U2, a) for a in d.values())
                    else:
                        for al in als:
                            a = d.get(al)
                            if a is not None:
                                unknowns.append((U2, a))
                continue
            pc = sp.piece(sU, Sm.state(U2), R) if low is None else self.bounded_piece(sU, Sm.state(U2), R, low)
            for a in pc:
                unknowns.append((U2, a))
        self.stats["_last_unknowns"] = len(unknowns)
        self.stats["t_piece"] += time.time() - _t
        self._last_keys = {}
        if not unknowns:
            return None
        _t = time.time()
        keys = {}
        cols = []
        for (U2, a) in unknowns:
            # a = x^alpha * psi_b (dots at the source): a * y = x^alpha * (psi_b * y), so the products psi_b * d_m(U2)
            # are computed once per (target vertex, braid) and the dot monomial only shifts the coordinates
            (b, mon), = list(a)
            base = self._base_col(m, U2, sU, b)
            (al,) = mon.exponents()
            if sp.mode == "one":       # coordinates at parameters 1 carry the dot exponents only
                al = tuple(x for i, x in enumerate(al) if i not in sp.pidx)
            else:
                al = tuple(al)
            col = {}
            for (w, (word, e)), v in base:
                key = (w, (word, tuple(x + y for x, y in zip(e, al))))
                i = keys.get(key)
                if i is None:
                    i = keys[key] = len(keys)
                col[i] = col.get(i, 0) + v
            cols.append(col)
        self._last_keys = dict(keys)          # the coordinates produced by the columns (tier L saturation)
        for key in rhs:
            if key not in keys:
                keys[key] = len(keys)
        self.stats["t_cols"] += time.time() - _t
        _t = time.time()
        self.stats["systems"] += 1
        self.stats["unknowns"] += len(unknowns)
        self.stats["max_unknowns"] = max(self.stats["max_unknowns"], len(unknowns))
        self.stats["max_rows"] = max(self.stats["max_rows"], len(keys))
        bidx = {keys[key]: v for key, v in rhs.items()}

        def sage_system():
            M = matrix(QQ, len(keys), len(unknowns), sparse=True)
            for j, col in enumerate(cols):
                for i, v in col.items():
                    if v:
                        M[i, j] = v
            b = vector(QQ, len(keys), sparse=True)
            for i, v in bidx.items():
                b[i] = v
            return M, b

        if self.dump_dir and len(unknowns) >= self.dump_min:
            from sage.all import save
            self.stats["_dumped"] += 1
            save(sage_system(), os.path.join(self.dump_dir, "system_%d_%d_%s_%d.sobj" % (
                k, m, "".join(sorted(U)), self.stats["_dumped"])))
        # sparse elimination mod p (15_lib.solve_mod_p) + exact check over QQ; Sage's exact solver only as a fallback
        # (Round 2: 0.06 s instead of 11 s on a 7676 x 2546 system of sl_6 w3 step 0, 22_bench_solve.py)
        x = "exact" if self.exact_solver else self._solve_modp(cols, bidx)
        if x is None and not final:
            self.stats["t_solve"] += time.time() - _t
            return None                # inconsistent mod p: this (restricted) tier fails, the next one is tried
        if x is None or isinstance(x, str):
            why = {"exact": "exact_solves", "retry": "modp_retry"}.get(x, "modp_confirm_final")
            self.stats[why] += 1
            M, b = sage_system()
            try:
                x = M.solve_right(b)
            except ValueError:
                self.stats["t_solve"] += time.time() - _t
                return None
            if why == "modp_confirm_final":
                self.stats["modp_false_negative"] += 1     # inconsistent mod p but solvable over QQ
        row = defaultdict(lambda: K.zero())
        for (U2, a), xi in zip(unknowns, x):
            if xi:
                row[U2] += xi * a
        self.stats["t_solve"] += time.time() - _t
        return {U2: e for U2, e in row.items() if not e.is_zero()}

    def _memory_guard(self):
        """bound the caches (klrw's cached products, the degree pieces, the column cache) by the resident memory of
        this process: above self.mem_limit_gb they are cleared (they are caches only; results do not change)"""
        try:
            import subprocess
            rss = int(subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())], capture_output=True, text=True,
                                     timeout=10).stdout.strip() or 0) / 1048576.0
        except Exception:
            return
        if rss > self.mem_limit_gb:
            self.K.clear_cache(verbose=False)
            try:
                self.K.right_base_action._act_on_bases_.clear_cache()    # not reached by KLRW.clear_cache
            except AttributeError:
                pass
            self.sp._piece.clear()
            self._colcache.clear()
            self._bpiece.clear()
            self._pindex.clear()
            import gc
            gc.collect()
            self.stats["cache_clears"] += 1

    def _base_col(self, m, U2, s, b):
        """coordinates (parameters 1) of psi_b * d_m(U2 -> w) for all w, cached across sources and pairs"""
        key = (m, U2, b)
        v = self._colcache.get(key)
        if v is None:
            self.stats["col_products"] += 1
            pb = self.K.monomial(b)
            v = []
            for w, y in self.env[m].d(U2).items():
                for kk, c in self.sp.coords(pb * y).items():
                    v.append(((w, kk), c))
            if len(self._colcache) > 200000:
                self._colcache.clear()
            self._colcache[key] = v
        else:
            self.stats["col_cache_hits"] += 1
        return v

    @staticmethod
    def _hyp(n, U):
        h = len(U) + n - 2
        if h >= 1:
            return "e(s_U) S_m exact in homological degree %d (20 (H-mod)(b); 20 section 6)" % h
        if n == 1:
            return "the generator is a module map Delta_k -> Delta_m (20 (H-mod)(c))"
        return "the module composites cancel on H_0 (order 2 at the empty vertex)"

    # ============================================================================================ stage 4
    def restore_and_rescale(self):
        """Laurent monomial of every term (forced by degree), then envelope rescalings mu_k = p^{f_k}, f chosen by
        difference constraints per parameter: every exponent >= 0; f = 0 on the top level and, level by level
        downwards, the LARGEST feasible f_m = min_k (f_k + low_km) (so the gluing exponents are as small as the
        constraints allow given f_top = 0), then a common shift making every f_k >= 0 (22_pipeline.md section 1, stage 5)"""
        t0 = time.time()
        gr, Dalg, K = self.gr, self.Dalg, self.K
        npar = len(gr.pnames)
        terms = []
        minexp = {}
        for (k, m), G in self.g.items():
            c = F.vsub(self.pot[k], self.pot[m])
            low = [None] * npar
            for U, r in G.items():
                for U2, x in r.items():
                    R = F.vadd(F.vsub(self.D(k, U), self.D(m, U2)), c)
                    for b, cf in x:
                        Rb = F.vsub(R, self.sp.vec(K.braid_degree(b)))
                        for e, q in cf.iterator_exp_coeff():
                            dots = {g: a for g, a in zip(self.sp.gens, e) if a and g.startswith("x_")}
                            assert all(a == 0 for g, a in zip(self.sp.gens, e) if not g.startswith("x_"))
                            Rp = Rb
                            for g, a in dots.items():
                                for _ in range(a):
                                    Rp = F.vsub(Rp, gr.ddeg[int(g.split("_")[1])])
                            pe = gr.solve(Rp)
                            if pe is None:
                                raise PipelineError("restore", "every term homogeneous in the Laurent multidegree",
                                                    "S_%d -> S_%d, %s -> %s" % (k, m, sorted(U), sorted(U2)))
                            low = [x2 if l is None else min(l, x2) for l, x2 in zip(low, pe)]
                            terms.append(((k, m), U, U2, b, dots, pe, q))
            minexp[(k, m)] = low
        # difference constraints per parameter: f_m <= f_k + low_km for every component k -> m (a DAG, higher
        # level -> lower level); take f = 0 at the top level and the largest feasible value elsewhere
        order = sorted(self.ideal, key=lambda k: -self.level[k])
        f = {k: [0] * npar for k in self.ideal}
        top = max(self.level.values())
        for m in order:
            if self.level[m] == top:
                continue
            bounds = [minexp[(k, m)] for k in self.ideal if (k, m) in minexp]
            best = [None] * npar
            for k in self.ideal:
                if (k, m) not in minexp:
                    continue
                for i in range(npar):
                    v = f[k][i] + minexp[(k, m)][i]
                    best[i] = v if best[i] is None else min(best[i], v)
            f[m] = [0 if v is None else v for v in best]
        # normalise: subtract the minimum so that every envelope monomial is polynomial
        mn = [min(f[k][i] for k in f) for i in range(npar)]
        f = {k: [a - b for a, b in zip(v, mn)] for k, v in f.items()}
        out = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: K.zero())))
        maxexp = [0] * npar
        for (k, m), U, U2, b, dots, pe, q in terms:
            ex = [x + f[k][i] - f[m][i] for i, x in enumerate(pe)]
            if any(x < 0 for x in ex):
                raise PipelineError("restore", "the rescaled brane is polynomial", "negative exponent at S_%d -> S_%d" % (k, m))
            maxexp = [max(a, x) for a, x in zip(maxexp, ex)]
            mon = Dalg(q)
            for nme, a in zip(gr.pnames, ex):
                if a:
                    mon *= Dalg(nme) ** a
            for g, a in dots.items():
                mon *= Dalg(g) ** a
            out[(k, m)][U][U2] += K.term(b, mon)
        self.gp = {km: {U: {U2: x for U2, x in r.items() if not x.is_zero()} for U, r in G.items()} for km, G in out.items()}
        self.resc = {k: {gr.pnames[i]: a for i, a in enumerate(v) if a} for k, v in f.items()}
        # final potentials pi'_k = pi_k + deg mu_k
        self.pot_final = {}
        for k in self.ideal:
            v = self.pot[k]
            for i, a in enumerate(f[k]):
                for _ in range(a):
                    v = F.vadd(v, gr.pdeg[i])
            self.pot_final[k] = v
        self.timing["restore"] = time.time() - t0
        log("   restore + rescale: %d gluing terms; envelope monomials: %d non-trivial; max exponent per parameter %s [%.0fs]" % (
            len(terms), sum(1 for v in self.resc.values() if v), {gr.pnames[i]: a for i, a in enumerate(maxexp) if a}, time.time() - t0))

    # ============================================================================================ stage 5
    def row(self, k, U, gmap=None):
        """all components of D out of (k, U): dict (m, U2) -> element (polynomial brane)"""
        gmap = self.gp if gmap is None else gmap
        out = {(k, U2): x for U2, x in self.env[k].d(U).items()}
        for m in self.ideal:
            if (k, m) in gmap:
                for U2, x in gmap[(k, m)].get(U, {}).items():
                    out[(m, U2)] = x
        return out

    def dsq_at(self, k, U, gmap=None):
        self._bound_caches()
        acc = defaultdict(lambda: self.K.zero())
        for (m, U2), a in self.row(k, U, gmap).items():
            for (m2, w), b in self.row(m, U2, gmap).items():
                if m2 == k or self.selected(k, m2):
                    acc[(m2, w)] += a * b
        return [key for key, x in acc.items() if not x.is_zero()]

    def verify(self, nsample=None, seed=2, workers=1):
        """D^2 = 0 over Q[r, t, u] (no specialisation) at all sources, or at nsample random sources per envelope
        (always including the empty vertex and the one-element vertices)"""
        global _BR
        t0 = time.time()
        rng = random.Random(seed)
        nsrc = 0
        bad = []
        sample = {}
        for k in sorted(self.ideal):
            vs = self.sources(k)
            if nsample is not None and len(vs) > nsample:
                keep = [U for U in vs if len(U) <= 1]
                rest = [U for U in vs if len(U) > 1]
                vs = keep + rng.sample(rest, max(0, nsample - len(keep)))
            sample[k] = vs
            nsrc += len(vs)
        if workers > 1 and nsrc > self.verify_parallel_min:
            import multiprocessing as mp
            _BR = self
            jobs = []
            for k, vs in sample.items():
                for i in range(0, len(vs), 64):
                    jobs.append((k, i, vs[i:i + 64]))
            # blocks that passed are recorded next to the lift checkpoint and skipped by a later run on the SAME
            # brane.  Fingerprint (after R22, G4): sha256 of the code version and of the serialised polynomial brane
            # that is checked (every envelope term and every gluing term), and of the sample
            vck, passed = None, set()
            if self.ckpt_dir and os.path.isdir(self.ckpt_dir):
                h = self.brane_fingerprint()
                h.update(repr((nsample, seed, [(k, i, [sorted(U) for U in bl]) for k, i, bl in jobs])).encode())
                vck = os.path.join(self.ckpt_dir, "verify_passed_%s.jsonl" % h.hexdigest()[:16])
                if os.path.exists(vck):
                    with open(vck) as fh:
                        passed = {tuple(json.loads(line)) for line in fh if line.strip()}
                    log("   verify: %d of %d source blocks already passed (%s)" % (len(passed), len(jobs), vck))
            todo = [j for j in jobs if (j[0], j[1], len(j[2])) not in passed]
            ndone, tl = 0, time.time()
            with mp.get_context("fork").Pool(workers, maxtasksperchild=2) as pool:
                for k, i, n, bl in pool.imap_unordered(_w_verify, todo):
                    bad += [(k, U, nn) for U, nn in bl]
                    ndone += 1
                    if vck and not bl:
                        with open(vck, "a") as fh:
                            fh.write(json.dumps([k, i, n]) + "\n")
                    if time.time() - tl > 300 or bl:
                        tl = time.time()
                        log("      verify: %d of %d remaining source blocks done, %d defects [%.0fs]" % (
                            ndone, len(todo), len(bad), time.time() - t0))
            _BR = None
        else:
            for k, vs in sample.items():
                for U in vs:
                    d = self.dsq_at(k, U)
                    if d:
                        bad.append((k, sorted(U), len(d)))
        self.timing["verify"] = time.time() - t0
        tot = sum(len(self.sources(k)) for k in self.ideal)
        log("   VERIFY D^2 = 0 over Q[r,t,u] (envelopes and all gluing components, exact klrw products): %s at %d of %d "
            "sources%s [%.0fs, peak %.2f GB]" % ("PASS" if not bad else "FAIL (%d sources)" % len(bad), nsrc, tot,
                                                 "" if nsrc == tot else " (sample: all |U| <= 1 and random others, seed %d)" % seed,
                                                 time.time() - t0, peak_gb()))
        if bad:
            raise PipelineError("verify", "D^2 = 0 over the polynomial ring", "defects at %s" % bad[:5])
        return nsrc, tot

    def brane_fingerprint(self):
        """(after R22, G4) sha256 object over the code version and the serialised polynomial brane: every envelope
        term at every source and every gluing term (braid word, dot/parameter exponents, coefficient), in a fixed
        order.  A change of the code or of any term changes the fingerprint."""
        import hashlib
        h = hashlib.sha256()
        h.update(repr(sorted(code_version().items())).encode())
        names = list(self.Dalg.variable_names())

        def ser(x):
            return sorted((tuple(b.word()), tuple(e), str(q)) for b, cf in x for e, q in cf.iterator_exp_coeff())

        def key(U):
            return tuple(sorted(self.P.index[q] for q in U))
        h.update(repr(names).encode())
        for k in sorted(self.ideal):
            for U in sorted(self.sources(k), key=key):
                for U2, x in sorted(self.env[k].d(U).items(), key=lambda kv: key(kv[0])):
                    h.update(repr((k, key(U), key(U2), ser(x))).encode())
        for km in sorted(self.gp):
            for U in sorted(self.gp[km], key=key):
                for U2, x in sorted(self.gp[km][U].items(), key=lambda kv: key(kv[0])):
                    h.update(repr((km, key(U), key(U2), ser(x))).encode())
        return h

    def negative_control_term(self, seed=3):
        """double one coefficient of the polynomial brane; the D^2 check must fail at the affected sources"""
        keys = [(km, U, U2) for km, G in sorted(self.gp.items()) for U, r in G.items() for U2 in r]
        km, U, U2 = random.Random(seed).choice(keys)
        g2 = {a: {u: dict(r) for u, r in G.items()} for a, G in self.gp.items()}
        x = g2[km][U][U2]
        b, cf = list(x)[0]
        g2[km][U][U2] = x + self.K.term(b, cf)
        k = km[0]
        srcs = [(k, U)] + [(k, V) for V in self.env[k].vertices() if U in self.env[k].d(V)]
        srcs += [(k2, V) for k2 in self.ideal if (k2, k) in self.gp for V, r in self.gp[(k2, k)].items() if U in r]
        det = any(self.dsq_at(kk, V, g2) for kk, V in srcs)
        log("   negative control (one coefficient of S_%d -> S_%d at %s -> %s doubled): %s" % (
            km[0], km[1], sorted(U), sorted(U2), "detected" if det else "NOT DETECTED"))
        return det

    # ============================================================================================ H_0
    def h0_test(self, kind="module", nclasses=4, seed=5):
        """Singular, parameters 1: exactness in degrees > 0 and H_0 at the class of the states W_L w W_R (w a linear
        extension of P) and at `nclasses` random other classes"""
        MC = importlib.import_module("20_modcomplex")
        t0 = time.time()
        br = dict(env=self.env, g=self.gp, ideal=self.ideal, ctx=self.ctx)
        levels = dict(self.level)
        first = {(k, m): self.gp[(k, m)][frozenset()][frozenset()] for (k, m, p) in self.edges}
        C0 = L20.TwoStack(self.env[min(self.ideal, key=lambda k: self.level[k])])
        reps, nall = L20.state_classes(C0)
        # the L state: all black strands between the red strands, in the order of the first linear extension
        P = self.P
        from cupbrane import NodeInFramedQuiver
        St = self.K.KLRWBraid.KLRWstate_set
        Lst = St._element_constructor_(tuple([NodeInFramedQuiver(P.kL, framing=True)] + [NodeInFramedQuiver(P.colour[q]) for q in P.elems]
                                             + [NodeInFramedQuiver(P.kR, framing=True)]))
        members = L20.state_classes.members
        Lrep = None
        for r in reps:
            if str(Lst) in members[str(r)]:
                Lrep = r
        assert Lrep is not None
        others = [r for r in reps if r != Lrep]
        rng = random.Random(seed)
        test = [Lrep] + rng.sample(others, min(nclasses, len(others)))
        res = []
        for s in test:
            r = self._h0_at(kind, s, br, first, levels)
            r.update(state=str(s), is_L_class=(s == Lrep), class_size=len(members[str(s)]))
            res.append(r)
            log("   H_0 test (%s complex, parameters 1) at %s%s: exact in degrees > 0: %s; dim H_0 = %s; verdicts "
                "complete: %s%s" % (kind, s, " [the class of L]" if s == Lrep else "", r["exact_pos"],
                                    r["h0_dim_per_class_rep"], r["complete"], " ERROR " + r["error"] if r["error"] else ""))
        okL = res[0]["ok"] and res[0]["h0_dim_per_class_rep"] == 1
        okO = all(r["ok"] and r["h0_dim_per_class_rep"] == 0 for r in res[1:])
        self.timing["h0"] = time.time() - t0
        log("   H_0 test: %s (L class: exact, dim 1: %s; %d other classes: exact, H_0 = 0: %s) [%.0fs]" % (
            "PASS" if okL and okO else "FAIL", okL, len(res) - 1, okO, time.time() - t0))
        if not (okL and okO):
            raise PipelineError("h0", "the brane resolves the simple module L (20 (H-mod)(e))", json.dumps(res)[:500])
        self._h0_ctx = (kind, br, first, levels, Lrep, test, others)
        return res

    def _h0_at(self, kind, s, br, first, levels):
        """one H_0 test at the state s (Singular, parameters 1).  After R22 (G5) a verdict counts only if Singular
        returned an EXACT line for every degree that has one, a CPLX (resp. DSQ) line for every square and every
        one of them true, a finite VDIM, and no error"""
        MC = importlib.import_module("20_modcomplex")
        if kind == "module":
            scr, F0, off = MC.module_complex_script(br, s, "one", first, levels)
            out = L20.run_singular(scr, timeout=3600)
            lv = sorted(set(levels.values()))
            want_exact = set(lv[1:])
            want_cplx = set(j for j in lv if j >= lv[0] + 2)
            cplx = {}
            for line in out["raw"].splitlines():
                w = line.split()
                if len(w) == 3 and w[0] == "CPLX":
                    cplx[int(w[1])] = (w[2] == "1")
        else:
            BC = MC.BraneComplex(br, None, self.sp)
            E = L20.EComplex(BC, s)
            out = L20.run_singular(L20.singular_script(E, "one"), timeout=3600)
            rk = E.ranks()
            want_exact = set(range(1, E.top + 1))          # the script prints an EXACT line for every h = 1 .. top
            cplx = dict(out.get("dsq", {}))
            want_cplx = set(h for h in range(1, E.top) if all(rk.get(x, 0) for x in (h - 1, h, h + 1)))
        complete = set(out["exact"]) == want_exact and set(cplx) == want_cplx and out["vdim"] is not None
        err = out.get("singular_error", "")[:200]
        exact = complete and all(out["exact"].values())
        ok = exact and all(cplx.values()) and not err and out["vdim"] >= 0
        return dict(exact_pos=exact, complex_ok=all(cplx.values()), complete=complete, ok=ok,
                    h0_dim_per_class_rep=out["vdim"], error=err)

    def h0_negative_control(self, seed=7, cap=60):
        """(after R22, repair 7) the H_0 test must be able to FAIL: one first-order generator (seeded choice) replaced
        by 0.  A given generator is seen by the module complex only at a few classes (sl_4 omega_2: at 1-5 of the 54
        classes, F22_logs), so the classes are scanned -- the tested ones first, then the others in a seeded order --
        until the corrupted complex fails the test (not a complex, not exact, or the wrong dim H_0), at most `cap`
        classes.  Returns True (detected), None (not detected within the cap: inconclusive) or raises if every
        class was scanned without detection (the test would be blind to that generator)."""
        kind, br, first, levels, Lrep, test, others = self._h0_ctx
        rng = random.Random(seed)
        km = rng.choice(sorted(first))
        first2 = dict(first)
        first2[km] = self.K.zero()
        rest = [s for s in others if s not in test]
        rng.shuffle(rest)
        order = list(test) + rest
        for i, s in enumerate(order[:cap]):
            r = self._h0_at(kind, s, br, first2, levels)
            if not (r["ok"] and r["h0_dim_per_class_rep"] == (1 if s == Lrep else 0)):
                log("   negative control of the H_0 test (generator S_%d -> S_%d replaced by 0): detected at the %d-th "
                    "class scanned, %s (complex check %s, exact %s, dim H_0 %s)" % (
                        km[0], km[1], i + 1, s, r["complex_ok"], r["exact_pos"], r["h0_dim_per_class_rep"]))
                return True
        n = min(cap, len(order))
        if n == len(order):
            log("   negative control of the H_0 test (generator S_%d -> S_%d replaced by 0): NOT DETECTED at any of the %d "
                "classes" % (km[0], km[1], n))
            return False
        log("   negative control of the H_0 test (generator S_%d -> S_%d replaced by 0): not detected within %d of %d "
            "classes (inconclusive)" % (km[0], km[1], n, len(order)))
        return None

    # ============================================================================================ save
    def labels_state(self, k, U):
        st = self.env[k].state(U)
        return [repr(x) for x in st]

    def save(self, path, verification):
        """22 brane format, gzipped JSON (see 22_load.py)"""
        t0 = time.time()
        P, K, gr = self.P, self.K, self.gr
        G = K.grading_group
        order = list(G.basis().keys())

        def gdict(v):
            # v: integer vector in the order of the grading group basis (Grad.vec)
            return {repr(l): int(a) for l, a in zip(order, v) if a}

        projs = []
        pid = {}
        for k in sorted(self.ideal):
            for U in self.sources(k):
                eq = F.vsub((0,) * gr.dim, F.vadd(self.D(k, U), self.pot_final[k]))
                pid[(k, U)] = len(projs)
                projs.append(dict(id=len(projs), k=k, U=sorted(U, key=lambda q: P.index[q]), h=self.level[k] + len(U),
                                  state=self.labels_state(k, U), eq=gdict(eq)))
        names = list(self.Dalg.variable_names())

        def terms_of(x):
            out = []
            for b, cf in x:
                for e, q in cf.iterator_exp_coeff():
                    out.append([list(b.word()), {names[i]: int(a) for i, a in enumerate(e) if a}, str(q)])
            return out

        diff = []
        nt = Counter()
        for k in sorted(self.ideal):
            for U in self.sources(k):
                for (m, U2), x in self.row(k, U).items():
                    if (m, U2) not in pid:
                        continue     # outside the piece (cannot happen: the piece is closed under D)
                    ts = terms_of(x)
                    nt["envelope" if m == k else "gluing"] += len(ts)
                    diff.append([pid[(k, U)], pid[(m, U2)], ts])
        rec = dict(
            format=FORMAT, tag=self.tag, case=self.case, cartan=list(P.ct), kL=P.kL, kR=P.kR,
            elements=[[q, P.colour[q]] for q in P.elems], less=sorted([list(x) for x in P.less]),
            ideals={str(k): sorted(J, key=lambda q: P.index[q]) for k, J in self.ideal.items()},
            levels={str(k): v for k, v in self.level.items()},
            chains={str(k): [list(l), list(r)] for k, (l, r) in self.chains.items()},
            chain_source=self.chain_source,
            regimes={str(k): dict(left=v[0][0], right=v[1][0]) for k, v in self.regime.items()},
            piece=self.piece, level_interval=self.levels,
            construction=("lifted DIRECTLY over Q[r,t,u] (formal parameters, exact multidegree) from the generators "
                          "lambda*rho_p listed in module_maps; no rescaling" if self.sp.mode == "formal" else
                          "lifted at parameters 1, Laurent monomials restored, envelope S_k multiplied by the monomial "
                          "rescaling[k]: over the LAURENT ring this is isomorphic to the brane (a conjugation); over "
                          "Q[r,t,u] it is a twisted complex with D^2 = 0 whose generators are mu*rho_p (mu as listed), in "
                          "general not the polynomial brane with the least normalisations"),
            ring="coefficients polynomial in Q[r,t,u] (every exponent >= 0); D^2 = 0 checked over Q[r,t,u]",
            variables=names, differential_degree=-1,
            homological_degree="h = |J_k| + |U|", equivariant_degree="eq(k, U) = -(D_k(U) + pi_k); deg(entry U -> U2) = eq(target) - eq(source)",
            entry_convention="an entry source -> target is an element of e_source A e_target (klrw, first-then products, "
                             "right multiplication P_source -> P_target; dots x_c_i = i-th strand of colour c from the left "
                             "of the SOURCE state); a term [word, monomial, coeff] = coeff * monomial * klrw basis braid "
                             "with this word from the source state to the target state",
            rescaling={str(k): v for k, v in self.resc.items()},
            module_maps={"%d->%d" % (k, m): dict(p=p, word=list(self.rho_b[(k, m)].word()), scalar_at_parameters_1=str(self.scal[(k, m)]),
                                                 polynomial_generator=terms_of(self.gp[(k, m)][frozenset()][frozenset()]))
                         for (k, m, p) in self.edges if (k, m) in self.gp},
            squares=self.squares,
            max_order=self.max_order, only_edges=None if self.only_edges is None else sorted(list(e) for e in self.only_edges),
            checked_pairs=sorted([list(km) for km in self.selected_pairs()]),
            projectives=projs, differential=diff,
            nterms=dict(nt), verification=verification,
            code=self.run_info(),        # after R22 (E3): code version (sha256 of 22_brane.py, git HEAD), solver, ansatz
        )
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with gzip.open(path, "wt") as fh:
            json.dump(rec, fh, separators=(",", ":"))
        sz = os.path.getsize(path)
        log("   saved %s: %d projectives, %d entries, %d envelope terms + %d gluing terms; %.1f MB (gzip) [%.0fs]" % (
            path, len(projs), len(diff), nt["envelope"], nt["gluing"], sz / 1e6, time.time() - t0))
        return dict(projectives=len(projs), entries=len(diff), terms=dict(nt), bytes=sz)


# ============================================================================================ driver
def run(argv):
    t, rank, node = argv[0], int(argv[1]), int(argv[2])
    opts = dict(chains="canonical", tag=None, check=None, piece=None, h0="none", negctrl=False, corrupt=None,
                stop=None, save=True, allow_cyclic=False, env_sample=64, max_order=None, edges=None, h0_classes="4", workers=1, levels=None, worker_mem_gb=2.0, bound=0, formal=None,
                lead=False, cache_entries=300000, vertex_log=None, exact_solver=False, checkpoint=None, verify_workers=None,
                ckpt_any_code=False)
    a = argv[3:]
    i = 0
    while i < len(a):
        o = a[i]
        if o == "--chains":
            opts["chains"] = a[i + 1]; i += 2
        elif o == "--tag":
            opts["tag"] = a[i + 1]; i += 2
        elif o == "--check":
            opts["check"] = a[i + 1]; i += 2
        elif o == "--piece":
            opts["piece"] = int(a[i + 1]); i += 2
        elif o == "--h0":
            opts["h0"] = a[i + 1]; i += 2
        elif o == "--negctrl":
            opts["negctrl"] = True; i += 1
        elif o == "--corrupt":
            kind, km = a[i + 1].split(":")
            opts["corrupt"] = (kind, tuple(int(z) for z in km.split("->"))); i += 2
        elif o == "--stop-after":
            opts["stop"] = a[i + 1]; i += 2
        elif o == "--no-save":
            opts["save"] = False; i += 1
        elif o == "--allow-cyclic":
            opts["allow_cyclic"] = True; i += 1
        elif o == "--env-sample":
            opts["env_sample"] = int(a[i + 1]); i += 2
        elif o == "--levels":
            opts["levels"] = tuple(int(z) for z in a[i + 1].split(":")); i += 2
        elif o == "--verify-workers":
            opts["verify_workers"] = int(a[i + 1]); i += 2
        elif o == "--workers":
            opts["workers"] = int(a[i + 1]); i += 2
        elif o == "--worker-mem-gb":
            opts["worker_mem_gb"] = float(a[i + 1]); i += 2
        elif o == "--bound":
            opts["bound"] = int(a[i + 1]); i += 2
        elif o == "--formal":
            opts["formal"] = a[i + 1]; i += 2
        elif o == "--lead":
            opts["lead"] = True; i += 1
        elif o == "--checkpoint":
            opts["checkpoint"] = a[i + 1]; i += 2
        elif o == "--exact-solver":
            opts["exact_solver"] = True; i += 1
        elif o == "--vertex-log":
            opts["vertex_log"] = a[i + 1]; i += 2
        elif o == "--cache-entries":
            opts["cache_entries"] = int(a[i + 1]); i += 2
        elif o == "--max-order":
            opts["max_order"] = int(a[i + 1]); i += 2
        elif o == "--edges":
            opts["edges"] = [tuple(int(z) for z in e.split("->")) for e in a[i + 1].split(",")]; i += 2
        elif o == "--h0-classes":
            opts["h0_classes"] = a[i + 1]; i += 2
        elif o == "--ckpt-any-code":
            opts["ckpt_any_code"] = True; i += 1
        else:
            raise SystemExit("unknown option %s (see the docstring)" % o)
    T0 = time.time()
    B = Brane(t, rank, node, opts["chains"], opts["tag"], opts["levels"])
    if opts["levels"]:
        B.tag += "_levels%d-%d" % opts["levels"]
    if opts["corrupt"]:
        B.tag += "_corrupt_%s_%d_%d" % (opts["corrupt"][0], *opts["corrupt"][1])
    B.piece = opts["piece"]
    B.worker_mem_gb = opts["worker_mem_gb"]
    B.bound = opts["bound"]
    B.lead = opts["lead"]
    B.exact_solver = opts["exact_solver"]
    B.ckpt_dir = opts["checkpoint"]
    B.ckpt_any_code = opts["ckpt_any_code"]
    if opts["vertex_log"]:
        B.vlog = open(opts["vertex_log"], "a")       # appended (a resumed run continues the same log)
    B.cache_entries = opts["cache_entries"]
    B.max_order = opts["max_order"]
    if opts["edges"]:
        B.only_edges = set(opts["edges"])
        B.max_order = 1
        for (k, m) in B.only_edges:
            assert B.order(k, m) == 1, "--edges takes first-order (adjacent) pairs"
    if B.piece is not None:
        B.tag += "_piece%d" % B.piece
    if opts["formal"]:
        B.tag += "_formal" + ("_min" if opts["formal"].startswith("min:") else "")
    if B.only_edges:
        B.tag += "_edges_" + "_".join("%d-%d" % e for e in sorted(B.only_edges))
    elif B.max_order is not None:
        B.tag += "_order%d" % B.max_order
    summary = dict(tag=B.tag, case=B.case, chains=B.chain_source, piece=B.piece, max_order=B.max_order,
                   edges=opts["edges"], started=time.strftime("%Y-%m-%d %H:%M:%S"),
                   argv=list(argv), run=B.run_info())        # after R22 (E3): code version, solver, ansatz
    sumpath = os.path.join(HERE, "22_data", "summary_%s.json" % B.tag)

    def dump_summary(status, err=None):
        summary.update(status=status, seconds=round(time.time() - T0, 1), peak_gb=round(peak_gb(), 2),
                       timing={k: round(v, 1) for k, v in B.timing.items()}, stats=dict(B.stats))
        if err is not None:
            summary["failure"] = dict(stage=err.stage, hypothesis=err.hypothesis, message=str(err), data=err.data)
        json.dump(summary, open(sumpath, "w"), indent=1, default=str)

    try:
        B.report_setup()
        summary["regimes"] = {str(k): [v[0][0], v[1][0]] for k, v in B.regime.items()}
        summary["n_envelopes"], summary["n_elements"], summary["n_pairs"] = len(B.ideal), B.N, len(B.pairs)
        B.check_regimes(opts["allow_cyclic"])
        if opts["stop"] == "setup":
            dump_summary("stopped after setup")
            return B
        small = 2 ** B.N <= 512
        nsamp = None if (opts["check"] == "all" or (opts["check"] is None and small)) else int(opts["check"] or 48)
        B.check_envelopes(None if small else opts["env_sample"])
        if opts["stop"] == "envelopes":
            dump_summary("stopped after envelopes")
            return B
        if opts["formal"]:
            # lift directly over Q[r,t,u] from lambda * rho_p (no parameter-1 step, no rescaling)
            B.sp = MM.Space(B.ctx, "formal")
            B.B.sp = B.sp
            B.formal = True
            src = opts["formal"]
            lam0 = B.lambdas_from(src.split(":", 1)[1] if ":" in src else src)
            B.lam = B.lambda_min(lam0) if src.startswith("min:") else lam0
            B.bound = 0
            summary["formal"] = dict(source=src, lambdas={"%d->%d" % km: str(v) for km, v in B.lam.items()})
        B.module_maps(opts["corrupt"])
        summary["module_maps"] = {"%d->%d" % (k, m): dict(p=p, word=list(B.rho_b[(k, m)].word()), scalar=str(B.scal[(k, m)]))
                                  for (k, m, p) in B.map_edges()}
        summary["squares"] = B.squares
        if opts["stop"] == "modmaps":
            dump_summary("stopped after module maps")
            return B
        B.lift(opts["workers"])
        B.stats["components"] = len(B.g)
        if opts["stop"] == "lift":
            dump_summary("stopped after lift")
            return B
        if opts["formal"]:
            B.gp, B.resc, B.pot_final = B.g, {k: {} for k in B.ideal}, dict(B.pot)
        else:
            B.restore_and_rescale()
        nsrc, tot = B.verify(nsamp, workers=opts["verify_workers"] or opts["workers"])
        verification = dict(dsq_polynomial=dict(sources_checked=nsrc, sources_total=tot, passed=True,
                                                sample=None if nsrc == tot else "all |U| <= 1 plus random, seed 2, %d per envelope" % nsamp))
        if opts["negctrl"]:
            verification["negctrl_term_doubled_detected"] = B.negative_control_term()
            if not verification["negctrl_term_doubled_detected"]:
                raise PipelineError("verify", "negative control detected", "a doubled coefficient was not detected")
        if opts["h0"] != "none" and (B.max_order is not None or B.only_edges or B.levels or B.piece is not None):
            log("   H_0 test skipped: only part of the brane was built")
        elif opts["h0"] != "none":
            nc = opts["h0_classes"]
            verification["h0"] = B.h0_test(opts["h0"], nclasses=10 ** 9 if nc == "all" else int(nc))
            if opts["negctrl"]:
                verification["h0_negctrl_generator_zero_detected"] = B.h0_negative_control()
                if verification["h0_negctrl_generator_zero_detected"] is False:
                    raise PipelineError("h0", "negative control of the H_0 test detected",
                                        "a module complex with one first-order generator 0 passed the H_0 test at "
                                        "every class")
        nterms = Counter()
        for (k, m), G in B.gp.items():
            nterms["order%d" % B.order(k, m)] += sum(len(list(x)) for r in G.values() for x in r.values())
        summary["gluing_terms_by_order"] = dict(nterms)
        summary["components_nonzero"] = len(B.gp)
        summary["verification"] = verification
        if opts["save"]:
            summary["file"] = B.save(os.path.join(HERE, "22_data", "brane_%s.json.gz" % B.tag), verification)
        dump_summary("SUCCESS")
        log("== %s: SUCCESS in %.0fs (peak %.2f GB); gluing terms by order %s" % (B.tag, time.time() - T0, peak_gb(), dict(nterms)))
    except PipelineError as e:
        dump_summary("FAILED", e)
        log("== %s: PIPELINE FAILED after %.0fs: %s" % (B.tag, time.time() - T0, e))
        raise
    return B


if __name__ == "__main__":
    if len(sys.argv) < 4 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        sys.exit(0)
    try:
        run(sys.argv[1:])
    except PipelineError:
        sys.exit(2)
