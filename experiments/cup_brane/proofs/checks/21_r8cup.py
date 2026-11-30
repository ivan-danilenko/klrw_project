"""
21, round 8 -- the minimal model of a WHOLE cup brane of front 22 by RESTRICTED probes, with the trace certificate at
every vertex (21 section 13).  Written for sl_6 omega_3 (10240 vertices); validated on the smaller cups.

    sage -python 21_r8cup.py check     BRANE [--p P --seed S] [--n N] [--klrw K]       compiler / operator self-checks
    sage -python 21_r8cup.py decompose BRANE --dir DIR [--workers W]                    Ebar(s) at every vertex state class
    sage -python 21_r8cup.py types     BRANE --dir DIR [--workers W] [--drop-type N]    type search + restricted probes
    sage -python 21_r8cup.py report    BRANE --dir DIR [--json OUT]                     certificates, summary, data file

Nothing here uses klrw products: the brane file (22_load.py format) is compiled directly into operators on the
polynomial representation V (01_polyrep operators, 21_probe.PR) and on its coinvariant quotient Vbar = V/Lambda_+V
(21_rankcert.Vbar), over GF(p) at random non-zero parameter values (seed).

Method (21 section 13.1).
 (1) DECOMPOSE.  For one state s per commutation class of the vertex states, Ebar(s) (the image of E_0(s) in End(Vbar_s))
     is split into primitive idempotents with residue field kappa, grouped into summand classes (21_rankcert.ebar_blocks,
     accepted only if sum size^2 = rank of the trace form = dim E_0(s)/rad, Lemma 11.1).  For every class e its
     SIGNATURE is recorded: the q-graded dimension of Vbar_s e (y-degree d sits in q-degree 2d + delta(s)).
 (2) The signature is a type invariant up to a shift (Lemma 13.1): if P_T is a summand of P_t and of P_s, x in
     (e_t A e_s)_m, y in (e_s A e_t)_{-m} with phi_T(xy) != 0, right multiplication by x maps Vbar_t g_t isomorphically
     onto Vbar_s g_s raising the q-degree by m.  So the multiplicity of T at (s, m) can be non-zero only if s has a class
     whose signature is that of T shifted by m: the probe of T is computed only at these candidate pairs (s, m); every
     other multiplicity is 0, rigorously.
 (3) A probe functional of a class: phi(z) = tr_{Vbar^(d)}(e z e) on ONE y-degree d of Vbar_s (the one where Vbar^(d) e
     has the smallest dimension, usually 1); it is [Vbar^(d) : S] * res(g z g) (traces only see composition factors), so
     Lemma 9.1(a)-(c) hold with it (pairing ranks = multiplicities, ranks of x d y = top complex).
 (4) TYPES.  Classes of different signature shapes are different types.  A class is "explained" when the found types
     account for its group (state class, signature shape, position): a class is tested against the found types present
     in its group by one local pairing (rank > 0 <=> same type); an untested, unexplained class with no match is a NEW
     type and is probed (all candidates of its shape).  One class per shape per batch, so no two probes of a batch can
     be the same type.  Stops when every class of every vertex state is explained.
 (5) REPORT.  Trace certificate sum_T m_T(v)^2 = rank tau(s(v)) and Lambda-rank certificate sum_T m_T(v) r_T = dim Vbar
     at every vertex, recomputed from the stored probe rows alone; minimal model (Lemma 9.1(c)), one-offset test, Ext
     polynomials, per-envelope minimal models (top complex restricted to an envelope and its internal components).
"""
import os
import sys
import json
import gzip
import time
import random
import hashlib
import itertools
import importlib
from fractions import Fraction
from collections import defaultdict, Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
PRB = importlib.import_module("21_probe")
RC = importlib.import_module("21_rankcert")
BR = importlib.import_module("21_branes")
from klrw.stable_envelopes import braid_from_marked_state  # noqa: E402
from degree_model import edges as dynkin_edges  # noqa: E402


def log(msg):
    print(msg, flush=True)


def arg(a, name, default=None, typ=str):
    return typ(a[a.index(name) + 1]) if name in a else default


# ------------------------------------------------------------------------------------------------ the brane, compiled
class _Names:
    def __init__(self, names):
        self.names = list(names)

    def variable_names(self):
        return tuple(self.names)


def tok(name):
    return name if name.startswith("W") else int(name[1:])


class Cup:
    """the brane of a 22 file as data: vertices, states (token tuples as in 21_probe), h, Delta (= -eq['0']), envelope,
    and the components compiled to operators on V (list of (multiplier {exp: c}, word)), parameters mod p"""

    def __init__(self, path, p=134217689, seed=23):
        op = gzip.open if path.endswith(".gz") else open
        with op(path, "rt") as fh:
            raw = json.load(fh)
        assert raw.get("format") == "22-brane-v1"
        self.raw = raw
        self.path = path
        self.ct = [raw["case"][0], int(raw["case"][1])]
        self.E = dynkin_edges(self.ct)
        self.p = p
        proj = raw["projectives"]
        self.verts = list(range(len(proj)))
        self.st = {v: tuple(tok(x) for x in proj[v]["state"]) for v in self.verts}
        self.h = {v: int(proj[v]["h"]) for v in self.verts}
        self.env = {v: int(proj[v]["k"]) for v in self.verts}
        self.dq = {v: -int(proj[v]["eq"].get("0", 0)) for v in self.verts}
        n = len(self.st[0])
        self.n = n
        self.P = PRB.PR(_Names(raw["variables"]), self.E, n, p, seed)
        self.F = self.P.F
        self.out = defaultdict(list)       # v -> list of (w, compiled)
        self.nentries = 0
        for s, t, terms in raw["differential"]:
            assert self.h[t] == self.h[s] - 1
            self.out[s].append((t, self.compile_terms(self.st[s], terms)))
            self.nentries += 1
        self._mbd = {}
        self.vidx = {v: v for v in self.verts}

    def compile_terms(self, s, terms):
        p = self.p
        out = []
        for word, mono, cf in terms:
            c = Fraction(cf)
            v = (c.numerator % p) * pow(c.denominator % p, p - 2, p) % p
            e = [0] * self.n
            for nm, ex in mono.items():
                ex = int(ex)
                if nm.startswith("x_"):
                    _, col, idx = nm.split("_")
                    col, idx = int(col), int(idx)
                    q = [j for j in range(len(s)) if s[j] == col][idx - 1]
                    e[q] += ex
                else:
                    v = v * pow(self.P.val[nm], ex, p) % p
            if v:
                out.append(({tuple(e): v}, tuple(word)))
        return out

    def mbd(self, a, b):
        kk = (a, b)
        if kk not in self._mbd:
            if len(self._mbd) > 400000:
                self._mbd = {}
            self._mbd[kk] = BR.min_braid_degree(self.E, PRB.colst_of(a), PRB.colst_of(b))
        return self._mbd[kk]

    def dcomp(self, v, w, x):
        return x


# ------------------------------------------------------------------------------------------------ bases (cached words)
_WORDS = {}


def basis_bar(cup, VB, a, b, m):
    """as 21_rankcert.basis_bar (basis braids x Artin dot monomials of the source a), with the reduced words cached per
    pair of states (bounded cache)"""
    kk = (a, b)
    if kk not in _WORDS:
        if len(_WORDS) > 3000:
            _WORDS.clear()
        ca, cb = PRB.colst_of(a), PRB.colst_of(b)
        n = len(ca)
        L = []
        for img in BR.bijections(ca, cb):
            d0 = BR.braid_q(cup.E, ca, img)
            right = [None] * n
            for i, j in enumerate(img):
                right[j] = i
            L.append((d0, tuple(braid_from_marked_state(list(range(n)), right))))
        _WORDS[kk] = L
    art = VB.artin(a)
    for d0, word in _WORDS[kk]:
        if d0 > m or (m - d0) % 2:
            continue
        k = (m - d0) // 2
        if k not in art:
            continue
        for e in art[k]:
            yield [({e: 1}, word)]


# ------------------------------------------------------------------------------------------------ pairing (Lemma 9.1(a))
def pairing(cup, VB, t, U, Cf, s, m, proj=None):
    """the pairing (x, y) -> phi(x y), phi(z) = sum_i Cf_i(U_i . z), x in (e_t A e_s)_m, y in (e_s A e_t)_{-m}, computed
    in Vbar (21_rankcert.vprobe_run, inner loop).  Returns (rank, kept rows = tuples (U_i.x)_i, kept y's).
    proj = (U2, Cf2): the rows of a primitive idempotent e2 of Ebar(s) in the y-degree reached (f -> sum_j Cf2_j(f) U2_j);
    then the pairing is (x, y) -> phi(x g2 y), g2 a primitive idempotent of E_0(s) with image e2, and its rank is 1 if
    the type of phi is the type of e2 at this shift, else 0 (local test, Lemma 13.3)."""
    P = cup.P
    p = cup.p
    if proj is not None:
        U2, C2 = proj

        def project(f):
            out = {}
            for u, c in zip(U2, C2):
                lam = 0
                for e, v in f.items():
                    w = c.get(e)
                    if w:
                        lam += v * w
                lam %= p
                if lam:
                    P.add_into(out, u, lam)
            return out
    lo, hi = cup.mbd(t, s), -cup.mbd(s, t)
    if m < lo or m > hi or (m - lo) % 2:
        return 0, [], []

    def pair(fs, y, sv):
        tot = 0
        for f, c in zip(fs, Cf):
            if not f:
                continue
            g = VB.act(sv, y, f)
            for e, v in g.items():
                w = c.get(e)
                if w:
                    tot += v * w
        return tot % p

    ech = {}
    basis = []
    for x in basis_bar(cup, VB, t, s, m):
        fs = [VB.act(t, x, u) for u in U]
        if proj is not None:
            fs = [project(f) if f else f for f in fs]
        if not any(fs):
            continue
        vct = {}
        for i, f in enumerate(fs):
            for e, c in f.items():
                vct[(i, e)] = c
        comb = list(fs)
        while vct:
            lead = max(vct)
            if lead not in ech:
                break
            rv, rf = ech[lead]
            c = vct[lead]
            vct = dict(vct)
            for kk, a in rv.items():
                w = (vct.get(kk, 0) - c * a) % p
                if w:
                    vct[kk] = w
                else:
                    vct.pop(kk, None)
            comb = [P.add_into(dict(f1), f2, -c) for f1, f2 in zip(comb, rf)]
        if not vct:
            continue
        lead = max(vct)
        inv = pow(vct[lead], p - 2, p)
        rv = {kk: (a * inv) % p for kk, a in vct.items()}
        rf = [{e: (c2 * inv) % p for e, c2 in f.items()} for f in comb]
        ech[lead] = (rv, rf)
        basis.append(rf)
    if not basis:
        return 0, [], []
    nb_ = len(basis)
    cols, ys = [], []
    cpiv = {}
    for y in basis_bar(cup, VB, s, t, -m):
        col = [pair(b, y, s) for b in basis]
        if not any(col):
            continue
        cc = list(col)
        for r_, pc in cpiv.items():
            if cc[r_]:
                lam = cc[r_]
                cc = [(a - lam * b2) % p for a, b2 in zip(cc, pc)]
        lead = next((j for j in range(nb_) if cc[j]), None)
        if lead is None:
            continue
        inv = pow(cc[lead], p - 2, p)
        cc = [(a * inv) % p for a in cc]
        for r_ in list(cpiv):
            if cpiv[r_][lead]:
                lam = cpiv[r_][lead]
                cpiv[r_] = [(a - lam * b2) % p for a, b2 in zip(cpiv[r_], cc)]
        cpiv[lead] = cc
        cols.append(col)
        ys.append(y)
        if len(cpiv) == nb_:
            break
    r = len(cpiv)
    if not r:
        return 0, [], []
    M = [[cols[j][i] for j in range(r)] for i in range(nb_)]
    rows_keep = []
    rp = {}
    for i in range(nb_):
        rr = list(M[i])
        for c_, pr in rp.items():
            if rr[c_]:
                lam = rr[c_]
                rr = [(a - lam * b2) % p for a, b2 in zip(rr, pr)]
        lead = next((j for j in range(r) if rr[j]), None)
        if lead is None:
            continue
        inv = pow(rr[lead], p - 2, p)
        rr = [(a * inv) % p for a in rr]
        for c_ in list(rp):
            if rp[c_][lead]:
                lam = rp[c_][lead]
                rp[c_] = [(a - lam * b2) % p for a, b2 in zip(rp[c_], rr)]
        rp[lead] = rr
        rows_keep.append(basis[i])
    assert len(rows_keep) == r
    return r, rows_keep, ys


def rank_np(rows, ncol, p):
    if not rows or not ncol:
        return 0
    return RC.rank_modp(np.array(rows, dtype=np.int64), p)


# ------------------------------------------------------------------------------------------------ a restricted probe
def probe(cup, VB, t, U, Cf, cands):
    """cands: dict state -> sorted list of m.  Pairings at (s, m) for the candidates only (all other multiplicities
    vanish by Lemma 13.1); then the top complex over the whole brane and over each envelope (internal components).
    Returns dict(spans [(v, m, rank)], res {(h, a): (n0, mult)}, env {k: {(h, a): (n0, mult)}}, footprint)."""
    p = cup.p
    per_state = {}
    for s, ms in cands.items():
        for m in ms:
            r, rows, ys = pairing(cup, VB, t, U, Cf, s, m)
            if r:
                per_state[(s, m)] = (rows, ys, r)
    bystate = defaultdict(list)
    for (s, m) in per_state:
        bystate[s].append(m)
    data = {}
    for v in cup.verts:
        for m in bystate.get(cup.st[v], ()):
            data[(v, m)] = per_state[(cup.st[v], m)]

    def pair(fs, y, sv):
        tot = 0
        for f, c in zip(fs, Cf):
            if not f:
                continue
            g = VB.act(sv, y, f)
            for e, vv in g.items():
                w = c.get(e)
                if w:
                    tot += vv * w
        return tot % p

    blocks = defaultdict(lambda: defaultdict(list))
    for (v, m) in data:
        blocks[cup.dq[v] + m][cup.h[v]].append((v, m))
    res = {}
    envres = defaultdict(dict)
    for a, byh in blocks.items():
        rk = {}
        rke = defaultdict(dict)
        for hh in byh:
            if hh - 1 not in byh:
                continue
            src, tgt = byh[hh], byh[hh - 1]
            tset = {w: mw for (w, mw) in tgt}
            cidx, c0 = {}, 0
            for (w, mw) in tgt:
                cidx[w] = c0
                c0 += data[(w, mw)][2]
            rows = []
            rowenv = []
            for (v, mv) in src:
                for fs in data[(v, mv)][0]:
                    row = [0] * c0
                    for (w, comp) in cup.out[v]:
                        if w not in tset:
                            continue
                        gs = [VB.act(cup.st[v], comp, f) if f else {} for f in fs]
                        if not any(gs):
                            continue
                        for j, y in enumerate(data[(w, tset[w])][1]):
                            row[cidx[w] + j] = (row[cidx[w] + j] + pair(gs, y, cup.st[w])) % p
                    rows.append(row)
                    rowenv.append(cup.env[v])
            rk[hh] = rank_np(rows, c0, p)
            # per envelope: rows and columns of envelope k (the entries between them are its internal components)
            colenv = []
            for (w, mw) in tgt:
                colenv += [cup.env[w]] * data[(w, mw)][2]
            for k in set(rowenv) & set(colenv):
                ci = [j for j, kk in enumerate(colenv) if kk == k]
                sub = [[row[j] for j in ci] for row, kk in zip(rows, rowenv) if kk == k]
                rke[k][hh] = rank_np(sub, len(ci), p)
        for hh, lst in byh.items():
            n0 = sum(data[kk][2] for kk in lst)
            mult = n0 - rk.get(hh, 0) - rk.get(hh + 1, 0)
            assert mult >= 0
            res[(hh, a)] = (n0, mult)
            byk = Counter()
            for (v, m) in lst:
                byk[cup.env[v]] += data[(v, m)][2]
            for k, n0k in byk.items():
                mk = n0k - rke[k].get(hh, 0) - rke[k].get(hh + 1, 0)
                assert mk >= 0
                envres[k][(hh, a)] = (n0k, mk)
    spans = sorted((v, m, data[(v, m)][2]) for (v, m) in data)
    m0 = min((m for (_, m, _) in spans), default=0)
    fpt = tuple((v, m - m0, r) for (v, m, r) in spans)
    fp = hashlib.md5(repr(fpt).encode()).hexdigest()[:16]
    return dict(spans=spans, res=res, env=dict(envres), footprint=fp)


# ------------------------------------------------------------------------------------------------ decomposition
def signature(VB, s, U):
    """q-graded dimension of Vbar_s e (rows U, each in one y-degree): tuple of (q-degree, dim), and per y-degree"""
    byd = Counter()
    for u in U:
        ds = {sum(mm) for mm in u}
        assert len(ds) == 1, "a row of e is not homogeneous"
        byd[ds.pop()] += 1
    return byd


class _PB:
    """the attributes of a 21_probe.Probe that 21_rankcert.ebar_blocks / ebar_mats need"""

    def __init__(self, cup):
        self.P = cup.P
        self.E = cup.E


def decompose(cup, VB, s, seed):
    rnd = random.Random(seed)
    t0 = time.time()
    B = RC.ebar_blocks(_PB(cup), VB, s, rnd)
    dl = RC.delta(cup, s)
    classes = []
    for c in B["classes"]:
        byd = signature(VB, s, c["U"])
        # the functional: the y-degree with the fewest rows (Lemma 13.2)
        dstar = min(byd, key=lambda d: (byd[d], d))
        idx = [i for i, u in enumerate(c["U"]) if sum(next(iter(u))) == dstar]
        U = [c["U"][i] for i in idx]
        Cf = [c["Cf"][i] for i in idx]
        for cf in Cf:
            assert all(sum(mm) == dstar for mm in cf), "dual functional not homogeneous"
        qsig = sorted((2 * d + dl, n) for d, n in byd.items())
        classes.append(dict(size=c["size"], k=c["k"], qsig=qsig, dstar=dstar,
                            U=[sorted([list(e), v] for e, v in u.items()) for u in U],
                            Cf=[sorted(([list(e), v] for e, v in cf.items())) for cf in Cf]))
    return dict(state=list(s), ok=B["ok"], rank_tau=B["rank_tau"], dimE=B["dimE"], nb=B["nb"], fails=B["fails"],
                classes=classes, delta=dl, sec=round(time.time() - t0, 2))


def to_poly(L):
    return {tuple(e): v for e, v in L}


def shape_of(qsig):
    q0 = qsig[0][0]
    return tuple((q - q0, n) for q, n in qsig)


# ------------------------------------------------------------------------------------------------ worker plumbing
_G = {}


def _init_vbar(cup):
    VB = RC.Vbar(cup.P)
    for v in cup.verts:
        for pos in VB.groups(cup.st[v]):
            VB.table(len(pos))
    return VB


def _dec_work(args):
    s, seed = args
    cup, VB = _G["cup"], _G["VB"]
    try:
        return decompose(cup, VB, s, seed)
    except Exception as ex:  # report, do not lose the run
        return dict(state=list(s), ok=False, error=repr(ex))


def _probe_work(args):
    tid, t, U, Cf, cands = args
    cup, VB = _G["cup"], _G["VB"]
    t0 = time.time()
    r = probe(cup, VB, t, [to_poly(u) for u in U], [to_poly(c) for c in Cf], cands)
    r["sec"] = round(time.time() - t0, 1)
    r["tid"] = tid
    return r


def _pair_work(args):
    key, t, U, Cf, s, m, U2, C2 = args
    cup, VB = _G["cup"], _G["VB"]
    r, _, _ = pairing(cup, VB, t, [to_poly(u) for u in U], [to_poly(c) for c in Cf], s, m,
                      proj=([to_poly(u) for u in U2], [to_poly(c) for c in C2]))
    return key, r


def make_pool(workers):
    if workers <= 1:
        return None
    import multiprocessing as mp
    return mp.get_context("fork").Pool(workers)  # no worker replacement: forks after the handler threads start can deadlock


# ------------------------------------------------------------------------------------------------ mode: check
def mode_check(path, a):
    p = arg(a, "--p", 134217689, int)
    seed = arg(a, "--seed", 23, int)
    t0 = time.time()
    cup = Cup(path, p, seed)
    log("%s: %d vertices, %d entries, %d distinct states; Delta_q - h values %s; envelopes %d [%.0fs]" % (
        os.path.basename(path), len(cup.verts), cup.nentries, len(set(cup.st.values())),
        dict(Counter(cup.dq[v] - cup.h[v] for v in cup.verts)), len(set(cup.env.values())), time.time() - t0))
    rnd = random.Random(seed + 1)
    P = cup.P
    # (1) D^2 = 0 as operators on V (faithful): random sources, random polynomials
    nsrc = arg(a, "--n", 200, int)
    srcs = rnd.sample(cup.verts, min(nsrc, len(cup.verts)))
    bad = 0
    tested = 0
    for v in srcs:
        s = cup.st[v]
        blacks = [q for q in range(len(s)) if not PRB.is_red(s[q])]
        f = {}
        for _ in range(3):
            e = [0] * len(s)
            for _ in range(rnd.randint(0, 2)):
                e[rnd.choice(blacks)] += 1
            P.add_into(f, {tuple(e): rnd.randint(1, 50)})
        acc = defaultdict(dict)
        for (w, c1) in cup.out[v]:
            g = P.act(s, c1, f)
            if not g:
                continue
            for (u, c2) in cup.out[w]:
                P.add_into(acc[u], P.act(cup.st[w], c2, g))
        tested += 1
        if any(acc[u] for u in acc):
            bad += 1
    log("  D^2 = 0 on V (compiled operators, random polynomial at %d random sources): %d failures" % (tested, bad))
    # (2) negative control: one coefficient doubled is detected
    cand = [(v, j) for v in srcs for j, (w, c1) in enumerate(cup.out[v]) if cup.out[w]]
    v, j = rnd.choice(cand)
    w, c1 = cup.out[v][j]
    c1b = [({e: (c * 2) % p for e, c in mult.items()}, word) if i == 0 else (mult, word) for i, (mult, word) in enumerate(c1)]
    s = cup.st[v]
    det = False
    for trial in range(20):
        blacks = [q for q in range(len(s)) if not PRB.is_red(s[q])]
        e = [0] * len(s)
        for _ in range(rnd.randint(0, 3)):
            e[rnd.choice(blacks)] += 1
        f = {tuple(e): 1}
        acc = defaultdict(dict)
        for jj, (w2, cc) in enumerate(cup.out[v]):
            g = P.act(s, c1b if jj == j else cc, f)
            for (u, c2) in cup.out[w2]:
                P.add_into(acc[u], P.act(cup.st[w2], c2, g))
        if any(acc[u] for u in acc):
            det = True
            break
    log("  negative control (one coefficient of entry %d -> %d doubled): %s" % (v, w, "detected" if det else "NOT detected"))
    # (3) the compiler against klrw (22_load builds the klrw elements of K entries; 21_probe.PR.compile compiles them)
    nk = arg(a, "--klrw", 0, int)
    if nk:
        LD22 = importlib.import_module("22_load")
        raw = cup.raw
        K = LD22.algebra(raw)
        Dalg = K.base()
        var = {nm: Dalg(nm) for nm in raw["variables"]}
        St = K.KLRWBraid.KLRWstate_set
        Braid = K.KLRWBraid
        from sage.rings.rational_field import QQ
        idx = rnd.sample(range(len(raw["differential"])), nk)
        mism = 0
        for i in idx:
            s_, t_, terms = raw["differential"][i]
            Ts = St._element_constructor_(tuple(LD22.node(x) for x in raw["projectives"][t_]["state"]))
            x = K.zero()
            for word, mono, cf in terms:
                b = Braid._element_constructor_(Ts, tuple(word))
                c = Dalg(QQ(cf))
                for vn, ex in mono.items():
                    c *= var[vn] ** int(ex)
                x += K.term(b, c)
            ck = P.compile(cup.st[s_], x)
            mine = [c for (w_, c) in cup.out[s_] if w_ == t_][0]
            sst = cup.st[s_]
            blacks = [q for q in range(len(sst)) if not PRB.is_red(sst[q])]
            for _ in range(3):
                e = [0] * len(sst)
                for _ in range(rnd.randint(0, 3)):
                    e[rnd.choice(blacks)] += 1
                f = {tuple(e): rnd.randint(1, 9)}
                if P.act(sst, ck, f) != P.act(sst, mine, f):
                    mism += 1
                    break
        log("  compiler vs klrw elements (21_probe.PR.compile) on %d random entries: %d mismatches" % (nk, mism))
    # (4) Vbar self-checks (21_rankcert): reduce(f.x) = reduce(f).x, Lambda-linearity, grading of delta
    VB = _init_vbar(cup)
    pbp = _PB(cup)
    pbp.st = cup.st
    pbp.verts = cup.verts
    pbp.mbd = cup.mbd
    pbp.basis_iter = lambda a_, b_, m_: _basis_iter(cup, a_, b_, m_)
    RC.selfcheck(pbp, arg(a, "--vbn", 20, int))
    RC.degree_check(pbp, VB)
    log("check done [%.0fs]" % (time.time() - t0))


def _basis_iter(cup, a, b, m):
    ca, cb = PRB.colst_of(a), PRB.colst_of(b)
    n = len(ca)
    black = [i for i in range(n) if ca[i][0] == "b"]
    for img in BR.bijections(ca, cb):
        d0 = BR.braid_q(cup.E, ca, img)
        if d0 > m or (m - d0) % 2:
            continue
        k = (m - d0) // 2
        right = [None] * n
        for i, j in enumerate(img):
            right[j] = i
        word = tuple(braid_from_marked_state(list(range(n)), right))
        for combo in itertools.combinations_with_replacement(black, k):
            e = [0] * n
            for i in combo:
                e[i] += 1
            yield [({tuple(e): 1}, word)]


# ------------------------------------------------------------------------------------------------ mode: decompose
def state_classes(cup):
    """commutation classes of the vertex states: canon -> list of distinct vertex states; representative = the
    least vertex state of the class"""
    cls = defaultdict(set)
    for v in cup.verts:
        cls[PRB.canon_class(cup.st[v], cup.P.adj)].add(cup.st[v])
    return {c: sorted(ss, key=str) for c, ss in cls.items()}


def load_jsonl(path):
    out = []
    if os.path.exists(path):
        with open(path) as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        out.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass          # a line cut by an interruption
    return out


def mode_decompose(path, a):
    p = arg(a, "--p", 134217689, int)
    seed = arg(a, "--seed", 23, int)
    d = arg(a, "--dir")
    os.makedirs(d, exist_ok=True)
    workers = arg(a, "--workers", 1, int)
    t0 = time.time()
    cup = Cup(path, p, seed)
    cls = state_classes(cup)
    reps = sorted((ss[0] for ss in cls.values()), key=str)
    log("%s: %d vertices, %d distinct vertex states, %d commutation classes [%.0fs]" % (
        os.path.basename(path), len(cup.verts), len(set(cup.st.values())), len(reps), time.time() - t0))
    out = os.path.join(d, "decomp.jsonl")
    done = {tuple(r["state"]) for r in load_jsonl(out) if r.get("ok")}
    todo = [s for s in reps if s not in done]
    if "--limit" in a:
        todo = todo[:arg(a, "--limit", 0, int)]
    log("decomposition: %d done earlier, %d to do, workers %d" % (len(done), len(todo), workers))
    VB = _init_vbar(cup)
    _G["cup"], _G["VB"] = cup, VB
    pool = make_pool(workers)
    jobs = [(s, seed * 7919 + i) for i, s in enumerate(todo)]
    it = pool.imap_unordered(_dec_work, jobs, chunksize=4) if pool else map(_dec_work, jobs)
    nbad = 0
    tsum = 0.0
    with open(out, "a") as fh:
        for k, r in enumerate(it):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            if not r.get("ok"):
                nbad += 1
                log("  NOT OK: %s %s" % (" ".join(map(str, r["state"])), r.get("error", r.get("fails"))))
            tsum += r.get("sec", 0)
            if k % 200 == 0 or k == len(jobs) - 1:
                log("  %d/%d: %s rank tau %s, classes %s [%.1fs; total %.0fs]" % (
                    k + 1, len(jobs), " ".join(map(str, r["state"])), r.get("rank_tau"),
                    [(c["size"], c["k"]) for c in r.get("classes", [])], r.get("sec", 0), time.time() - t0))
    if pool:
        pool.terminate()
    log("decomposition finished: %d states, %d not ok; worker time %.0fs [%.0fs]" % (len(jobs), nbad, tsum, time.time() - t0))


# ------------------------------------------------------------------------------------------------ mode: types
class Book:
    """bookkeeping of the classes: for every commutation class c of vertex states and every (shape, qmin): the class
    sizes (from the decomposition) and the multiplicities of the found types (from their probes)"""

    def __init__(self, cup, dec, cls):
        self.cup = cup
        self.cls = cls                      # canon -> list of vertex states
        self.canon_of = {s: c for c, ss in cls.items() for s in ss}
        self.dec = {}                       # canon -> decomposition record
        for r in dec:
            if r.get("ok"):
                self.dec[PRB.canon_class(tuple(r["state"]), cup.P.adj)] = r
        missing = [c for c in cls if c not in self.dec]
        assert not missing, "decomposition missing for %d classes" % len(missing)
        self.group = defaultdict(list)      # (canon, shape, qmin) -> list of class indices
        self.byshape = defaultdict(list)    # shape -> list of (canon, class index, qmin)
        for c, r in self.dec.items():
            for i, cl in enumerate(r["classes"]):
                sh = shape_of(cl["qsig"])
                q0 = cl["qsig"][0][0]
                self.group[(c, sh, q0)].append(i)
                self.byshape[sh].append((c, i, q0))
        self.found = defaultdict(list)      # (canon, shape, qmin) -> list of (tid, mult)

    def candidates(self, shape, q0T, explained=None):
        """state -> list of m for a type of this shape whose class at its probe state starts in q-degree q0T.  Groups
        already explained (their class sizes = the multiplicities of found types) are skipped: a new type cannot have
        a summand there (every class is exactly one (type, shift))."""
        out = defaultdict(set)
        for (c, i, q0) in self.byshape[shape]:
            if explained is not None and (c, shape, q0) in explained:
                continue
            for s in self.cls[c]:
                out[s].add(q0 - q0T)
        return {s: sorted(ms) for s, ms in out.items()}

    def add_type(self, tid, shape, q0T, spans, check=True):
        """record the multiplicities of a found type; returns the list of inconsistencies (should be empty)"""
        bad = []
        seen = {}
        for (v, m, r) in spans:
            s = self.cup.st[v]
            c = self.canon_of[s]
            key = (c, shape, q0T + m)
            if (key, s) in seen:
                continue
            seen[(key, s)] = r
            if check and key not in self.group:
                bad.append(("no class with this signature", key, r))
        # one entry per (group, canon): all vertex states of a commutation class must give the same rank
        per = defaultdict(set)
        for (key, s), r in seen.items():
            per[key].add(r)
        for key, rs in per.items():
            if len(rs) != 1:
                bad.append(("different ranks within a commutation class", key, sorted(rs)))
            self.found[key].append((tid, max(rs)))
            sizes = sorted(self.dec[key[0]]["classes"][i]["size"] for i in self.group[key])
            fm = [mm for (_, mm) in self.found[key]]
            if sum(fm) > sum(sizes) or (check and Counter(fm) - Counter(sizes)):
                bad.append(("found multiplicities exceed the classes", key, fm, sizes))
        return bad

    def unexplained(self):
        """groups whose class sizes are not all accounted for by found types"""
        out = []
        for key, idx in self.group.items():
            sizes = Counter(self.dec[key[0]]["classes"][i]["size"] for i in idx)
            fm = Counter(mm for (_, mm) in self.found.get(key, []))
            if sizes != fm:
                out.append(key)
        return out


def type_record(tid, origin, t, cl, pr, mode):
    res = pr["res"]
    surv = sorted((hh, a, mm) for (hh, a), (n0, mm) in res.items() if mm)
    offs = Counter(a - hh for (hh, a, mm) in surv for _ in range(mm))
    allo = Counter(a - hh for (hh, a), (n0, mm) in res.items() for _ in range(n0))
    env = {}
    for k, rr in pr["env"].items():
        env[str(k)] = dict(brane=sum(n0 for (n0, mm) in rr.values()),
                           surviving=sorted((hh, a, mm) for (hh, a), (n0, mm) in rr.items() if mm))
    return dict(tid=tid, origin=origin, probe=list(t), class_size=cl["size"], lam_rank=cl["k"], qsig=cl["qsig"],
                dstar=cl["dstar"], nU=len(cl["U"]), U=cl["U"], Cf=cl["Cf"], footprint=pr["footprint"],
                spans=pr["spans"], surviving=surv, linear=len(offs) <= 1, offsets=dict(offs), all_offsets=dict(allo),
                summands_in_brane=sum(n0 for (n0, mm) in res.values()), env=env, sec=pr.get("sec"), mode=mode)


def mode_types(path, a):
    p = arg(a, "--p", 134217689, int)
    seed = arg(a, "--seed", 23, int)
    d = arg(a, "--dir")
    workers = arg(a, "--workers", 1, int)
    maxbatch = arg(a, "--batch", 10 ** 9, int)
    pershape = arg(a, "--per-shape", 12, int)
    tlimit = arg(a, "--stop-after", 10 ** 9, float)
    t0 = time.time()
    cup = Cup(path, p, seed)
    cls = state_classes(cup)
    dec = load_jsonl(os.path.join(d, "decomp.jsonl"))
    book = Book(cup, dec, cls)
    nbad_dec = sum(1 for r in book.dec.values() if not r["ok"])
    log("%s: %d vertices, %d commutation classes of vertex states, %d decompositions (not ok %d); %d summand classes, "
        "%d signature shapes [%.0fs]" % (os.path.basename(path), len(cup.verts), len(cls), len(book.dec), nbad_dec,
                                         sum(len(r["classes"]) for r in book.dec.values()), len(book.byshape),
                                         time.time() - t0))
    tpath = os.path.join(d, "types.jsonl")
    types = load_jsonl(tpath)
    drop = arg(a, "--drop-type", None, int)        # negative control: forget one stored type
    if drop is not None:
        types = [r for r in types if r["tid"] != drop]
        log("NEGATIVE CONTROL: type %d dropped from the found types (nothing is written)" % drop)
    # local tests already made: (canon, class index) -> set of tids it was tested against without a match; and matches
    against = defaultdict(set)
    matched = {}
    tpath_t = os.path.join(d, "tested.jsonl")
    for r in load_jsonl(tpath_t):
        key = (tuple(r["canon"]), r["i"])
        if r.get("match") is not None:
            matched[key] = r["match"]
        else:
            against[key] |= set(r["against"])
    for r in types:
        bad = book.add_type(r["tid"], shape_of(r["qsig"]), r["qsig"][0][0], [tuple(x) for x in r["spans"]])
        if bad:
            log("  INCONSISTENT stored type %d: %s" % (r["tid"], bad[:3]))
    if drop is not None:
        matched = {k: v for k, v in matched.items() if v != drop}
    log("found types loaded: %d; local tests loaded: %d matched classes" % (len(types), len(matched)))
    VB = _init_vbar(cup)
    _G["cup"], _G["VB"] = cup, VB
    pool = make_pool(workers)
    known_fp = {r["footprint"]: r["tid"] for r in types}
    tid_next = max([r["tid"] for r in types], default=-1) + 1
    tinfo = {r["tid"]: r for r in types}
    rnd_round = 0

    def run_pairs(jobs):
        if not jobs:
            return []
        return pool.map(_pair_work, jobs, chunksize=max(1, len(jobs) // (4 * workers))) if pool else \
            [_pair_work(j) for j in jobs]

    while True:
        rnd_round += 1
        unexp = book.unexplained()
        if not unexp:
            log("all classes of all vertex states are explained: %d types" % len(tinfo))
            break
        if time.time() - t0 > tlimit:
            log("stopping (time limit) with %d unexplained groups" % len(unexp))
            break
        unexp.sort(key=lambda key: (str(key[1]), key[2], str(key[0])))
        # (a) the unexplained classes (not matched to a found type), at most `perShape` per signature shape; local tests
        #     against the found types of the same size in the same group (rank > 0 <=> same type)
        cand = defaultdict(list)                   # shape -> list of (canon, i, q0)
        jobs = []
        for key in unexp:
            c, sh, q0 = key
            if len(cand[sh]) >= pershape:
                continue
            fnd = book.found.get(key, [])
            for i in book.group[key]:
                if (c, i) in matched:
                    continue
                cl = book.dec[c]["classes"][i]
                todo = [tid for (tid, mm) in fnd if mm == cl["size"] and tid not in against[(c, i)]]
                s_rep = tuple(book.dec[c]["state"])
                for tid in todo:
                    T = tinfo[tid]
                    jobs.append(((c, i, tid), s_rep, cl["U"], cl["Cf"], tuple(T["probe"]), T["qsig"][0][0] - q0,
                                 T["U"], T["Cf"]))
                cand[sh].append((c, i, q0))
                if len(cand[sh]) >= pershape:
                    break
        outs = run_pairs(jobs)
        nm = 0
        with open(tpath_t, "a") as fh:
            for ((c, i, tid), r) in outs:
                if r:
                    if (c, i) in matched and matched[(c, i)] != tid:
                        log("  WARNING: class (%s, %d) matches types %d and %d" % (c, i, matched[(c, i)], tid))
                    matched[(c, i)] = tid
                    nm += 1
                    fh.write(json.dumps(dict(canon=list(c), i=i, match=tid)) + "\n")
                else:
                    against[(c, i)].add(tid)
                    fh.write(json.dumps(dict(canon=list(c), i=i, against=[tid])) + "\n")
        for sh in list(cand):
            cand[sh] = [x for x in cand[sh] if (x[0], x[1]) not in matched]
            if not cand[sh]:
                del cand[sh]
        # (b) pairwise tests among the remaining candidates of one shape (same group => different types, no test)
        pj = []
        for sh, L in cand.items():
            for x in range(len(L)):
                for y in range(x + 1, len(L)):
                    (c1, i1, q1), (c2, i2, q2) = L[x], L[y]
                    if c1 == c2 and q1 == q2:
                        continue
                    cl = book.dec[c1]["classes"][i1]
                    cl2 = book.dec[c2]["classes"][i2]
                    pj.append(((sh, x, y), tuple(book.dec[c1]["state"]), cl["U"], cl["Cf"], tuple(book.dec[c2]["state"]),
                               q2 - q1, cl2["U"], cl2["Cf"]))
        same = set()
        for (key, r) in run_pairs(pj):
            if r:
                same.add(key)
        picks = []
        for sh, L in cand.items():
            acc = []
            for y in range(len(L)):
                if all((sh, x, y) not in same for x in acc):
                    acc.append(y)
            picks += [(sh, L[y]) for y in acc]
        log("round %d: %d unexplained groups; %d local tests -> %d matches; %d candidates in %d shapes, %d pairwise tests "
            "(%d same); %d new probes [%.0fs]" % (rnd_round, len(unexp), len(jobs), nm, sum(len(L) for L in cand.values()),
                                                 len(cand), len(pj), len(same), len(picks), time.time() - t0))
        if not picks:
            if not jobs:
                log("STUCK: %d unexplained groups, every class in them matched: %s" % (len(unexp), unexp[:5]))
                break
            continue
        # (c) full (restricted) probes of the picked classes
        picks = picks[:maxbatch]
        unexp_set = set(unexp)
        explained = set(k for k in book.group if k not in unexp_set)
        pjobs = []
        for sh, (c, i, q0) in picks:
            cl = book.dec[c]["classes"][i]
            t = tuple(book.dec[c]["state"])
            cands = book.candidates(sh, q0, explained)
            pjobs.append((tid_next, t, cl["U"], cl["Cf"], cands))
            tinfo[tid_next] = dict(pending=True, c=c, i=i)
            tid_next += 1
        ncs = sorted(sum(len(v) for v in j[4].values()) for j in pjobs)
        log("round %d: probing %d new types (candidate pairs per probe: min %d, max %d, total %d)" % (
            rnd_round, len(pjobs), ncs[0], ncs[-1], sum(ncs)))
        outs = pool.imap_unordered(_probe_work, pjobs) if pool else map(_probe_work, pjobs)
        for pr in outs:
            tid = pr["tid"]
            c, i = tinfo[tid]["c"], tinfo[tid]["i"]
            cl = book.dec[c]["classes"][i]
            t = tuple(book.dec[c]["state"])
            rec = type_record(tid, dict(canon=list(c), i=i), t, cl, pr, "class")
            if pr["footprint"] in known_fp:
                log("  probe %d: footprint of known type %d (duplicate; discarded)" % (tid, known_fp[pr["footprint"]]))
                del tinfo[tid]
                continue
            known_fp[pr["footprint"]] = tid
            tinfo[tid] = rec
            matched[(c, i)] = tid
            bad = book.add_type(tid, shape_of(cl["qsig"]), cl["qsig"][0][0], [tuple(x) for x in rec["spans"]])
            if bad:
                log("  INCONSISTENT new type %d: %s" % (tid, bad[:3]))
            if drop is None:
                with open(tpath, "a") as fh:
                    fh.write(json.dumps(rec) + "\n")
                with open(tpath_t, "a") as fh:
                    fh.write(json.dumps(dict(canon=list(c), i=i, match=tid)) + "\n")
            log("  type %d (probe %s, size %d, Lambda-rank %d, sig %s): brane %d (offsets %s) -> minimal %s; %s "
                "[%.0fs; total %.0fs]" % (tid, " ".join(map(str, t)), cl["size"], cl["k"], cl["qsig"],
                                          rec["summands_in_brane"], rec["all_offsets"], rec["surviving"],
                                          "ONE OFFSET" if rec["linear"] else "SEVERAL OFFSETS", pr["sec"],
                                          time.time() - t0))
    if pool:
        pool.terminate()                 # every result is already written; join() could wait for a stuck worker
    log("types: %d found [%.0fs]" % (len([1 for r in tinfo.values() if not r.get("pending")]), time.time() - t0))


# ------------------------------------------------------------------------------------------------ mode: report
def mode_report(path, a):
    p = arg(a, "--p", 134217689, int)
    seed = arg(a, "--seed", 23, int)
    d = arg(a, "--dir")
    t0 = time.time()
    cup = Cup(path, p, seed)
    cls = state_classes(cup)
    dec = load_jsonl(os.path.join(d, "decomp.jsonl"))
    book = Book(cup, dec, cls)
    types = load_jsonl(os.path.join(d, "types.jsonl"))
    drop = arg(a, "--drop-type", None, int)
    if drop is not None:
        types = [r for r in types if r["tid"] != drop]
        log("NEGATIVE CONTROL: type %d dropped" % drop)
    # duplicates by footprint (must not occur)
    fps = Counter(r["footprint"] for r in types)
    log("%d types stored, %d distinct footprints" % (len(types), len(fps)))
    # certificates at every vertex
    dimV = None
    sq = defaultdict(int)
    lin = defaultdict(int)
    for r in types:
        for (v, m, rk) in r["spans"]:
            sq[v] += rk * rk
            lin[v] += rk * r["lam_rank"]
    eq_t = eq_l = 0
    bad_t, bad_l = [], []
    for v in cup.verts:
        c = book.canon_of[cup.st[v]]
        R = book.dec[c]
        if dimV is None:
            dimV = sum(cc["k"] * cc["size"] for cc in R["classes"])
        if sq[v] == R["rank_tau"]:
            eq_t += 1
        else:
            bad_t.append((R["rank_tau"] - sq[v], v, " ".join(map(str, cup.st[v]))))
        if lin[v] == dimV:
            eq_l += 1
        else:
            bad_l.append((dimV - lin[v], v))
    okdec = sum(1 for R in book.dec.values() if R["ok"])
    log("decompositions complete (sum size^2 = rank tau, every idempotent of residue field kappa): %d of %d classes" % (
        okdec, len(book.dec)))
    log("TRACE CERTIFICATE: sum_T m_T(v)^2 = rank tau(s(v)) at %d of %d vertices; deficits at %d (total %d), "
        "inconsistent %d" % (eq_t, len(cup.verts), sum(1 for x in bad_t if x[0] > 0), sum(x[0] for x in bad_t if x[0] > 0),
                             sum(1 for x in bad_t if x[0] < 0)))
    if bad_t:
        log("  examples: %s" % sorted(bad_t, reverse=True)[:6])
    log("LAMBDA-RANK CERTIFICATE: sum_T m_T(v) r_T = dim Vbar = %d at %d of %d vertices; deficits %d, inconsistent %d" % (
        dimV, eq_l, len(cup.verts), sum(1 for x in bad_l if x[0] > 0), sum(1 for x in bad_l if x[0] < 0)))
    # the minimal model
    nl = [r for r in types if not r["linear"]]
    tot = sum(mm for r in types for (_, _, mm) in r["surviving"])
    totb = sum(r["summands_in_brane"] for r in types)
    byh = Counter()
    for r in types:
        for (hh, a_, mm) in r["surviving"]:
            byh[hh] += mm
    hs = sorted(byh)
    seq = [byh[h] for h in range(hs[0], hs[-1] + 1)] if hs else []
    nosurv = sum(1 for r in types if not r["surviving"])
    log("MINIMAL MODEL: %d types (%d with several offsets, %d without survivors); brane summands %d -> minimal %d; "
        "by h from %s: %s; palindromic %s" % (len(types), len(nl), nosurv, totb, tot, hs[0] if hs else None, seq,
                                               seq == seq[::-1]))
    ext = Counter()
    for r in types:
        if r["surviving"]:
            h0 = min(x[0] for x in r["surviving"])
            ext[(h0, tuple((hh - h0, mm) for (hh, a_, mm) in r["surviving"]))] += 1
    log("  Ext polynomials t^h0 [(h - h0, mult)] : count")
    for k, c in sorted(ext.items()):
        log("     t^%d %s : %d" % (k[0], list(k[1]), c))
    offs = Counter(next(iter(r["offsets"])) if r["offsets"] else None for r in types)
    log("  offsets a - h of the types: %s" % dict(sorted(offs.items(), key=lambda kv: str(kv[0]))))
    single = sum(1 for r in types if len({x[0] for x in r["surviving"]}) == 1)
    log("  types whose survivors lie in one homological degree (one-offset test empty): %d" % single)
    # per envelope
    envs = sorted(set(cup.env.values()))
    log("PER ENVELOPE (minimal model of the envelope alone, internal components): k: types / brane / minimal / by h "
        "/ one offset with the cup's offset")
    envsum = Counter()
    for k in envs:
        nty = 0
        nb = nm = 0
        byh = Counter()
        offok = True
        lin_k = True
        for r in types:
            e = r["env"].get(str(k))
            if not e:
                continue
            nb += e["brane"]
            if e["surviving"]:
                nty += 1
                oo = {a_ - hh for (hh, a_, mm) in e["surviving"]}
                if len(oo) > 1:
                    lin_k = False
                if r["offsets"] and oo != set(int(x) for x in r["offsets"]):
                    offok = False
            for (hh, a_, mm) in e["surviving"]:
                byh[hh] += mm
                nm += mm
        hs = sorted(byh)
        seqk = [byh[h] for h in range(hs[0], hs[-1] + 1)] if hs else []
        envsum[k] = nm
        log("  %2d (|J| = %s): %d / %d / %d / from h=%s %s / one offset %s, = cup offset %s" % (
            k, cup.raw["levels"][str(k)], nty, nb, nm, hs[0] if hs else None, seqk, lin_k, offok))
    log("  sum over envelopes of the envelope minimal models: %d (cup minimal model %d)" % (sum(envsum.values()), tot))
    # P1' type by type: sum over envelopes of the envelope survivors = the cup survivors (with h shifted? no: same h)
    p1 = 0
    for r in types:
        acc = Counter()
        for k, e in r["env"].items():
            for (hh, a_, mm) in e["surviving"]:
                acc[(hh, a_)] += mm
        cupc = Counter({(hh, a_): mm for (hh, a_, mm) in r["surviving"]})
        if acc == cupc:
            p1 += 1
    log("  types with sum_k (envelope k survivors) = cup survivors, position by position: %d of %d" % (p1, len(types)))
    log("report [%.0fs]" % (time.time() - t0))


if __name__ == "__main__":
    a = sys.argv[1:]
    mode, path = a[0], a[1]
    {"check": mode_check, "decompose": mode_decompose, "types": mode_types, "report": mode_report}[mode](path, a)
