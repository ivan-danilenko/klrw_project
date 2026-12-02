"""
35 -- library for front 35 (complement types: explicit idempotents and degree-1 maps).

Imports READ-ONLY (nothing is modified): R32_lib (the referee's independent polynomial representation of 01 Def. A.2,
right action, double cosets, block reversal; validated against klrw in R32 §2.0), 26_whole (Case, Gram series pieces),
26_terms (Pairing: exact truncated Gram series G_st of 26 Lemma 26.1).  Data read: 26_data/terms_CASE.json (types as
combinations of states, koszul indexing), 26_data/canon_CASE.json (source states of the complements), the part-0 pickle of
26_koszul4 (states, g_json, arrow_json; through R32_lib.load_case), 29_data/tri_CASE_V2.json.gz (leading states).

Conventions (as R32_lib): product a*b = first a then b; operators {perm: coeff}: f -> sum c * f^perm, composed "first A
then B" by Rep.comp; dots of klrw json terms are at the LEFT state.  M_s = polynomials symmetric in every run of s.
"""
import os
import sys
import json
import gzip
import itertools
import importlib
from collections import defaultdict, Counter
from fractions import Fraction

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RL = importlib.import_module("R32_lib")
W = importlib.import_module("26_whole")
TM = importlib.import_module("26_terms")

SCRATCH = RL.SCRATCH
MYPARTS = os.path.join(SCRATCH, "35_parts")


def jload(p):
    return RL.jload(p)


# ------------------------------------------------------------------------------------------------ family of types
class Fam:
    """the stored family of types of a case (koszul indexing = 26_data/terms_CASE.json order = part-file order)"""

    def __init__(self, case, load_parts=True):
        self.case = case
        self.C = W.Case(case)
        terms = jload(os.path.join(HERE, "26_data", "terms_%s.json" % case))
        self.types = terms["types"]
        self.nT = len(self.types)
        self.whole = [bool(t["member"]) for t in self.types]
        self.nW = sum(self.whole)
        self.cover = terms["cover_type"]
        self.combos = [{self.C.parse(s): int(co) for s, co in t["combination"]} for t in self.types]
        self.state = [self.C.parse(t["member"]) if t["member"] else None for t in self.types]
        if self.nT > self.nW:
            canon = jload(os.path.join(HERE, "26_data", "canon_%s.json" % case))
            for k, x in enumerate(canon["new"]):
                U = self.nW + k
                assert {self.C.parse(s): int(co) for s, co in x["combination"]} == self.combos[U]
                self.state[U] = self.C.parse(x["source"])
        self.P0 = None
        if load_parts:
            self.P0, wh = RL.load_case(case)
            assert wh == self.whole
            for T in range(self.nT):
                assert RL.parse_state(self.P0["states"][T]) == self.state[T], T
        self._Cq = None
        self._PR = None

    @property
    def PR(self):
        if self._PR is None:
            self._PR = TM.Pairing(self.C)
        return self._PR

    def cartan(self, K):
        """C'_{TV}(q) for q-degrees 0..K: array (nT, nT, K+1), exact (Lemma 26.1 series, bilinear in the combos)"""
        if self._Cq is not None and self._Cq.shape[2] > K:
            return self._Cq[:, :, :K + 1]
        states = sorted(set(s for cb in self.combos for s in cb))
        sidx = {s: i for i, s in enumerate(states)}
        e0, G = self.PR.series(states, states, K)
        assert e0 >= 0
        Gs = np.zeros((len(states), len(states), K + 1), dtype=np.int64)
        Gs[:, :, e0:] = G[:, :, :K + 1 - e0]
        Cm = np.zeros((len(states), self.nT), dtype=np.int64)
        for U, cb in enumerate(self.combos):
            for s, co in cb.items():
                Cm[sidx[s], U] += co
        Cq = np.stack([Cm.T @ Gs[:, :, d] @ Cm for d in range(K + 1)], axis=2)
        assert (Cq[:, :, 0] == np.eye(self.nT, dtype=np.int64)).all()
        self._Cq = Cq
        return Cq

    def pair_with_states(self, slist, emax):
        """<b_V, m_s>(q) for all types V and the states s of slist: (emin, array (nT, len(slist), width))"""
        states = sorted(set(s for cb in self.combos for s in cb))
        sidx = {s: i for i, s in enumerate(states)}
        emin, G = self.PR.series(states, list(slist), emax)
        Cm = np.zeros((len(states), self.nT), dtype=np.int64)
        for U, cb in enumerate(self.combos):
            for s, co in cb.items():
                Cm[sidx[s], U] += co
        out = np.einsum("su,sbe->ube", Cm, G)
        return emin, out

    def decompose(self, slist, emax=4):
        """decomposition of [P'_s] = sum_V c_V(q) b_V for every s in slist (the family is complete, so c = C'^{-1} g).
        Returns a list of dicts {V: {e: c}} (palindromic, checked for |e| <= min(emax, -emin))."""
        emin, g = self.pair_with_states(slist, emax)
        K = emax - emin
        Cq = self.cartan(max(K, 1))
        out = []
        for j in range(len(slist)):
            c = np.zeros((self.nT, K + 1), dtype=np.int64)     # c[:, e - emin]
            for k in range(K + 1):
                acc = g[:, j, k].copy()
                for kk in range(1, k + 1):
                    acc -= Cq[:, :, kk] @ c[:, k - kk]
                c[:, k] = acc
            dec = {}
            for V in np.nonzero(c.any(axis=1))[0]:
                dec[int(V)] = {e: int(c[V, e - emin]) for e in range(emin, emax + 1) if c[V, e - emin]}
            # palindromic check on the computed window
            for V, cc in dec.items():
                for e, x in cc.items():
                    if -e >= emin and -e <= emax:
                        assert cc.get(-e, 0) == x, ("not palindromic", slist[j], V, cc)
            for V, cc in dec.items():
                assert min(cc) <= 0 and max(cc) == -min(cc), ("window too small or not palindromic", slist[j], V, cc)
            out.append(dec)
        return emin, out


# ------------------------------------------------------------------------------------------------ operators
class Ops:
    """push-pull operators in the polynomial representation (R32_lib.Rep), for arbitrary states"""

    def __init__(self, case, L, keep=False):
        self.rep = RL.Rep(case, L, keep=keep)
        self.adj = self.rep.adj
        self._g = {}
        self._w = {}

    def word(self, s, w):
        key = (s, tuple(w))
        if key not in self._w:
            self._w[key] = self.rep.word(s, w)
        return self._w[key]

    def gdiv(self, s):
        """operator of the divided-power idempotent g_s as stored (26_koszul.nh_idempotent): per run of length 2
        r^-1 x_i psi_i, of length 3 r^-3 x_i^2 x_{i+1} psi_i psi_{i+1} psi_i"""
        if s in self._g:
            return self._g[s]
        R = self.rep
        op = {R.ident: R.one}
        for (c, p0, ln) in RL.runs(s):
            if ln == 1:
                continue
            if ln == 2:
                mono, w = R.y[p0], [p0 + 1]
            elif ln == 3:
                mono, w = R.y[p0] ** 2 * R.y[p0 + 1], [p0 + 1, p0 + 2, p0 + 1]
            else:
                raise NotImplementedError(ln)
            wo, t = self.word(s, w)
            assert t == s
            f = R.comp({R.ident: mono * R.r(c) ** (-(ln * (ln - 1) // 2))}, wo)
            op = R.comp(op, f)
        self._g[s] = op
        return op

    def push_pull(self, s, t, d, with_g=True):
        """g_s psi_d psi_{w^t} g_t  (bubble-sort words; w^t the block reversal of 32 §2) as an operator on V_s"""
        R = self.rep
        wd = RL.bubble(d)
        op1, t1 = self.word(s, wd)
        assert t1 == t, (s, t, d, t1)
        wt = RL.block_reversal(t, d, s)
        op2, t2 = self.word(t, RL.bubble(wt))
        assert t2 == t
        op = R.comp(op1, op2)
        if with_g:
            op = R.comp(self.gdiv(s), R.comp(op, self.gdiv(t)))
        return op

    def phi_M(self, s, t, d):
        """the push-pull g_s psi_d psi_{w^t} g_t restricted to M_s (inputs run-symmetric; g_s acts as 1 there),
        outputs in M_t"""
        return self.rep.sym(self.rep.comp(self._pp_nog(s, t, d), self.gdiv(t)), s)

    def _pp_nog(self, s, t, d):
        R = self.rep
        op1, t1 = self.word(s, RL.bubble(d))
        assert t1 == t
        op2, t2 = self.word(t, RL.bubble(RL.block_reversal(t, d, s)))
        return R.comp(op1, op2)

    def on_M(self, op, s):
        return self.rep.sym(op, s)

    def scalar_on(self, op, t):
        """op restricted to M_t must be a scalar: return it (else raise)"""
        so = self.rep.sym(op, t)
        if not so:
            return self.rep.zero
        if set(so) != {self.rep.ident}:
            raise ValueError("not a multiplication operator on M_t: %d components" % len(so))
        c = so[self.rep.ident]
        ys = set(self.rep.R.gens()[:self.rep.L])
        if set(c.numerator().variables()) & ys or set(c.denominator().variables()) & ys:
            raise ValueError("not a constant: %s" % c)
        return c


def make_move(rep, s, t, d):
    """an R32_lib.Move for an arbitrary run-minimal bijection d: s -> t (not only the delta = 1 coset), so that its
    closed formulas (Prop. 32.4 (a)-(c); id_formula = r^{f_s+f_t} pi^s_*(E/e^t_K)) can be evaluated"""
    mv = object.__new__(RL.Move)
    mv.rep, mv.s, mv.t, mv.d = rep, s, t, list(d)
    L = len(s)
    rs, rt = RL.run_id(s), RL.run_id(t)
    mv.piece = {p: (rs[p], rt[d[p]]) for p in range(L) if s[p] > 0}
    mv.dinv = [None] * L
    for p, q in enumerate(d):
        mv.dinv[q] = p
    mv.ncc = ncc_of(s, d)
    mv.fT = sum(1 for p in range(L) for q in range(p + 1, L)
                if s[p] > 0 and s[p] == s[q] and rs[p] == rs[q] and mv.piece[p] != mv.piece[q])
    mv.fU = sum(1 for p in range(L) for q in range(p + 1, L)
                if s[p] > 0 and s[p] == s[q] and mv.piece[p][1] == mv.piece[q][1] and mv.piece[p] != mv.piece[q])
    mv.wU = RL.block_reversal(t, d, s)
    mv.ok = True
    return mv


def inverse(d):
    dinv = [None] * len(d)
    for p, q in enumerate(d):
        dinv[q] = p
    return dinv


def ncc_of(s, d):
    L = len(s)
    return sum(1 for p in range(L) for q in range(p + 1, L) if s[p] > 0 and s[p] == s[q] and d[p] > d[q])


def cosets_upto(adj, s, t, dmax):
    """double cosets s -> t with delta <= dmax, sorted by delta then by d"""
    out = [c for c in RL.double_cosets(adj, s, t) if c["delta"] <= dmax]
    out.sort(key=lambda c: (c["delta"], c["d"]))
    return out


def fmt(s):
    return RL.state_text(s)
