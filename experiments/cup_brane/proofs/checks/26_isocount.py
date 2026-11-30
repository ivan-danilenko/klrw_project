#!/usr/bin/env python3
"""
26 -- isomorphism classes of whole states at scale (pure python3 + numpy), from the normal forms of 26_dfs.py.

Invariant (Lemma 26.10): for a reference state v whose black strands form one run per colour ("sorted thick" state), the
double coset S_runs(s) \\ Sym / S_runs(v) is a single one, so
    G_{s v}(q) = q^{delta(s, v)} / ((1-q^2)^n R_s(q)),   delta(s, v) = deg psi_d - N_v + N_s,
d = the order-preserving bijection (i-th strand of colour c -> i-th position of colour c).  G_{sv} = dim_q Hom(A g_s, A g_v)
depends only on the isomorphism class of A g_s (isomorphic whole states have no relative shift, Prop. 26.3), so the vector
(delta(s, v), R_s) over a set of such v is an isomorphism invariant.  Normal forms are bucketed by it; inside a bucket every
pair is decided by the exact criterion of Prop. 26.3 (min over all bijections of deg + N_s + N_t <= 0), with union-find.
Different buckets are non-isomorphic, so the number of classes is exact.

    python3 26_isocount.py CASE [--nref 60] [--check] [--noexact]
        (--check: compare with 26_data/whole_CASE.json; by default every normal form is first tested exactly for wholeness
         (Lemma 26.4 over all self-bijections), since H_loc alone is not sufficient)
"""
import sys
import os
import gzip
import json
import time
import random
import importlib
from collections import defaultdict, Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
W = importlib.import_module("26_whole")
T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


def positions(Lb, states):
    pos = np.zeros((len(states), Lb.L), dtype=np.int16)
    for si, s in enumerate(states):
        cnt = Counter()
        rj = 0
        for p_, x in enumerate(s):
            if x > 0:
                pos[si, Lb.lid[("b", x, cnt[x])]] = p_
                cnt[x] += 1
            else:
                pos[si, Lb.lid[("r", rj)]] = p_
                rj += 1
    return pos


def refs_sorted_thick(case, nref, seed=1):
    cols = sorted(case.ncol)
    rnd = random.Random(seed)
    out = []
    for _ in range(nref):
        pi = cols[:]
        rnd.shuffle(pi)
        nb = len(pi)
        a = rnd.randint(0, nb)
        b = rnd.randint(a, nb)
        v = []
        for i in range(nb + 1):
            if i == a:
                v.append(case.reds[0])
            if i == b:
                v.append(case.reds[1])
            if i < nb:
                v += [pi[i]] * case.ncol[pi[i]]
        out.append(tuple(v))
    return out


def invariants(case, Lb, states, refs, chunk=20000):
    Nv = sum(c * (c - 1) // 2 for c in case.ncol.values())
    pv = positions(Lb, refs).astype(np.int64)
    Uv = np.sign(pv[:, None, :] - pv[:, :, None]).astype(np.int8)       # (R, L, L)
    iu = np.triu_indices(Lb.L, 1)
    cdu = Lb.cd[iu].astype(np.int64)
    out = np.zeros((len(states), len(refs)), dtype=np.int64)
    Ns = np.array([W.Nruns(s) for s in states], dtype=np.int64)
    for c0 in range(0, len(states), chunk):
        ps = positions(Lb, states[c0:c0 + chunk]).astype(np.int64)
        Us = np.sign(ps[:, None, :] - ps[:, :, None]).astype(np.int8)[:, iu[0], iu[1]]   # (n, P)
        for r in range(len(refs)):
            diff = Us != Uv[r][iu][None, :]
            out[c0:c0 + chunk, r] = diff.astype(np.int64) @ cdu
    return out - Nv + Ns[:, None]


class Exact:
    """exact isomorphism test of Prop. 26.3: min over colour-preserving bijections w: s -> t of deg psi_w + N_s + N_t <= 0"""

    def __init__(self, case, Lb):
        self.case, self.Lb = case, Lb
        self.P = np.array(Lb.perms)                                   # (m, L)
        self.iu = np.triu_indices(Lb.L, 1)

    def lo(self, s, t):
        Lb = self.Lb
        ps = positions(Lb, [s])[0].astype(np.int64)
        pt = positions(Lb, [t])[0].astype(np.int64)
        # target position of label l under w: pt[w(l)]
        T = pt[self.P]                                                # (m, L)
        a, b = self.iu
        inv = (np.sign(ps[b] - ps[a])[None, :] != np.sign(T[:, b] - T[:, a]))
        deg = inv.astype(np.int64) @ Lb.cd[a, b].astype(np.int64)
        return int(deg.min()) + W.Nruns(s) + W.Nruns(t)


def main():
    a = sys.argv[1:]
    name = a[0]
    nref = int(a[a.index("--nref") + 1]) if "--nref" in a else 60
    case = W.Case(name)
    Lb = W.Labels(case)
    path = os.path.join(HERE, "26_data", "dfs_%s.txt.gz" % name)
    states = [case.parse(x) for x in gzip.open(path, "rt").read().split("\n") if x]
    log("%s: %d whole normal forms (26_dfs.py); %d bijections per pair; predicted simples %s" % (
        name, len(states), len(Lb.perms), W.PREDICTED_TYPES.get(name)))
    if "--noexact" not in a:
        # H_loc is necessary but NOT sufficient in general (26 section 1.3): exact filter, Lemma 26.4, all self-bijections
        HL = importlib.import_module("26_hloc")
        P = np.array(Lb.perms)
        keep = [s for s in states if HL.exact_whole(case, Lb, P, s)]
        log("exact wholeness filter: %d of %d H_loc normal forms are whole (%d are not)" % (
            len(keep), len(states), len(states) - len(keep)))
        states = keep
    refs = refs_sorted_thick(case, nref)
    inv = invariants(case, Lb, states, refs)
    rl = [W.runlens(s) for s in states]
    buckets = defaultdict(list)
    for i in range(len(states)):
        buckets[(tuple(inv[i]), rl[i])].append(i)
    sizes = Counter(len(v) for v in buckets.values())
    log("invariant buckets: %d; sizes %s" % (len(buckets), dict(sorted(sizes.items()))))
    EX = Exact(case, Lb)
    uf = W.UF(len(states))
    ntest = npos = nneg = 0
    for key, idx in buckets.items():
        if len(idx) == 1:
            continue
        for x in range(len(idx)):
            for y in range(x + 1, len(idx)):
                if uf.find(idx[x]) == uf.find(idx[y]):
                    continue
                v = EX.lo(states[idx[x]], states[idx[y]])
                ntest += 1
                if v < 0:
                    nneg += 1
                if v <= 0:
                    npos += 1
                    uf.union(idx[x], idx[y])
    ncl = len(set(uf.find(i) for i in range(len(states))))
    log("exact tests inside buckets: %d (isomorphic %d, negative exponent %d)" % (ntest, npos, nneg))
    pred = W.PREDICTED_TYPES.get(name)
    log("RESULT %s: isomorphism classes of whole states %d; simples of the block (predicted) %s; deficit %s" % (
        name, ncl, pred, (pred - ncl) if pred else "?"))
    if "--check" in a:
        d = json.load(open(os.path.join(HERE, "26_data", "whole_%s.json" % name)))
        lab = {}
        for ci, cl in enumerate(d["classes"]):
            for r in cl["reps"]:
                lab[case.parse(r)] = ci
        agree = Counter()
        rootlab = defaultdict(set)
        for i, s in enumerate(states):
            rootlab[uf.find(i)].add(lab.get(s, -1))
        log("CHECK against 26_whole classes: %d of my classes map to exactly one class there; classes there %d" % (
            sum(1 for v in rootlab.values() if len(v) == 1 and -1 not in v), len(d["classes"])))
    out = defaultdict(list)
    for i, s in enumerate(states):
        out[uf.find(i)].append(case.fmt(s))
    with gzip.open(os.path.join(HERE, "26_data", "iso_%s.json.gz" % name), "wt") as f:
        json.dump(dict(case=name, nclasses=ncl, classes=list(out.values())), f)


if __name__ == "__main__":
    main()
