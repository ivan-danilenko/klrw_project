"""
R23b (referee of 23 round 2) -- INDEPENDENT test of P2 (23 section 9.2/9.4) on one-stack cubes (one red strand), with the
referee's own minimal-model code (pairing ranks, as in R23b_envmin.py; imports its Alg and split only), the cube built by
13_lib.Rec (tree formula), and the referee's own eta (R23b_eta.py) and components (R23_data).

    sage -python R23b_onered.py A 3 2 213  [--seed S --p P]      (type, rank, red, word)

Prediction P2: types of the minimal model of C(w_J) <-> components K with p_J in K and K^T inside X_J^T (Schubert variety
of p_J; fixed points of X_J = weights mu' >= mu_J in the dominance order, = inclusion of order ideals for minuscule weights),
Ext(L_w, L_K) = eta_{K, p_J}.  Compared as multisets of Ext polynomials (no envelope sets in a one-stack cube).
"""
import os
import sys
import json
import random
import itertools
import importlib
import importlib.util
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))


def _load(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fn))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


EM = _load("r23benvmin", "R23b_envmin.py")
ETA = EM.ETA
R13 = importlib.import_module("13_lib")
log = EM.log
from sage.all import matrix, QQ  # noqa: E402


class _Ctx:
    def __init__(self, K):
        self.KLRW = K
        self.D = K.base()


class Machine:
    def __init__(self, A, verts, st, hh, Dq, comps, rnd):
        self.A, self.F = A, A.F
        self.verts, self.st, self.hh, self.Dq, self.comps = verts, st, hh, Dq, comps
        states = sorted(set(st.values()), key=repr)
        self.states = states
        self.idem = {s: EM.split(A, s, rnd) for s in states}
        self.reps = []
        self._pair = {}
        type_of = {}
        for s in states:
            for i, gi in enumerate(self.idem[s]):
                found = None
                for T in range(len(self.reps)):
                    for rho in self.rho_range(self.reps[T][0], s):
                        if self.pairing(T, s, rho, gi).rank() > 0:
                            found = (T, rho)
                            break
                    if found:
                        break
                if not found:
                    elems = A.basis(s, s, 0)[0]
                    cor = [A.mul(A.mul(gi, A.unit((s, s), j, 0), s, s, s, 0, 0), gi, s, s, s, 0, 0)
                           for j in range(len(elems))]
                    assert matrix(self.F, cor).rank() == 1
                    self.reps.append((s, gi))
                    found = (len(self.reps) - 1, 0)
                type_of[(s, i)] = found
        self.NT = len(self.reps)
        self.mult = {}
        for s in states:
            tot = 0
            for T in range(self.NT):
                for rho in self.rho_range(self.reps[T][0], s):
                    r = self.pairing(T, s, rho).rank()
                    if r:
                        self.mult[(s, T, rho)] = r
                        tot += r
            assert tot == len(self.idem[s])
            cnt = Counter(type_of[(s, i)] for i in range(len(self.idem[s])))
            assert cnt == Counter({(T, rho): r for (s2, T, rho), r in self.mult.items() if s2 == s})

    def coeffT(self, T, z):
        sT, gT = self.reps[T]
        i0 = next(i for i, c in enumerate(gT) if c)
        lam = z[i0] / gT[i0]
        assert [lam * c for c in gT] == list(z)
        return lam

    def rho_range(self, sT, s):
        lo, hi = self.A.min_deg(sT, s), self.A.min_deg(s, sT)
        if lo is None or hi is None:
            return []
        return list(range(lo, -hi + 1))

    def left_vecs(self, T, s, rho):
        A = self.A
        sT, gT = self.reps[T]
        nb = len(A.basis(sT, s, rho)[0])
        return [A.mul(gT, A.unit((sT, s), i, rho), sT, sT, s, 0, rho) for i in range(nb)]

    def right_vecs(self, T, s, rho):
        A = self.A
        sT, gT = self.reps[T]
        nb = len(A.basis(s, sT, -rho)[0])
        return [A.mul(A.unit((s, sT), j, -rho), gT, s, sT, sT, -rho, 0) for j in range(nb)]

    def pairing(self, T, s, rho, eL=None):
        key = (T, s, rho, None if eL is None else tuple(eL))
        if key in self._pair:
            return self._pair[key]
        A = self.A
        sT = self.reps[T][0]
        Y = self.left_vecs(T, s, rho)
        X = self.right_vecs(T, s, rho)
        if eL is not None:
            Y = [A.mul(y, eL, sT, s, s, rho, 0) for y in Y]
        M = matrix(self.F, len(Y), len(X))
        for i, y in enumerate(Y):
            if not any(y):
                continue
            for j, x in enumerate(X):
                if not any(x):
                    continue
                z = A.mul(y, x, sT, s, sT, rho, -rho)
                if any(z):
                    M[i, j] = self.coeffT(T, z)
        self._pair[key] = M
        return M

    def minimal_model(self):
        A, F, st, hh, Dq = self.A, self.F, self.st, self.hh, self.Dq
        res = defaultdict(Counter)
        bycomp = defaultdict(list)
        for v, w, x in self.comps:
            bycomp[(v, w)].append(x)
        for T in range(self.NT):
            sT = self.reps[T][0]
            terms = defaultdict(lambda: defaultdict(list))
            for v in self.verts:
                for rho in self.rho_range(sT, st[v]):
                    m = self.mult.get((st[v], T, rho), 0)
                    if m:
                        terms[Dq[v] + rho][hh[v]].append((v, rho, m))
            for apos, byh in terms.items():
                rk = {}
                for h in byh:
                    tgt = byh.get(h - 1)
                    if not tgt:
                        continue
                    rows = [(v, rv, self.left_vecs(T, st[v], rv)) for (v, rv, _) in byh[h]]
                    cols = [(w, rw, self.right_vecs(T, st[w], rw)) for (w, rw, _) in tgt]
                    M = matrix(F, sum(len(Y) for _, _, Y in rows), sum(len(X) for _, _, X in cols))
                    r0 = 0
                    for (v, rv, Y) in rows:
                        c0 = 0
                        for (w, rw, X) in cols:
                            xs = bycomp.get((v, w), [])
                            if xs:
                                dd = Dq[v] - Dq[w]
                                dvec = [F(0)] * len(A.basis(st[v], st[w], dd)[0])
                                for x in xs:
                                    dvec = [p_ + q_ for p_, q_ in zip(dvec, A.vec(x, st[v], st[w], dd))]
                                for i, y in enumerate(Y):
                                    if not any(y):
                                        continue
                                    yd = A.mul(y, dvec, sT, st[v], st[w], rv, dd)
                                    if not any(yd):
                                        continue
                                    for j, xx in enumerate(X):
                                        z = A.mul(yd, xx, sT, st[w], sT, rw, -rw)
                                        if any(z):
                                            M[r0 + i, c0 + j] = self.coeffT(T, z)
                            c0 += len(X)
                        r0 += len(Y)
                    rk[h] = M.rank()
                for h, lst in byh.items():
                    mm = sum(m for _, _, m in lst) - rk.get(h, 0) - rk.get(h + 1, 0)
                    assert mm >= 0
                    if mm:
                        res[T][(h, apos)] += mm
        return res


def eps_weight(kind, n, red, colours):
    """mu = omega_red - sum alpha_c in epsilon coordinates (type A: length n+1; type D: length n)"""
    if kind == "A":
        w = [0] * (n + 1)
        for i in range(red):
            w[i] += 1
        for c in colours:
            w[c - 1] -= 1
            w[c] += 1
        return w
    w = [0] * n
    if red == 1:
        w[0] = 1
    else:
        raise NotImplementedError
    for c in colours:
        if c < n:
            w[c - 1] -= 1
            w[c] += 1
        else:
            w[n - 2] -= 1
            w[n - 1] -= 1
    return w


def label(kind, w):
    if kind == "A":
        idx = [i + 1 for i, x in enumerate(w) if x == 1]
        assert len(idx) == 2 and sum(w) == 2 and all(x in (0, 1) for x in w)
        return "%d%d" % tuple(idx)
    nz = [(i + 1, x) for i, x in enumerate(w) if x]
    assert len(nz) == 1 and abs(nz[0][1]) == 1
    return "%+d" % (nz[0][0] * nz[0][1])


def in_Qplus(kind, n, v):
    """v (epsilon coordinates) in Q^+ = N-span of the simple roots"""
    if kind == "A":
        simple = [[1 if j == i else (-1 if j == i + 1 else 0) for j in range(n + 1)] for i in range(n)]
    else:
        simple = [[1 if j == i else (-1 if j == i + 1 else 0) for j in range(n)] for i in range(n - 1)]
        simple.append([1 if j in (n - 2, n - 1) else 0 for j in range(n)])
    M = matrix(QQ, simple).transpose()
    try:
        c = M.solve_right(matrix(QQ, [v]).transpose())
    except ValueError:
        return False
    return all(x >= 0 and x.denominator() == 1 for x in c.list())


def fixed_labels_and_weights(kind, n):
    """all weights of the minuscule representation (labels -> epsilon vectors)"""
    out = {}
    if kind == "A":
        for a, b in itertools.combinations(range(1, n + 2), 2):
            w = [0] * (n + 1)
            w[a - 1] = w[b - 1] = 1
            out["%d%d" % (a, b)] = w
    else:
        for j in range(1, n + 1):
            for sg in (1, -1):
                w = [0] * n
                w[j - 1] = sg
                out["%+d" % (sg * j)] = w
    return out


def main():
    kind, rank, red, wspec = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    a = sys.argv
    seed = int(a[a.index("--seed") + 1]) if "--seed" in a else 5
    p = int(a[a.index("--p") + 1]) if "--p" in a else 1000003
    w = [int(x) for x in wspec]
    R = R13.Rec([kind, rank], red, w)
    S = R.S
    m = len(w)
    verts = [frozenset(i + 1 for i in range(m) if e[i]) for e in itertools.product((0, 1), repeat=m)]
    comps = []
    for v in verts:
        for K, el in R.D(m, v).items():
            comps.append((v, frozenset(K), el))
    st = {v: S.state(S.labels(v)) for v in verts}
    hh = {v: len(v) for v in verts}
    # degrees
    Dq = {verts[0]: 0}
    adj = defaultdict(list)
    for v, u, x in comps:
        dq = int(x.degree(check_if_homogeneous=True).ordinary_grading())
        adj[v].append((u, -dq))
        adj[u].append((v, dq))
    todo = [verts[0]]
    while todo:
        v = todo.pop()
        for u, dd in adj[v]:
            if u not in Dq:
                Dq[u] = Dq[v] + dd
                todo.append(u)
    assert len(Dq) == len(verts)
    c0 = min(Dq[v] - hh[v] for v in verts)
    for v in verts:
        Dq[v] -= c0
    A = EM.Alg(_Ctx(S.KLRW), p, seed)
    rnd = random.Random(seed + 7)
    M = Machine(A, verts, st, hh, Dq, comps, rnd)
    res = M.minimal_model()
    tot = sum(sum(c.values()) for c in res.values())
    nonlin = sum(1 for c in res.values() if len(set(ap - h for (h, ap) in c)) > 1)
    log("R23b_onered %s%d red %d word %s: %d vertices, %d components, Delta_q - h %s; states %d, summands %d, types %d; "
        "minimal model: %d types, %d summands, non-linear types %d" % (
            kind, rank, red, wspec, len(verts), len(comps), dict(Counter(Dq[v] - hh[v] for v in verts)), len(M.states),
            sum(len(M.idem[st[v]]) for v in verts), M.NT, len(res), tot, nonlin))
    got = Counter()
    for T, c in res.items():
        pol = Counter()
        for (h, ap), mm in c.items():
            pol[h] += mm
        got[tuple(sorted(pol.items()))] += 1
    # model
    n = rank + 1 if kind == "A" else rank      # Gr(2, n) resp. D_n
    zfname = ("zf_A_2_%d.json" % n) if kind == "A" else ("zf_D_%d.json" % n)
    zf = json.load(open(os.path.join(HERE, "R23_data", zfname)))
    wJ = eps_weight(kind, rank, red, w)
    pJ = label(kind, wJ)
    allw = fixed_labels_and_weights(kind, rank)
    XJ = set(lab for lab, wt in allw.items() if in_Qplus(kind, rank, [x - y for x, y in zip(wt, wJ)]))
    pred = Counter()
    pred_all = Counter()
    for ci, comp in enumerate(zf):
        if pJ not in comp["fixed"]:
            continue
        e = ETA.eta_of(kind, n, comp, pJ)[0]
        key = tuple(sorted(e.items()))
        pred_all[key] += 1
        if set(comp["fixed"]) <= XJ:
            pred[key] += 1
    log("  p_J = %s, |X_J^T| = %d; P2 predicts %d types / %d summands; all K through p_J: %d types" % (
        pJ, len(XJ), sum(pred.values()), sum(sum(c for _, c in k) * v for k, v in pred.items()), sum(pred_all.values())))
    for k in sorted(set(got) | set(pred), key=lambda k: (len(k), k)):
        log("    %-30s computed %3d   P2 %3d %s" % (ETA.fmt(Counter(dict(k))), got[k], pred[k], "" if got[k] == pred[k] else "<-- DIFFER"))
    log("  P2 %s" % ("AGREES (multiset of Ext polynomials)" if got == pred else "FAILS"))


if __name__ == "__main__":
    main()
