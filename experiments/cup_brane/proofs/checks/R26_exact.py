#!/usr/bin/env python3
"""
R26 -- referee: exactness of front 26's sl_4 omega_2 complex (26_data/kosz26_A3_w2.json) with the referee's own code (klrw
read-only through alg.py; nothing from 26_* / 23_*).

Mode "coinv": for every state u, the complex e_u P_. (x)_Lambda Q (Lambda = colour-symmetric dot polynomials, central):
  e_u A e_s (x)_Lambda Q has the basis (Artin monomial in the dots at u) x (basis braid u -> s); for colour multiplicities
  <= 2 the reduction is x_{c,2} = -x_{c,1}, x_{c,1}^2 = 0, single strands x = 0.  e_u A g (x) Q = span{b g}; components act
  by right multiplication.  Lemma 18.5 of 23: acyclic => e_u P_. contractible (exact, H_0 = 0).  At the support states of L
  this is only a necessary condition (reported).
Mode "degree": at a given state u, the finite-dimensional complex (e_u P_.)_j in every internal degree j <= J, exactly (no
  reduction): internal degree of x in e_u A g_sigma (element degree m) in P'_sigma<h> is m + o_sigma + h, o = number of
  run pairs (N) of the summand's state -- the offsets of 26 section 4.

    sage -python R26_exact.py coinv [--states all|support]
    sage -python R26_exact.py degree --state "W2 2 1 3 2 W2" --J 8
"""
import sys
import os
import json
import time
import itertools
import importlib
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
R = importlib.import_module("R26_gst")
from alg import Alg  # noqa: E402
from sage.all import QQ, matrix, vector  # noqa: E402

T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


def bij_words(case, s, t):
    """(reduced word, deg) for every colour-preserving bijection s -> t (bubble sort)"""
    pos_t = defaultdict(list)
    for p, x in enumerate(t):
        if x > 0:
            pos_t[x].append(p)
    src = defaultdict(list)
    for p, x in enumerate(s):
        if x > 0:
            src[x].append(p)
    rs = [p for p, x in enumerate(s) if x < 0]
    rt = [p for p, x in enumerate(t) if x < 0]
    cols = sorted(src)
    out = []
    for combo in itertools.product(*[itertools.permutations(pos_t[c]) for c in cols]):
        w = {}
        for c, im in zip(cols, combo):
            for a, b in zip(src[c], im):
                w[a] = b
        for a, b in zip(rs, rt):
            w[a] = b
        cur = list(range(len(s)))
        word = []
        ch = True
        while ch:
            ch = False
            for i in range(len(s) - 1):
                if w[cur[i]] > w[cur[i + 1]]:
                    cur[i], cur[i + 1] = cur[i + 1], cur[i]
                    word.append(i + 1)
                    ch = True
        dg = sum(case.d(s[a], s[b]) for a in range(len(s)) for b in range(a + 1, len(s)) if w[a] > w[b])
        out.append((tuple(word), dg))
    return out


class Cx:
    def __init__(self, path):
        self.case = R.Case("A3_w2")
        d = json.load(open(path))
        self.S = {s["id"]: s for s in d["summands"]}
        self.comps = defaultdict(list)
        for c in d["differential"]:
            self.comps[c["src"]].append(c)
        st0 = self.S[0]["state"].replace("V", "")
        self.A = Alg(["A", 3], st0, base=QQ)
        self.K = self.A.K
        self.D = self.A.D
        self.names = [str(g) for g in self.D.gens()]
        self.gen = dict(zip(self.names, self.D.gens()))
        self.isdot = [nm.startswith("x_") for nm in self.names]
        self.dotinfo = [(nm.split("_")[1], int(nm.split("_")[2])) if nm.startswith("x_") else None for nm in self.names]
        self.cache = {}

    def element(self, terms):
        key = json.dumps(terms, sort_keys=True)
        if key not in self.cache:
            z = None
            for t in terms:
                b = self.K.KLRWBraid._element_constructor_(self.A.state(t["right_state"].replace("V", "")), tuple(t["word"]))
                c = QQ(t["coeff"])          # parameters at 1
                m = self.D.one()
                for nm, e in t["dots"].items():
                    m *= self.gen[nm] ** int(e)
                el = self.K.term(b, c * m)
                z = el if z is None else z + el
            self.cache[key] = z
        return self.cache[key]

    def ev(self, z, reduce):
        """element -> {(braid, dot exponents): coeff}; parameters at 1; reduce: coinvariant reduction of the left dots"""
        out = defaultdict(lambda: QQ(0))
        mult = self.case.mult
        for b, poly in z:
            for exp, c in poly.dict().items():
                dexp = {}
                for nm, e, info in zip(self.names, exp, self.dotinfo):
                    if info is not None and e:
                        dexp[info] = e
                v = QQ(c)
                if reduce:
                    # colour c with 1 strand: x = 0; with 2: x2 = -x1, x1^2 = 0
                    ok = True
                    newd = {}
                    for (col, i), e in dexp.items():
                        cc = int(col)
                        if mult[cc] == 1:
                            ok = False
                            break
                        if i == 2:
                            v *= (-1) ** e
                        newd[cc] = newd.get(cc, 0) + e
                    if not ok or any(e > 1 for e in newd.values()):
                        continue
                    key = (str(b), tuple(sorted(newd.items())))
                else:
                    key = (str(b), tuple(sorted(dexp.items())))
                out[key] += v
        return {k: v for k, v in out.items() if v}

    def summand_state(self, i):
        return self.case.parse(self.S[i]["state"])


def span_basis(rows, keys=None):
    """rows: list of dicts; returns (indices of a maximal independent subset, keys, matrix of those rows)"""
    if keys is None:
        keys = sorted(set(k for r in rows for k in r), key=str)
    kid = {k: i for i, k in enumerate(keys)}
    chosen = []
    M = None
    rank = 0
    for i, r in enumerate(rows):
        v = [QQ(0)] * len(keys)
        for k, x in r.items():
            v[kid[k]] = x
        M2 = matrix(QQ, ([list(row) for row in M.rows()] if M is not None else []) + [v])
        if M2.rank() > rank:
            M = M2
            rank += 1
            chosen.append(i)
    return chosen, keys, M


def complex_at(C, u, reduce, J=None):
    """returns dict h -> (list of (summand, element x in e_u A g_sigma)) giving a basis, per internal degree if J given"""
    case = C.case
    A = C.A
    useq = case.fmt(u)
    out = defaultdict(list)          # key: (h, j) or (h,)
    for sid, s in C.S.items():
        st = C.summand_state(sid)
        g = C.element(s["idempotent"])
        o = R.N_of(st)
        h = s["h"]
        cand = []
        for word, dg in bij_words(case, u, st):
            br = A.word(useq, word)
            if reduce:
                monos = [()]
                # Artin monomials at u: x_{c,1} for the colours with 2 strands (0 or 1 each)
                cols2 = [c for c, m in case.mult.items() if m == 2]
                firstpos = {c: [p for p, x in enumerate(u) if x == c][0] for c in cols2}
                monos = []
                for k in range(len(cols2) + 1):
                    for sub in itertools.combinations(cols2, k):
                        monos.append(tuple(firstpos[c] for c in sub))
                for mono in monos:
                    el = A.e(useq)
                    for p in mono:
                        el = el * A.dot(useq, p + 1)
                    cand.append((None, el * br * g))
            else:
                blackpos = [p for p, x in enumerate(u) if x > 0]
                for j in range(-20, J + 1):
                    m = j - o - h
                    rem = m - dg
                    if rem < 0 or rem % 2:
                        continue
                    for mono in itertools.combinations_with_replacement(blackpos, rem // 2):
                        el = A.e(useq)
                        for p in mono:
                            el = el * A.dot(useq, p + 1)
                        cand.append((j, el * br * g))
        groups = defaultdict(list)
        for j, x in cand:
            groups[j].append(x)
        for j, xs in groups.items():
            rows = [C.ev(x, reduce) for x in xs]
            chosen, keys, M = span_basis(rows)
            for i in chosen:
                out[(h, j)].append((sid, xs[i], rows[i]))
    return out


DIMS = {}


def homology(C, u, reduce, J=None):
    B = complex_at(C, u, reduce, J)
    degs = sorted(set(j for (h, j) in B))
    res = {}
    d2bad = 0
    for j in degs:
        hs = sorted(set(h for (h, jj) in B if jj == j))
        dims = {h: len(B[(h, j)]) for h in hs}
        ranks = {}
        for h in hs:
            if (h - 1, j) not in B or not B[(h, j)]:
                ranks[h] = 0
                continue
            tgt = B[(h - 1, j)]
            # coordinates in the target: per summand, solve in the span of its basis rows
            bysum = defaultdict(list)
            for k, (sid, x, row) in enumerate(tgt):
                bysum[sid].append(k)
            cols = []
            for (sid, x, row) in B[(h, j)]:
                img = defaultdict(lambda: defaultdict(lambda: QQ(0)))
                for c in C.comps[sid]:
                    y = C.ev(x * C.element(c["element"]), reduce)
                    for key, v in y.items():
                        img[c["tgt"]][key] += v
                coords = [QQ(0)] * len(tgt)
                for t, yv in img.items():
                    yv = {k: v for k, v in yv.items() if v}
                    if not yv:
                        continue
                    idx = bysum.get(t, [])
                    keys = sorted(set(k for kk in idx for k in tgt[kk][2]) | set(yv), key=str)
                    kid = {k: i for i, k in enumerate(keys)}
                    Mt = matrix(QQ, len(idx), len(keys))
                    for a_, kk in enumerate(idx):
                        for k, v in tgt[kk][2].items():
                            Mt[a_, kid[k]] = v
                    yvec = vector(QQ, len(keys))
                    for k, v in yv.items():
                        yvec[kid[k]] = v
                    sol = Mt.solve_left(yvec)          # raises if not in the span
                    for a_, kk in enumerate(idx):
                        coords[kk] = sol[a_]
                cols.append(coords)
            Md = matrix(QQ, cols)
            ranks[h] = Md.rank()
        Hj = {h: dims[h] - ranks.get(h, 0) - ranks.get(h + 1, 0) for h in hs}
        res[j] = Hj
        DIMS[j] = dims
    return res


def main():
    a = sys.argv[1:]
    mode = a[0]
    C = Cx(os.path.join(HERE, "26_data", "kosz26_A3_w2.json"))
    case = C.case
    supp = {case.parse("W2 2 1 3 2 W2"), case.parse("W2 2 3 1 2 W2")}
    if mode == "coinv":
        which = a[a.index("--states") + 1] if "--states" in a else "all"
        states = R.block_states(case) if which == "all" else sorted(supp)
        stat = Counter()
        for i, u in enumerate(states):
            H = homology(C, u, True, None)[None]
            tot = [H.get(h, 0) for h in range(9)]
            key = "support" if u in supp else ("acyclic" if not any(tot) else "NOT acyclic")
            stat[key] += 1
            if u in supp or key == "NOT acyclic":
                log("   state %s: dims H_h(C (x) Q) = %s" % (case.fmt(u), tot))
            if (i + 1) % 20 == 0:
                log("  %d / %d states: %s" % (i + 1, len(states), dict(stat)))
        log("RESULT coinvariant criterion: %s" % dict(stat))
    else:
        u = case.parse(a[a.index("--state") + 1])
        J = int(a[a.index("--J") + 1])
        H = homology(C, u, False, J)
        for j in sorted(H):
            log("   internal degree %d: chain dims %s; dims of H_h = %s" % (j, dict(sorted(DIMS[j].items())),
                                                                       dict(sorted(H[j].items()))))
        nonzero = {j: {h: v for h, v in Hj.items() if v} for j, Hj in H.items()}
        nonzero = {j: v for j, v in nonzero.items() if v}
        log("RESULT degree-wise homology at %s for internal degrees <= %d: non-zero only at %s" % (
            case.fmt(u), J, nonzero))


if __name__ == "__main__":
    main()
