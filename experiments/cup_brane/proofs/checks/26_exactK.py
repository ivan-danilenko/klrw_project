"""
26 -- copy of 23_exactK.py (round 5, unchanged method), generalised to the cases of 26_whole.py: the algebra word is the
cover state, supp(L) = the states W_k w W_k* with w a linear extension of the minuscule heap (computed, not read from a
characters file), and the input file is any complex in the 23_data/kosz_CASE.json format (e.g. 26_data/kosz26_CASE.json).
Original docstring:

23, round 5 -- exactness of an explicit complex over the KLRW algebra at EVERY state of the block, via the coinvariant
criterion (cheap, finite-dimensional):

  Lemma 18.5 [proved, standard].  Let Lambda = the central subalgebra of colour-symmetric polynomials in the dots (a graded
  polynomial ring, Lambda_0 = Q).  For a state s, C = e_s P_. is a bounded complex of finitely generated graded projective,
  hence free, Lambda-modules (e_s A g_a is a graded direct summand of the free Lambda-module e_s A e_{s_a}, 21 Lemma 12.1(b)).
  Such a complex is isomorphic to C_min (+) (contractible) with C_min (x)_Lambda Q having zero differential.  Hence:
  C (x)_Lambda Q acyclic  =>  C_min = 0  =>  C contractible, in particular exact in all degrees with H_0 = 0.

So at every state s outside the support of ch(L) the complex is exact (H_0 = 0) iff C (x)_Lambda Q is acyclic.  At the states of
the support, H_0 = e_s L = Q and the minimal resolution of Q over Lambda is the Koszul complex, so a resolution has
dim H_*(C (x) Q) = 2^{rank Lambda} = 2^{number of black strands}, with H_0(C (x) Q) = Q; reported (a necessary condition).

Computation: e_s A e_t (x)_Lambda Q has the basis {Artin dot monomial at the left state x klrw basis braid}; for colours occurring
at most twice: x_{c,2} = -x_{c,1}, x_{c,1}^2 = 0, single strands x = 0.  Components act by right multiplication (klrw, parameters
1, 23_laur); ranks over GF(p) (rank_GF(p) <= rank_Q, so acyclicity mod p implies acyclicity over Q for p-integral data).

    sage -python 23_exactK.py CASE FILE [--states all|support|random:N] [--neg] [--p P]
"""
import os
import sys
import json
import time
import random
import importlib
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("23_laur")
CH = importlib.import_module("23_chars")
W26 = importlib.import_module("26_whole")
TM26 = importlib.import_module("26_terms")
from sage.all import GF, QQ, matrix  # noqa: E402

log = L.log
WORD = {"A3_w2": (["A", 3], "W2 2 1 3 2 W2"), "D4_w1": (["D", 4], "1 1 W1 2 3 4 2 W1"),
        "A4_w2": (["A", 4], "1 2 W2 2 3 W3 4 3")}


def main():
    a = sys.argv[1:]
    case, FILE = a[0], a[1]
    mode = a[a.index("--states") + 1] if "--states" in a else "all"
    p = int(a[a.index("--p") + 1]) if "--p" in a else 8388593       # < 2^23: LinBox (large primes fall back to generic matrices)
    F = GF(p)
    C26 = W26.Case(case)
    ct = [C26.t, C26.n]
    word = C26.fmt(TM26.cover_state(C26))
    L.init(ct, word)
    # dot variables: name x_c_i ; colours with two strands
    dn = L.DN
    col = {}
    for i, nm in enumerate(dn):
        _, c, k = nm.split("_")
        col[i] = (int(c), int(k))
    ncol = Counter(c for (c, k) in col.values())
    assert max(ncol.values()) <= 2

    def reduce_dots(de):
        """coinvariant normal form of the monomial x^de: (sign, reduced exponent tuple) or None (= 0)"""
        out = [0] * len(dn)
        sign = 1
        for c in ncol:
            idx = sorted((k, i) for i, (cc, k) in col.items() if cc == c)
            if ncol[c] == 1:
                if de[idx[0][1]]:
                    return None
                continue
            i1, i2 = idx[0][1], idx[1][1]
            e = de[i1] + de[i2]
            if e >= 2:
                return None
            if de[i2]:
                sign = -sign
            out[i1] = e
        return sign, tuple(out)
    d = importlib.import_module("26_jsonio").load(FILE)   # [after R26b] FILE or FILE.gz (repository keeps > 2 MB gzipped)
    S = {s["id"]: s for s in d["summands"]}
    ids = sorted(S)
    st = {x: L.state(S[x]["state"]) for x in ids}
    h = {x: S[x]["h"] for x in ids}
    g = {x: L.parse(S[x]["idempotent"]) for x in ids}
    dd = defaultdict(dict)
    for c in d["differential"]:
        dd[c["src"]][c["tgt"]] = L.parse(c["element"])
    if "--neg" in a:
        a0 = sorted(dd)[3]
        b0 = sorted(dd[a0])[0]
        dd[a0][b0] = L.add(dd[a0][b0], dd[a0][b0])
        log("NEGATIVE CONTROL: component %d -> %d doubled" % (a0, b0))
    H = max(h.values())
    byh = defaultdict(list)
    for x in ids:
        byh[h[x]].append(x)
    supp = set(C26.fmt(tuple([C26.reds[0]] + list(w) + [C26.reds[1]])) for w in heap_words(C26))
    allst = CH.block_states(tuple(CH.FP.tok(x) for x in word.split()))
    allst = sorted(set(" ".join(("W%d" % c) if k == "r" else str(c) for k, c in s) for s in allst))
    if mode == "all":
        states = allst
    elif mode == "support":
        states = sorted(supp)
    else:
        rnd = random.Random(1)
        states = sorted(supp) + rnd.sample([s for s in allst if s not in supp], int(mode.split(":")[1]))
    nblack = len(dn)
    artin = []
    for c in sorted(ncol):
        pass
    log("%s: %d summands (by h %s); %d states (support of L: %d); rank Lambda = %d" % (
        case, len(ids), {k: len(v) for k, v in sorted(byh.items())}, len(states), len(supp), nblack))
    ZP = tuple([0] * len(L.PN))
    # Artin monomials (exponent tuples) for the coinvariant basis
    mons = [()]
    for i in range(len(dn)):
        pass
    two = [c for c in ncol if ncol[c] == 2]
    firsts = {c: min(((k, i) for i, (cc, k) in col.items() if cc == c))[1] for c in two}
    artin = []
    for bits in range(2 ** len(two)):
        de = [0] * len(dn)
        for j, c in enumerate(two):
            if (bits >> j) & 1:
                de[firsts[c]] = 1
        artin.append(tuple(de))
    t0 = time.time()
    res = Counter()
    bad = []
    tot_support = []
    for si, sname in enumerate(states):
        s = L.state(sname)
        # basis of V~_h: (summand a, braid w, artin dots) ; element = x^beta psi_w (dots at the left state s)
        basis, bidx = {}, {}
        for hh in range(H + 1):
            lst = []
            for x in byh[hh]:
                for w in L.K.KLRWBraid.braids_by_states(s, st[x]):
                    for de in artin:
                        lst.append((x, w, de))
            basis[hh] = lst
            bidx[hh] = {k: i for i, k in enumerate(lst)}

        def vec_of(z, hh, x):
            """z: Laurent object in e_s A e_{s_x}; coordinates in V~_hh (summand x block), reduced mod Lambda_+"""
            out = defaultdict(lambda: F(0))
            for (br, de), c in L.at_one(z).items():
                r = reduce_dots(de)
                if r is None:
                    continue
                sg, de2 = r
                out[bidx[hh][(x, br, de2)]] += F(sg) * F(c)
            return out
        dimV = {}
        ranks = {}
        mats = {}
        for hh in range(H + 1):
            # dim V_h = rank of right multiplication by g_x on each block
            dv = 0
            for x in byh[hh]:
                rows = []
                for (xx, w, de) in [k for k in basis[hh] if k[0] == x]:
                    el = {(w, de): {ZP: QQ(1)}}
                    rows.append(vec_of(L.mul(el, g[x]), hh, x))
                if rows:
                    keys = sorted(set(k for r in rows for k in r))
                    if keys:
                        Mx = matrix(F, len(rows), len(keys), {(i, keys.index(k)): v for i, r in enumerate(rows)
                                                              for k, v in r.items() if v})
                        dv += Mx.rank()
            dimV[hh] = dv
            if hh >= 1:
                rows = []
                for (x, w, de) in basis[hh]:
                    el = {(w, de): {ZP: QQ(1)}}
                    acc = defaultdict(lambda: F(0))
                    for y, comp in dd[x].items():
                        for k, v in vec_of(L.mul(el, comp), hh - 1, y).items():
                            acc[k] += v
                    rows.append(acc)
                Mx = matrix(F, len(rows), len(basis[hh - 1]), {(i, k): v for i, r in enumerate(rows) for k, v in r.items()
                                                                if v}, sparse=True)
                mats[hh] = Mx
                ranks[hh] = Mx.rank()
        Hd = [dimV[hh] - ranks.get(hh, 0) - ranks.get(hh + 1, 0) for hh in range(H + 1)]
        d2 = sum(1 for hh in range(2, H + 1) if (mats[hh] * mats[hh - 1]) != 0)
        if d2:
            res["d^2 != 0"] += 1
        ctrl = dimV[H - 1] - ranks.get(H - 1, 0)          # H_{H-1} without Phi_H
        if ctrl:
            res["control (H_{H-1} without Phi_H) non-zero"] += 1
        if sname in supp:
            tot_support.append((sname, Hd))
            res["support"] += 1
        elif any(Hd):
            bad.append((sname, Hd))
            res["NOT acyclic"] += 1
        else:
            res["acyclic"] += 1
        L._PC.clear()
        if (si + 1) % 20 == 0 or si + 1 == len(states):
            log("  %d / %d states: %s [%.0fs]" % (si + 1, len(states), dict(res), time.time() - t0))
    log("RESULT %s: states outside supp(L): C (x)_Lambda Q acyclic at %d, NOT at %d %s" % (
        case, res["acyclic"], res["NOT acyclic"], bad[:3]))
    for (sname, Hd) in tot_support:
        log("   support state %s: dims of H_h(C (x)_Lambda Q) = %s, total %d (2^rank Lambda = %d), H_0 = %d" % (
            sname, Hd, sum(Hd), 2 ** nblack, Hd[0]))


def heap_words(case):
    """all linear extensions of the minuscule heap: from omega_k subtract alpha_i whenever <current, alpha_i^vee> = 1"""
    Cm = case.C
    n = len(Cm)
    out = []

    def rec(cur, w):
        cand = [i for i in range(n) if cur[i] == 1]
        if not cand:
            out.append(tuple(w))
            return
        for i in cand:
            rec([cur[j] - Cm[i][j] for j in range(n)], w + [i + 1])
    rec([1 if i == case.k - 1 else 0 for i in range(n)], [])
    return out


if __name__ == "__main__":
    main()
