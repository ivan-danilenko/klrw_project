"""
12 -- term-by-term comparison of a generated gluing component with the stored N-representative of 10
(same chains, tree-formula envelopes; the stored map is twisted by (-1)^{|U|}, the convention change
found by 12_data.py).

    python3 12_compare.py A3_w2_tree [--gen unique|full]

For records on klrw-built envelopes (A4_w2, D4_w1, D4_w3 non-tree) only supports and |coefficients|
are compared, and the sign pattern is tested for a vertex-sign coboundary.
"""
import os
import sys
import importlib
from collections import defaultdict, Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
L = importlib.import_module("12_lib")
DA = importlib.import_module("12_data")
log = L.log


def coords(G, sources):
    """(U, U2, braid word, exponent tuple) -> coefficient"""
    out = {}
    for U in sources:
        for U2, x in G(U).items():
            for b, cf in x:
                for e, c in cf.iterator_exp_coeff():
                    out[(U, U2, tuple(b.word()), tuple(e))] = c
    return out


def compare(step, Gmine, Gdata, tree=True):
    srcs = list(step.S.vertices())
    A = coords(Gmine, srcs)
    B = coords(Gdata, srcs)
    # overall monomial factor: compare on (U, U2, word) and shift exponents of the data by the
    # difference found on the first common diagram
    shift = None
    da = {(k[0], k[1], k[2]): k[3] for k in A}
    for k in B:
        if (k[0], k[1], k[2]) in da:
            shift = tuple(a - b for a, b in zip(da[(k[0], k[1], k[2])], k[3]))
            break
    if shift and any(shift):
        B = {(k[0], k[1], k[2], tuple(a + s for a, s in zip(k[3], shift))): c for k, c in B.items()}
    common = set(A) & set(B)
    onlyA = set(A) - set(B)
    onlyB = set(B) - set(A)
    ratios = Counter(A[k] / B[k] for k in common)
    absr = Counter(abs(A[k] / B[k]) for k in common)
    res = dict(mine=len(A), data=len(B), common=len(common), only_mine=len(onlyA), only_data=len(onlyB),
               ratios=dict(ratios) if len(ratios) <= 4 else dict(absr))
    if shift and any(shift):
        names = step.ctx.D.variable_names()
        res["data/mine monomial"] = " ".join("%s^%d" % (names[i], -s) for i, s in enumerate(shift) if s)
    if not tree and common:
        res["coboundary"] = coboundary(step, A, B, common)
    return res, onlyA, onlyB


def coboundary(step, A, B, common):
    """is A[k]/B[k] = alpha * eps_S(U) eps_T(U2) for vertex signs?  (propagation)"""
    edges = defaultdict(list)
    for k in common:
        U, U2 = k[0], k[1]
        s = 1 if A[k] / B[k] > 0 else -1
        edges[("S", U)].append((("T", U2), s))
        edges[("T", U2)].append((("S", U), s))
    sign = {}
    ok = True
    for start in list(edges):
        if start in sign:
            continue
        sign[start] = 1
        todo = [start]
        while todo:
            a = todo.pop()
            for b, s in edges[a]:
                want = sign[a] * s
                if b not in sign:
                    sign[b] = want
                    todo.append(b)
                elif sign[b] != want:
                    ok = False
    return ok


def term_names(step, keys, G):
    """group a set of coordinates by move description"""
    cnt = Counter()
    for (U, U2, w, e) in keys:
        x = G(U)[U2]
        for b, cf in x:
            if tuple(b.word()) == w:
                lab = list(step.S.labels(U))
                for letter in b.word():
                    lab[letter - 1], lab[letter] = lab[letter], lab[letter - 1]
                sig = {a: c for a, c in zip(lab, step.T.labels(U2)) if a not in ("WL", "WR")}
                cnt[L.describe(step.S, U, step.T, U2, sig)] += 1
    return cnt


if __name__ == "__main__":
    case = sys.argv[1]
    gen = sys.argv[sys.argv.index("--gen") + 1] if "--gen" in sys.argv else "unique"
    tree = case.endswith("_tree")
    U12 = importlib.import_module("12_unique")
    if gen == "full":
        FG = importlib.import_module("12_full")
    if gen == "sigma":
        SG = importlib.import_module("12_sigma")
    for ci, ctx, k, j, p, step, M, n in DA.load_case(case):
        P = ci.P
        unique = sum(1 for q in P.elems if P.colour[q] == P.colour[p]) == 1
        if gen == "unique" and not unique:
            continue
        if gen == "unique":
            Gm = U12.generator(step, U12.predicted(step))
        elif gen == "full":
            Gm = FG.generator(step)
        else:
            flags = sys.argv[sys.argv.index("--flags") + 1].split(",") if "--flags" in sys.argv else None
            Gm = SG.SigmaGen(step, flags=flags).G
        Gd = lambda U, _M=M: {w: (-1) ** len(U) * x for w, x in _M.get(U, {}).items()} if tree else _M.get(U, {})
        res, oA, oB = compare(step, Gm, Gd, tree)
        if "--check" in sys.argv:
            nchk, fl = L.check_all(step, Gm)
            res["D2=0 at"] = "%d/%d" % (nchk - len(fl), nchk)
        log("%s S_%d -> S_%d p=%s: %s" % (case, k, j, p, res))
        if oA:
            log("   only in generator:", dict(term_names(step, oA, Gm)))
        if oB:
            log("   only in data:", dict(term_names(step, oB, Gd)))
