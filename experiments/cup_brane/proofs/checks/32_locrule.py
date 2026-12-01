"""
32 -- the LOCALIZATION RULE for the 2-cycles at whole types, tested against the stored products.

For whole types T, U joined by an arrow, the move is the unique double coset D of colour-preserving bijections s_T -> s_U with
delta(D) = 1 (26 Lemma 26.2: [q^1]C'_TU = #{D : delta(D) = 1} since H_D = 1 + O(q^2); none with delta <= 0), with run-minimal
representative d (order-preserving inside every run of s_T and of s_U).  K = the pieces {strands of T-run R going to U-run R'}.
  E_TU     = prod over the pairs p < q (positions in s_T) of different colours inverted by d:  Q_{s_p s_q}(y_p, y_q)
             (adjacent black: t_ab y_p + t_ba y_q; black k / red W_k: u_k y_black; otherwise 1)
  e^T_K    = prod over pairs p < q in one T-run, different pieces:  (y_p - y_q)
  e^U_K    = prod over pairs p, q with d(p) < d(q) in one U-run, different pieces:  (y_p - y_q)
  pi^T_*(h) = sum over w in S_T / S_K of  w( h / e^T_K )      (Gysin pushforward from K-symmetric to T-symmetric functions)
PREDICTION:  identity component of the 2-cycle alpha_TU alpha_UT acting on run-symmetric polynomials of s_T
             = kappa * prod_c r_c^{n_c} * pi^T_*( E_TU / e^U_K ),
with kappa a rational constant (expected +-1 at parameters 1) and n_c = number of pairs of colour c in e^T_K and e^U_K.
The script reports kappa per arrow, whether the ratio is a constant, and (rank test) whether the identity components of the
2-cycles at T have the same rank as the 2-cycles themselves (then D(T) = the kernel of U |-> identity component).

    sage -python 32_locrule.py CASE [--params] [--sample N]
"""
import os
import sys
import json
import time
import itertools
import importlib
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sage.all import QQ, matrix  # noqa: E402

R31 = importlib.import_module("31_rel")
W = importlib.import_module("26_whole")
LOC = importlib.import_module("32_loc")
CY = importlib.import_module("32_cycles")
T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


def runs_of(s):
    rid, runs = CY.run_index(s)
    return rid, runs


def moves(C, sT, sU):
    """all double cosets of bijections sT -> sU with their delta and run-minimal representative d (list target pos)"""
    ridT, runsT = runs_of(sT)
    ridU, runsU = runs_of(sU)
    colsT = defaultdict(list)
    colsU = defaultdict(list)
    for k, (c, p0, ln) in enumerate(runsT):
        colsT[c].append(k)
    for k, (c, p0, ln) in enumerate(runsU):
        colsU[c].append(k)
    cols = sorted(colsT)
    assert sorted(colsU) == cols

    def mats(rows, cols_):
        out = []
        r, cc = len(rows), len(cols_)

        def rec(i, colrem, acc):
            if i == r:
                if all(x == 0 for x in colrem):
                    out.append(tuple(acc))
                return

            def rowrec(j, rem, row):
                if j == cc:
                    if rem == 0:
                        rec(i + 1, [a - b for a, b in zip(colrem, row)], acc + [tuple(row)])
                    return
                for x in range(min(rem, colrem[j]) + 1):
                    rowrec(j + 1, rem - x, row + [x])
            rowrec(0, rows[i], [])
        rec(0, list(cols_), [])
        return out
    choices = [mats([runsT[k][2] for k in colsT[c]], [runsU[k][2] for k in colsU[c]]) for c in cols]
    redsT = [p for p, x in enumerate(sT) if x < 0]
    redsU = [p for p, x in enumerate(sU) if x < 0]
    NT = sum(ln * (ln - 1) // 2 for (_, _, ln) in runsT)
    NU = sum(ln * (ln - 1) // 2 for (_, _, ln) in runsU)
    out = []
    for combo in itertools.product(*choices):
        d = [None] * len(sT)
        for a, b in zip(redsT, redsU):
            d[a] = b
        Nd = 0
        piece = {}
        for c, m in zip(cols, combo):
            rT, rU = colsT[c], colsU[c]
            for i in range(len(rT)):
                src = list(range(runsT[rT[i]][1], runsT[rT[i]][1] + runsT[rT[i]][2]))
                k = 0
                for j in range(len(rU)):
                    off = sum(m[i2][j] for i2 in range(i))
                    for t in range(m[i][j]):
                        d[src[k]] = runsU[rU[j]][1] + off + t
                        piece[src[k]] = (rT[i], rU[j])
                        k += 1
                    Nd += m[i][j] * (m[i][j] - 1) // 2
        dg = W.deg_of(C, sT, d)
        out.append((dg - NT - NU + 2 * Nd, d, piece, combo))
    return out


def prediction(Lc, C, sT, sU):
    mv = moves(C, sT, sU)
    low = sorted(x[0] for x in mv)
    one = [x for x in mv if x[0] == 1]
    info = dict(min_delta=low[0], n_delta1=len(one))
    if low[0] < 1 or len(one) != 1:
        return None, info
    _, d, piece, combo = one[0]
    L = len(sT)
    y = Lc.y
    E = Lc.F(1)
    ncc = 0
    for p in range(L):
        for q in range(p + 1, L):
            if d[p] > d[q]:
                a, b = sT[p], sT[q]
                if a > 0 and b > 0 and a == b:
                    ncc += 1
                    continue
                # Q_{ab}(y_p, y_q) with the black variable(s)
                if a > 0 and b > 0:
                    E *= Lc.Q(a, b, y[p], y[q])
                elif a > 0 and b < 0:
                    E *= Lc.Q(a, b, y[p], None) if a == -b else 1
                elif a < 0 and b > 0:
                    E *= Lc.Q(a, b, None, y[q]) if b == -a else 1
    info["same_colour_inversions"] = ncc
    rid, runsT = runs_of(sT)
    eT = Lc.F(1)
    eU = Lc.F(1)
    rpow = Lc.F(1)
    for p in range(L):
        for q in range(p + 1, L):
            if sT[p] > 0 and sT[p] == sT[q]:
                if rid[p] == rid[q] and piece[p] != piece[q]:
                    eT *= (y[p] - y[q])
                    rpow *= Lc.par("r", sT[p])
                if piece[p][1] == piece[q][1] and piece[p] != piece[q]:
                    eU *= (y[p] - y[q]) if d[p] < d[q] else (y[q] - y[p])
                    rpow *= Lc.par("r", sT[p])
    # Gysin pushforward over S_T / S_K: sum over the distinct arrangements of the pieces inside each T-run
    h = E / eU / eT
    terms = [h]
    for k, (c, p0, ln) in enumerate(runsT):
        pos = list(range(p0, p0 + ln))
        labels = [piece[p] for p in pos]
        if len(set(labels)) == 1:
            continue
        new = []
        arrs = set(itertools.permutations(labels))
        for arr in arrs:
            # substitution sending the strand of piece label at position pos[i] ... : assign positions to labels
            # w maps the K-structure "labels" to "arr": variable y_{pos[i]} -> y_{pos[j]} where j runs over arr's slots of
            # the same label in order
            slots = defaultdict(list)
            for j, lb in enumerate(arr):
                slots[lb].append(pos[j])
            it = {lb: iter(v) for lb, v in slots.items()}
            sub = list(range(L))
            for i, p in enumerate(pos):
                sub[p] = next(it[labels[i]])
            sub = tuple(sub)
            for t in terms:
                new.append(Lc.sub_apply(t, sub))
        terms = new
    pred = sum(terms, Lc.F(0)) * rpow
    info["E_deg"] = E.numerator().degree()
    return pred, info


def main():
    case = sys.argv[1]
    keep = "--params" in sys.argv
    C = W.Case(case)
    terms = json.load(open(os.path.join(HERE, "26_data", "terms_%s.json" % case)))
    nW = sum(1 for t in terms["types"] if t["member"])
    P0, prods = R31.load_parts(case)
    st = P0["states"]
    PN = P0["PN"]
    L23 = importlib.import_module("23_laur")
    L23.init([C.t, C.n], st[terms["cover_type"]].replace("V", ""))
    DN = list(L23.DN)
    S = lambda X: C.parse(st[X].replace("V", ""))
    Lc = LOC.Loc(C, len(S(0)), PN, keep_params=keep)
    arrows = sorted(tuple(x) for x in P0["arrows"])
    nbrs = defaultdict(list)
    for (a, b) in arrows:
        nbrs[a].append(b)
    stat = Counter()
    kap = Counter()
    kap_alt = Counter()
    rk = Counter()
    out = []
    import gzip
    iso = json.load(gzip.open(os.path.join(HERE, "26_data", "iso_%s.json.gz" % case), "rt"))
    cls_of = {}
    for i, cl in enumerate(iso["classes"]):
        for m in cl:
            cls_of[W.lexnf(C, C.parse(m))] = i
    Tlist = list(range(nW))
    if "--sample" in sys.argv:
        import random as _r
        _r.seed(32)
        Tlist = sorted(_r.sample(Tlist, min(int(sys.argv[sys.argv.index("--sample") + 1]), nW)))
        stat["sampled whole types: %d of %d" % (len(Tlist), nW)] += 1
    for T in Tlist:
        sT = S(T)
        ids = []
        fulls = []
        allwhole = all(U < nW for U in nbrs[T])
        for U in nbrs[T]:
            if U >= nW:
                stat["neighbour is a complement (skipped)"] += 1
                continue
            # the stored 2-cycle (= composite of the two stored arrows: 32_check_loc.py)
            op = Lc.elem_from_prod(sT, prods[(T, U, T)], DN, PN)
            sym = Lc.on_symmetric(op, sT)
            idc = sym.get(Lc.ident, Lc.F(0))
            ids.append(idc)
            fulls.append(sym)
            pred, info = prediction(Lc, C, sT, S(U))
            if pred is None:
                stat["move not unique / delta < 1: %s" % (info,)] += 1
                continue
            stat["same-colour inversions in d: %d" % info["same_colour_inversions"]] += 1
            if info["same_colour_inversions"]:
                # P32.3: other whole states of the class of U
                found = None
                for m in iso["classes"][cls_of[W.lexnf(C, S(U))]]:
                    p2, i2 = prediction(Lc, C, sT, C.parse(m))
                    if p2 is None or i2["same_colour_inversions"]:
                        continue
                    if not p2 or not idc:
                        found = "zero (data %s, prediction %s)" % (bool(idc), bool(p2))
                        break
                    r2 = idc / p2
                    found = str(r2) if (r2.numerator().is_constant() and r2.denominator().is_constant()) else "non-constant"
                    break
                kap_alt[(found or "no inversion-free state in the class of U") + " | ncc=%d" % info["same_colour_inversions"]] += 1
            if not idc and not pred:
                stat["both zero"] += 1
                kap["0/0"] += 1
                continue
            if not idc or not pred:
                stat["one of data / prediction zero"] += 1
                out.append(dict(T=T, U=U, data=str(idc), pred=str(pred)))
                continue
            ratio = idc / pred
            if ratio.numerator().is_constant() and ratio.denominator().is_constant():
                kap[str(ratio)] += 1
                stat["ratio constant"] += 1
            else:
                kap["non-constant"] += 1
                stat["ratio NOT constant"] += 1
                out.append(dict(T=T, U=U, data=str(idc.factor()), pred=str(pred.factor())))
        # rank of identity components vs rank of the full operators (parameters 1 recommended)
        if not keep and ids:
            pts = []
            import random
            random.seed(T)
            for _ in range(3 * len(ids) + 6):
                pts.append([QQ(random.randint(-10 ** 6, 10 ** 6)) for _ in range(Lc.L)])
            def evalv(c):
                return [c.numerator()(pt) / c.denominator()(pt) if c.denominator()(pt) else None for pt in pts]
            Mi = [evalv(c) for c in ids]
            if any(None in v for v in Mi):
                stat["rank test: pole hit"] += 1
            else:
                keysF = sorted(set(k for f in fulls for k in f))
                Mf = []
                for f in fulls:
                    row = []
                    for k in keysF:
                        row += evalv(f.get(k, Lc.F(0)))
                    Mf.append(row)
                ri = matrix(QQ, Mi).rank()
                rf = matrix(QQ, Mf).rank() if None not in sum(Mf, []) else -1
                rk["rank(identity components) %s rank(2-cycles)%s" % ("=" if ri == rf else "!=", "" if allwhole else " [T has complement neighbours]")] += 1
    log("%s (%s): %s" % (case, "parameters kept" if keep else "parameters 1", sorted(stat.items())))
    log("kappa (data / prediction): %s" % sorted(kap.items()))
    log("P32.3, inversion arrows with another state of U: kappa %s" % sorted(kap_alt.items()))
    log("rank test: %s" % sorted(rk.items()))
    for x in out[:12]:
        log("  mismatch", x)
    os.makedirs(os.path.join(HERE, "32_data"), exist_ok=True)
    json.dump(dict(case=case, params=keep, stat=dict(stat), kappa=dict(kap), kappa_alt=dict(kap_alt), rank=dict(rk), mismatches=out),
              open(os.path.join(HERE, "32_data", "locrule_%s%s%s.json" % (case, "_params" if keep else "", "_sample" if "--sample" in sys.argv else "")), "w"))


if __name__ == "__main__":
    main()
