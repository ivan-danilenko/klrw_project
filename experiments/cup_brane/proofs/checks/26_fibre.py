"""
26 (round 2) -- exactness of an explicit complex P_. (26_data/kosz26*_CASE.json[.gz]) at sampled states, by the FIBRE
criterion of R24b Lemma R1 (proved there): at a state s, e_s P_. is a bounded complex of finitely generated free graded
modules over S_s = Q[dots at the left end, state s] (basis theorem, klrw normal form: dots at the left), and
  (a) F_s := e_s P_. (x)_{S_s} Q acyclic  <=>  e_s P_. exact;
  (b)+(c) if H(e_s P_.) is finite-dimensional and H(F_s) has dimensions binom(n, k) (n = rank S_s = number of black strands),
          nothing above n, then e_s P_. is exact in degrees >= 1 with H_0 one-dimensional (only the total dimensions are
          tested here, not the internal degrees of (c)).
Computation (parameters 1, ranks over GF(p), p = 2^31 - 1, which bounds the rational rank from below):
  V_x := span of the dot-free basis braids s -> state(x) (dimension = number of colour-preserving bijections); the
  differential component x -> y is right multiplication by c_xy = c * alpha_{T(x)T(y)} (alpha = g_T psi g_U), so
  D(b) = b . c_xy reduced mod left dots (drop every term carrying a dot).  As c_xy = g_x c_xy, (V, D) = (F_s, d) (+) (ker pi, 0)
  with pi = right multiplication by g_x, whose rank is the S_s-rank of e_s A g_x = (number of bijections) * sum_t M[t, T] / F_t(1)
  (combinatorial: A e_t = A g_t (x) F_t, complements g_U = g_s - sum eps_T).  Hence
      dim H_h(F_s) = sum_{x in P_h} rank pi_x - rank D_h - rank D_{h+1}.
  One product b . alpha per (braid b, arrow (T, U)), reused for all components with that arrow.
Negative control: one component with a non-zero contribution at the state doubled -> D^2 != 0 or H changes.

    sage -python 26_fibre.py CASE FILE --states cup|random:N|cup+random:N [--seed S] [--neg]
"""
import os
import sys
import json
import gzip
import time
import random
import importlib
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
W = importlib.import_module("26_whole")
TM = importlib.import_module("26_terms")
KZ = importlib.import_module("26_koszul")
EK = importlib.import_module("26_exactK")
L = KZ.L
from sage.all import GF, QQ, matrix, binomial  # noqa: E402

log = L.log
P_ = 2147483647


def clear_caches():
    """23_laur's product cache and klrw's unbounded cached methods (as in 26_koszul3/4): klrw grows ~35 KB per product"""
    L._PC.clear()
    bs = L.K.KLRWBraid
    for nm in ("find_state_on_other_side", "braids_with_left_state_by_right_state"):
        try:
            getattr(bs, nm).clear_cache()
        except Exception:
            pass
    try:
        L.K.clear_cache(verbose=False)
    except Exception:
        pass


def main():
    a = sys.argv[1:]
    case, FILE = a[0], a[1]
    mode = a[a.index("--states") + 1] if "--states" in a else "cup"
    seed = int(a[a.index("--seed") + 1]) if "--seed" in a else 1
    F = GF(P_)
    C = W.Case(case)
    # [after R26b] X.json and X.json.gz are interchangeable (the repository keeps files above 2 MB gzipped only)
    d = importlib.import_module("26_jsonio").load(FILE)
    L.init([C.t, C.n], C.fmt(TM.cover_state(C)))
    KZ.L = L
    KZ.W = W
    ZP = tuple([0] * len(L.PN))
    summ = {x["id"]: x for x in d["summands"]}
    ids = sorted(summ)
    H = max(x["h"] for x in summ.values())
    st_tok = {x: C.parse(summ[x]["state"].replace("V", "")) for x in ids}
    typ = {x: summ[x]["type"] for x in ids}
    # types: state of each type, and the combination (for the ranks of pi); from the terms file
    terms = json.load(open(os.path.join(HERE, "26_data", "terms_%s.json" % case)))
    combos = {T: {C.parse(s): int(c) for s, c in t["combination"]} for T, t in enumerate(terms["types"])}
    tstate = {}
    for x in ids:
        tstate.setdefault(typ[x], st_tok[x])
    # arrows: one element per (T0, T1), coefficient of each component relative to it (parameters 1)
    comp = defaultdict(dict)                      # src -> {tgt: (arrow key, coefficient)}
    arrow_el = {}
    for c_ in d["differential"]:
        x, y = c_["src"], c_["tgt"]
        key = (typ[x], typ[y])
        el = L.at_one(L.parse(c_["element"]))
        if key not in arrow_el:
            arrow_el[key] = el
            ref = next(iter(el))
        ref = next(iter(arrow_el[key]))
        coef = el.get(ref, 0) / arrow_el[key][ref]
        if any(el.get(k, 0) != coef * v for k, v in arrow_el[key].items()) or set(el) - set(arrow_el[key]):
            raise AssertionError("component %d -> %d is not a multiple of its arrow" % (x, y))
        comp[x][y] = (key, coef)
    negc = None
    if "--neg" in a:
        # negative control in the same run (products reused): one component doubled, evaluated at every tested state
        x0 = sorted(comp)[len(comp) // 2]
        y0 = sorted(comp[x0])[0]
        negc = (x0, y0)
        log("NEGATIVE CONTROL (evaluated next to the real complex): component %d -> %d doubled" % (x0, y0))
    byh = defaultdict(list)
    for x in ids:
        byh[summ[x]["h"]].append(x)
    nb = C.nblack
    # states
    cup = sorted(set(tuple([C.reds[0]] + list(w) + [C.reds[1]]) for w in EK.heap_words(C)))
    rnd = random.Random(seed)
    blacks = [c for c, m in sorted(C.ncol.items()) for _ in range(m)]

    def rstate():
        w = blacks[:]
        rnd.shuffle(w)
        p1 = rnd.randint(0, nb)
        p2 = rnd.randint(p1, nb)
        return tuple(w[:p1] + [C.reds[0]] + w[p1:p2] + [C.reds[1]] + w[p2:])
    states = []
    if mode.startswith("cup"):
        states += cup[:int(a[a.index("--ncup") + 1])] if "--ncup" in a else cup
    if "random" in mode:
        k = int(mode.split(":")[1])
        while len([s for s in states if s not in cup]) < k:
            s = rstate()
            if s not in cup and s not in states:
                states.append(s)
    log("%s: %s; %d summands (by h %s), %d components, %d arrows; %d states to test (%d cup states of %d); n = %d" % (
        case, os.path.basename(FILE), len(ids), [len(byh[h]) for h in range(H + 1)], sum(len(v) for v in comp.values()),
        len(arrow_el), len(states), sum(1 for s in states if s in cup), len(cup), nb))
    nbij = 1
    for c_, m in C.ncol.items():
        for i in range(2, m + 1):
            nbij *= i

    def fac1(t):
        out = 1
        for (_, k) in W.runs(t):
            for i in range(2, k + 1):
                out *= i
        return out
    rk_pi_type = {T: sum(c * nbij // fac1(t) for t, c in combos[T].items()) for T in combos}
    t0 = time.time()
    for si, s in enumerate(states):
        S = L.state(C.fmt(s))
        braids = {}                                      # type -> list of dot-free basis braids s -> state(type)
        for T, tsx in tstate.items():
            braids[T] = KZ.bij_braids(C, s, tsx, S, L.state(C.fmt(tsx)))
        prod = {}
        nprod = 0
        for key, el in arrow_el.items():
            rows = []
            for b in braids[key[0]]:
                z = L.mul({(b, tuple([0] * len(L.DN))): {ZP: QQ(1)}}, {k: {ZP: v} for k, v in el.items()})
                red = {}
                for (bb, de), P in z.items():
                    if any(de):
                        continue
                    c1 = sum(P.values())
                    if c1:
                        red[bb] = c1
                rows.append(red)
                nprod += 1
            prod[key] = rows
            if nprod % 500 < len(braids[key[0]]):
                clear_caches()
        clear_caches()
        def evaluate(compd):
            ranks, mats = {}, {}
            for h in range(1, H + 1):
                colidx = {}
                entries = defaultdict(lambda: F(0))
                nrows = 0
                for x in byh[h]:
                    T0 = typ[x]
                    for i in range(len(braids[T0])):
                        for y, (key, coef) in compd[x].items():
                            for bb, c1 in prod[key][i].items():
                                j = colidx.setdefault((y, bb), len(colidx))
                                entries[(nrows, j)] += F(coef) * F(c1)
                        nrows += 1
                Mx = matrix(F, nrows, len(colidx), {k: v for k, v in entries.items() if v}, sparse=True)
                mats[h] = (Mx, colidx)
                ranks[h] = Mx.rank()
            d2bad = 0
            for h in range(2, H + 1):
                Mh, colh = mats[h]
                Mh1, _ = mats[h - 1]
                rowpos = {}
                r = 0
                for y in byh[h - 1]:
                    for i, bb in enumerate(braids[typ[y]]):
                        rowpos[(y, bb)] = r + i
                    r += len(braids[typ[y]])
                Pm = matrix(F, len(colh), Mh1.nrows(), {(j, rowpos[k]): 1 for k, j in colh.items()}, sparse=True)
                if (Mh * Pm * Mh1) != 0:
                    d2bad += 1
            return ranks, d2bad
        ranks, d2bad = evaluate(comp)
        if negc is not None:
            compn = {x: dict(v) for x, v in comp.items()}
            k_, c_ = compn[negc[0]][negc[1]]
            compn[negc[0]][negc[1]] = (k_, 2 * c_)
            ranksN, d2badN = evaluate(compn)
        dimF = [sum(rk_pi_type[typ[x]] for x in byh[h]) for h in range(H + 1)]
        Hd = [dimF[h] - ranks.get(h, 0) - ranks.get(h + 1, 0) for h in range(H + 1)]
        kind = "cup" if s in cup else "other"
        expect = [int(binomial(nb, k)) if k <= nb else 0 for k in range(H + 1)] if kind == "cup" else [0] * (H + 1)
        ok = (Hd == expect) and d2bad == 0
        log("state %d/%d %s [%s]: %d products; dim F_h %s; H(F_s) %s; D^2 = 0: %s; %s [%.0fs]" % (
            si + 1, len(states), C.fmt(s), kind, nprod, dimF, Hd, d2bad == 0,
            ("EXACT (acyclic fibre)" if kind == "other" else "H(F) = binom(n,k): resolution pattern") if ok else
            "NOT AS EXPECTED", time.time() - t0))
        if negc is not None:
            HdN = [dimF[h] - ranksN.get(h, 0) - ranksN.get(h + 1, 0) for h in range(H + 1)]
            log("   negative control at this state: H(F_s) %s; D^2 = 0: %s; %s" % (
                HdN, d2badN == 0, "detected" if (HdN != expect or d2badN) else "NOT DETECTED"))


if __name__ == "__main__":
    main()
