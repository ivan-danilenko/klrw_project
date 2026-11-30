#!/usr/bin/env python3
"""
R26b -- full independent recomputation of the degree-2 data of a stored brane-free Koszul complex (26 §9, D_5 omega_5),
with the referee's own product loop (klrw read-only via alg.py; R26b_d2.Lau) and own combinatorics (R26b_comb).
Nothing imported from 26_* / 23_*.

Phase 1 (--products): the arrow elements alpha_{TU} are the stored components normalised to one representative per type
  pair (R26b_static S4: every component is rational x Laurent monomial x this element).  ALL products alpha_{TU} alpha_{UW}
  of 2-paths are computed exactly over Q[params^{+-1}] and pickled in chunks (resumable) in the scratchpad.
Phase 2 (--analyse):
  A1 d^2 = 0 at EVERY source, exactly over Q[params^{+-1}] (no klrw product: the stored ratios times the products);
  A2 rank(B_1 (x) B_1 -> B_2)(T, W) = [q^2]C'_{TW} (own series) at every pair with a 2-path, ranks mod p at a random
     point (a lower bound for the generic rank; equality with the combinatorial dim B_2 then certifies it);
  A3 the Koszul recursion K_h(T) = ker(V (x) E_{h-1} -> B_2 (x) E_{h-2}) with the stored E_{h-1}, E_{h-2} as bases, mod p at a
     random point: dim = number of stored summands of type T at level h, for every (T, h) (with A1 and R26b_static S5
     this proves E_h = K_h by induction on h, cf. R26b_referee.md Lemma R26b.2).

    sage -python R26b_full.py FILE CT RANK --arrows                  ((F5) for all arrows, g^2 = g for all idempotents)
    sage -python R26b_full.py FILE CT RANK --products [--chunks M]
    sage -python R26b_full.py FILE CT RANK --analyse [--terms TERMS]
"""
import sys
import os
import json
import gzip
import time
import pickle
import random
from fractions import Fraction
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

SCR = "/private/tmp/claude-501/-Users-marco-Documents--research-klrw-project/74b900cf-f14a-404c-8ada-376dc11468cc/scratchpad/R26b_full"
T0 = time.time()
P = 2147483647


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


def key_of(t):
    return (t["right_state"], tuple(t["word"]), tuple(sorted((k, int(v)) for k, v in t["dots"].items())))


def mono_of(t):
    return tuple(sorted((k, int(v)) for k, v in t["laurent"].items() if int(v)))


def as_dict(el):
    out = {}
    for t in el:
        out[key_of(t)] = (Fraction(t["coeff"]), mono_of(t))
    return out


def mdiv(m1, m2):
    d = defaultdict(int)
    for k, v in m1:
        d[k] += v
    for k, v in m2:
        d[k] -= v
    return tuple(sorted((k, v) for k, v in d.items() if v))


def load(path):
    op = gzip.open if path.endswith(".gz") else open
    d = json.load(op(path, "rt"))
    S = {s["id"]: s for s in d["summands"]}
    ref, refjson, rat = {}, {}, {}
    for c in d["differential"]:
        T, U = S[c["src"]]["type"], S[c["tgt"]]["type"]
        el = as_dict(c["element"])
        if (T, U) not in ref:
            ref[(T, U)] = el
            refjson[(T, U)] = c["element"]
        r = None
        for k in ref[(T, U)]:
            c1, m1 = el[k]
            c0, m0 = ref[(T, U)][k]
            rr = (c1 / c0, mdiv(m1, m0))
            assert r is None or r == rr
            r = rr
        assert set(el) == set(ref[(T, U)])
        rat[(c["src"], c["tgt"])] = r
    return d, S, refjson, rat


def products(path, ct, nchunks):
    from R26b_d2 import Lau
    d, S, refjson, rat = load(path)
    E = Lau(ct, d["summands"][0]["state"])
    outs = defaultdict(list)
    for (T, U) in refjson:
        outs[T].append(U)
    paths = sorted((T, U, W) for (T, U) in refjson for W in outs[U])
    log("%d arrows, %d 2-paths, %d chunks" % (len(refjson), len(paths), nchunks))
    os.makedirs(SCR, exist_ok=True)
    elc = {}

    def el(x):
        if x not in elc:
            elc[x] = E.parse(refjson[x])
        return elc[x]
    for ch in range(nchunks):
        fn = os.path.join(SCR, "%s_chunk_%03d_of_%03d.pkl" % (os.path.basename(path).split(".")[0], ch, nchunks))
        if os.path.exists(fn):
            continue
        mine = [p for i, p in enumerate(paths) if i % nchunks == ch]
        res = {}
        intern = {}
        for (T, U, W) in mine:
            z = E.mul(el((T, U)), el((U, W)))
            lst = []
            for (b, de), Pp in z.items():
                sk = str(b.right_state())
                sk = intern.setdefault(sk, sk)
                for pe, c in Pp.items():
                    lst.append(((sk, tuple(b.word()), de), pe, str(c)))
            res[(T, U, W)] = lst
        pickle.dump(dict(PN=E.PN, res=res), open(fn + ".tmp", "wb"))
        os.replace(fn + ".tmp", fn)
        E.pc.clear()
        E.clear_klrw()
        if len(elc) > 30000:
            elc.clear()
        log("chunk %d/%d: %d products, %d klrw basis products so far" % (ch + 1, nchunks, len(res), E.nprod))
    log("RESULT products done")


def arrows_check(path, ct):
    """(F5) for ALL arrows: g_T alpha = alpha = alpha g_U exactly (Laurent), q-degree 1 + o_T - o_U (o = N of the type's
    state); g_T^2 = g_T for ALL stored idempotents."""
    from R26b_d2 import Lau, nruns
    d, S, refjson, rat = load(path)
    E = Lau(ct, d["summands"][0]["state"])
    gj, st = {}, {}
    for s_ in d["summands"]:
        gj.setdefault(s_["type"], s_["idempotent"])
        st.setdefault(s_["type"], s_["state"])
    g = {}
    badg = 0
    for T in sorted(gj):
        g[T] = E.parse(gj[T])
        if E.mul(g[T], g[T]) != g[T]:
            badg += 1
        if T % 200 == 0:
            E.pc.clear()
            E.clear_klrw()
    log("RESULT idempotents: %d stored g_T, g^2 != g for %d" % (len(g), badg))
    bad = Counter()
    for k, (T, U) in enumerate(sorted(refjson)):
        x = E.parse(refjson[(T, U)])
        if not x:
            bad["zero"] += 1
        if E.mul(g[T], x) != x:
            bad["g_T alpha != alpha"] += 1
        if E.mul(x, g[U]) != x:
            bad["alpha g_U != alpha"] += 1
        if E.qdeg(x) != {1 + nruns(st[T]) - nruns(st[U])}:
            bad["degree"] += 1
        if (k + 1) % 2000 == 0:
            E.pc.clear()
            E.clear_klrw()
            log("   %d / %d arrows, failures %s" % (k + 1, len(refjson), dict(bad)))
    log("RESULT arrows: %d arrow elements (one per type pair); failures %s" % (len(refjson), dict(bad)))


def rank_mod(rows, ncol):
    """rows: list of dict col -> value mod P; returns rank"""
    piv = {}
    rk = 0
    for r in rows:
        r = {k: v % P for k, v in r.items() if v % P}
        while r:
            c = min(r)
            if c in piv:
                pr = piv[c]
                f = r[c]
                for k, v in pr.items():
                    r[k] = (r.get(k, 0) - f * v) % P
                    if not r[k]:
                        del r[k]
            else:
                inv = pow(r[c], P - 2, P)
                piv[c] = {k: v * inv % P for k, v in r.items()}
                rk += 1
                break
    return rk


def analyse(path, ct, tpath):
    from R26b_comb import Comb, parse_state
    d, S, refjson, rat = load(path)
    PN = None
    prod = {}
    for fn in sorted(os.listdir(SCR)):
        if fn.startswith("%s_chunk_" % os.path.basename(path).split(".")[0]) and fn.endswith(".pkl"):
            z = pickle.load(open(os.path.join(SCR, fn), "rb"))
            PN = z["PN"]
            prod.update(z["res"])
    outs = defaultdict(list)
    for (T, U) in refjson:
        outs[T].append(U)
    npaths = sum(len(outs[U]) for (T, U) in refjson)
    log("loaded %d products of %d 2-paths" % (len(prod), npaths))
    assert len(prod) == npaths
    pidx = {nm: i for i, nm in enumerate(PN)}
    ZP = tuple([0] * len(PN))

    def mvec(mono):
        v = [0] * len(PN)
        for k, e in mono:
            v[pidx[k]] += e
        return tuple(v)
    ratv = {k: (c, mvec(m)) for k, (c, m) in rat.items()}
    # ------------------------------------------------------------ A1: d^2 at every source, exact over the Laurent ring
    comps = defaultdict(list)
    for (x, y), r in ratv.items():
        comps[x].append((y, r))
    nbad = nsrc = n2 = 0
    for x in S:
        if S[x]["h"] < 2:
            continue
        T = S[x]["type"]
        acc = defaultdict(lambda: defaultdict(Fraction))
        for (y, (c1, m1)) in comps[x]:
            U = S[y]["type"]
            for (z, (c2, m2)) in comps[y]:
                W = S[z]["type"]
                n2 += 1
                for (bk, pe, cc) in prod[(T, U, W)]:
                    acc[(z, bk)][tuple(a + b + e for a, b, e in zip(pe, m1, m2))] += c1 * c2 * Fraction(cc)
        nsrc += 1
        if any(v for D_ in acc.values() for v in D_.values()):
            nbad += 1
            if nbad <= 3:
                log("   d^2 != 0 at source %d (type %d, h %d)" % (x, T, S[x]["h"]))
    log("RESULT A1: d^2 over Q[params^{+-1}] at ALL %d sources with h >= 2 (%d component 2-paths): non-zero at %d" % (
        nsrc, n2, nbad))
    # negative control
    xs = [x for x in S if S[x]["h"] >= 2 and comps[x]]
    x = xs[len(xs) // 2]
    (y0, _) = comps[x][0]
    acc = defaultdict(lambda: defaultdict(Fraction))
    for (y, (c1, m1)) in comps[x]:
        f = 2 if y == y0 else 1
        for (z, (c2, m2)) in comps[y]:
            for (bk, pe, cc) in prod[(S[x]["type"], S[y]["type"], S[z]["type"])]:
                acc[(z, bk)][tuple(a + b + e for a, b, e in zip(pe, m1, m2))] += f * c1 * c2 * Fraction(cc)
    log("CONTROL A1 (component %d -> %d doubled): non-zero coefficients %d" % (
        x, y0, sum(1 for D_ in acc.values() for v in D_.values() if v)))
    # ------------------------------------------------------------ evaluation mod P at a random point
    rnd = random.Random(2611)
    val = [rnd.randrange(2, P - 1) for _ in PN]

    def evm(pe, c):
        v = Fraction(c)
        r = v.numerator % P * pow(v.denominator % P, P - 2, P) % P
        for x_, e in zip(val, pe):
            if e:
                r = r * pow(x_ if e > 0 else pow(x_, P - 2, P), abs(e), P) % P
        return r
    pv = {}
    for k, terms in prod.items():
        dd = defaultdict(int)
        for (bk, pe, cc) in terms:
            dd[bk] = (dd[bk] + evm(pe, cc)) % P
        pv[k] = {b: v for b, v in dd.items() if v}
    rv = {k: evm(m, c) for k, (c, m) in ratv.items()}
    # ------------------------------------------------------------ A2: rank vs [q^2]C' (own combinatorics)
    terms = json.load(open(tpath))
    comb = Comb(*ct)
    combos = [[(parse_state(s_), int(c_)) for s_, c_ in t["combination"]] for t in terms["types"]]
    bypair = defaultdict(list)
    for (T, U, W) in prod:
        bypair[(T, W)].append(U)
    bad2 = 0
    tot2 = 0
    for k_, ((T, W), Us) in enumerate(sorted(bypair.items())):
        keys = {}
        rows = []
        for U in Us:
            r = {}
            for b, v in pv[(T, U, W)].items():
                r[keys.setdefault(b, len(keys))] = v
            rows.append(r)
        rk = rank_mod(rows, len(keys))
        c2 = comb.Cprime(combos[T], combos[W], 2).get(2, 0)
        tot2 += c2
        if rk != c2:
            bad2 += 1
            if bad2 <= 5:
                log("   rank %d != [q^2]C' %d at (%d, %d)" % (rk, c2, T, W))
        if (k_ + 1) % 20000 == 0:
            log("   A2: %d / %d pairs" % (k_ + 1, len(bypair)))
    log("RESULT A2: pairs (T, W) with a 2-path %d; rank != [q^2]C'_TW (own series) at %d; sum of [q^2]C' over these "
        "pairs %d" % (len(bypair), bad2, tot2))
    # ------------------------------------------------------------ A3: Koszul recursion with the stored bases
    bylev = defaultdict(list)
    for s_ in d["summands"]:
        bylev[(s_["h"], s_["type"])].append(s_["id"])
    cover = [s_["type"] for s_ in d["summands"] if s_["h"] == 0][0]
    H = max(s_["h"] for s_ in d["summands"])
    bad3 = 0
    checked = 0
    for h in range(1, H + 2):
        for T in range(len(terms["types"])):
            # unknowns: (U, y) with arrow T->U and y in E_{h-1}(U)
            unk = [(U, y) for U in outs[T] for y in bylev.get((h - 1, U), [])]
            want = len(bylev.get((h, T), []))
            if not unk:
                if want:
                    bad3 += 1
                continue
            if h == 1:
                dimK = sum(1 for (U, y) in unk)          # K_1 e_c = V e_c: no condition
            else:
                rows = defaultdict(dict)                    # (z, basis key) -> {unknown index: value}
                for j, (U, y) in enumerate(unk):
                    for (z, (c2, m2)) in comps[y]:
                        W = S[z]["type"]
                        rz = rv[(y, z)]
                        for b, v in pv[(T, U, W)].items():
                            rr = rows[(z, b)]
                            rr[j] = (rr.get(j, 0) + rz * v) % P
                # kernel dimension = #unknowns - rank of the transposed system
                cols = defaultdict(dict)
                for i, (_, rr) in enumerate(rows.items()):
                    for j, v in rr.items():
                        cols[j][i] = v
                rk = rank_mod([cols[j] for j in range(len(unk)) if j in cols], len(rows))
                dimK = len(unk) - rk
            checked += 1
            if dimK != want:
                bad3 += 1
                if bad3 <= 5:
                    log("   K_%d(%d): kernel %d, stored summands %d" % (h, T, dimK, want))
        log("   A3: level %d done (blocks checked so far %d, mismatches %d)" % (h, checked, bad3))
    log("RESULT A3: Koszul recursion (mod p, random point) vs stored summand counts: blocks %d, mismatches %d; "
        "level H+1 = %d empty: %s" % (checked, bad3, H + 1, not any(bylev.get((H + 1, T)) for T in range(len(terms["types"])))))


def main():
    a = sys.argv[1:]
    path, ct = a[0], [a[1], int(a[2])]
    if "--arrows" in a:
        arrows_check(path, ct)
    if "--products" in a:
        nch = int(a[a.index("--chunks") + 1]) if "--chunks" in a else 40
        products(path, ct, nch)
    if "--analyse" in a:
        tpath = a[a.index("--terms") + 1]
        analyse(path, ct, tpath)


if __name__ == "__main__":
    main()
