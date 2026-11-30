#!/usr/bin/env python3
"""
R26b (referee of 26 §§7-12) -- static checks of a stored brane-free Koszul complex (26_data/kosz26*_CASE.json[.gz]), no
KLRW product, nothing imported from 26_* / 23_*.  Pure python3.

Checks:
 S1  summands per (type, h) = the Ext polynomials of 26_data/terms_CASE.json (which R26 reproduced type by type with its
     own code); totals by h; end terms P_0 = P_{2N} = the cover; palindromic Ext type by type.
 S2  every component goes from level h to level h-1; its arrow label is "type(tgt)->type(src)"; every term of the stored
     element ends at the state of the target summand.
 S3  for each Laurent element: every basis key (right_state, word, dots) carries exactly ONE Laurent monomial (so no
     specialisation to non-zero parameters can make a component, or its coefficient ratio, vanish).
 S4  all components with the same arrow label are (rational) x (Laurent monomial) multiples of one element alpha_{TU}
     (term-by-term ratio constant): the complex is "one arrow per type pair, scaled".
 S5  injectivity of the generator maps iota_h : E_h(T) -> (+)_U B_1(T,U) (x) E_{h-1}(U) for every type T and every h >= 1
     (matrix of the ratios of S4), at parameters 1 and at a random point, ranks mod two primes (full row rank mod p
     implies full row rank over Q).  With d^2 = 0 and the counts S1 = (26.6), this is what makes the stored complex the
     Koszul complex (argument in R26b_referee.md, Lemma R26b.2).

    python3 R26b_static.py 26_data/kosz26L_D5_w5.json.gz 26_data/terms_D5_w5.json
"""
import sys
import json
import gzip
import time
import random
from fractions import Fraction
from collections import defaultdict, Counter

T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


def key_of(t):
    return (t["right_state"], tuple(t["word"]), tuple(sorted((k, int(v)) for k, v in t["dots"].items())))


def mono_of(t):
    return tuple(sorted((k, int(v)) for k, v in t["laurent"].items() if int(v)))


def as_dict(el):
    """element -> {basis key: (Fraction coeff, monomial)}; S3: one monomial per key"""
    out = {}
    bad = 0
    for t in el:
        k = key_of(t)
        if k in out:
            bad += 1
            c0, m0 = out[k]
            if m0 == mono_of(t):
                out[k] = (c0 + Fraction(t["coeff"]), m0)
            continue
        out[k] = (Fraction(t["coeff"]), mono_of(t))
    out = {k: v for k, v in out.items() if v[0] != 0}
    return out, bad


def mdiv(m1, m2):
    d = defaultdict(int)
    for k, v in m1:
        d[k] += v
    for k, v in m2:
        d[k] -= v
    return tuple(sorted((k, v) for k, v in d.items() if v))


def ratio(el, ref):
    """el = c * monomial * ref term by term?  -> (c, monomial) or None"""
    if set(el) != set(ref):
        return None
    r = None
    for k in ref:
        c1, m1 = el[k]
        c0, m0 = ref[k]
        rr = (c1 / c0, mdiv(m1, m0))
        if r is None:
            r = rr
        elif r != rr:
            return None
    return r


def rank_mod(rows, p):
    rows = [list(r) for r in rows]
    rk = 0
    ncol = len(rows[0]) if rows else 0
    for c in range(ncol):
        piv = None
        for i in range(rk, len(rows)):
            if rows[i][c] % p:
                piv = i
                break
        if piv is None:
            continue
        rows[rk], rows[piv] = rows[piv], rows[rk]
        inv = pow(rows[rk][c], p - 2, p)
        rows[rk] = [(x * inv) % p for x in rows[rk]]
        for i in range(len(rows)):
            if i != rk and rows[i][c] % p:
                f = rows[i][c]
                rows[i] = [(a - f * b) % p for a, b in zip(rows[i], rows[rk])]
        rk += 1
    return rk


def ev_mod(c, mono, val, p):
    v = c.numerator % p * pow(c.denominator % p, p - 2, p) % p
    for k, e in mono:
        x = val[k]
        v = v * pow(x if e > 0 else pow(x, p - 2, p), abs(e), p) % p
    return v


def main():
    path, tpath = sys.argv[1], sys.argv[2]
    op = gzip.open if path.endswith(".gz") else open
    d = json.load(op(path, "rt"))
    terms = json.load(open(tpath))
    S = {s["id"]: s for s in d["summands"]}
    nT = len(terms["types"])
    cover = int(terms["cover_type"])
    log("%s: %d summands, %d components; terms file: %d types, cover %d" % (
        d.get("case"), len(S), len(d["differential"]), nT, cover))
    # ---------------------------------------------------------------- S1
    cnt = Counter((s["type"], s["h"]) for s in d["summands"])
    H = max(s["h"] for s in d["summands"])
    mism = 0
    for T, ty in enumerate(terms["types"]):
        for h, m in enumerate(ty["ext"]):
            if cnt.get((T, h), 0) != m:
                mism += 1
    extra = sum(1 for (T, h) in cnt if T >= nT or h >= len(terms["types"][T]["ext"]))
    byh = [sum(v for (T, h), v in cnt.items() if h == x) for x in range(H + 1)]
    occurring = len(set(T for (T, h) in cnt))
    pal = sum(1 for ty in terms["types"] if any(ty["ext"][h] != (ty["ext"][H - h] if H - h >= 0 else 0)
                                                for h in range(H + 1)))
    end0 = [(s["type"], s["h"]) for s in d["summands"] if s["h"] in (0, H)]
    log("S1 summands per (type,h) vs terms: mismatches %d, extra %d; by h %s (total %d); types occurring %d of %d; "
        "types whose Ext is not palindromic about h = %d: %d; end terms %s (cover %d)" % (
            mism, extra, byh, sum(byh), occurring, nT, H // 2, pal, end0, cover))
    # state of each type (from the summands)
    tstate = {}
    for s in d["summands"]:
        if s["type"] in tstate and tstate[s["type"]] != s["state"]:
            log("   type %d with two states" % s["type"])
        tstate[s["type"]] = s["state"]
    # ---------------------------------------------------------------- S2, S3, S4
    bad2 = Counter()
    bad3 = 0
    ref = {}
    rat = {}
    for c in d["differential"]:
        a, b = S[c["src"]], S[c["tgt"]]
        if a["h"] != b["h"] + 1:
            bad2["level"] += 1
        lab = c["arrow"].split("->")
        if (int(lab[1]), int(lab[0])) == (a["type"], b["type"]):
            bad2["label convention tgt->src (ok)"] += 0
        elif (int(lab[0]), int(lab[1])) == (a["type"], b["type"]):
            bad2["label convention src->tgt (info)"] += 0
        else:
            bad2["label"] += 1
        for t in c["element"]:
            if t["right_state"] != b["state"]:
                bad2["right state"] += 1
        el, nb = as_dict(c["element"])
        bad3 += nb
        if not el:
            bad2["zero element"] += 1
            continue
        key = (a["type"], b["type"])
        if key not in ref:
            ref[key] = el
        r = ratio(el, ref[key])
        if r is None:
            bad2["not proportional to the arrow of its type pair"] += 1
            continue
        rat[(c["src"], c["tgt"])] = r
    nterms = Counter(len(v) for v in ref.values())
    log("S4' components whose ratio to the arrow of their type pair carries a NON-trivial Laurent monomial: %d of %d "
        "(0 = the generator matrices iota_h are the same rational matrices at every parameter point)" % (
            sum(1 for r in rat.values() if r[1]), len(rat)))
    log("S2 component structure: failures %s" % dict(bad2))
    log("S3 basis keys with more than one Laurent monomial (or repeated): %d" % bad3)
    log("S4 type pairs used as arrows: %d; all components proportional (rational x monomial) to one element per pair: %s;"
        " terms per arrow element: %s" % (len(ref), bad2["not proportional to the arrow of its type pair"] == 0,
                                          dict(sorted(nterms.items())[:12])))
    # ---------------------------------------------------------------- S5
    outs = defaultdict(list)
    for (x, y), r in rat.items():
        outs[x].append((y, r))
    bylev = defaultdict(list)
    for s in d["summands"]:
        bylev[(s["type"], s["h"])].append(s["id"])
    rnd = random.Random(26)
    names = sorted(set(k for r in rat.values() for k, _ in r[1]))
    results = {}
    for p in (2147483647, 1000000007):
        for point in ("one", "random"):
            val = {nm: (1 if point == "one" else rnd.randrange(2, p - 1)) for nm in names}
            notinj = 0
            for (T, h), xs in bylev.items():
                if h == 0:
                    continue
                cols = {}
                for x in xs:
                    for y, _ in outs[x]:
                        cols.setdefault(y, len(cols))
                rows = []
                for x in xs:
                    row = [0] * len(cols)
                    for y, (cc, mono) in outs[x]:
                        row[cols[y]] = ev_mod(cc, mono, val, p)
                    rows.append(row)
                if not cols or rank_mod(rows, p) != len(xs):
                    notinj += 1
            results[(p, point)] = notinj
    log("S5 (type, h >= 1) blocks: %d; blocks where iota_h is NOT injective: %s" % (
        sum(1 for (T, h) in bylev if h >= 1), {"p=%d %s" % k: v for k, v in results.items()}))
    log("RESULT static: S1 mismatches %d, S2 failures %d, S3 %d, S5 non-injective %d" % (
        mism + extra, sum(bad2.values()), bad3, max(results.values())))


if __name__ == "__main__":
    main()
