#!/usr/bin/env python3
"""
R31 (referee of 31) -- own loaders and exact linear algebra.  Imports nothing from 31_* / 26_* / 23_*.

Data used (read-only):
  * the stored complexes 26_data/kosz26*_CASE.json[.gz] (summands, components);
  * the 2-path products computed by the referee of 26 with ITS OWN code (R26b_full.py --products, klrw via alg.py),
    chunk pickles SCRATCH/R26b_full/<file>_chunk_NNN_of_MMM.pkl.  Arrows there = the first stored component of each type
    pair ("rep arrow"); every component is (rational) x (Laurent monomial) x rep arrow (checked here again);
  * ONLY to fix the normalisation called "canonical arrows" in 31: the arrow elements `arrow_json` of 31's / 26's part
    files (no products from those files are used).
Exact arithmetic: fractions.Fraction (rationals); Laurent monomials as exponent tuples.
"""
import os
import sys
import json
import gzip
import pickle
import time
from fractions import Fraction
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
SCRATCH = "/private/tmp/claude-501/-Users-marco-Documents--research-klrw-project/74b900cf-f14a-404c-8ada-376dc11468cc/scratchpad"
R26B = os.path.join(SCRATCH, "R26b_full")
MYPARTS = os.path.join(SCRATCH, "R31_parts")

# case -> (stored complex file, R26b chunk prefix, #chunks, (dir, M) of 31's/26's part files for the canonical arrows, Cartan type)
CASES = {
    "A3_w2": ("kosz26_A3_w2.json", "kosz26_A3_w2", 4, ("31_parts", 1), ("A", 3)),
    "A4_w2": ("kosz26_A4_w2.json", "kosz26_A4_w2", 4, ("31_parts", 1), ("A", 4)),
    "D4_w1": ("kosz26L_D4_w1.json.gz", "kosz26L_D4_w1", 4, ("koszul4_parts", 2), ("D", 4)),
    "D5_w1": ("kosz26_D5_w1.json", "kosz26_D5_w1", 8, ("31_parts", 2), ("D", 5)),
    "A5_w2": ("kosz26_A5_w2.json", "kosz26_A5_w2", 8, ("31_parts", 2), ("A", 5)),
    "A5_w3": ("kosz26L_A5_w3.json.gz", "kosz26L_A5_w3", 20, ("koszul4_parts", 3), ("A", 5)),
    "D5_w5": ("kosz26L_D5_w5.json.gz", "kosz26L_D5_w5", 40, ("koszul4_parts", 6), ("D", 5)),
}
ORDER = ["A3_w2", "A4_w2", "D4_w1", "D5_w1", "A5_w2", "A5_w3", "D5_w5"]
T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


def jload(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as f:
        return json.load(f)


# ----------------------------------------------------------------------------------------------- elements of A
def tkey(t):
    return (t["right_state"].replace("V", ""), tuple(int(x) for x in t["word"]),
            tuple(sorted((k, int(v)) for k, v in t["dots"].items() if int(v))))


def tmono(t):
    return tuple(sorted((k, int(v)) for k, v in t["laurent"].items() if int(v)))


def as_laurent(terms):
    """json element -> {key: {mono: Fraction}}"""
    out = defaultdict(lambda: defaultdict(Fraction))
    for t in terms:
        out[tkey(t)][tmono(t)] += Fraction(t["coeff"])
    return {k: {m: c for m, c in v.items() if c} for k, v in out.items() if any(c for c in v.values())}


def mono_sub(a, b):
    d = defaultdict(int)
    for k, v in a:
        d[k] += v
    for k, v in b:
        d[k] -= v
    return tuple(sorted((k, v) for k, v in d.items() if v))


def ratio(x, y):
    """x = c * m * y for x, y laurent elements (every coefficient a single monomial)?  -> (c, m) or None"""
    if set(x) != set(y) or not x:
        return None
    r = None
    for k in x:
        if len(x[k]) != 1 or len(y[k]) != 1:
            return None
        (mx, cx), = x[k].items()
        (my, cy), = y[k].items()
        rr = (cx / cy, mono_sub(mx, my))
        if r is None:
            r = rr
        elif r != rr:
            return None
    return r


# ----------------------------------------------------------------------------------------------- the stored complex
class Complex:
    def __init__(self, case):
        self.case = case
        fn, self.prefix, self.nch, self.partsrc, self.ct = CASES[case]
        d = jload(os.path.join(HERE, "26_data", fn))
        self.summ = {s["id"]: s for s in d["summands"]}
        self.types = sorted(set(s["type"] for s in d["summands"]))
        self.state = {}
        for s in d["summands"]:
            self.state.setdefault(s["type"], s["state"])
        self.rep = {}            # (T, U) -> laurent element of the rep arrow (first stored component)
        self.comp = {}           # (src, tgt) -> (c, mono) relative to the rep arrow
        self.bad = 0
        for c in d["differential"]:
            T, U = self.summ[c["src"]]["type"], self.summ[c["tgt"]]["type"]
            el = as_laurent(c["element"])
            if (T, U) not in self.rep:
                self.rep[(T, U)] = el
            r = ratio(el, self.rep[(T, U)])
            if r is None:
                self.bad += 1
                continue
            self.comp[(c["src"], c["tgt"])] = r
        self.arrows = sorted(self.rep)
        self.ncomp = len(d["differential"])

    def canonical_scalars(self):
        """rep arrow = c * m * (canonical arrow of 31 / 26_koszul4): {(T,U): (c, m)} (None if not proportional)"""
        dname, M = self.partsrc
        fn = os.path.join(SCRATCH, dname, "%s_part_0_of_%d.pkl" % (self.case, M))
        P0 = pickle.load(open(fn, "rb"))
        out = {}
        for k, v in P0["arrow_json"].items():
            a, b = (int(x) for x in k.split("->"))
            if (a, b) in self.rep:
                out[(a, b)] = ratio(self.rep[(a, b)], as_laurent(v))
        return out, sorted(tuple(x) for x in P0["arrows"])


# ----------------------------------------------------------------------------------------------- R26b's products
def load_products(case, laurent=False):
    """(T, U, W) -> {keyid: Fraction} at parameters 1, and (if laurent) {keyid: {pexp: Fraction}}; key ids interned"""
    fn, prefix, nch, _, _ = CASES[case]
    keyid = {}
    P1, PL = {}, {}
    PN = None
    for ch in range(nch):
        z = pickle.load(open(os.path.join(R26B, "%s_chunk_%03d_of_%03d.pkl" % (prefix, ch, nch)), "rb"))
        PN = z["PN"]
        for path, terms in z["res"].items():
            acc = defaultdict(lambda: defaultdict(Fraction))
            for (bk, pe, cc) in terms:
                k = keyid.setdefault(bk, len(keyid))
                acc[k][tuple(pe)] += Fraction(cc)
            lv = {k: {p: c for p, c in v.items() if c} for k, v in acc.items()}
            lv = {k: v for k, v in lv.items() if v}
            v1 = {}
            for k, v in lv.items():
                s = sum(v.values(), Fraction(0))
                if s:
                    v1[k] = s
            P1[path] = v1
            if laurent:
                PL[path] = lv
        del z
    return P1, (PL if laurent else None), PN, keyid


# ----------------------------------------------------------------------------------------------- exact linear algebra
def rref(vecs):
    """vecs: list of {col: Fraction}.  Returns (rank, rows) with rows in reduced echelon form (pivot = min col, coeff 1)"""
    piv = {}            # pivot col -> row
    for v in vecs:
        r = {k: c for k, c in v.items() if c}
        for pc in sorted(piv):
            if pc in r:
                f = r[pc]
                for k, c in piv[pc].items():
                    r[k] = r.get(k, 0) - f * c
                r = {k: c for k, c in r.items() if c}
        if not r:
            continue
        p = min(r)
        f = r[p]
        r = {k: c / f for k, c in r.items()}
        for pc in list(piv):
            if p in piv[pc]:
                g = piv[pc][p]
                row = dict(piv[pc])
                for k, c in r.items():
                    row[k] = row.get(k, 0) - g * c
                piv[pc] = {k: c for k, c in row.items() if c}
        piv[p] = r
    return len(piv), [piv[p] for p in sorted(piv)]


def rank(vecs):
    """rank of a list of sparse vectors (incremental elimination, exact)"""
    piv = {}
    for v in vecs:
        r = {k: c for k, c in v.items() if c}
        while r:
            p = min(r)
            if p in piv:
                f = r[p]
                for k, c in piv[p].items():
                    r[k] = r.get(k, 0) - f * c
                r = {k: c for k, c in r.items() if c}
            else:
                f = r[p]
                piv[p] = {k: c / f for k, c in r.items()}
                break
    return len(piv)


def left_kernel(vecs):
    """the space of (a_i) with sum a_i vecs[i] = 0, as RREF rows over the index set range(len(vecs))"""
    n = len(vecs)
    piv = {}
    ker = []
    for i, v in enumerate(vecs):
        r = {("v", k): c for k, c in v.items() if c}
        r[("e", i)] = Fraction(1)
        while True:
            vk = [k for k in r if k[0] == "v"]
            if not vk:
                ker.append({k[1]: c for k, c in r.items() if c})
                break
            p = min(vk)
            if p in piv:
                f = r[p]
                for k, c in piv[p].items():
                    r[k] = r.get(k, 0) - f * c
                r = {k: c for k, c in r.items() if c}
            else:
                f = r[p]
                piv[p] = {k: c / f for k, c in r.items()}
                break
    return rref(ker)[1] if ker else []


# ----------------------------------------------------------------------------------------------- GF(2) with int bitsets
class GF2:
    """incremental elimination; rows are python ints (bit i = variable i); rhs carried in bit nv if wanted"""

    def __init__(self, nv):
        self.nv = nv
        self.piv = {}
        self.mask = (1 << nv) - 1

    def reduce(self, row):
        while True:
            m = row & self.mask
            if not m:
                return row
            b = m.bit_length() - 1
            p = self.piv.get(b)
            if p is None:
                return row
            row ^= p

    def add(self, row):
        """returns 1 if independent, 0 if dependent and consistent, -1 if inconsistent (0 = 1)"""
        row = self.reduce(row)
        m = row & self.mask
        if not m:
            return -1 if row else 0
        self.piv[m.bit_length() - 1] = row
        return 1

    def rank(self):
        return len(self.piv)
