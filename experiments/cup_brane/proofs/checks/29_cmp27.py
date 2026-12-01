#!/usr/bin/env python3
"""
29 -- compare the LABELS of the leading-state rule (29_tri*.py output: label (gamma, gamma', pi) -> class of 26's canonfast
family) with front 27's canonical basis (27_data/cb_CASE.json.gz: element k has leading pure tensor
e_k = b (x) v_a (x) v'_b, elabels[k] = [a, b, beta, index in B(infinity)_beta]; 27_data/cb_bij26_CASE.json: 26's type
index in 26_data/terms_CASE.json -> k).  Read-only use of 27's and 26's data.

Matching of 26's terms_CASE types with the canonfast classes: [q^0] <b, b'> = 1 (29_fam, exact).
Prints: for how many labels my block (lambda, lambda') = omega - gamma, omega* - gamma' equals 27's (V_lam[a], W_lam[b]),
and my beta = 27's beta.

    python3 29_cmp27.py CASE TRI_JSON_GZ
"""
import os
import sys
import gzip
import json
import importlib
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
W = importlib.import_module("26_whole")
L = importlib.import_module("29_lib")
FM = importlib.import_module("29_fam")


def main():
    name, tri = sys.argv[1], sys.argv[2]
    case = W.Case(name)
    R = L.Root(case)
    fam, kind = FM.load_canonfast(case, os.path.join(HERE, "26_data", "canonfast_%s.json.gz" % name))
    F = FM.Family(case, fam)
    t26 = json.load(open(os.path.join(HERE, "26_data", "terms_%s.json" % name)))["types"]
    bij = json.load(open(os.path.join(HERE, "27_data", "cb_bij26_%s.json" % name)))["type_to_b"]
    cb = json.load(gzip.open(os.path.join(HERE, "27_data", "cb_%s.json.gz" % name), "rt"))
    # terms type -> canonfast class
    states = sorted(set(case.parse(s) for t in t26 for s, _ in t["combination"]))
    sid = {s: i for i, s in enumerate(states)}
    G, _ = F.q0(states)
    G = G.tocsr()
    t2c = {}
    for i, t in enumerate(t26):
        row = None
        for s, c in t["combination"]:
            r = G.getrow(sid[case.parse(s)]) * int(c)
            row = r if row is None else row + r
        row = row.tocoo()
        hits = [(int(j), int(v)) for j, v in zip(row.col, row.data) if v]
        assert len(hits) == 1 and hits[0][1] == 1, (i, hits[:5])
        t2c[i] = hits[0][0]
    assert len(set(t2c.values())) == len(t26)
    c2k = {t2c[int(i)]: int(k) for i, k in bij.items()}
    d = json.load(gzip.open(tri, "rt"))
    labs = d.get("labels") or [r["label"] for r in d["rows"]]
    rows = d["rows"]
    n = len(case.C)

    def fund(k, g):                     # omega_k - sum g_j alpha_j in fundamental-weight coordinates
        return [(1 if i + 1 == k else 0) - sum(g[j] * case.C[j][i] for j in range(n)) for i in range(n)]
    stat = Counter()
    for lab, r in zip(labs, rows):
        T = r["type"]
        if T is None:
            stat["no type"] += 1
            continue
        k = c2k[T]
        a, b, beta, idx = cb["elabels"][k]
        g1 = [int(x) for x in lab[0]]
        g2 = [int(x) for x in lab[1]]
        mine = (fund(case.k, g1), fund(case.ks, g2))
        theirs = (cb["V_lam"][a], cb["W_lam"][b])
        mybeta = [case.content[j] - g1[j] - g2[j] for j in range(n)]
        stat[("block equal" if list(map(list, mine)) == [list(theirs[0]), list(theirs[1])] else "block DIFFERENT",
              "beta equal" if mybeta == list(beta) else "beta DIFFERENT")] += 1
    print(name, os.path.basename(tri), dict(stat))


if __name__ == "__main__":
    main()
