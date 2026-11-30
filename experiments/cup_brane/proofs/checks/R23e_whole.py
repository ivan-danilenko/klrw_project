#!/usr/bin/env python3
"""
R23e -- re-derivation (own code) of the whole / divided-whole classification of 23 section 18.2 from the stored characters
23_data/chars_CASE.json (23's characters; only the decision rule and the class count are re-implemented here):
  s is whole for T if M_s = q^k delta_T; divided-whole if s has r >= 1 runs c c (equal adjacent black colours) and
  M_s = [2]^r q^k delta_T with [2] = q^{-1} + q.  Counts per type, classes modulo invertible swaps, the representative
  of 23_closedD's rule and its number of runs.        python3 R23e_whole.py
"""
import json, os
from collections import Counter, defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
T = {"A3_w2": "A", "D4_w1": "D", "A4_w2": "A"}


def adj(t, c, e):
    return abs(c - e) == 1 if t == "A" else (c == 2) != (e == 2)


def nruns(s):
    t = s.split(); i = r = 0
    while i < len(t) - 1:
        if t[i][0] != "W" and t[i] == t[i + 1]:
            r += 1; i += 2
        else:
            i += 1
    return r


def two_pow(r):
    p = {0: 1}
    for _ in range(r):
        q = defaultdict(int)
        for k, v in p.items():
            q[k - 1] += v; q[k + 1] += v
        p = dict(q)
    return p


for case, t in T.items():
    ch = json.load(open(os.path.join(HERE, "23_data", "chars_%s.json" % case)))
    comps = ch["components"]
    bystate = defaultdict(dict)
    for nm, dct in ch["chars"].items():
        for s, pol in dct.items():
            bystate[s][nm] = {int(k): v for k, v in pol.items()}
    whole = defaultdict(list)
    for s, row in bystate.items():
        if len(row) != 1:
            continue
        (nm, pol), = row.items()
        r = nruns(s)
        f = two_pow(r)
        k0 = min(pol) - min(f)
        if {k0 + k: v for k, v in f.items()} == pol:
            whole[nm].append((s, r))
    # classes modulo invertible swaps (restricted to the set of whole states of the type)
    def key_cls(states):
        par = {s: s for s in states}
        def find(x):
            while par[x] != x:
                par[x] = par[par[x]]; x = par[x]
            return x
        S = set(states)
        for s in states:
            tk = s.split()
            for i in range(len(tk) - 1):
                x, y = tk[i], tk[i + 1]
                if x[0] == "W" and y[0] == "W":
                    continue
                if x[0] == "W" or y[0] == "W":
                    r_, b = (x, y) if x[0] == "W" else (y, x)
                    ok = int(r_[1:]) != int(b)
                else:
                    ok = x != y and not adj(t, int(x), int(y))
                if ok:
                    t2 = list(tk); t2[i], t2[i + 1] = y, x
                    s2 = " ".join(t2)
                    if s2 in S:
                        par[find(s)] = find(s2)
        return len(set(find(s) for s in states))
    ordn = sum(1 for nm in comps if any(r == 0 for _, r in whole[nm]))
    onlyd = sum(1 for nm in comps if whole[nm] and all(r > 0 for _, r in whole[nm]))
    none = sum(1 for nm in comps if not whole[nm])
    ncls = Counter(key_cls([s for s, _ in whole[nm]]) for nm in comps if whole[nm])
    # 23_closedD's representative rule: ordinary first, then dim K black strands between the reds, then lexicographic
    def nb(s):
        tk = s.split(); r = [i for i, x in enumerate(tk) if x[0] == "W"]; return r[1] - r[0] - 1
    reps = {}
    for nm in comps:
        ws = whole[nm]
        cand = [s for s, r in ws if r == 0] or [s for s, r in ws]
        reps[nm] = sorted(cand, key=lambda s: (nb(s) != comps[nm]["dim"], s))[0]
    cd = json.load(open(os.path.join(HERE, "23_data", "closedD_%s.json" % case)))
    same = sum(1 for nm in comps if cd["types"][nm]["state"] == reps[nm])
    print("%s: %d types; with an ordinary whole state %d, only divided %d, none %d; whole states %d ordinary / %d divided; "
          "classes per type %s; representative = 23_closedD's at %d; runs of the representatives %s" % (
              case, len(comps), ordn, onlyd, none, sum(1 for nm in comps for s, r in whole[nm] if r == 0),
              sum(1 for nm in comps for s, r in whole[nm] if r > 0), dict(ncls), same,
              dict(Counter(nruns(reps[nm]) for nm in comps))))
