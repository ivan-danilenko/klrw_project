"""
08 -- the leading dotted part of the cyclic terms (proofs/08_cyclic_normal_form.md, Prop. 6.2).  Pure Python.

    python3 08_leading.py 08_data/*_dotted_R3.json

For every 4-cycle configuration (j, F) (3 pairs) and every vertex I at which it is admissible, the
component I -> J(j,F) of the stored N_T differential, bijection sigma(j,F), must be (exactly, all dotted
coefficients, klrw basis, dots at the source)

    sum over the nodes v of the cycle of D_v,   with  c_e := sign(T_e) mono(T_e) t_{c(v), c(w)}  for the link e = (v, w),
    D_M = (c_e + c_e') x_j                                  (e, e' the two links at the mover),
    D_v = c_e x_{a_v} + c_e' x_{b_v},  c_e = c_e'           if the pair v is a source or a sink of the cycle (order by b, b(M) = j),
    D_v = 0,  c_e = -c_e'                                   if v lies between its two neighbours.

T_e = C - e is the spanning tree, sign and monomial those of formula.Stack (tree formula).  The script checks
these identities (including c_e = +-c_e') and that there are no other dotted terms with this bijection.
"""
import os
import sys
import json
import importlib
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
C8 = importlib.import_module("08_comb")
AN = importlib.import_module("08_analyse")


def mono_mul(mono, extra):
    m = Counter(dict(mono))
    m[extra] += 1
    return tuple(sorted(m.items()))


def check(path, verbose=False):
    W, data, terms = AN.load(path)
    if data.get("kernel_dim", 0):
        return None
    rep = AN.analyse(path, verbose=False)
    vset = set(frozenset(v) for v in data["vertices"]) if "vertices" in data else None
    n_ok = n_bad = 0
    for I, J, sp, dotted, plain in rep:
        if vset is not None and (I not in vset or J not in vset):
            continue
        # recover the configuration
        j = None
        for (e, sign, mono, par) in sp:
            for v in e:
                pass
        # configuration from the spanning data: nodes
        nodes = set()
        for (e, sign, mono, par) in sp:
            nodes |= set(e)
        F = tuple(sorted(v for v in nodes if v != "M"))
        jj = [s for s in I if s not in {b for a, b in F} and all(s not in p for p in F)]
        # the mover is the slot of I that leaves: I - J - {b_p}
        (j,) = [s for s in I - J if s not in {b for a, b in F}]
        bkey = lambda v: j if v == "M" else v[1]
        coef = defaultdict(lambda: defaultdict(int))     # node -> link -> (mono -> int)
        links = {}
        for (e, sign, mono, par) in sp:
            links[e] = (sign, mono)
        pred = Counter()
        okflag = True
        for v in nodes:
            inc = [e for e in links if v in e]
            if len(inc) != 2:
                okflag = False
                continue
            cs = []
            for e in inc:
                w = e[0] if e[1] == v else e[1]
                cv = W.c(j) if v == "M" else W.c(v[0])
                cw = W.c(j) if w == "M" else W.c(w[0])
                sign, mono = links[e]
                cs.append((sign, mono_mul(mono, "t_%d_%d" % (cv, cw))))
            (s1, m1), (s2, m2) = cs
            if v == "M":
                if m1 == m2:
                    pred[(m1, j)] += s1 + s2
                else:
                    pred[(m1, j)] += s1
                    pred[(m2, j)] += s2
                continue
            o = [e[0] if e[1] == v else e[1] for e in inc]
            between = (bkey(o[0]) < bkey(v)) != (bkey(o[1]) < bkey(v))
            if m1 != m2:
                okflag = False
                continue
            if between:
                if s1 != -s2:
                    okflag = False
            else:
                if s1 != s2:
                    okflag = False
                pred[(m1, v[0])] += s1
                pred[(m1, v[1])] += s1
        obs = Counter()
        for m, c in dotted:
            params = tuple(sorted((n, p) for n, p in m.items() if not n.startswith("x_")))
            ds = [(n, p) for n, p in m.items() if n.startswith("x_")]
            if len(ds) != 1 or ds[0][1] != 1:
                okflag = False
                continue
            obs[(params, AN.dot_slot(W, I, ds[0][0]))] += c
        pred = {k: v for k, v in pred.items() if v}
        obs = {k: v for k, v in obs.items() if v}
        good = okflag and pred == obs
        n_ok += good
        n_bad += (not good)
        if verbose or not good:
            print("  %s %s -> %s: %s" % ("".join(map(str, W.col)), sorted(I), sorted(J), "OK" if good else "MISMATCH pred %s obs %s" % (pred, obs)))
    return n_ok, n_bad


if __name__ == "__main__":
    tot = Counter()
    for p in sys.argv[1:]:
        r = check(p)
        if r is None:
            tot["skipped (N_T not unique)"] += 1
            continue
        tot["components OK"] += r[0]
        tot["components bad"] += r[1]
        tot["files"] += 1
    print(dict(tot))
