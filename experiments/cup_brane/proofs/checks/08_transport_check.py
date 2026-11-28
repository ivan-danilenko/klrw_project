"""
08 -- test of Observation 11.1 (transport term at the step after a cyclic prefix; proofs/08_cyclic_normal_form.md §11).
Pure Python.

    python3 08_transport_check.py LISTFILE [...]        (lines TYPE RANK RED WORD; N_T^mon files in 08_data/)

For w = w'.c (last slot m) and every vertex I_C of w with m not in I_C, every 4-cycle configuration
C = (j; F_C) of w' admissible at I_C (08_comb minimal cyclic configurations of w' with 3 pairs) and every pair
q = (a_q, b_q) in F_C that is an in-between node of the cycle (order by b, b(M) = j) with c(q) = c(m):
prediction  I = I_C - b_q + m  ->  J = J_C,  sigma = sigma_C with (a_q b_q) replaced by a_q -> b_q -> m -> a_q,
coefficient  (-1)^{#{x in I_C : b_q < x < m}} * r_{c(q)} * c_{e_<}(q)   (c_e as in Prop. 6.2, e_< the link
to the neighbour with the smaller b).  Reports: predictions found with the right coefficient / wrong /
missing, and the terms of F (C_R -> C_L) that are neither tree terms nor predictions nor in a component of
a cyclic configuration through m (or a hand-over next to one).
"""
import os
import sys
import json
import itertools
import importlib
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
C8 = importlib.import_module("08_comb")
AN = importlib.import_module("08_analyse")
DS = importlib.import_module("08_dataset")


MODE = os.environ.get("TRANSPORT_MODE", "conf")


def mono_mul(mono, extra):
    m = Counter(dict(mono))
    m[extra] += 1
    return tuple(sorted(m.items()))


def predictions(W, Wp, I_C, j, F):
    """transport predictions for the configuration (j, F) of the prefix at I_C (m not in I_C)."""
    m = W.m
    links, sp = AN.spanning_data(Wp, I_C, j, F)
    bkey = lambda v: j if v == "M" else v[1]
    out = []
    lk = {e: (sign, mono) for (e, sign, mono, par) in sp}
    for q in F:
        if W.c(q[0]) != W.c(m) or not q[1] < m:
            continue
        if MODE == "next" and any(W.c(x) == W.c(m) for x in range(q[1] + 1, m)):
            continue                       # m must be the next slot of the colour of q after b_q
        if MODE == "inI" and any(W.c(x) == W.c(m) and x in I_C for x in range(q[1] + 1, m)):
            continue                       # no slot of I_C of the colour of q between b_q and m
        cslots = {j} | {x for p in F for x in p}
        if MODE == "conf" and any(W.c(x) == W.c(m) and x in cslots for x in range(q[1] + 1, m)):
            continue                       # no slot of the configuration of the colour of q between b_q and m
        inc = [e for e in lk if q in e]
        if len(inc) != 2:
            continue
        nb = [e[0] if e[1] == q else e[1] for e in inc]
        if (bkey(nb[0]) < bkey(q)) == (bkey(nb[1]) < bkey(q)):
            continue                       # q is a source or a sink, not in-between
        e_lt = inc[0] if bkey(nb[0]) < bkey(q) else inc[1]
        v_lt = nb[0] if bkey(nb[0]) < bkey(q) else nb[1]
        sign, mono = lk[e_lt]
        cv = W.c(j) if v_lt == "M" else W.c(v_lt[0])
        kappa = (-1) ** sum(1 for x in I_C if q[1] < x < m)
        coeff = kappa * sign
        mono2 = mono_mul(mono_mul(mono, "t_%d_%d" % (W.c(q[0]), cv)), "r_%d" % W.c(q[0]))
        a, b = q
        I = frozenset(I_C - {b} | {m})
        J = frozenset((I_C - {j} - {bb for aa, bb in F}) | {aa for aa, bb in F})
        sigma = list(W.slots)
        for aa, bb in F:
            sigma[aa - 1], sigma[bb - 1] = bb, aa
        sigma[a - 1], sigma[b - 1], sigma[m - 1] = b, m, a
        out.append((I, J, tuple(sigma), mono2, coeff))
    return out


def check(t, r, red, w):
    path = os.path.join(HERE, "08_data", "%s%s_W%s_%s_mon_dotted_R3.json" % (t, r, red, w))
    if not os.path.exists(path):
        return None
    data = json.load(open(path))
    W = C8.WordData(data["cartan_type"], data["red"], data["word"])
    Wp = C8.WordData(data["cartan_type"], data["red"], data["word"][:-1])
    m = W.m
    terms = {}
    for src, tgt, sg, mono, c in data["terms"]:
        terms[(frozenset(src), frozenset(tgt), tuple(sg), tuple(sorted(mono.items())))] = c
    confs = [(j, F) for j, F in Wp.minimal_cyclic() if len(F) == 3]
    pred = {}
    for j, F in confs:
        base = {j} | {b for a, b in F}
        others = [s for s in Wp.slots if s not in base and s not in {a for a, b in F}]
        for k in range(len(others) + 1):
            for ex in itertools.combinations(others, k):
                I_C = frozenset(base | set(ex))
                for (I, J, sg, mono, c) in predictions(W, Wp, I_C, j, F):
                    pred[(I, J, sg, mono)] = c
    ok = sum(1 for k, c in pred.items() if terms.get(k) == c)
    wrong = sum(1 for k, c in pred.items() if k in terms and terms[k] != c)
    missing = sum(1 for k in pred if k not in terms)
    # unexplained F-terms
    tree = {}
    for k_ in range(1, m + 1):
        for cc in itertools.combinations(W.slots, k_):
            I = frozenset(cc)
            if m not in I:
                continue
            for J, sg, mono, sign in W.tree_terms(I):
                tree[(I, J, tuple(sg), mono)] = sign
    cyc_comp = set()
    for k_ in range(1, m + 1):
        for cc in itertools.combinations(W.slots, k_):
            I = frozenset(cc)
            if m not in I:
                continue
            for jj, FF, info in DS.configs_at(W, I):
                if jj == m or any(m in p for p in FF):
                    J, _ = DS.config_diagram(W, I, jj, FF)
                    cyc_comp.add(I)
    unexplained = []
    for (I, J, sg, mono), c in terms.items():
        if not (m in I and m not in J):
            continue
        if tree.get((I, J, sg, mono)) == c or (I, J, sg, mono) in pred:
            continue
        if I in cyc_comp or any((I ^ {x}) in cyc_comp for x in W.slots):
            continue
        unexplained.append((sorted(I), sorted(J), W.cycle_str(sg), mono, c))
    return dict(word=w, kernel=data.get("kernel_dim", 0), predictions=len(pred), ok=ok, wrong=wrong, missing=missing, unexplained=len(unexplained),
                examples=unexplained[:3])


if __name__ == "__main__":
    tot = Counter()
    for lf in sys.argv[1:]:
        for line in open(lf):
            if not line.strip():
                continue
            t, r, red, w = line.split()[:4]
            res = check(t, r, red, w)
            if res is None:
                continue
            tot["words"] += 1
            for k in ("predictions", "ok", "wrong", "missing", "unexplained"):
                tot[k] += res[k]
            print("%-10s kernel %d predictions %3d ok %3d wrong %2d missing %2d | F-terms unexplained (away from new cycles) %3d %s" % (
                w, res["kernel"], res["predictions"], res["ok"], res["wrong"], res["missing"], res["unexplained"], res["examples"][:1]), flush=True)
    print(dict(tot))
