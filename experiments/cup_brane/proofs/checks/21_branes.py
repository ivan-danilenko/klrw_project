"""
21 -- the stored whole branes (15_data/brane_*.json): vertices, homological and internal degrees, and the
graded endomorphism rings of the vertex projectives (from the basis theorem).

    sage -python 21_branes.py 15_data/brane_A3_w2.json [--json OUT]

For every vertex (envelope k, vertex U):
  * state (colours, red strands as W), homological degree h = |J_k| + |U| (checked: every component lowers it by 1),
  * full multidegree Delta (klrw's grading group), obtained by propagating the degrees of the stored components
    (deg of a component U -> U2 = Delta(U) - Delta(U2)); consistency is checked on every component;
  * q-part Delta_q, and Delta_q - h (constant <=> linear at the level of the vertex projectives);
  * graded dimension of End(P_s) = e_s A e_s in q-degrees <= 0, from the basis theorem (F1): sum over colour-preserving
    bijections w of q^{deg psi_w} / (1 - q^2)^{#black}.
States with End_{<0} != 0 or dim End_0 > 1 are listed (candidates for decomposable / shifted-summand projectives).
"""
import os
import sys
import json
import itertools
import importlib
from math import comb
from collections import defaultdict, Counter, deque

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
LD = importlib.import_module("15_load")
L = LD.L
log = L.log


# ------------------------------------------------------------------------------------------ combinatorics
def cross_q(ct_edges, a, b):
    """q-degree of a crossing of strands a, b = (kind, colour); kind 'b' (black) or 'r' (red)"""
    if a[0] == "r" and b[0] == "r":
        raise ValueError("red-red")
    if a[0] == "b" and b[0] == "b":
        if a[1] == b[1]:
            return -2
        return 1 if frozenset((a[1], b[1])) in ct_edges else 0
    return 1 if a[1] == b[1] else 0


def bijections(s, t):
    """colour-preserving bijections strands of s -> strands of t (reds in order): yields list img[i] = position in t"""
    groups_s, groups_t = defaultdict(list), defaultdict(list)
    for i, a in enumerate(s):
        groups_s[a].append(i)
    for j, a in enumerate(t):
        groups_t[a].append(j)
    assert {k: len(v) for k, v in groups_s.items()} == {k: len(v) for k, v in groups_t.items()}, (s, t)
    keys = list(groups_s)
    choices = []
    for k in keys:
        if k[0] == "r":
            choices.append([tuple(groups_t[k])])
        else:
            choices.append(list(itertools.permutations(groups_t[k])))
    for ch in itertools.product(*choices):
        img = [None] * len(s)
        for k, perm in zip(keys, ch):
            for i, j in zip(groups_s[k], perm):
                img[i] = j
        yield img


def braid_q(ct_edges, s, img):
    d = 0
    n = len(s)
    for i in range(n):
        for j in range(i + 1, n):
            if img[i] > img[j]:
                d += cross_q(ct_edges, s[i], s[j])
    return d


def hom_dims(ct_edges, s, t, qmax):
    """graded dimension of e_s A e_t (q-grading) in degrees <= qmax: dict deg -> dim (basis theorem)"""
    nb = sum(1 for a in s if a[0] == "b")
    out = Counter()
    for img in bijections(s, t):
        d0 = braid_q(ct_edges, s, img)
        for m in range(d0, qmax + 1):
            if (m - d0) % 2:
                continue
            k = (m - d0) // 2
            out[m] += comb(k + nb - 1, nb - 1) if nb else (1 if k == 0 else 0)
    return out


def min_braid_degree(ct_edges, s, t):
    return min(braid_q(ct_edges, s, img) for img in bijections(s, t))


# ------------------------------------------------------------------------------------------ the brane
def analyse(path, out_json=None):
    br = LD.load_brane(path)
    ctx, env, g, ideal, P = br["ctx"], br["env"], br["g"], br["ideal"], br["P"]
    E = P.E
    def col_state(k, U):
        out = []
        for x in env[k].labels(U):
            if x == "WL":
                out.append(("r", P.kL))
            elif x == "WR":
                out.append(("r", P.kR))
            else:
                out.append(("b", P.colour[x]))
        return tuple(out)
    verts = [(k, U) for k in sorted(env) for U in env[k].vertices()]
    h = {(k, U): len(ideal[k]) + len(U) for (k, U) in verts}
    # all components with their degrees
    comps = []
    for k in sorted(env):
        for U in env[k].vertices():
            for U2, x in env[k].d(U).items():
                comps.append(((k, U), (k, U2), x))
    for (k, m), G in g.items():
        for U, row in G.items():
            for U2, x in row.items():
                comps.append(((k, U), (m, U2), x))
    bad_h = sum(1 for a, b, x in comps if h[a] - h[b] != 1)
    # degrees
    deg = {}
    adj = defaultdict(list)
    for a, b, x in comps:
        dx = x.degree(check_if_homogeneous=True)
        adj[a].append((b, dx, +1))
        adj[b].append((a, dx, -1))
    start = verts[0]
    zero = None
    for a, b, x in comps:
        zero = x.degree() * 0
        break
    deg[start] = zero
    dq = deque([start])
    while dq:
        a = dq.popleft()
        for b, dx, sgn in adj[a]:
            val = deg[a] - dx if sgn > 0 else deg[a] + dx
            if b not in deg:
                deg[b] = val
                dq.append(b)
    unreached = [v for v in verts if v not in deg]
    bad_deg = 0
    for a, b, x in comps:
        if a in deg and b in deg and deg[a] - deg[b] != x.degree(check_if_homogeneous=True):
            bad_deg += 1
    dqv = {v: deg[v].ordinary_grading() for v in deg}
    lin = Counter(dqv[v] - h[v] for v in deg)
    log("%s: %d vertices, %d components; components not lowering h by 1: %d; unreached: %d; "
        "degree inconsistencies: %d; Delta_q - h values: %s" % (
            os.path.basename(path), len(verts), len(comps), bad_h, len(unreached), bad_deg, dict(lin)))
    # states and endomorphism rings
    states = {v: col_state(*v) for v in verts}
    distinct = sorted(set(states.values()))
    endo = {}
    for s in distinct:
        endo[s] = hom_dims(E, s, s, 0)
    special = [s for s in distinct if any(endo[s][m] for m in endo[s] if m < 0) or endo[s][0] > 1]
    log("  distinct states: %d; states with End_{<0} != 0 or dim End_0 > 1: %d" % (len(distinct), len(special)))
    def fmt(s):
        return " ".join(("W%d" % c) if kd == "r" else str(c) for kd, c in s)
    rows = []
    for s in special:
        vs = [v for v in verts if states[v] == s]
        hs = sorted(set(h[v] for v in vs))
        lowdeg = {m: endo[s][m] for m in sorted(endo[s]) if endo[s][m]}
        log("    %-28s End_{<=0} dims %s ; occurs at %d vertices, h in %s" % (fmt(s), lowdeg, len(vs), hs))
        rows.append(dict(state=fmt(s), end_low=lowdeg, nvert=len(vs), h=hs))
    if out_json:
        data = dict(file=os.path.basename(path),
                    vertices=[dict(k=k, U=sorted(U), state=fmt(states[(k, U)]), h=h[(k, U)],
                                   Dq=int(dqv[(k, U)]), D=str(deg[(k, U)])) for (k, U) in verts],
                    special=rows)
        json.dump(data, open(out_json, "w"), indent=1)
    return br, verts, states, h, deg, comps, endo


if __name__ == "__main__":
    path = sys.argv[1]
    out = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
    analyse(path, out)
