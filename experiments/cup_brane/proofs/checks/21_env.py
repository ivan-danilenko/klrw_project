"""
21 -- round 2, task (1): the minimal model of a SINGLE stable envelope (one stack, one red strand), with the
differential of 13_lib.Rec (the tree formula on cycle-free prefixes, the recursion of 13 section 6 on cyclic ones).

    sage -python 21_env.py A 2 2 1221122            # type, rank, red colour, word (digits; or comma separated)
    sage -python 21_env.py A 5 3 minuscule          # the whole minuscule word of (A5, omega_3)
    sage -python 21_env.py D 5 5 minuscule:8        # its prefix of length 8

Checks d^2 = 0 on the whole cube (exact, klrw), records the recursion's non-divisible components, then runs the
minimal-model analysis of 21_top.run_core (types, top complex, offsets per type, positivity, dim B_1).
"""
import os
import sys
import importlib
from collections import defaultdict, deque, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
R13 = importlib.import_module("13_lib")
TOP = importlib.import_module("21_top")
log = TOP.log
from degree_model import edges as dynkin_edges  # noqa: E402
from cupbrane import minuscule_word  # noqa: E402
from cyclefree import find_cycle  # noqa: E402
from formula import Stack  # noqa: E402


class _P:
    pass


class _Ctx:
    def __init__(self, KLRW, ct):
        self.KLRW = KLRW
        self.D = KLRW.base()
        self.Braid = KLRW.KLRWBraid
        self.P = _P()
        self.P.E = dynkin_edges(ct)


def main(t, rank, red, wspec, seed=11):
    ct = [t, int(rank)]
    red = int(red)
    if wspec.startswith("minuscule"):
        w = list(minuscule_word(ct, red))
        if ":" in wspec:
            w = w[:int(wspec.split(":")[1])]
    else:
        w = [int(x) for x in (wspec.split(",") if "," in wspec else list(wspec))]
    cnt = Counter(w)
    cyc = find_cycle(Stack(ct, w), max_pairs=4) is not None
    log("word %s (type %s%s, red %d): length %d, multiplicities %s, cyclic: %s" % (
        "".join(map(str, w)), t, rank, red, len(w), dict(cnt), cyc))
    R = R13.Rec(ct, red, w)
    S = R.S
    m = len(w)
    import itertools
    verts = []
    for e in itertools.product((0, 1), repeat=m):
        verts.append((0, frozenset(i + 1 for i in range(m) if e[i])))
    comps = []
    for v in verts:
        for K, el in R.D(m, v[1]).items():
            comps.append((v, (0, frozenset(K)), el))
    nondiv = sum(len(x) for x in R.nondiv.values())
    # d^2 = 0
    out = defaultdict(lambda: defaultdict(lambda: S.KLRW.zero()))
    by_src = defaultdict(list)
    for (a, b, x) in comps:
        by_src[a].append((b, x))
    bad = 0
    for a in verts:
        acc = defaultdict(lambda: S.KLRW.zero())
        for (b, x) in by_src[a]:
            for (c, y) in by_src[b]:
                acc[c] += x * y
        bad += sum(1 for z in acc.values() if not z.is_zero())
    log("  vertices %d, components %d, non-divisible components in the recursion: %d, d^2 != 0 at %d places" % (
        len(verts), len(comps), nondiv, bad))
    st_of = {v: S.state(S.labels(v[1])) for v in verts}
    h = {v: len(v[1]) for v in verts}
    # degrees by propagation
    adj = defaultdict(list)
    for (a, b, x) in comps:
        dx = x.degree(check_if_homogeneous=True)
        adj[a].append((b, dx, 1))
        adj[b].append((a, dx, -1))
    deg = {}
    zero = comps[0][2].degree() * 0
    for v0 in verts:
        if v0 in deg:
            continue
        deg[v0] = zero
        dq = deque([v0])
        while dq:
            a = dq.popleft()
            for b, dx, sg in adj[a]:
                if b not in deg:
                    deg[b] = deg[a] - dx if sg > 0 else deg[a] + dx
                    dq.append(b)
    incons = sum(1 for (a, b, x) in comps if deg[a] - deg[b] != x.degree(check_if_homogeneous=True))
    lin = Counter(int(deg[v].ordinary_grading()) - h[v] for v in verts)
    log("  degree inconsistencies %d; Delta_q - h values %s" % (incons, dict(lin)))
    ctx = _Ctx(S.KLRW, ct)
    res = TOP.run_core(ctx, verts, st_of, h, deg, comps, seed=seed, p=0, fname="env_%s%s_%d_%s" % (t, rank, red, "".join(map(str, w))))
    return res


if __name__ == "__main__":
    main(*sys.argv[1:5])
