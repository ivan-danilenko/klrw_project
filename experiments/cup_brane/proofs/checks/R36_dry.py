"""
R36 -- the dry run D_5 omega_1, with my own code (R36_lib; nothing of 36 imported):
  (a) every component of the STORED complex 26_data/kosz26_D5_w1.json (klrw products of 26, Laurent; read at parameters 1)
      is c * Phi_TU with c rational, EXACTLY (my representation, test polynomials; c from one coefficient, then the whole
      equality checked);
  (b) the stored complex and 36's complex 36_data/kosz_D5_w1.json.gz are isomorphic as complexes by a block-diagonal change
      of basis of the multiplicity spaces E_h(T), identity on the arrows: by induction on h, stored generator vector j at
      (T, h), rewritten in 36's basis of level h-1 through the change of basis already found, = sum_r M[j, r] (36's vector
      r); M must exist and be invertible at every (T, h).  (Then e_j -> sum_r M[j, r] e_r commutes with the differentials.)
  (c) the stored complex's summand states / types equal 36's types file.

    sage -python R36_dry.py
"""
import os
import sys
import time
from fractions import Fraction
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R36_lib as RL  # noqa: E402
from sage.all import QQ, matrix  # noqa: E402

T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


def ratio(F, G):
    """F = c G for a rational c?  (lists of polynomials)  -> c or None"""
    c = None
    for f, g in zip(F, G):
        for m, v in g.items():
            if m in f:
                c = Fraction(f[m]) / Fraction(v)
                break
        if c is not None:
            break
    if c is None:
        return None
    for f, g in zip(F, G):
        if f != {m: c * v for m, v in g.items()}:
            return None
    return c


def main():
    case = "D5_w1"
    ty = RL.jload(os.path.join(RL.DATA36, "types_%s.json.gz" % case))
    st = [RL.parse_state(x) for x in ty["states"]]
    sidx = {s: i for i, s in enumerate(st)}
    A = RL.Arrows(case, st)
    sc = RL.jload(os.path.join(HERE, "26_data", "kosz26_D5_w1.json"))
    kz = RL.jload(os.path.join(RL.DATA36, "kosz_%s.json.gz" % case))
    ssum = sc["summands"]
    stat = Counter()
    sinfo = {}
    for s in ssum:
        T = s["type"]
        stat["stored summand state = 36's state of its type" if RL.parse_state(s["state"]) == st[T] else
             "STATE MISMATCH"] += 1
        sinfo[s["id"]] = (T, s["h"])
    log("(c) stored summands %d: %s" % (len(ssum), dict(stat)))
    stc = Counter()
    scomp = defaultdict(dict)
    phis = {}
    for e in sc["differential"]:
        T, h = sinfo[e["src"]]
        U, h1 = sinfo[e["tgt"]]
        assert h1 == h - 1
        tp = RL.test_polys(st[T])
        if (T, U) not in phis:
            phis[(T, U)] = [A.act(f, T, U) for f in tp]
        el = [A.act_json(f, st[T], e["element"]) for f in tp]
        c = ratio(el, phis[(T, U)])
        if c is None or c == 0:
            stc["STORED COMPONENT NOT A MULTIPLE OF Phi"] += 1
            continue
        stc["stored component = c * Phi_TU (exact)"] += 1
        scomp[e["src"]][e["tgt"]] = (c, T, U)
    log("(a) stored components %d: %s; arrow pairs used %d" % (len(sc["differential"]), dict(stc), len(phis)))
    # (b) isomorphism
    msum = kz["summands"]
    mrows = defaultdict(dict)            # (T, h) -> {r: {(U, i): c}}
    for (src, tgt, c, T, U) in kz["components"]:
        T_, h, r = msum[src]
        U_, h1, i = msum[tgt]
        mrows[(T_, h)].setdefault(r, {})[(U_, i)] = QQ(Fraction(c))
    mcount = Counter((T, h) for (T, h, r) in msum)
    sids = defaultdict(list)
    for s in ssum:
        sids[(s["type"], s["h"])].append(s["id"])
    pos = {x: j for key, ids in sids.items() for j, x in enumerate(ids)}
    scount = Counter({k: len(v) for k, v in sids.items()})
    log("(b) multiplicities equal at every (T, h): %s" % (dict(mcount) == dict(scount)))
    cover = ty["cover"]
    Mb = {(cover, 0): matrix(QQ, [[1]])}
    fails = []
    hmax = max(h for (_, h) in mcount)
    nblocks = 1
    for h in range(1, hmax + 1):
        for (T, hh), n in sorted(mcount.items()):
            if hh != h:
                continue
            nblocks += 1
            cols = set(c for row in mrows[(T, h)].values() for c in row)
            srows = []
            for x in sids[(T, h)]:
                v = defaultdict(lambda: QQ(0))
                for y, (c, _, U) in scomp[x].items():
                    Mp = Mb[(U, h - 1)]
                    j = pos[y]
                    for i in range(Mp.ncols()):
                        if Mp[j, i]:
                            v[(U, i)] += QQ(c) * Mp[j, i]
                            cols.add((U, i))
                srows.append(v)
            cols = sorted(cols)
            ci = {c: k for k, c in enumerate(cols)}
            Mm = matrix(QQ, n, len(cols), {(r, ci[c]): v for r, row in mrows[(T, h)].items() for c, v in row.items()})
            Ms = matrix(QQ, len(srows), len(cols), {(j, ci[c]): v for j, row in enumerate(srows) for c, v in row.items()
                                                    if v})
            try:
                Mh = Mm.solve_left(Ms)
            except ValueError:
                fails.append((T, h, "stored vectors not in the span of 36's"))
                Mb[(T, h)] = matrix(QQ, n, n, 1)
                continue
            if Mh * Mm != Ms:
                fails.append((T, h, "solve_left inexact"))
            if Mh.rank() != n:
                fails.append((T, h, "change of basis singular"))
            Mb[(T, h)] = Mh
    log("(b) change of basis found and invertible at %d / %d (T, h) blocks; failures %d %s" % (
        nblocks - len(fails), nblocks, len(fails), fails[:5]))
    log("RESULT dry run %s: stored components all c * Phi: %s; isomorphic complexes (identity on the arrows): %s" % (
        case, stc.get("STORED COMPONENT NOT A MULTIPLE OF Phi", 0) == 0,
        not fails and dict(mcount) == dict(scount) and stc.get("STORED COMPONENT NOT A MULTIPLE OF Phi", 0) == 0))


if __name__ == "__main__":
    main()
