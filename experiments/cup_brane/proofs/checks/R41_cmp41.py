"""
R41 -- TEST OF 41's ENGINE against my own (not a decisive check of the mathematics; this script imports 41_lib and
41_cert ON PURPOSE, to run 41's code exactly as in the decisive run).  At blocks of a sample chosen with my seed, the
numbers that 41's decisive run used are recomputed with 41's code (41_lib.XEng, 41_cert's Gstore reading the SAME
complement-idempotent pickles from 41_parts/, the same points read from a decisive chunk output) and compared, class by
class, with my engine (R41_eng.py: point pull-backs of the true elements, class sums by sorting the values inside the
runs of the source state):
  * off-diagonal blocks: the class coefficients of every 2-path at the base point of value set A (41's comp_base);
  * diagonal blocks: the class coefficients of every 2-cycle at sampled points of the 8 orbits B (41's sym(comp));
  * complement idempotents: 41's pickled G_T (engines A1 and B8) at sampled points;
  * arrows: 41's Z_TU at sampled points of the orbit A.
Equality is exact (41's numerator / denominator against my Fraction).  41's pickles are only read; if a pickle is
missing the type is skipped (nothing is written to 41's folders).
Control: one of my values changed by +1 at the first compared operator must be reported as a difference.

    python3 R41_cmp41.py CASE SAMPLEFILE [--seed S] [--ntypes K] [--allG] [--nA K] [--nB K] [--fullA N] [--fullB N] [--noG] [--noblocks] [--cache N] [--budget S]
"""
import os
import sys
import random
import importlib
from fractions import Fraction
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R41_eng as E  # noqa: E402
L41 = importlib.import_module("41_lib")
C41 = importlib.import_module("41_cert")


def to_V(vs):
    return [{int(c): list(v) for c, v in d.items()} for d in vs]


def main():
    a = sys.argv[1:]
    case, sp = a[0], a[1]
    seed = int(a[a.index("--seed") + 1]) if "--seed" in a else 4141042
    ntypes = int(a[a.index("--ntypes") + 1]) if "--ntypes" in a else 60
    rng = random.Random(seed)
    samp = E.jload(sp)
    # the points of the decisive run, from one of its chunk outputs
    chunk = os.path.join(E.SCRATCH, "41_parts", "%s_cert" % case, "6636_6686.json.gz")
    d = E.jload(chunk)
    V1, VD = to_V(d["V1"]), to_V(d["VD"])
    C = L41.CaseData(case)
    assert V1 == L41.make_points(sorted(C.cc), C.cc, 1, "A") and VD == L41.make_points(sorted(C.cc), C.cc, 8, "B")
    E.log("points of 41's decisive run (from %s): V1 = %s; VD = %s" % (chunk, V1, VD))
    arr = L41.load_arrow_table(case)
    idem = {r["T"]: r for r in L41.jload(os.path.join(L41.DATA39, "idem_%s.json.gz" % case))["rows"]}
    E1 = L41.XEng(case, C.cc, V1)
    ED = L41.XEng(case, C.cc, VD)
    dirA = os.path.join(L41.PARTS, "%s_G_A1" % case)
    dirB = os.path.join(L41.PARTS, "%s_G_B8" % case)
    G1 = C41.Gstore(E1, C, "A1", idem)
    GD = C41.Gstore(ED, C, "B8", idem, maxn=50)
    comps = [T for T in range(C.n) if not C.whole[T]]
    assert all(os.path.exists(os.path.join(dirA, "%d.pkl" % T)) for T in comps)
    assert all(os.path.exists(os.path.join(dirB, "%d.pkl" % T)) for T in comps)
    M = E.Case(case)
    st = Counter()
    ctl = {"done": False}

    def compare(name, Op, s, t, pts):
        """Op: 41's operator s -> t on M_s (keys = G indices of class representatives; values (Q, nG) or (Q,));
        pts: list of (q, g_index or None for base) -- compare 41's class values with my symmetrised pull-backs"""
        el = name[1]
        diffs = 0
        nval = 0
        for (q, gi, Eng41, Vq) in pts:
            g = Eng41.G[gi] if gi is not None else Eng41.G[Eng41.e]
            perm = {c: list(g[Eng41.ci[c]]) for c in Eng41.cols}
            z = E.point(t, Vq, perm)
            mine = E.symm(s, M.eng.pb(el, {z: Fraction(1)}))
            if not ctl["done"] and mine:
                k0 = next(iter(mine))
                mine_ctl = dict(mine)
                mine_ctl[k0] += 1
            else:
                mine_ctl = None
            theirs = {}
            ps, pt = Eng41.pk(s), Eng41.pk(t)
            post = {x: p for p, x in enumerate(pt) if x is not None}
            for key, arrv in Op.d.items():
                v = arrv[q, gi if gi is not None else Eng41.e] if arrv.ndim == 2 else arrv[q]
                v = Fraction(int(v), Op.den)
                pi = Eng41.G[key]
                zp = []
                for p, x in enumerate(ps):
                    if x is None:
                        zp.append(None)
                    else:
                        c, k = x
                        k2 = pi[Eng41.ci[c]][k]
                        zp.append(z[post[(c, k2)]])
                zc = E.canon(s, tuple(zp))
                theirs[zc] = theirs.get(zc, Fraction(0)) + v
            theirs = {k: v for k, v in theirs.items() if v}
            nval += len(set(theirs) | set(mine))
            if theirs != mine:
                diffs += 1
                if st["printed differences"] < 10:
                    st["printed differences"] += 1
                    E.log("  DIFFERENCE %s at q %d g %s: 41 %d classes, mine %d" % (name[0], q, gi, len(theirs), len(mine)))
            if mine_ctl is not None:
                ctl["done"] = True
                st["CONTROL (one of my values + 1) detected"] += int(theirs != {k: v for k, v in mine_ctl.items() if v})
        return diffs, nval

    # ---- complement idempotents (41's pickles, both engines; --allG: every pickle)
    # --nA K / --nB K: random orbit points per pickle (A1: plus the base point; B8: each in a random value set);
    # --fullA N / --fullB N: N pickles (chosen with a separate generator) compared at EVERY point (A1: the whole orbit of
    # value set A; B8: the whole orbits of all 8 value sets B).  Defaults 4, 2, 0, 0 (as in the first run cmp41_42).
    allG = "--allG" in a
    kA = int(a[a.index("--nA") + 1]) if "--nA" in a else 4
    kB = int(a[a.index("--nB") + 1]) if "--nB" in a else 2
    rfull = random.Random(seed + 7)
    fullA = set(rfull.sample(comps, int(a[a.index("--fullA") + 1]))) if "--fullA" in a else set()
    fullB = set(rfull.sample(comps, int(a[a.index("--fullB") + 1]))) if "--fullB" in a else set()
    # [added 03:20] --noG: skip the pickles; --noblocks: skip the blocks; --cache N: memo in my engine (R41_eng.Eng.pb)
    noG, noblocks = "--noG" in a, "--noblocks" in a
    import signal
    budget = int(a[a.index("--budget") + 1]) if "--budget" in a else 0

    class Budget(Exception):
        pass

    def _alarm(signum, frame):
        raise Budget()
    signal.signal(signal.SIGALRM, _alarm)

    def timed_compare(tag, *args):
        if budget:
            signal.alarm(budget)
        try:
            return compare(*args)
        except Budget:
            st["%s: SKIPPED (time budget %d s)" % (tag, budget)] += 1
            E.log("  SKIPPED %s (time budget %d s)" % (args[0][0], budget))
            return None, 0
        finally:
            if budget:
                signal.alarm(0)
    if "--cache" in a:
        M.eng.cache_max = int(a[a.index("--cache") + 1])
    import time
    t0 = time.time()
    for iT, T in enumerate([] if noG else (comps if allG else rng.sample(comps, min(ntypes, len(comps))))):
        if iT % 200 == 0:
            E.log("  A1 pickles: %d done (%.0f s)" % (iT, time.time() - t0))
        x = C.st[T]
        assert tuple(x) == M.st[T]
        GA = G1(T)
        if T in fullA:
            ptsA = [(0, gi, E1, V1[0]) for gi in range(E1.nG)]
        else:
            ptsA = [(0, rng.randrange(E1.nG), E1, V1[0]) for _ in range(kA)] + [(0, None, E1, V1[0])]
        dA, nA = timed_compare("idempotent A1", ("G_A1 %d" % T, M.G(T)), GA, x, x, ptsA)
        if dA is None:
            continue
        st["idempotent pickles A1 compared"] += 1
        st["idempotent pickles A1 equal at all sampled points"] += int(dA == 0)
        st["idempotent A1: class values compared"] += nA
        st["idempotent A1: points compared"] += len(ptsA)
        if T in fullA:
            st["idempotent A1 at EVERY point of orbit A: compared"] += 1
            st["idempotent A1 at EVERY point of orbit A: equal"] += int(dA == 0)
    E.log("A1 pickles done: %s" % dict(st))
    for iT, T in enumerate([] if noG else (comps if allG else rng.sample(comps, min(ntypes // 2, len(comps))))):
        if iT % 200 == 0:
            E.log("  B8 pickles: %d done (%.0f s)" % (iT, time.time() - t0))
        x = C.st[T]
        GB = GD(T)
        if T in fullB:
            ptsB = [(q, gi, ED, VD[q]) for q in range(8) for gi in range(ED.nG)]
        else:
            ptsB = []
            for _ in range(kB):
                q = rng.randrange(8)
                ptsB.append((q, rng.randrange(ED.nG), ED, VD[q]))
        dB, nB = timed_compare("idempotent B8", ("G_B8 %d" % T, M.G(T)), GB, x, x, ptsB)
        if dB is None:
            continue
        st["idempotent pickles B8 compared"] += 1
        st["idempotent pickles B8 equal at all sampled points"] += int(dB == 0)
        st["idempotent B8: class values compared"] += nB
        st["idempotent B8: points compared"] += len(ptsB)
        if T in fullB:
            st["idempotent B8 at EVERY point of the 8 orbits B: compared"] += 1
            st["idempotent B8 at EVERY point of the 8 orbits B: equal"] += int(dB == 0)
    E.log("idempotents done: %s" % dict(st))
    # ---- blocks
    for ib, (T, V) in enumerate([] if noblocks else [tuple(b) for b in samp["blocks"]]):
        if ib % 100 == 0:
            E.log("  blocks: %d done (%.0f s)" % (ib, time.time() - t0))
        kind = samp["kind"]["%d,%d" % (T, V)]
        s = C.st[T]
        Us = sorted(U for U in C.out[T] if V in C.out[U])
        if T != V:
            for U in Us:
                A1 = L41.arrow_op(E1, C, T, U, arr[(T, U)][0], G1)
                Zb = E1.base(L41.arrow_op(E1, C, U, V, arr[(U, V)][0], G1))
                op = E1.comp_base(A1, Zb, s)
                P = E.prod(M.Z(T, U), M.Z(U, V))
                dd, nv = compare(("2-path %d,%d,%d" % (T, U, V), P), op, s, C.st[V], [(0, None, E1, V1[0])])
                st["%s: 2-paths compared at 41's base point A" % kind] += 1
                st["%s: equal" % kind] += int(dd == 0)
                st["%s: class values compared" % kind] += nv
                if rng.random() < 0.15:
                    da, na = compare(("arrow %d,%d" % (T, U), M.Z(T, U)), A1, s, C.st[U],
                                     [(0, rng.randrange(E1.nG), E1, V1[0]) for _ in range(2)])
                    st["arrows compared on orbit A (2 points)"] += 1
                    st["arrows equal"] += int(da == 0)
        else:
            for U in Us:
                ZTU = L41.arrow_op(ED, C, T, U, arr[(T, U)][0], GD)
                ZUT = L41.arrow_op(ED, C, U, T, arr[(U, T)][0], GD)
                op = ED.sym(ED.comp(ZTU, ZUT), s)
                P = E.prod(M.Z(T, U), M.Z(U, T))
                q = rng.randrange(8)
                dd, nv = compare(("2-cycle %d,%d" % (T, U), P), op, s, s,
                                 [(q, rng.randrange(ED.nG), ED, VD[q]) for _ in range(2)])
                st["%s: 2-cycles compared at 2 points of the orbits B" % kind] += 1
                st["%s: equal" % kind] += int(dd == 0)
                st["%s: class values compared" % kind] += nv
    E.log("RESULT comparison of 41's engine (decisive points, decisive pickles) with R41_eng:")
    for k, v in sorted(st.items()):
        E.log("   %8d  %s" % (v, k))


if __name__ == "__main__":
    main()
