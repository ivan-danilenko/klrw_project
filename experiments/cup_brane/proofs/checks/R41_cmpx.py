"""
R41 -- supplement to R41_cmp41.py (same set-up and the same comparison function, copied): 41's B8 idempotent pickles of
given complement types compared with my engine, either at K random points of the 8 orbits B or at EVERY point of all 8
orbits ('all').  Used for the one B8 pickle that cmp41_41041_G.log skipped (type 7052, its full-orbit comparison ran
over the 120 s budget) and for full-orbit comparisons of a few more B8 pickles.  Imports 41_lib / 41_cert on purpose (a
test of 41's data, not a decisive check of the mathematics).

    python3 R41_cmpx.py CASE SAMPLEFILE --typesB T1,T2,... --points K|all [--seed S]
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

    tB = [int(x) for x in a[a.index("--typesB") + 1].split(",")]
    how = a[a.index("--points") + 1]
    import time
    t0 = time.time()
    for T in tB:
        assert T in comps
        x = C.st[T]
        GB = GD(T)
        if how == "all":
            pts = [(q, gi, ED, VD[q]) for q in range(8) for gi in range(ED.nG)]
        else:
            pts = []
            for _ in range(int(how)):
                q = rng.randrange(8)
                pts.append((q, rng.randrange(ED.nG), ED, VD[q]))
        dB, nB = compare(("G_B8 %d" % T, M.G(T)), GB, x, x, pts)
        st["B8 pickles compared (%s points)" % how] += 1
        st["B8 pickles equal at all compared points"] += int(dB == 0)
        st["B8 class values compared"] += nB
        st["B8 points compared"] += len(pts)
        E.log("  type %d: %d points, %d differences (%.0f s)" % (T, len(pts), dB, time.time() - t0))
    E.log("RESULT supplementary comparison of 41's B8 pickles with R41_eng:")
    for k, v in sorted(st.items()):
        E.log("   %8d  %s" % (v, k))


if __name__ == "__main__":
    main()
