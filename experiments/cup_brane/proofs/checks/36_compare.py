"""
36 -- dry run only: comparison of 36's products-free construction with the STORED data of a case computed by brute force.
Reads (read-only) R31_data/rel_CASE.json.gz (relation spaces from R26b's klrw products of the canonical arrows) and the
stored complex 26_data/kosz26*_CASE (from 26's klrw products).

  (1) relations: R(Phi) of 36 (36_data/rel_CASE) and the stored R, block by block: equal row spaces (exact over Q)?
      If not, is there an arrow sign change making them equal (34_verify's test, done here only if (1) fails)?
  (2) complexes: every stored component is c * Phi_TU for a rational c (evaluation form; c read mod p, rational
      reconstruction, verified on all moduli); then by induction on h a change of basis M_h(T) of the multiplicity spaces
      with  stored vector = M (x) my vectors: each stored Koszul vector at (T, h), rewritten through M_{h-1}, must lie in
      the span of 36's vectors at (T, h), and the resulting M_h(T) must be invertible.  If this holds at every (T, h), the two
      complexes are isomorphic (block-diagonal change of basis of the multiplicity spaces, identity on the arrows).

    sage -python 36_compare.py CASE STOREDFILE
"""
import os
import sys
import time
from fractions import Fraction
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import importlib  # noqa: E402
X = importlib.import_module("36_lib")
GA = importlib.import_module("36_gauge")
log = X.log
from sage.all import QQ, matrix  # noqa: E402


def main():
    case, sfile = sys.argv[1], sys.argv[2]
    t0 = time.time()
    ty = X.jload(os.path.join(X.DATA, "types_%s.json.gz" % case))
    mine = X.jload(os.path.join(X.DATA, "rel_%s.json.gz" % case))
    tr = X.jload(os.path.join(HERE, "R31_data", "rel_%s.json.gz" % case))
    # ---------------------------------------------------------------- (1) relations
    st = Counter()
    diff = []
    for k, Us in mine["mids"].items():
        assert tr["mids"].get(k, []) == Us, k
        ui = {U: i for i, U in enumerate(Us)}
        a = [[QQ(c) for c in r] for r in []]
        Ra = mine["rel"][k] or []
        Rb = tr["rel"].get(k, [])
        Ma = matrix(QQ, len(Ra), len(Us), {(i, ui[int(U)]): QQ(c) for i, r in enumerate(Ra) for U, c in r})
        Mb = matrix(QQ, len(Rb), len(Us), {(i, ui[int(U)]): QQ(c) for i, r in enumerate(Rb) for U, c in r})
        ra, rb = Ma.rank(), Mb.rank()
        rab = Ma.stack(Mb).rank() if (Ra or Rb) else 0
        T, V = (int(x) for x in k.split(","))
        kind = "diagonal" if T == V else "off-diagonal"
        if ra == rb == rab:
            st["%s blocks: equal" % kind] += 1
        else:
            st["%s blocks: DIFFERENT" % kind] += 1
            diff.append((k, ra, rb, rab))
    log("(1) relation spaces R(Phi) of 36 vs the stored R (R31_data, klrw products): %s; differences %s [%.0fs]" % (
        dict(st), diff[:5], time.time() - t0))
    # ---------------------------------------------------------------- (2) complexes
    kz = X.jload(os.path.join(X.DATA, "kosz_%s.json.gz" % case))
    sc = X.jload(sfile)
    E = X.EvalRep(case, X.parse_state(ty["states"][0]))
    A = GA.Arrows(case, ty, E)
    p0 = int(E.mods[0])
    ssum = sc["summands"]
    stype = {s["id"]: (s["type"], s["h"]) for s in ssum}
    # stored components -> (c, T0, T1)
    scomp = defaultdict(dict)
    cst = Counter()
    for c in sc["differential"]:
        T0, h0 = stype[c["src"]]
        T1, h1 = stype[c["tgt"]]
        assert h1 == h0 - 1
        s0 = X.parse_state(ty["states"][T0])
        op = E.from_json(s0, c["element"])
        ph = A.Phi(T0, T1)
        k0, g0 = [int(v[0]) for v in ph[:, 0, :].nonzero()]
        ratio = int(op[k0, 0, g0]) * pow(int(ph[k0, 0, g0]), p0 - 2, p0) % p0
        cf = X.ratrec(ratio, p0)
        ok = cf is not None and not ((op - E.lin([(cf, ph)])) % E._mq).any()
        cst["stored component = c * Phi" if ok else "stored component NOT a multiple of Phi"] += 1
        if ok:
            scomp[c["src"]][c["tgt"]] = (cf, T0, T1)
    log("(2a) stored components: %s [%.0fs]" % (dict(cst), time.time() - t0))
    # my complex: summand (T, h, r); components
    msum = kz["summands"]
    mvec = defaultdict(dict)        # (T, h) -> {r: {(T1, i): c}}
    for (s, t, c, T0, T1) in kz["components"]:
        T, h, r = msum[s]
        _, h1, i = msum[t]
        mvec[(T, h)].setdefault(r, {})[(T1, i)] = QQ(Fraction(c))
    sid = defaultdict(list)          # (T, h) -> stored summand ids (ordered)
    for s in ssum:
        sid[(s["type"], s["h"])].append(s["id"])
    sidx = {}
    for key, ids in sid.items():
        for j, x in enumerate(ids):
            sidx[x] = j
    mcount = Counter((T, h) for (T, h, r) in msum)
    scount = Counter((s["type"], s["h"]) for s in ssum)
    log("(2b) terms: same multiplicities at every (T, h): %s (%d / %d summands)" % (mcount == scount, len(msum), len(ssum)))
    cover = ty["cover"]
    Mb = {(cover, 0): matrix(QQ, [[1]])}
    hmax = max(h for (_, h) in mcount)
    bad = []
    for h in range(1, hmax + 1):
        for (T, hh), n in sorted(mcount.items()):
            if hh != h:
                continue
            # columns: pairs (T1, i) with i < mult(T1, h-1)
            cols = sorted(set((T1, i) for r in mvec[(T, h)].values() for (T1, i) in r) |
                          set((scomp[x][y][2], j) for x in sid[(T, h)] for y in scomp[x] for j in range(mcount[(scomp[x][y][2], h - 1)])))
            ci = {c: k for k, c in enumerate(cols)}
            Mmine = matrix(QQ, n, len(cols), {(r, ci[c]): v for r, row in mvec[(T, h)].items() for c, v in row.items()})
            rows = []
            for x in sid[(T, h)]:
                v = defaultdict(lambda: QQ(0))
                for y, (cf, T0, T1) in scomp[x].items():
                    j = sidx[y]
                    Mprev = Mb[(T1, h - 1)]          # stored basis_j = sum_i Mprev[j, i] my_i
                    for i in range(Mprev.ncols()):
                        if Mprev[j, i]:
                            v[(T1, i)] += QQ(cf) * Mprev[j, i]
                rows.append([v.get(c, QQ(0)) for c in cols])
            Ms = matrix(QQ, rows)
            # solve Ms = Mh * Mmine
            try:
                Mh = Mmine.solve_left(Ms)
            except ValueError:
                bad.append((T, h, "not in span"))
                Mb[(T, h)] = matrix(QQ, n, n, 1)
                continue
            if Mh.rank() != n:
                bad.append((T, h, "singular"))
            Mb[(T, h)] = Mh
    log("(2c) change of basis of the multiplicity spaces: %d (T, h) blocks; failures %d %s [%.0fs]" % (
        len(mcount), len(bad), bad[:5], time.time() - t0))
    log("RESULT %s: relations equal to the stored ones (exactly, no gauge): %s; complexes isomorphic by a change of basis "
        "of the multiplicity spaces (identity on the arrows Phi): %s" % (
            case, not diff, mcount == scount and not bad and cst.get("stored component NOT a multiple of Phi", 0) == 0))


if __name__ == "__main__":
    main()
