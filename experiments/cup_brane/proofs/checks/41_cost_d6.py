"""
41 -- cost sample for D_6 omega_6 (half-spin, 17 strands, |G| = 3456) of the EXACT certificate of 41_cert.py, on whole
blocks only (the complement idempotents of D_6 omega_6 are not implemented).  Nothing of D_6 omega_6 is certified here.
Measured, single process, exact engine 41_lib.XEng:
  (1) whole arrows Z = Phi_D on the full orbit of ONE value set (scheme A) -- the first factors;
  (2) the second factors at the base point only (inside (3));
  (3) W blocks: random whole pairs (T, V), T != V, all of whose middles are whole with runs <= 3 and with every coset
      T -> V of delta >= 1 (so b = [q^2]C'_TV = |Delta_2|, 26 Lemma 26.2): the 2-paths at the base point of one value set,
      the rank lower bound against b (does ONE base point suffice at D_6 omega_6?), and the time per block;
  (4) a few D blocks (T = V whole, all middles whole with runs <= 3): all classes on QD orbits (scheme B), the rank
      against b = #runs + |Delta_2| (26 Lemma 26.2; no coset T -> T with delta < 0 asserted), time per block.
Data (read-only): 29_data/types_D6_w6.json.gz, 29_data/arrows_D6_w6.json.gz (as 39_cost_d6.py; type order "whole first").

    python3 41_cost_d6.py NARROWS NPAIRS NDIAG [--QD 6]
"""
import os
import sys
import time
import random
import importlib
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("41_lib")
L.CASES["D6_w6"] = ("D", 6)


def main():
    na, npairs, ndiag = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    QD = int(sys.argv[sys.argv.index("--QD") + 1]) if "--QD" in sys.argv else 6
    rnd = random.Random(41)
    ty = L.jload(os.path.join(HERE, "29_data", "types_D6_w6.json.gz"))
    whole = [L.parse_state(s) for s in ty["whole"]]
    ar = L.jload(os.path.join(HERE, "29_data", "arrows_D6_w6.json.gz"))
    arrows = [tuple(a[:2]) for a in (ar["arrows"] if isinstance(ar, dict) else ar)]
    nW = len(whole)

    def ok(t):
        return t < nW and max(ln for _, _, ln in L.runs(whole[t])) <= 3
    out = defaultdict(list)
    for a, b in arrows:              # 29's file lists every arrow pair ONCE (no pair in both directions); [q^1]C' is
        out[a].append(b)             # symmetric for the self-dual family, so the arrows go both ways
        out[b].append(a)
    ww = [(a, b) for a, b in arrows if ok(a) and ok(b)] + [(b, a) for a, b in arrows if ok(a) and ok(b)]
    L.log("D6_w6: %d whole types, %d arrows, %d whole-whole arrows with runs <= 3" % (nW, len(arrows), len(ww)))
    t0 = time.time()
    cc = Counter(a for a in whole[0] if a > 0)
    E1 = L.XEng("D6_w6", cc, L.make_points(sorted(cc), cc, 1, "A"))
    L.log("engine A (Q = 1): |G| = %d, L = %d, set-up %.0f s, points %s" % (E1.nG, E1.L, time.time() - t0, E1.V))

    def arrow(E, a, b):
        cs = [c for c in L.cosets(E.adj, whole[a], whole[b]) if c["delta"] == 1]
        if len(cs) != 1:
            return None
        return L.normalize(E.pp(whole[a], whole[b], cs[0]["d"]))
    # (1), (2)
    t1s, tb = [], []
    for (a, b) in rnd.sample(ww, min(na, len(ww))):
        t1 = time.time()
        Z = arrow(E1, a, b)
        if Z is None:
            continue
        t1s.append((time.time() - t1, len(Z.d)))
    t1s.sort()
    if t1s:
        L.log("(1) arrow on the full orbit (Q = 1, exact): %d timed, median %.3f s, mean %.3f s, max %.3f s; classes median "
              "%d, max %d" % (len(t1s), t1s[len(t1s) // 2][0], sum(x[0] for x in t1s) / len(t1s), t1s[-1][0],
                              sorted(x[1] for x in t1s)[len(t1s) // 2], max(x[1] for x in t1s)))
    # (3) W blocks
    st = Counter()
    times = []
    tried = 0
    while len(times) < npairs and tried < 200 * npairs:
        tried += 1
        a = rnd.choice(ww)[0]
        mids = defaultdict(list)
        for U in out[a]:
            for V in out.get(U, []):
                mids[V].append(U)
        cand = [V for V, Us in mids.items() if V != a and ok(V) and all(ok(U) for U in Us)]
        if not cand:
            continue
        V = rnd.choice(cand)
        Us = sorted(mids[V])
        cos = L.cosets(E1.adj, whole[a], whole[V])
        if min(c["delta"] for c in cos) < 1:
            st["pairs skipped: a coset of delta <= 0"] += 1
            continue
        b = sum(1 for c in cos if c["delta"] == 2)
        t1 = time.time()
        A = [arrow(E1, a, U) for U in Us]
        Bb = [arrow(E1, U, V) for U in Us]
        if any(x is None for x in A + Bb):
            st["pairs skipped: an arrow without a unique delta = 1 coset"] += 1
            continue
        Bb = [E1.base(x) for x in Bb]
        t2 = time.time()
        ops = [E1.comp_base(x, y, whole[a]) for x, y in zip(A, Bb)]
        keys = sorted(set(k for o in ops for k in o.d))
        rows = [[int(o.d[k][0]) if k in o.d else 0 for k in keys] for o in ops]
        rk = L.rank_lower(rows, b, rnd)
        t3 = time.time()
        times.append((t3 - t1, t3 - t2, len(Us), b))
        st["W blocks: rank at the base point of 1 value set >= b: %s" % (rk >= b)] += 1
        if rk < b:
            full = [E1.sym(E1.comp(x, arrow(E1, U, V)), whole[a]) for x, U in zip(A, Us)]
            rkf = L.rank_lower(L.op_rows(E1, full, None), b, rnd)
            st["W blocks with rank < b at the base point: rank >= b on the full orbit: %s" % (rkf >= b)] += 1
            L.log("  block (%d, %d): n %d, b %d, rank at the base point %d, on the full orbit %d" % (a, V, len(Us), b, rk,
                                                                                                    rkf))
        if rk > b:
            st["W blocks: rank > b (IMPOSSIBLE)"] += 1
    if times:
        ts = sorted(x[0] for x in times)
        L.log("(3) W blocks: %d, n mean %.2f max %d, b mean %.2f max %d; time per block (arrows on the full orbit + 2-paths "
              "at the base point + rank) median %.3f s, mean %.3f s, max %.3f s; of which 2-paths + rank: mean %.4f s" % (
                  len(times), sum(x[2] for x in times) / len(times), max(x[2] for x in times),
                  sum(x[3] for x in times) / len(times), max(x[3] for x in times), ts[len(ts) // 2],
                  sum(ts) / len(ts), ts[-1], sum(x[1] for x in times) / len(times)))
    # (4) D blocks
    if ndiag:
        t0 = time.time()
        ED = L.XEng("D6_w6", cc, L.make_points(sorted(cc), cc, QD, "B"))
        L.log("engine B (Q = %d): set-up %.0f s, L = %d" % (QD, time.time() - t0, ED.L))
        dt = []
        tried = 0
        while len(dt) < ndiag and tried < 2000:
            tried += 1
            a = rnd.choice(ww)[0]
            Us = sorted(U for U in out[a] if a in out.get(U, []))
            if not Us or not all(ok(U) for U in Us):
                continue
            cos = L.cosets(ED.adj, whole[a], whole[a])
            assert min(c["delta"] for c in cos) >= 0
            if sum(1 for c in cos if c["delta"] == 0) != 1:
                continue
            b = sum(1 for _, _, ln in L.runs(whole[a])) + sum(1 for c in cos if c["delta"] == 2)
            t1 = time.time()
            xy = [(arrow(ED, a, U), arrow(ED, U, a)) for U in Us]
            t2 = time.time()
            ops = [ED.sym(ED.comp(x, y), whole[a]) for x, y in xy]
            rows = L.op_rows(ED, ops, None)
            rk = L.rank_lower(rows, b, rnd)
            t3 = time.time()
            opsb = [ED.comp_base(x, ED.base(y), whole[a]) for x, y in xy]
            rowsb = L.op_rows(ED, opsb, None)
            rkb = L.rank_lower(rowsb, b, rnd)
            t4 = time.time()
            dt.append((t4 - t1, len(Us), b, t2 - t1, t3 - t2, t4 - t3))
            st["D blocks (%d orbits): rank >= b: %s" % (QD, rk >= b)] += 1
            st["D blocks (base points of the %d value sets only): rank >= b: %s" % (QD, rkb >= b)] += 1
            L.log("  D block %d: n %d, b %d (#runs %d), rank on %d orbits %d, at the %d base points %d; arrows %.1f s, "
                  "products on the orbits + rank %.1f s, at the base points + rank %.2f s" % (
                      a, len(Us), b, len(L.runs(whole[a])), QD, rk, QD, rkb, t2 - t1, t3 - t2, t4 - t3))
            if rk > b:
                st["D blocks: rank > b (IMPOSSIBLE)"] += 1
        if dt:
            L.log("(4) D blocks: %d, n mean %.1f, b mean %.1f; time per block mean %.1f s, max %.1f s" % (
                len(dt), sum(x[1] for x in dt) / len(dt), sum(x[2] for x in dt) / len(dt),
                sum(x[0] for x in dt) / len(dt), max(x[0] for x in dt)))
    L.log("RESULT cost sample D6_w6:")
    for k, v in sorted(st.items()):
        L.log("   %6d  %s" % (v, k))


if __name__ == "__main__":
    main()
