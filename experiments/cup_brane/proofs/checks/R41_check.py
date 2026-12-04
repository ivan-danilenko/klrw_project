"""
R41 -- independent exact certificate on a random sample of blocks of every kind (own engine R41_eng.py; nothing from
39_* or 41_* is imported).  For a sampled block (T, V) with middles U_1 < ... < U_n (from 39's arrow list; compared with
the stored middles), 2-paths P_i = Z_TU_i Z_U_iV built by my own code from 39's recorded data:
  M   = the exact pull-backs of the P_i at points of x_V of MY value sets (seed below), i.e. the coefficients
        c_pi(P_i)(z) of all colour-preserving bijections pi -- NOT class sums, NOT 41's points;
  (a) rank_Q M >= b := [q^2]C'_TV (rank modulo 2^61 - 1 of the integer rows: a lower bound);  rank > b flagged
      IMPOSSIBLE;
  (b) every stored relation row mu (39_data/rel_CASE.json.gz) has mu M = 0 EXACTLY (Fractions);
  (c) dim R~ = n - b (exact RREF);
  (d) MY OWN exact left kernel of M (over b independent columns) has the same RREF as R~ (equality of row spaces);
  (e) every distinct non-zero d^2 coefficient vector v of the complex 39_data/kosz_CASE.json.gz at the block has
      v M = 0 exactly -- with (a) this proves those d^2 components are 0 in A without using 39's relation rows.
Stages of points (until rank >= b): off-diagonal: base point of value set 0; base points of all value sets; 6 random
orbit points of every value set.  Diagonal: 6 random orbit points of every value set; then 18.
In-run controls: in the first block of each kind with a relation of >= 2 terms, (i) one coefficient + (2^31 - 1):
must fail (b) exactly although mu M = 0 modulo 2^31 - 1; (ii) one coefficient negated: must fail (b).
Also: b compared with R39's independent table (R39_data/c2_CASE.json.gz) and n, nrel with 41's per-block records.

    python3 R41_check.py CASE --sample FILE --d2 FILE --part i k [--seed S] [--Q 8] [--out NAME] [--pred FILE] [--cache N] [--budget S]
"""
import os
import sys
import random
import time
import signal
from fractions import Fraction
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R41_eng as E  # noqa: E402

P31 = 2 ** 31 - 1


def frac(c):
    return Fraction(c)


def main():
    a = sys.argv[1:]
    case = a[0]
    samp = E.jload(a[a.index("--sample") + 1])
    part, k = (int(x) for x in a[a.index("--part") + 1:a.index("--part") + 3])
    seed = int(a[a.index("--seed") + 1]) if "--seed" in a else 4141041
    Q = int(a[a.index("--Q") + 1]) if "--Q" in a else 8
    out = a[a.index("--out") + 1] if "--out" in a else "check_%s_p%dof%d" % (case, part, k)
    if "--pred" in a:
        pp = a[a.index("--pred") + 1]
        E.log("PREDICTION FILE %s SHA-256 %s" % (pp, E.sha(pp)))
    blocks = [tuple(b) for b in samp["blocks"]][part::k]
    E.log("sample %s (seed %s), part %d of %d: %d blocks" % (a[a.index("--sample") + 1], samp["seed"], part, k,
                                                                len(blocks)))
    C = E.Case(case)
    if "--cache" in a:      # [added 03:05] memo of single-point pull-backs of G_T and Z_TU (R41_eng.Eng.pb); same numbers
        C.eng.cache_max = int(a[a.index("--cache") + 1])
        E.log("memo of single-point pull-backs of G_T, Z_TU: up to %d entries" % C.eng.cache_max)
    relp = os.path.join(HERE, "39_data", "rel_%s.json.gz" % case)
    E.log("relations %s SHA-256 %s; cartan SHA-256 %s" % (relp, E.sha(relp), C.cartan_sha))
    rel = E.jload(relp)
    r39 = E.jload(os.path.join(HERE, "R39_data", "c2_%s.json.gz" % case))
    r39c2 = r39["c2"] if "c2" in r39 else r39
    r39c2 = {tuple(map(int, kk.split(","))): int(v) for kk, v in r39c2.items()}
    # 41's per-block records (for the comparison of n, b, nrel only)
    rec41 = {}
    p41 = os.path.join(E.SCRATCH, "41_parts", "%s_cert" % case)
    want = set(blocks)
    if os.path.isdir(p41):
        for f in os.listdir(p41):
            d = E.jload(os.path.join(p41, f))
            for r in d["recs"]:
                if (r[0], r[1]) in want:
                    rec41[(r[0], r[1])] = r
    # the d^2 coefficient vectors at the sampled blocks (precomputed from the complex by R41_d2prep.py)
    d2p = a[a.index("--d2") + 1]
    d2f = E.jload(d2p)
    assert d2f["case"] == case
    d2vec = {tuple(map(int, kk.split(","))): [tuple((int(U), Fraction(c)) for U, c in v) for v in vs]
             for kk, vs in d2f["d2"].items()}
    E.log("d^2 vectors %s (SHA-256 %s): %d distinct non-zero vectors at the sampled blocks" % (
        d2p, E.sha(d2p), sum(len(v) for v in d2vec.values())))

    rng = random.Random(seed)
    cc = E.colours(C.st[0])
    VS = E.value_sets(cc, Q, rng)
    E.log("my value sets (seed %d): %s" % (seed, VS))
    perms_cache = {}

    def rand_perms(m, r):
        out = []
        for _ in range(m):
            out.append({c: r.sample(range(n), n) for c, n in cc.items()})
        return out
    st = Counter()
    recs = []
    fails = []
    skipped = []
    budget = int(a[a.index("--budget") + 1]) if "--budget" in a else 0

    class BlockTimeout(Exception):
        pass

    def _alarm(signum, frame):
        raise BlockTimeout()
    signal.signal(signal.SIGALRM, _alarm)
    ctl_done = set()
    t0 = time.time()
    for ib, (T, V) in enumerate(blocks):
        tb0 = time.time()
        key = "%d,%d" % (T, V)
        Us = sorted(U for U in C.out[T] if V in C.out[U])
        assert [int(u) for u in rel["mids"][key]] == Us, ("middles differ", key)
        n = len(Us)
        b = C.c2.get((T, V), 0)
        b39 = r39c2.get((T, V), 0)
        kind = samp["kind"]["%d,%d" % (T, V)]
        relrows = [[(int(U), frac(c)) for U, c in row] for row in rel["rel"].get(key, [])]
        ui = {U: i for i, U in enumerate(Us)}
        dense = []
        for row in relrows:
            r = [Fraction(0)] * n
            for U, c in row:
                r[ui[U]] = c
            dense.append(r)
        Ps = [E.prod(C.Z(T, U), C.Z(U, V)) for U in Us]
        xV = C.st[V]
        prng = random.Random(seed * 1000003 + T * 7919 + V)
        if T != V:
            stages = [("base point of value set 0", [E.point(xV, VS[0])]),
                      ("base points of %d value sets" % Q, [E.point(xV, vs) for vs in VS]),
                      ("6 orbit points of %d value sets" % Q,
                       [E.point(xV, vs, p) for vs in VS for p in rand_perms(6, prng)])]
        else:
            stages = [("6 orbit points of %d value sets" % Q, [E.point(xV, vs, p) for vs in VS for p in rand_perms(6, prng)]),
                      ("18 orbit points of %d value sets" % Q, [E.point(xV, vs, p) for vs in VS for p in rand_perms(18, prng)])]
        rows = None
        rk = -1
        stage = None
        cols = []
        pb_cache = {}
        # [added 03:22] time budget per block (--budget S): the pull-backs and the rank are abandoned after S seconds and
        # the block is recorded as SKIPPED (never as passed)
        if budget:
            signal.alarm(budget)
        try:
            for (sname, zs) in stages:
                cols_d = {}
                rows_d = []
                for i, P in enumerate(Ps):
                    rd = {}
                    for iz, z in enumerate(zs):
                        if (i, z) not in pb_cache:
                            pb_cache[(i, z)] = C.eng.pb(P, {z: Fraction(1)})
                        for zp, w in pb_cache[(i, z)].items():
                            rd[(z, zp)] = w
                            cols_d[(z, zp)] = 1
                    rows_d.append(rd)
                cols = sorted(cols_d, key=lambda c: (tuple(-10 ** 6 if v is None else v for v in c[0]),
                                                      tuple(-10 ** 6 if v is None else v for v in c[1])))
                rows = [[rd.get(c, Fraction(0)) for c in cols] for rd in rows_d]
                if cols:
                    rk, piv = E.rank_mod_pivots(E.int_rows(rows))
                else:
                    rk, piv = 0, []
                stage = sname
                if rk >= b:
                    break
        except BlockTimeout:
            skipped.append([T, V, kind, n, b])
            st["%s: SKIPPED (time budget %d s)" % (kind, budget)] += 1
            E.log("  SKIPPED block %s kind %s n %d b %d: time budget %d s exceeded" % (key, kind, n, b, budget))
            continue
        finally:
            if budget:
                signal.alarm(0)
        ca = rk >= b
        # (b) exact vanishing of every stored row (sparse: mu M accumulated over the non-zero entries)
        def muM_zero(mu):
            acc = defaultdict(Fraction)
            for i in range(n):
                if mu[i]:
                    for col, w in rows_d[i].items():
                        acc[col] += mu[i] * w
            return not any(acc.values())
        van = [muM_zero(mu) for mu in dense]
        cb = all(van)
        # (c)
        rrel = len(E.rref(dense, n)) if dense else 0
        cc_ = (rrel == len(dense) == n - b)
        # (d) own left kernel over b independent columns (pivots mod p are independent over Q)
        if ca and rk == b:
            K = E.left_kernel(rows, n, piv[:b]) if n else []
            # the kernel over the pivot columns must annihilate all columns (else rank_Q > b: impossible)
            kfull = all(muM_zero(v) for v in K)
            cd = kfull and (K == (E.rref(dense, n) if dense else []))
        else:
            cd = False
        # (e) d^2 vectors
        nv = 0
        ce = True
        for v in d2vec.get((T, V), ()):
            nv += 1
            vv = [Fraction(0)] * n
            for U, c in v:
                vv[ui[U]] = c
            if not muM_zero(vv):
                ce = False
        # in-run controls
        ctl = ""
        if kind not in ctl_done and any(len(r) >= 2 for r in relrows) and ca:
            ctl_done.add(kind)
            ir = next(i for i, r in enumerate(relrows) if len(r) >= 2)
            U2 = relrows[ir][1][0]
            res = []
            for mode in ("plusP", "neg"):
                mu = list(dense[ir])
                mu[ui[U2]] = mu[ui[U2]] + P31 if mode == "plusP" else -mu[ui[U2]]
                acc = defaultdict(Fraction)
                for i in range(n):
                    if mu[i]:
                        for col, w in rows_d[i].items():
                            acc[col] += mu[i] * w
                exact0 = not any(acc.values())
                # the same test modulo P31 (all denominators here are prime to P31; checked)
                modp0 = all((x.numerator * pow(x.denominator, P31 - 2, P31)) % P31 == 0 for x in acc.values())
                assert all(x.denominator % P31 for x in acc.values())
                res.append("%s: exact test passes: %s, test mod 2^31-1 passes: %s" % (mode, exact0, modp0))
                st["CONTROL %s detected by the exact test" % mode] += int(not exact0)
                st["CONTROL %s passes modulo 2^31-1" % mode] += int(modp0)
                st["CONTROL %s run" % mode] += 1
            ctl = "; ".join(res)
            E.log("  CONTROL block %s kind %s relation %d coefficient of %d: %s" % (key, kind, ir, U2, ctl))
        r41 = rec41.get((T, V))
        same41 = r41 is not None and (r41[3], r41[4], r41[6]) == (n, b, len(dense))
        st["%s: blocks" % kind] += 1
        st["%s: (a) rank >= b at the %s" % (kind, stage)] += int(ca)
        st["%s: (a) rank > b (IMPOSSIBLE)" % kind] += int(rk > b)
        st["%s: (b) every stored row vanishes exactly" % kind] += int(cb)
        st["%s: (c) dim R~ = n - b" % kind] += int(cc_)
        st["%s: (d) own exact left kernel = R~ (RREF)" % kind] += int(cd)
        st["%s: (e) d^2 vectors checked" % kind] += nv
        st["%s: (e) all d^2 vectors give 0 exactly" % kind] += int(ce)
        st["%s: b = R39's independent [q^2]C'" % kind] += int(b == b39)
        st["%s: (n, b, nrel) = 41's record" % kind] += int(same41)
        st["%s: 2-paths" % kind] += n
        st["%s: relation rows" % kind] += len(dense)
        st["%s: blocks with b = 0" % kind] += int(b == 0)
        ok = ca and cb and cc_ and cd and ce and rk <= b and b == b39 and same41
        recs.append([T, V, kind, n, b, rk, len(dense), stage, int(ca), int(cb), int(cc_), int(cd), nv, int(ce),
                     int(b == b39), int(same41), len(cols)])
        if not ok:
            fails.append(recs[-1])
            E.log("  FAILURE: %s" % recs[-1])
        tb = time.time() - tb0
        if tb > 60:
            E.log("  slow block %s kind %s n %d b %d: %.0f s at the %s (%d columns)" % (key, kind, n, b, tb, stage, len(cols)))
        if (ib + 1) % 50 == 0 or ib + 1 == len(blocks):
            E.log("  %d / %d blocks (%.0f s); failures so far %d; pull-back letters %d; memo hits %d, misses %d" % (
                ib + 1, len(blocks), time.time() - t0, len(fails), C.eng.nlet, C.eng.nhit, C.eng.nmiss))
    E.log("RESULT %s own exact certificate, sample part %d of %d:" % (case, part, k))
    for kk, v in sorted(st.items()):
        E.log("   %8d  %s" % (v, kk))
    E.log("blocks with any failure: %d" % len(fails))
    E.log("blocks SKIPPED by the time budget: %d %s" % (len(skipped), skipped))
    for f in fails[:100]:
        E.log("   %s" % (f,))
    import json
    import gzip
    od = os.path.join(HERE, "R41_data")
    with gzip.open(os.path.join(od, "%s.json.gz" % out), "wt") as f:
        json.dump(dict(case=case, seed=seed, VS=VS, part=part, k=k, stat=dict(st), recs=recs, fails=fails, skipped=skipped,
                       fields="T V kind n b rank nrel stage a b c d nd2 e b=R39 same41 ncols".split()), f)
    E.log("wrote R41_data/%s.json.gz" % out)


if __name__ == "__main__":
    main()
