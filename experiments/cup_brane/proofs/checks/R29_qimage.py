#!/usr/bin/env python3
"""
R29 Part 1(d) / Part 3: a canonical-basis test that scales -- cyclotomic projections on the quantum side.

For a minuscule (or zero) weight lam0, q = q_{lam0} : VV_0 = (f (x) V(omega) (x) V(omega*))_0 -> W := (V(lam0) (x) V(omega)
(x) V(omega*))_{lam0},  y (x) w |-> y v_{lam0} (x) w.  Facts used (30 §§1.3-1.4, 3-4):
 (Q1) q maps the standard basis S = B(inf) (x) B(omega) (x) B(omega*) into S_W u {0}  (Lusztig 14.4.11: b^- v_lam0 is in
      B(lam0) or 0; restated in Fang-He, as used by 30 Lemma 30.4);
 (Q2) q(m_s) = the state vector of W_{lam0} s (computed here, R29_lib.Quantum) and Lusztig's Psi_W fixes these, so q Psi =
      Psi_W q (both antilinear, the m_s span).
Hence for b in B_0 (= the classes [P'_T], 30 Thm 30.1): q(b) is either 0 or the canonical basis element of W with leading
pure tensor q(e_b), and the non-zero images are in bijection with S_W.  NO computation of B_W or of Psi_W is needed: a
Psi_W-invariant vector (any palindromic combination of state vectors) lying in e + v^{-1} Z[v^{-1}] S_W IS the canonical
basis element of label e (uniqueness).  So, for each class x of a family:  q(x) = 0, or q(x) has all coefficients in
Z[v^{-1}] with exactly one constant term, equal to 1 -- and these leading terms must be distinct and exhaust S_W.
A family that is not B_0 fails this whenever an error survives q (e.g. x = b + b' with q(b), q(b') != 0).

Also (Part 3(c)): the invariant vector  x' = sum_lam (-q)^{ht(lam - w0 omega)} v_lam0 (x) v_lam (x) v'_{-lam}  = q((-q)^N x)
is expanded in the surviving images; by 30 Cor. 30.10(c) the coefficient of q(b_T) is E_T(-q) for the (unique) T with
that image (q(b_T) != 0), so the Ext polynomials of the surviving types are obtained from the quantum group alone and
compared with front 29's terms (h <= 10) / 26's terms.
    python3 R29_qimage.py CASE FAMILY.json[.gz] K0 [K0 ...] [--terms TERMSFILE] [--controls]
"""
import sys, os, time, json, gzip, random
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from R29_lib import Case, Quantum, load_family, cb_check, padd, pmul

T0 = time.time()
def log(*a):
    import resource
    print("[%7.1fs]" % (time.time() - T0), *a, "{%.2f GB}" % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30), flush=True)

termsfile = None
argv = list(sys.argv[1:])
if "--terms" in argv:
    i = argv.index("--terms")
    termsfile = argv[i + 1]
    del argv[i:i + 2]
args = [a for a in argv if not a.startswith("--")]
name, fampath = args[0], args[1]
k0s = [tuple(int(y) for y in x.split("+")) if "+" in x else int(x) for x in args[2:]]
controls = "--controls" in sys.argv
case = Case(name)
fam, kind = load_family(case, fampath)
log(name, "classes", len(fam), "kinds", {k: kind.count(k) for k in set(kind)})

ext = None
if termsfile:
    d = json.load(gzip.open(termsfile, "rt")) if termsfile.endswith(".gz") else json.load(open(termsfile))
    ext = d["ext"]
    log("terms file", termsfile, "levels", len(ext[0]), "cover_type", d.get("cover_type"))

summary = {}
for k0 in k0s:
    Q = Quantum(case, k0)
    SW = Q.target_basis()
    imgs, stat = {}, {}
    for T, x in enumerate(fam):
        y = Q.class_vector(x)
        st, lead = cb_check(y)
        stat[T] = (st, lead)
        if y:
            imgs[T] = y
    from collections import Counter
    cnt = Counter(v[0] for v in stat.values())
    leads = [stat[T][1] for T in imgs if stat[T][0].startswith("cb")]
    dup = len(leads) - len(set(leads))
    missing = set(SW) - set(leads)
    extra = set(leads) - set(SW)
    fails = [T for T in imgs if not stat[T][0].startswith("cb")]
    log("left reds %s: target weight space dim %d; statuses %s; surviving classes %d; duplicate leads %d; "
        "target tensors not hit %d; leads outside target %d; failures %s" % (
            k0, len(SW), dict(cnt), len(imgs), dup, len(missing), len(extra), fails[:10]))
    surv = sorted(imgs)
    byk = Counter(kind[T] for T in surv)
    log("   surviving by kind:", dict(byk), " surviving of the last 160 indices:",
        sum(1 for T in surv if T >= len(fam) - 160) if name == "D6_w6" else "-")
    summary[k0] = {"target_dim": len(SW), "statuses": dict(cnt), "surviving": surv, "dup": dup,
                   "missing": len(missing), "fails": fails}
    if name == "D6_w6" and k0 == 0:
        for T in (17033, 32805):
            log("   p_0(b_%d) =" % T, {b: v for b, v in imgs.get(T, {}).items()} or 0)
        lowest = (0, case.V1.lowest(), 0)   # (V(lam0) index, V(omega) index, V(omega*) index)
        log("   v_{w0 omega} (x) v'_{omega*} is the tensor", lowest)
    # ---------------------------------------------------------------- negative controls
    if controls:
        rng = random.Random(str(k0))
        good = [T for T in surv if stat[T][0].startswith("cb")]
        ok_det = 0
        trials = 0
        for _ in range(min(50, len(good) * (len(good) - 1) // 2)):
            a, b = rng.sample(good, 2)
            z = {}
            for bb, c in list(imgs[a].items()) + list(imgs[b].items()):
                z[bb] = padd(z.get(bb, {}), c)
            st, _ = cb_check({bb: c for bb, c in z.items() if c})
            trials += 1
            ok_det += (not st.startswith("cb"))
        # complements' source states (m_s = b_U + sum c_T b_T): detected if >= 2 summands survive
        src_fail, src_tot = 0, 0
        for T in surv:
            if kind[T] != "whole":
                s = max(fam[T], key=lambda s: fam[T][s].get(0, 0))       # the source state has coefficient +1
                y = Q.class_vector({s: {0: 1}})
                st, _ = cb_check(y)
                src_tot += 1
                src_fail += (not st.startswith("cb"))
        log("   controls: sums of two surviving classes detected %d/%d; source states of surviving non-whole classes "
            "failing %d/%d (expected to fail when another summand survives)" % (ok_det, trials, src_fail, src_tot))
    # ---------------------------------------------------------------- invariant vector and Ext polynomials
    if ext is not None or "--inv" in sys.argv:
        N = case.nblack
        V1, V2 = case.V1, case.V2
        xinv = {}
        for a, g in enumerate(V1.gammas):
            gp = tuple(case.nu[j] - g[j] for j in range(len(g)))
            if gp in V2.idx:
                m = N - sum(g)                      # ht(lam - w0 omega)
                xinv[tuple(0 for _ in Q.V0s) + (a, V2.idx[gp])] = {-m: (-1) ** m}         # (-q)^m = (-1)^m v^-m
        good = {stat[T][1]: T for T in surv if stat[T][0].startswith("cb")}
        # solve x' = sum_T a_T q(b_T) q-adically: a += (lead coordinates of the residual), residual -= sum d_T q(b_T);
        # q(b_T) = lead_T + v^-1 Z[v^-1](...), so the lead coordinates gain one power of v^-1 per round.
        TR = -(2 * N + 2)
        r = {e: dict(c) for e, c in xinv.items()}
        a = {}
        for it in range(2 * N + 6):
            dd = {good[e]: c for e, c in r.items() if e in good and c}
            if not dd:
                break
            for T, c in dd.items():
                a[T] = padd(a.get(T, {}), c)
                for bb, cc in imgs[T].items():
                    r[bb] = {k: v for k, v in padd(r.get(bb, {}), pmul(c, cc), -1).items() if k >= TR}
            r = {e: c for e, c in r.items() if c}
        a = {T: c for T, c in a.items() if c}
        if r:
            log("   !! residual of the invariant vector not zero (outside the span of the images?):", list(r.items())[:3])
        log("   invariant vector: %d surviving types with non-zero coefficient (iterations %d)" % (len(a), it))
        agree, disagree, rows = 0, 0, []
        for T, c in sorted(a.items()):
            # c in v; E_T(-q) = c  ->  E_T(t) coefficient at t^h = (-1)^h [q^h] c = (-1)^h [v^-h] c
            Eq = [(-1) ** h * c.get(-h, 0) for h in range(0, 2 * N + 1)]
            if any(k > 0 for k in c) or any(x < 0 for x in Eq):
                log("   !! type %d has non-polynomial / negative Ext from the quantum side: %s" % (T, c))
            rows.append((T, Eq))
            if ext is not None:
                H = len(ext[T])
                if Eq[:H] == list(ext[T]):
                    agree += 1
                else:
                    disagree += 1
                    if disagree <= 10:
                        log("   DISAGREE type %d (%s): quantum %s vs terms file %s" % (T, kind[T], Eq[:H], ext[T]))
        if ext is not None:
            # types whose image survives but have zero coefficient: terms file must be zero there too
            zero_ok = sum(1 for T in surv if T not in a and not any(ext[T]))
            zero_bad = [T for T in surv if T not in a and any(ext[T])]
            log("   Ext of surviving types, quantum side vs terms file (h <= %d): agree %d, disagree %d; zero both %d, "
                "zero only on the quantum side %s" % (len(ext[0]) - 1, agree, disagree, zero_ok, zero_bad[:10]))
        cover_rows = [r for r in rows if r[1][0] == 1]
        for T, Eq in cover_rows:
            log("   type with constant term (the cover): %d (%s), E(t) coefficients h=0..%d: %s" % (T, kind[T], 2 * N, Eq))
        summary[k0]["ext_rows"] = rows
os.makedirs(os.path.join(HERE, "R29_data"), exist_ok=True)
json.dump({str(k): v for k, v in summary.items()},
          open(os.path.join(HERE, "R29_data/qimage_%s%s.json" % (name, "_" + "_".join(str(k).replace(" ", "") for k in k0s) if len(k0s) < 4 or any(isinstance(k, tuple) for k in k0s) else "")), "w"), default=str)
log("done")
