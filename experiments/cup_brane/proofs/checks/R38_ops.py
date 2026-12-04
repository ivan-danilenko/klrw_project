"""
R38 -- tests of 38 Lemmas 38.0/38.1, Theorem 38.2, Prop. 38.7, the conclusion of Theorem 38.4, and the triangularity of
37's matrix N, with the referee's own numeric polynomial representation (R38_lib, validated against klrw in
R38_validate.py) and own double-coset code (R38_lib, validated in R38_selftest.py).  Arithmetic modulo the prime
p = 2^61 - 1 (R38_lib.PR): ranks mod p are lower bounds of ranks over Q, so "rank = number of elements" certifies
independence (parameters 1 for the certificates); formula checks are made at random points and, with --params, at
random parameter values.

MODES
  self CASE N   : N whole types (first state of each class of 26_data/iso_CASE.json.gz; N = 0: all), every self double
                  coset D != S_s with delta = 2, Psi_D = g_s psi_d psi_{w^s} g_s (bubble-sort words):
                  (L1) every class of the operator of Psi_D on M_s lies in a double coset D' with d' <= d (Bruhat);
                  (L2) the coefficient of the class [d] is r^{f} top(d) / e_K (38 Lemma 38.1(a));
                  (B)  the class-coefficient vectors of {e_1(R) g_s} u {Psi_D} at one point have rank #runs + #{delta=2}
                       (Theorem 38.2: a basis -- with 32 Lemma 32.0's dimension);
                  (I)  the identity components of these elements at #+4 points have full rank (Theorem 38.4's
                       conclusion; parameters 1; certificate); recorded separately at states where (HI) fails, if any.
                  controls: (n1) top(d) with the opposite sign of the same-colour factors (detected iff ncc odd);
                  (n2) e_K omitted (detected iff f > 0); (n3) how many Psi_D have classes outside D (non-vacuity of
                  the triangularity); (n4) the rank code with one row duplicated must drop by one.
  pairs CASE N  : N random pairs (s, t) of random states (not whole, mostly not neighbours), EVERY double coset D: s -> t
                  (all delta, with and without same-colour inversions): (L1), (L2), Phi_D != 0 (Prop. 38.7), and the
                  coefficient of f^d in the operator of psi_d alone = top(d) for two reduced words (Lemma 38.0(b));
                  controls (n1), (n2).
  offdiag CASE N: N random pairs of whole classes (T != V): 37's matrix N = (c_{D'}(Psi_D)) over the delta = 2 cosets
                  s_T -> s_V: zero unless d' <= d (Bruhat), diagonal non-zero; det N != 0.

    python3 R38_ops.py MODE CASE N [--seed S] [--params] [--maxcos M]
"""
import os
import sys
import time
import gzip
import json
import random
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R38_lib as L  # noqa: E402
PR = L.PR
T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


def rand_state(cs, rnd):
    letters = []
    for c, m in sorted(cs.content.items()):
        letters += [c] * m
    letters += [0, 0]
    rnd.shuffle(letters)
    rp = [p for p, a in enumerate(letters) if a == 0]
    letters[rp[0]], letters[rp[1]] = cs.reds
    return tuple(letters)


def check_pushpull(cs, s, t, D, par, P, st, tag, words=False):
    """(L1), (L2), Phi != 0, controls; returns the class operator (dict) of Psi_D on M_s at P"""
    d = D["d"]
    sc, gens = L.pushpull_mod(s, t, d, par)
    op = L.classes_mod(s, L.op_mod(s, gens, [P], par, sc))
    k = L.ncc(s, d)
    kind = "ncc>0" if k else "ncc=0"
    # (L1)
    ok1 = True
    outside = False
    for pi in op:
        dm = L.run_minimal_of(s, t, pi)
        if dm != tuple(d):
            outside = True
        if not L.bruhat_leq(dm, d):
            ok1 = False
    st["%s (L1) support in double cosets <= D (%s): %s" % (tag, kind, "yes" if ok1 else "NO")] += 1
    if outside:
        st["%s (n3) Psi_D has classes outside D (%s)" % (tag, kind)] += 1
    # (L2)
    top = L.top_mod(s, d, P, par)
    e, rf = L.eK_rf_mod(s, t, d, P, par)
    want = rf * top % PR * L.inv_mod(e) % PR
    got = op.get(tuple(d), [0])[0]
    st["%s (L2) coefficient of [d] = r^f top(d)/e_K (%s): %s" % (tag, kind, "yes" if got == want else "NO")] += 1
    # (L2full) the whole D-part: class [v o d] has coefficient r^f (top(d)/e_K)(P o v), v in S_t sending each block
    # d(K) increasingly onto pi(K) (pi the class representative, increasing on the source runs)
    okf = True
    nD = 0
    for pi, val in op.items():
        if L.run_minimal_of(s, t, pi) != tuple(d):
            continue
        nD += 1
        v = list(range(len(t)))
        for p in range(len(s)):
            v[d[p]] = pi[p]
        Pv = [P[v[q]] for q in range(len(t))]
        e2, rf2 = L.eK_rf_mod(s, t, d, Pv, par)
        w2 = rf2 * L.top_mod(s, d, Pv, par) % PR * L.inv_mod(e2) % PR
        if w2 != val[0]:
            okf = False
    st["%s (L2full) every class [v o d] of D has coefficient r^f v(top(d)/e_K) (%s): %s" % (
        tag, kind, "yes" if okf else "NO")] += 1
    if nD > 1:
        st["%s (L2full) non-vacuous (several classes in D)" % tag] += 1
    st["%s Phi_D != 0 (%s): %s" % (tag, kind, "yes" if op else "NO")] += 1
    bad1 = rf * L.top_mod(s, d, P, par, flip_same=True) % PR * L.inv_mod(e) % PR
    st["%s (n1) flipped same-colour sign: %s (ncc %s)" % (
        tag, "detected" if bad1 != got else "not detected", "odd" if k % 2 else "even")] += 1
    if e != 1:
        st["%s (n2) e_K omitted: %s" % (tag, "detected" if rf * top % PR != got else "not detected")] += 1
    if words:
        for nm, wf in (("bubble", L.bubble_word), ("right-insert", L.right_insert_word)):
            wd = wf(d)
            o = L.op_mod(s, [("psi", j) for j in wd], [P], par)
            ok = o.get(tuple(d), [0])[0] == top
            st["%s Lemma 38.0(b) coefficient of f^d in psi_d = top(d), %s word (%s): %s" % (
                tag, nm, kind, "yes" if ok else "NO")] += 1
    return op


def mode_self(cs, name, N, rnd, keep, maxcos):
    z = json.load(gzip.open(os.path.join(HERE, "26_data", "iso_%s.json.gz" % name), "rt"))
    cl = z["classes"]
    idx = list(range(len(cl)))
    if N and N < len(idx):
        idx = sorted(rnd.sample(idx, N))
    st = Counter()
    for j, i in enumerate(idx):
        s = L.parse(cl[i][0])
        cos = [D for D in L.double_cosets(cs.adj, s, s) if D["delta"] == 2]
        if maxcos and len(cos) > maxcos:
            st["types skipped (more than %d delta=2 cosets)" % maxcos] += 1
            continue
        st["types"] += 1
        hi = all(all(D["d"][D["d"][p]] == p for p in range(len(s))) for D in cos)
        par = L.ParamsMod(cs, rnd, ones=not keep)
        P = L.rand_point_mod(len(s), rnd)
        rows = {}
        for D in cos:
            st["delta=2 cosets"] += 1
            rows[D["d"]] = check_pushpull(cs, s, s, D, par, P, st, "self")
        # (B) class vectors at several points (concatenated)
        rr = [(p0, ln) for (_, p0, ln) in L.runs(s)]
        ident = tuple(range(len(s)))
        mB = len(rr) + 2
        PsB = [P] + [L.rand_point_mod(len(s), rnd) for _ in range(mB - 1)]
        vecs = [{ident: [sum(Pt[p] for p in range(p0, p0 + ln)) % PR for Pt in PsB]} for (p0, ln) in rr]
        for D in cos:
            sc, gens = L.pushpull_mod(s, s, D["d"], par)
            vecs.append(L.classes_mod(s, L.op_mod(s, gens, PsB, par, sc)))
        keys = sorted(set(k for v in vecs for k in v))
        M = [[x for k in keys for x in v.get(k, [0] * mB)] for v in vecs]
        rk = L.modp_rank(M, PR)
        st["(B) class vectors of {e_1(R)g} u {Psi_D} independent (rank = #runs + #delta2): %s" % (
            "yes" if rk == len(vecs) else "NO")] += 1
        # (I) identity components at parameters 1, several points
        par1 = L.ParamsMod(cs, ones=True)
        m = len(vecs) + 4
        Ps = [L.rand_point_mod(len(s), rnd) for _ in range(m)]
        Irows = [[sum(Pt[p] for p in range(p0, p0 + ln)) % PR for Pt in Ps] for (p0, ln) in rr]
        for D in cos:
            sc, gens = L.pushpull_mod(s, s, D["d"], par1)
            op = L.classes_mod(s, L.op_mod(s, gens, Ps, par1, sc))
            Irows.append(op.get(ident, [0] * m))
        rk = L.modp_rank(Irows, PR)
        tag = "(HI) holds" if hi else "(HI) FAILS"
        st["(I) rank(Id) = #runs + #delta2 [%s]: %s" % (tag, "yes" if rk == len(Irows) else "NO")] += 1
        if Irows:
            rk2 = L.modp_rank(Irows + [Irows[-1]], PR)
            st["(n4) duplicated row lowers the rank: %s" % ("yes" if rk2 == rk else "NO")] += 1
        if (j + 1) % 50 == 0:
            log("%d types" % (j + 1))
    return st


def mode_pairs(cs, name, N, rnd, keep, maxcos):
    st = Counter()
    for it in range(N):
        s, t = rand_state(cs, rnd), rand_state(cs, rnd)
        cos = L.double_cosets(cs.adj, s, t)
        if maxcos and len(cos) > maxcos:
            cos = rnd.sample(cos, maxcos)
            st["pairs with cosets sampled (more than %d)" % maxcos] += 1
        st["pairs"] += 1
        par = L.ParamsMod(cs, rnd, ones=not keep)
        P = L.rand_point_mod(len(s), rnd)
        for D in cos:
            st["cosets"] += 1
            st["cosets with delta %s" % ("<= 0" if D["delta"] <= 0 else "1" if D["delta"] == 1 else
                                         "2" if D["delta"] == 2 else ">= 3")] += 1
            check_pushpull(cs, s, t, D, par, P, st, "pair", words=True)
        if (it + 1) % 20 == 0:
            log("%d pairs" % (it + 1))
    return st


def mode_offdiag(cs, name, N, rnd, keep, maxcos):
    z = json.load(gzip.open(os.path.join(HERE, "26_data", "iso_%s.json.gz" % name), "rt"))
    cl = z["classes"]
    st = Counter()
    done = 0
    tries = 0
    while done < N and tries < 50 * N:
        tries += 1
        i, j = rnd.sample(range(len(cl)), 2)
        s, t = L.parse(cl[i][0]), L.parse(cl[j][0])
        cos = L.double_cosets(cs.adj, s, t)
        if min(D["delta"] for D in cos) < 1:
            st["pairs skipped: some delta <= 0"] += 1
            continue
        D2 = [D for D in cos if D["delta"] == 2]
        if len(D2) < 2 or (maxcos and len(D2) > maxcos):
            continue
        done += 1
        st["pairs with b >= 2"] += 1
        st["delta=2 cosets"] += len(D2)
        par = L.ParamsMod(cs, rnd, ones=not keep)
        P = L.rand_point_mod(len(s), rnd)
        Nm = []
        for D in D2:
            sc, gens = L.pushpull_mod(s, t, D["d"], par)
            op = L.classes_mod(s, L.op_mod(s, gens, [P], par, sc))
            Nm.append([op.get(tuple(D2[k]["d"]), [0])[0] for k in range(len(D2))])
        tri = True
        offzero = 0
        for a in range(len(D2)):
            for b in range(len(D2)):
                if a != b and Nm[a][b] != 0:
                    offzero += 1
                    if not L.bruhat_leq(D2[b]["d"], D2[a]["d"]):
                        tri = False
        diag = all(Nm[a][a] != 0 for a in range(len(D2)))
        st["N[D][D'] != 0 only if d' <= d: %s" % ("yes" if tri else "NO")] += 1
        st["diagonal non-zero: %s" % ("yes" if diag else "NO")] += 1
        st["det N != 0 (rank mod p): %s" % ("yes" if L.modp_rank(Nm, PR) == len(D2) else "NO")] += 1
        if offzero:
            st["(n3) pairs where N is not diagonal"] += 1
            st["(n3) non-zero off-diagonal entries"] += offzero
        if any(L.ncc(s, D["d"]) for D in D2):
            st["pairs with a delta=2 coset with same-colour inversions"] += 1
    return st


def main():
    mode, name, N = sys.argv[1], sys.argv[2], int(sys.argv[3])
    seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 3838
    maxcos = int(sys.argv[sys.argv.index("--maxcos") + 1]) if "--maxcos" in sys.argv else 0
    keep = "--params" in sys.argv
    rnd = random.Random(seed)
    cs = L.case(name)
    log("# %s %s N=%d seed=%d params=%s maxcos=%d" % (mode, name, N, seed, "random" if keep else "1", maxcos))
    st = {"self": mode_self, "pairs": mode_pairs, "offdiag": mode_offdiag}[mode](cs, name, N, rnd, keep, maxcos)
    log("RESULT %s %s" % (mode, name))
    for k, v in sorted(st.items()):
        print("   %s: %d" % (k, v))


if __name__ == "__main__":
    main()
