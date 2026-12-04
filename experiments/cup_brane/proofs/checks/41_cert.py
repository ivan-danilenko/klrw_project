"""
41 -- THE EXACT CERTIFICATE (Lemma 41.1 of 41_exact_certificate.md) for every relation block (T, V) of a case, for the
first types T in a range.

For a block with middles U_1 < ... < U_n (2-paths P_U = Z_TU Z_UV, Z the explicit elements of front 39: push-pulls,
complement idempotents of 35 Thm 35.2' with the recorded cosets and scalars, Rule SHORT's coset), the stored relation
rows R~ (39_data/rel_CASE.json.gz, or --rel FILE), and b = [q^2]C'_TV (39_data/cartan_CASE.json.gz):
  M  = the matrix of the class coefficients of the operators of the P_U on M_{x_T} at a finite set of INTEGER points,
       computed EXACTLY (41_lib.XEng: Python integers, no modulus);
  (a) rank lower bound: rank of M modulo the prime 2^61 - 1 (or of a random projection of M mod 2^31 - 1), which is
      <= rank_Q M;  CERTIFIED if it is >= b;
  (b) every row mu of R~ satisfies mu M = 0 EXACTLY (integer arithmetic);
  (c) dim R~ = n - b (rank of R~ over Q, exact) -- for the equality R~ = R.
  Lemma 41.1: (a) + (b) => every row of R~ is a true relation (R~ subset R); with (c), R~ = R.
Points: off-diagonal blocks -- the base point of Q1 value sets (default 1), first factor on its full G-orbit (needed to
compose), second factor at the base point; if (a) fails there: the base points of the QD value sets; if it still fails:
all points of the QD orbits (full composition).  Diagonal blocks (T = V) -- all classes at all points of QD orbits
(default 8; the identity class of a 2-cycle carries a linear form in the run sums whose colour-symmetric part is
constant on an orbit, so several orbits are needed).
Complement idempotents: 41_idem.py's exact pickles (PARTS/<case>_G_<tag>/), or built here (exactly) if missing.

    python3 41_cert.py CASE --types a:b [--Q1 1] [--QD 8] [--rel FILE] [--pred FILE] [--ctl-flip] [--ctl-plusP]
Output: PARTS/<case>_cert[_TAG]/<a>_<b>.json.gz (per-block records) and the log (counts; every failure printed).
"""
import os
import sys
import time
import pickle
import random
import importlib
from fractions import Fraction
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("41_lib")


class Gstore:
    """exact complement idempotents of one engine: pickles PARTS/<case>_G_<tag>/<T>.pkl, else built (and saved)"""

    def __init__(self, E, C, tag, idem, maxn=300):
        self.E, self.C, self.tag, self.idem = E, C, tag, idem
        self.dir = os.path.join(L.PARTS, "%s_G_%s" % (C.case, tag))
        os.makedirs(self.dir, exist_ok=True)
        self.c = {}
        self.maxn = maxn
        self.built = Counter()

    def __call__(self, T):
        if T in self.c:
            return self.c[T]
        p = os.path.join(self.dir, "%d.pkl" % T)
        if os.path.exists(p):
            with open(p, "rb") as f:
                rec = pickle.load(f)
            G = L.Op(rec["d"], rec["den"])
        else:
            dec = L.decompose(self.C, T)
            G, chk = L.build_G(self.E, self.C, T, self, dec, self.idem[T]["info"])
            for k, v in chk.items():
                self.built["%s: %s" % ("lambda exact" if k.startswith("lam") else k, v)] += 1
            if not all(chk.values()):
                L.log("IDEMPOTENT CHECK FAILED at type %d: %s" % (T, chk))
            tmp = p + ".tmp%d" % os.getpid()      # one temporary name per process: concurrent builders do not collide
            with open(tmp, "wb") as f:
                pickle.dump(dict(d=G.d, den=G.den, chk=chk), f, protocol=4)
            os.replace(tmp, p)
        if len(self.c) >= self.maxn:
            self.c.clear()
        self.c[T] = G
        return G


def points(C, Q1, QD):
    V1 = L.make_points(sorted(C.cc), C.cc, Q1, "A")
    VD = L.make_points(sorted(C.cc), C.cc, QD, "B")
    return V1, VD


def rows_of(ops, keys=None):
    """exact rows of several Ops (class coefficients at the points; any array shape): numerators as flat lists of
    Python ints over the union of keys, and the denominators"""
    if keys is None:
        keys = sorted(set(k for A in ops for k in A.d))
    size = next((v.size for A in ops for v in A.d.values()), 0)
    rows = []
    for A in ops:
        r = []
        for k in keys:
            v = A.d.get(k)
            r.extend([0] * size if v is None else [int(x) for x in v.flat])
        rows.append(r)
    return rows, [A.den for A in ops]


def vanish_exact(rows, dens, Us, relrows, flip=None):
    """for every relation row mu (list of (U, Fraction)): sum_U mu_U rows[U]/dens[U] == 0 exactly?  -> list of bools"""
    ui = {U: i for i, U in enumerate(Us)}
    out = []
    for ir, row in enumerate(relrows):
        D = 1
        for U, c in row:
            D = L.lcm(D, dens[ui[U]] * c.denominator)
        acc = None
        for U, c in row:
            i = ui[U]
            if flip is not None and flip == (ir, U):
                c = flip_value(c)
            f = c.numerator * (D // (dens[i] * c.denominator))
            v = np.array(rows[i], dtype=object) * f
            acc = v if acc is None else acc + v
        out.append(acc is None or not L.nz(acc))
    return out


FLIPMODE = {"mode": None}


def flip_value(c):
    if FLIPMODE["mode"] == "neg":
        return -c
    if FLIPMODE["mode"] == "plusP":
        return c + L.P31
    return c


rank_lower = L.rank_lower


def main():
    a = sys.argv[1:]
    case = a[0]
    lo, hi = (int(x) for x in a[a.index("--types") + 1].split(":"))
    Q1 = int(a[a.index("--Q1") + 1]) if "--Q1" in a else 1
    QD = int(a[a.index("--QD") + 1]) if "--QD" in a else 8
    tag = a[a.index("--tag") + 1] if "--tag" in a else ""
    if "--pred" in a:
        L.print_pred(a[a.index("--pred") + 1])
    relp = a[a.index("--rel") + 1] if "--rel" in a else os.path.join(L.DATA39, "rel_%s.json.gz" % case)
    ctl_flip = "--ctl-flip" in a
    ctl_plusP = "--ctl-plusP" in a
    FLIPMODE["mode"] = "neg" if ctl_flip else ("plusP" if ctl_plusP else None)
    C = L.CaseData(case)
    hi = min(hi, C.n)
    arr = L.load_arrow_table(case)
    assert set(arr) == C.aset, "arrow table does not match the arrow list"
    idem = {r["T"]: r for r in L.jload(os.path.join(L.DATA39, "idem_%s.json.gz" % case))["rows"]} if C.n > C.nW else {}
    L.log("relations: %s (SHA-256 %s)" % (relp, L.sha(relp)))
    rel = L.jload(relp)
    V1, VD = points(C, Q1, QD)
    E1 = L.XEng(case, C.cc, V1)
    ED = L.XEng(case, C.cc, VD)
    L.log("%s: types %d..%d of %d (%d complements), |G| = %d; points (exact integers) Q1 = %d: %s; QD = %d: %s; L = %d, %d"
          % (case, lo, hi, C.n, C.n - C.nW, E1.nG, Q1, V1, QD, VD, E1.L, ED.L))
    G1 = Gstore(E1, C, "A%d" % Q1, idem)
    GD = Gstore(ED, C, "B%d" % QD, idem, maxn=50)
    rnd = random.Random(4141 + lo)
    cache1 = L.LRU(40000)
    cacheD = L.LRU(4000)
    st = Counter()
    recs = []
    fails = []
    flipped = [False]
    t0 = time.time()

    def Z1(T, U):
        return L.arrow_op(E1, C, T, U, arr[(T, U)][0], G1)

    def Zb1(U, V):
        z = cache1.get2((U, V))
        if z is None:
            z = E1.base(Z1(U, V))
            cache1.put((U, V), z)
        return z

    def ZD(T, U):
        return L.arrow_op(ED, C, T, U, arr[(T, U)][0], GD)

    def ZbD(U, V):
        z = cacheD.get2((U, V))
        if z is None:
            z = ED.base(ZD(U, V))
            cacheD.put((U, V), z)
        return z

    for T in range(lo, hi):
        s = C.st[T]
        A1 = {U: Z1(T, U) for U in C.out[T]}
        AD = {}

        def ad(U):
            if U not in AD:
                AD[U] = ZD(T, U)
            return AD[U]
        mids = defaultdict(list)
        for U in C.out[T]:
            for V in C.out[U]:
                mids[V].append(U)
        for V in sorted(mids):
            Us = sorted(mids[V])
            key = "%d,%d" % (T, V)
            assert [int(u) for u in rel["mids"][key]] == Us, ("middles differ", key)
            relrows = [[(int(U), Fraction(c)) for U, c in row] for row in rel["rel"].get(key, [])]
            n = len(Us)
            b = C.c2.get((T, V), 0)
            kind = "D" if (T == V and C.whole[T]) else ("W" if (C.whole[T] and C.whole[V]) else "C")
            if T == V:
                kind = kind + "diag" if kind == "C" else kind
            flip = None
            if (ctl_flip or ctl_plusP) and not flipped[0] and any(len(r) >= 2 for r in relrows) and b > 0:
                ir = next(i for i, r in enumerate(relrows) if len(r) >= 2)
                flip = (ir, relrows[ir][1][0])
                flipped[0] = True
                L.log("CONTROL (%s): block %s, relation %d, the coefficient of the 2-path through %d changed" % (
                    FLIPMODE["mode"], key, ir, flip[1]))
            stage = None
            rk = -1
            van = None
            if T != V:
                ops = [E1.comp_base(A1[U], Zb1(U, V), s) for U in Us]
                rows, dens = rows_of(ops)
                rk = rank_lower(rows, b, rnd)
                van = vanish_exact(rows, dens, Us, relrows, flip)
                stage = "base points of %d value set(s)" % Q1
                if rk < b:
                    ops = [ED.comp_base(ad(U), ZbD(U, V), s) for U in Us]
                    rows, dens = rows_of(ops)
                    rk = rank_lower(rows, b, rnd)
                    van = vanish_exact(rows, dens, Us, relrows, flip)
                    stage = "base points of %d value sets" % QD
                if rk < b:
                    ops = [ED.sym(ED.comp(ad(U), ZD(U, V)), s) for U in Us]
                    rows, dens = rows_of(ops)
                    rk = rank_lower(rows, b, rnd)
                    van = vanish_exact(rows, dens, Us, relrows, flip)
                    stage = "all points of %d orbits" % QD
            else:
                ops = [ED.sym(ED.comp(ad(U), ZD(U, T)), s) for U in Us]
                rows, dens = rows_of(ops)
                rk = rank_lower(rows, b, rnd)
                van = vanish_exact(rows, dens, Us, relrows, flip)
                stage = "all points of %d orbits" % QD
            nrel = len(relrows)
            if nrel:
                ui = {U: i for i, U in enumerate(Us)}
                dense = [[Fraction(0)] * n for _ in relrows]
                for i, row in enumerate(relrows):
                    for U, c in row:
                        dense[i][ui[U]] = c
                rrel = L.rank_frac(dense)
            else:
                rrel = 0
            cert_a = rk >= b
            cert_b = all(van)
            cert_c = (rrel == nrel == n - b)
            st["%s: blocks" % kind] += 1
            st["%s: (a) rank lower bound >= b at the %s" % (kind, stage)] += int(cert_a)
            st["%s: (a) rank lower bound > b (IMPOSSIBLE if dim B_2 = b)" % kind] += int(rk > b)
            st["%s: (b) every relation row vanishes exactly" % kind] += int(cert_b)
            st["%s: (c) dim R~ = n - b (rows independent)" % kind] += int(cert_c)
            st["%s: CERTIFIED R~ subset R (a)+(b)" % kind] += int(cert_a and cert_b)
            st["%s: CERTIFIED R~ = R (a)+(b)+(c)" % kind] += int(cert_a and cert_b and cert_c)
            st["%s: relation rows" % kind] += nrel
            st["%s: 2-paths" % kind] += n
            if b == 0:
                st["%s: blocks with b = 0" % kind] += 1
            recs.append((T, V, kind, n, b, rk, nrel, int(cert_a), int(cert_b), int(cert_c)))
            if not (cert_a and cert_b and cert_c) or rk > b:
                fails.append((T, V, kind, n, b, rk, nrel, cert_a, cert_b, cert_c, [i for i, x in enumerate(van) if not x]))
                if len(fails) <= 30:
                    L.log("  NOT CERTIFIED: block %s kind %s n %d b %d rank>=%d nrel %d (a)%s (b)%s (c)%s failing rows %s"
                          % (key, kind, n, b, rk, nrel, cert_a, cert_b, cert_c, fails[-1][-1]))
        if (T - lo + 1) % 25 == 0 or T + 1 == hi:
            el = time.time() - t0
            L.log("  types %d..%d done (%d blocks, %.1f s, %.3f s/type); not certified so far: %d" % (
                lo, T + 1, len(recs), el, el / (T - lo + 1), len(fails)))
    for k, v in sorted(G1.built.items()) + sorted(GD.built.items()):
        st["idempotents built in this run: %s" % k] += v
    L.log("RESULT %s certificate types %d..%d%s:" % (case, lo, hi, " CONTROL %s" % FLIPMODE["mode"]
                                                    if FLIPMODE["mode"] else ""))
    for k, v in sorted(st.items()):
        L.log("   %9d  %s" % (v, k))
    L.log("NOT CERTIFIED: %d blocks" % len(fails))
    for f in fails[:200]:
        L.log("   %s" % (f,))
    od = os.path.join(L.PARTS, "%s_cert%s" % (case, ("_" + tag) if tag else ""))
    os.makedirs(od, exist_ok=True)
    L.jdump(dict(case=case, lo=lo, hi=hi, Q1=Q1, QD=QD, V1=V1, VD=VD, rel=relp, rel_sha=L.sha(relp), stat=dict(st),
                 fields="T V kind n b rank_lower nrel a b c".split(), recs=recs, fails=[list(map(str, f)) for f in fails]),
            os.path.join(od, "%d_%d.json.gz" % (lo, hi)))
    L.log("wrote %s" % os.path.join(od, "%d_%d.json.gz" % (lo, hi)))


if __name__ == "__main__":
    main()
