"""
36 -- [after R36, R10 (optional item); NEW material, not refereed] transport of the D_6 w_1 complex along the rescaling
isomorphism F_p : A_1 -> A_p (CONVENTIONS §1; statement and hand proof in 36_end_to_end.md, §6' "Every point with
non-zero parameters": Prop. 36.6, Cor. 36.7, Remark 36.8).  F_p:  e(s) -> e(s),  x_{q,s} -> lam_{s_q} x_{q,s},  psi_{i,s} -> nu(s_i, s_{i+1}) psi_{i,s}  with
   lam_root = 1, lam_{c'} = lam_c t_{c'c} / t_{cc'} along the edges of the tree (root = colour 1);
   nu(c, c)  = mu_c = 1 / (lam_c r_c);
   nu(a, b)  = A_ab = lam_a / t_ab  if a ~ b, a < b;      nu(a, b) = 1 if a ~ b, a > b;
   nu(k, W_k) = B_k = lam_k / u_k  (black k left of a red strand of colour k);    nu = 1 otherwise.
Then F_p(g'_T) = g_T^(p) and F_p(Phi'_TU) = m_TU(p) Phi_TU^(p), m_TU = product of nu over the letters of the words of
psi_d and psi_{w^U} (36_lib.PhiData), each at the state reached.  The transported complex X^(p) has the summands of
36_data/kosz_CASE.json.gz and the components  c * m_TU(p) * Phi_TU^(p).

TEST (klrw, R26b's Laurent wrapper as in 36_klrw.py: klrw products of parameter-free basis terms with the parameter
monomials kept as exponents; Phi_TU built one generator at a time with the idempotents of the types file,
g_T = prod_runs r_c^{-1} x psi):  at NCOMP sampled (source x, target z) components of d^2 (at least MININV of them with a
2-path through an arrow whose move has a same-colour inversion),
   (i)  sum_y c_xy c_yz m_TU m_UV Phi_TU Phi_UV = 0 over Q[params^{+-1}]   (every Laurent coefficient; exact);
   (ii) the same evaluated at a random rational point p (all parameters non-zero; exact over Q).
Controls (must be detected): (c1) m = 1 (the complex of the deliverable read at p without transport): non-zero at p at
some components; (c2) in each component the first 2-path term that is non-zero at p negated; (c3) the edge ratio
inverted in lam (t_{cc'}/t_{c'c} instead of t_{c'c}/t_{cc'}).  Positive control (must hold, the split of A_{cc'} and B_k
between the two orientations is free): (c4) the other split nu(a, b) = A_ab if a > b, B_k on (W_k, k).
Also (0): the idempotents of the types file are prod_runs r_c^{-1} x_first psi (so F_p(g'_T) = g_T^(p)).

    sage -python 36_rescale.py CASE NCOMP [--min-inv K] [--seed S]
"""
import os
import sys
import time
import random
from fractions import Fraction
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import importlib  # noqa: E402
X = importlib.import_module("36_lib")
KL = importlib.import_module("36_klrw")
from sage.all import QQ  # noqa: E402
log = X.log


class Scal:
    """Laurent monomials (exponent tuples over the parameter names PN) of the rescaling scalars"""

    def __init__(self, PN, adj, cols, root, invert_ratio=False, other_split=False):
        self.PN = list(PN)
        self.ix = {nm: i for i, nm in enumerate(self.PN)}
        self.adj = adj
        self.other = other_split
        self.n = len(self.PN)
        lam = {root: self.one()}
        todo = [root]
        while todo:                                   # propagate from the root along the tree
            c = todo.pop()
            for (a, b) in adj:
                if a == c and b not in lam:
                    ratio = self.mono({"t_%d_%d" % (b, a): 1, "t_%d_%d" % (a, b): -1})
                    if invert_ratio:                  # control (c3)
                        ratio = self.inv(ratio)
                    lam[b] = self.mul(lam[c], ratio)
                    todo.append(b)
        assert set(lam) == set(cols), (lam, cols)
        self.lam = lam

    def one(self):
        return (0,) * self.n

    def mono(self, d):
        e = [0] * self.n
        for nm, k in d.items():
            e[self.ix[nm]] += k
        return tuple(e)

    @staticmethod
    def mul(a, b):
        return tuple(x + y for x, y in zip(a, b))

    @staticmethod
    def inv(a):
        return tuple(-x for x in a)

    def nu(self, a, b):
        """scalar of a crossing whose left strand (before the crossing) has label a, right strand label b
        (labels as in 36_lib: colour c > 0, red strand of colour k = -k)"""
        if a > 0 and b > 0:
            if a == b:
                return self.inv(self.mul(self.lam[a], self.mono({"r_%d" % a: 1})))            # mu_a = 1/(lam_a r_a)
            if (a, b) in self.adj:
                A = self.mul(self.lam[a], self.mono({"t_%d_%d" % (a, b): -1}))               # A_ab = lam_a / t_ab
                return A if ((a < b) != self.other) else self.one()
            return self.one()
        if a > 0 and b < 0 and a == -b and not self.other:
            return self.mul(self.lam[a], self.mono({"u_%d" % a: -1}))                         # B_k = lam_k / u_k
        if a < 0 and b > 0 and b == -a and self.other:
            return self.mul(self.lam[b], self.mono({"u_%d" % b: -1}))
        return self.one()

    def word(self, s, word):
        m = self.one()
        s = list(s)
        for i in word:
            m = self.mul(m, self.nu(s[i - 1], s[i]))
            s[i - 1], s[i] = s[i], s[i - 1]
        return m, tuple(s)


def ev(mono, pv):
    v = QQ(1)
    for e, x in zip(mono, pv):
        if e:
            v *= x ** e
    return v


def main():
    case = sys.argv[1]
    ncomp = int(sys.argv[2])
    min_inv = int(sys.argv[sys.argv.index("--min-inv") + 1]) if "--min-inv" in sys.argv else ncomp // 2
    seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 3610
    rnd = random.Random(seed)
    t0 = time.time()
    ty = X.jload(os.path.join(X.DATA, "types_%s.json.gz" % case))
    kz = X.jload(os.path.join(X.DATA, "kosz_%s.json.gz" % case))          # the deliverable, read only
    Kx = KL.K(case, ty)
    PN = Kx.L.PN
    adj = Kx.adj
    cols = sorted(set(a for a in Kx.st[0] if a > 0))
    reds = sorted(set(-a for a in Kx.st[0] if a < 0))
    log("%s: parameters of klrw %s; colours %s; red colours %s; edges %s" % (case, PN, cols, reds, sorted(adj)))
    # ---- (0) the idempotents are prod_runs r_c^{-1} x_first psi_first
    st0 = Counter()
    for T, terms in enumerate(ty["g_json"]):
        s = Kx.st[T]
        rr = X.runs(s)
        assert all(ln <= 2 for (_, _, ln) in rr), "runs of length > 2 not covered by this check"
        r2 = [(c, i) for (c, i, ln) in rr if ln == 2]
        if not r2:
            ok = (terms == [] or (len(terms) == 1 and terms[0]["word"] == [] and terms[0]["dots"] == {} and
                                  terms[0]["coeff"] == "1" and not terms[0]["laurent"]))
        else:
            t = terms[0] if len(terms) == 1 else None
            want_l = Counter("r_%d" % c for (c, i) in r2)
            ok = (t is not None and t["coeff"] == "1" and sorted(t["word"]) == sorted(i + 1 for (c, i) in r2) and
                  {k: -v for k, v in t["laurent"].items()} == dict(want_l) and sum(t["dots"].values()) == len(r2) and
                  Counter(int(nm.split("_")[1]) for nm in t["dots"]) == Counter(c for (c, i) in r2))
        st0["g_T = prod_runs r_c^-1 x psi (as F_p(g'_T) requires)" if ok else "g_T of another form"] += 1
    log("(0) idempotents of the types file: %s" % dict(st0))
    # ---- the random rational point p
    pv = []
    for nm in PN:
        while True:
            v = QQ(rnd.randint(1, 29) * rnd.choice((1, -1))) / QQ(rnd.randint(1, 29))
            if v not in (QQ(1), QQ(-1)):
                break
        pv.append(v)
    log("parameter point p: %s" % ", ".join("%s = %s" % (nm, v) for nm, v in zip(PN, pv)))
    S = Scal(PN, adj, cols, root=1)
    S3 = Scal(PN, adj, cols, root=1, invert_ratio=True)
    S4 = Scal(PN, adj, cols, root=1, other_split=True)
    log("lam_c at p: %s" % {c: ev(S.lam[c], pv) for c in cols})
    # ---- the complex, the components of d^2
    summ = kz["summands"]
    outs = defaultdict(list)
    for (s, t, c, T0, T1) in kz["components"]:
        outs[s].append((t, QQ(c), T0, T1))
    keys = []
    for x in range(len(summ)):
        if summ[x][1] < 2:
            continue
        for (y, c1, T, U) in outs[x]:
            for (z, c2, _, V) in outs[y]:
                keys.append((x, z))
    keys = sorted(set(keys))
    log("components (x, z) of d^2: %d" % len(keys))
    pdc = {}

    def pd(T, U):
        if (T, U) not in pdc:
            pdc[(T, U)] = X.PhiData(Kx.RL, Kx.rep, adj, Kx.st[T], Kx.st[U])
        return pdc[(T, U)]

    def mTU(Sc, T, U):
        d = pd(T, U)
        m1, s1 = Sc.word(Kx.st[T], d.wd)
        m2, s2 = Sc.word(s1, d.ww)
        assert s2 == Kx.st[U]
        return Sc.mul(m1, m2)

    def middles(x, z):
        out = []
        for (y, c1, T, U) in outs[x]:
            for (zz, c2, _, V) in outs[y]:
                if zz == z:
                    out.append((y, c1 * c2, T, U, V))
        return out
    order = list(range(len(keys)))
    rnd.shuffle(order)
    chosen, ninv = [], 0
    for i in order:
        x, z = keys[i]
        mids = middles(x, z)
        inv = any(pd(T, U).ncc or pd(U, V).ncc for (_, _, T, U, V) in mids)
        if inv and ninv < min_inv:
            chosen.append((x, z, mids, True))
            ninv += 1
        elif not inv and len(chosen) - ninv < ncomp - min_inv:
            chosen.append((x, z, mids, False))
        if len(chosen) >= ncomp:
            break
    log("sample: %d components, %d with a 2-path through an arrow with a same-colour inversion [%.0fs]" % (
        len(chosen), ninv, time.time() - t0))
    st = Counter()
    prodc = {}
    distinct_m = set()
    first_fail = []
    for n, (x, z, mids, inv) in enumerate(chosen):
        acc = defaultdict(lambda: defaultdict(lambda: QQ(0)))           # (i): Laurent
        vals, vals1, vals3, vals4 = [], [], [], []
        monos = set()
        for (y, cc, T, U, V) in mids:
            key = (T, U, V)
            if len(Kx.phi) > 2500:
                # 36_klrw.K.Phi clears its cache AFTER inserting once it exceeds 3000 entries and then looks the entry
                # up (KeyError); 36's own runs never reached 3000.  Work-around here; 36_klrw.py is not changed.
                Kx.phi.clear()
            if key not in prodc:
                prodc[key] = Kx.L.mul(Kx.Phi(T, U), Kx.Phi(U, V))
                if len(prodc) > 4000:
                    prodc.clear()
                    prodc[key] = Kx.L.mul(Kx.Phi(T, U), Kx.Phi(U, V))
            P = prodc[key]
            m = S.mul(mTU(S, T, U), mTU(S, U, V))
            monos.add(m)
            distinct_m.add(mTU(S, T, U))
            for k, Pk in P.items():
                for pe, c in Pk.items():
                    acc[k][S.mul(pe, m)] += cc * c
            Pp = {k: sum(c * ev(pe, pv) for pe, c in Pk.items()) for k, Pk in P.items()}     # the 2-path at p
            vals.append((cc * ev(m, pv), Pp))
            vals1.append((cc, Pp))
            vals3.append((cc * ev(S3.mul(mTU(S3, T, U), mTU(S3, U, V)), pv), Pp))
            vals4.append((cc * ev(S4.mul(mTU(S4, T, U), mTU(S4, U, V)), pv), Pp))

        def total(vs, flip=None):
            out = defaultdict(lambda: QQ(0))
            for j, (a, Pp) in enumerate(vs):
                sg = -1 if j == flip else 1
                for k, v in Pp.items():
                    out[k] += sg * a * v
            return any(out.values())
        lau_zero = not any(c for k, Pk in acc.items() for c in Pk.values())
        st["(i) = 0 over Q[params^+-1] (exact)" if lau_zero else "(i) NON-ZERO over the Laurent ring"] += 1
        nzp = total(vals)
        st["(ii) = 0 at p (exact)" if not nzp else "(ii) NON-ZERO at p"] += 1
        if inv:
            st["   ... of which through an inversion arrow, (i) and (ii) = 0" if (lau_zero and not nzp) else
               "   ... through an inversion arrow, NON-ZERO"] += 1
        if len(monos) > 1:
            st["   components whose 2-paths carry different monomials m_TU m_UV"] += 1
        if (not lau_zero or nzp) and len(first_fail) < 3:
            first_fail.append((x, z))
        st["(c1) m = 1 at p: detected (non-zero)" if total(vals1) else "(c1) m = 1 at p: zero"] += 1
        jflip = next((j for j, (a, Pp) in enumerate(vals) if a and any(Pp.values())), None)
        if jflip is None:
            st["(c2) skipped: every 2-path term is 0 at p"] += 1
        else:
            st["(c2) one term negated: detected" if total(vals, jflip) else "(c2) one term negated: NOT detected"] += 1
        st["(c3) inverted ratio: detected (non-zero)" if total(vals3) else "(c3) inverted ratio: zero"] += 1
        st["(c4) other split: = 0 (as it must)" if not total(vals4) else "(c4) other split: NON-ZERO"] += 1
        if n % 50 == 49:
            Kx.clear()
            log("   %d / %d components; %s [%.0fs, %.2f GB]" % (n + 1, len(chosen), dict(st), time.time() - t0,
                                                                X.rss_gb()))
    log("distinct monomials m_TU among the arrows met: %d; e.g. %s" % (
        len(distinct_m), ["*".join("%s^%d" % (nm, e) for nm, e in zip(PN, m) if e) or "1"
                          for m in sorted(distinct_m)[:6]]))
    ok = (st["(i) = 0 over Q[params^+-1] (exact)"] == len(chosen) and st["(ii) = 0 at p (exact)"] == len(chosen) and
          st["(c4) other split: = 0 (as it must)"] == len(chosen) and st["(c1) m = 1 at p: detected (non-zero)"] > 0
          and st["(c3) inverted ratio: detected (non-zero)"] > 0 and st["(c2) one term negated: NOT detected"] == 0)
    log("RESULT %s rescale: %d components (%d through inversion arrows); %s; failures %s; all as required: %s "
        "[%.0fs, %.2f GB]" % (case, len(chosen), ninv, dict(st), first_fail, ok, time.time() - t0, X.rss_gb()))


if __name__ == "__main__":
    main()
