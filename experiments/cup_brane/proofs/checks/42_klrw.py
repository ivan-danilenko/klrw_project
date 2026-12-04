"""
42 -- exact checks in klrw (the ground truth; over Q[params^{+-1}], parameters kept as Laurent exponents, read at 1 where
needed), D_6 omega_6 (17 strands) and other cases:
  run4   : the run-4 divided-power idempotent e_4 = r^-6 x^3 x^2 x psi_{w_0} (42 §1) in random states with a run of length
           4: e_4 != 0, e_4 * e_4 = e_4 exactly; two reduced words of w_0 give the same element; the product over all runs
           g_s is idempotent; control: the dot exponents (3,2,0,1) instead of (3,2,1,0) do not give an idempotent;
  pp     : push-pulls Phi_D = psi_d psi_{w^t} g_t into run-4 states, built in klrw generator by generator; the klrw normal
           form, evaluated in the walker engine (42_lib), equals the walker's value of the word product (classes on M_s at
           the base points) -- an end-to-end check of the walker including the run-4 idempotent; control: one term
           dropped from the normal form is detected.
The klrw wrapper Lau is COPIED from R26b_d2.py (via 39_klrw.py; SHA-256 of R26b_d2.py printed at run time); klrw is
reached through checks/alg.py (read-only).

    sage -python 42_klrw.py run4 N [--seed S]
    sage -python 42_klrw.py pp N [--seed S]
    sage -python 42_klrw.py idem N [--from 42_data/idem_D6_w6_sample.json.gz]
    sage -python 42_klrw.py rel N [--from 42_data/rel_D6_w6_pilot.json.gz]
"""
import os
import sys
import json
import time
import random
import hashlib
import importlib
from collections import defaultdict, Counter
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("42_lib")
from alg import Alg  # noqa: E402
from sage.all import QQ  # noqa: E402
P = L.P


class Lau:
    """copy of R26b_d2.Lau (through 39_klrw.Lau): elements {(braid, dot-exponents): {param-exponents: QQ}}"""

    def __init__(self, ct, word):
        self.A = Alg(ct, word.replace("V", ""), base=QQ)
        self.K = self.A.K
        self.D = self.A.D
        self.names = [str(g) for g in self.D.gens()]
        self.gen = dict(zip(self.names, self.D.gens()))
        self.PI = [i for i, nm in enumerate(self.names) if not nm.startswith("x_")]
        self.DI = [i for i, nm in enumerate(self.names) if nm.startswith("x_")]
        self.PN = [self.names[i] for i in self.PI]
        self.DN = [self.names[i] for i in self.DI]
        self.pc = {}
        self.nprod = 0
        self.statecache = {}

    def st(self, text):
        if text not in self.statecache:
            self.statecache[text] = self.A.state(text.replace("V", ""))
        return self.statecache[text]

    def parse(self, terms):
        out = defaultdict(lambda: defaultdict(lambda: QQ(0)))
        for t in terms:
            b = self.K.KLRWBraid._element_constructor_(self.st(t["right_state"]), tuple(t["word"]))
            de = tuple(int(t["dots"].get(nm, 0)) for nm in self.DN)
            pe = tuple(int(t["laurent"].get(nm, 0)) for nm in self.PN)
            out[(b, de)][pe] += QQ(t["coeff"])
        return self.clean(out)

    @staticmethod
    def clean(x):
        return {k: {p: c for p, c in v.items() if c} for k, v in x.items() if any(c for c in v.values())}

    def dmono(self, de):
        m = self.D.one()
        for nm, e in zip(self.DN, de):
            if e:
                m *= self.gen[nm] ** e
        return m

    def bprod(self, k1, k2):
        key = (k1, k2)
        r = self.pc.get(key)
        if r is None:
            (b1, d1), (b2, d2) = k1, k2
            if b1.right_state() != b2.left_state():
                r = []
            else:
                z = self.K.term(b1, self.dmono(d1)) * self.K.term(b2, self.dmono(d2))
                self.nprod += 1
                r = []
                for b, poly in z:
                    for exp, c in poly.dict().items():
                        r.append(((b, tuple(exp[i] for i in self.DI)), tuple(exp[i] for i in self.PI), QQ(c)))
                if self.nprod % 400 == 0:
                    self.clear_klrw()
            if len(self.pc) > 200000:
                self.pc.clear()
            self.pc[key] = r
        return r

    def clear_klrw(self):
        K = self.K
        for f in (lambda: K.product_on_basis.clear_cache(), lambda: K.right_base_action._act_on_bases_.clear_cache()):
            try:
                f()
            except Exception:
                pass

    def mul(self, x, y):
        out = defaultdict(lambda: defaultdict(lambda: QQ(0)))
        for k1, P1 in x.items():
            for k2, P2 in y.items():
                for k, pe, c in self.bprod(k1, k2):
                    for p1, c1 in P1.items():
                        for p2, c2 in P2.items():
                            out[k][tuple(a + b + e for a, b, e in zip(pe, p1, p2))] += c * c1 * c2
        return self.clean(out)

    def lin(self, *pairs):
        out = defaultdict(lambda: defaultdict(lambda: QQ(0)))
        for c, x in pairs:
            for k, Pp in x.items():
                for p, v in Pp.items():
                    out[k][p] += QQ(c) * v
        return self.clean(out)

    def is_zero(self, x):
        return not x


def json_state(st):
    return " ".join(("W%d" % nd.node) if nd.is_framing() else ("V%d" % nd.node) for nd in st)


class Builder:
    """elements built generator by generator in klrw (letters one at a time)"""

    def __init__(self, ct, cover_text):
        self.L = Lau(list(ct), cover_text)

    def unit(self, s):
        return self.L.parse([dict(right_state=L.state_text(s), word=[], dots={}, coeff="1", laurent={})])

    def dots(self, s, de, laurent=None, coeff="1"):
        """the monomial of dots {position: exponent} on the state s"""
        dn = {}
        cnt = defaultdict(int)
        for p, a in enumerate(s):
            if a > 0:
                cnt[a] += 1
                dn[p] = "x_%d_%d" % (a, cnt[a])
        return self.L.parse([dict(right_state=L.state_text(s), word=[], dots={dn[p]: e for p, e in de.items() if e},
                                  coeff=coeff, laurent=laurent or {})])

    def letters(self, s, word, x):
        for i in word:
            t = L.swap(s, i)
            x = self.L.mul(x, self.L.parse([{"right_state": L.state_text(t), "word": [i], "dots": {}, "coeff": "1",
                                              "laurent": {}}]))
            s = t
        return x, s

    def run_idem(self, s, c, p0, ln, word=None, expo=None):
        """r_c^{-l(w_0)} x^delta psi_{w_0} on the run (c, p0, ln) of s"""
        expo = expo or [ln - 1 - m for m in range(ln)]
        w0 = word or [p0 + x for x in L.W0WORD[ln]]
        x = self.dots(s, {p0 + m: expo[m] for m in range(ln)}, laurent={"r_%d" % c: -(ln * (ln - 1) // 2)})
        x, t = self.letters(s, w0, x)
        assert t == s
        return x

    def gdiv(self, s):
        x = self.unit(s)
        for (c, p0, ln) in L.runs(s):
            if ln > 1:
                x = self.L.mul(x, self.run_idem(s, c, p0, ln))
        return x

    def pp(self, s, t, d, left_g=True):
        x = self.gdiv(s) if left_g else self.unit(s)
        x, s1 = self.letters(s, L.bubble(d), x)
        assert s1 == t
        x, s2 = self.letters(t, L.bubble(L.block_reversal(t, d, s)), x)
        return self.L.mul(x, self.gdiv(t))

    def to_json(self, x):
        out = []
        for (b, de), Pp in x.items():
            for pe, c in Pp.items():
                out.append(dict(right_state=json_state(b.right_state()), word=list(b.word()),
                                dots={nm: int(e) for nm, e in zip(self.L.DN, de) if e}, coeff=str(c),
                                laurent={nm: int(e) for nm, e in zip(self.L.PN, pe) if e}))
        return out


def sdict(S):
    H, V = S
    return {int(h): tuple(int(x) for x in v) for h, v in zip(H, V) if v.any()}


def walk_json(E, s, terms):
    """walker value (base points) of a klrw element given as json terms with left state s, parameters 1: final walker
    state (sum over terms of coefficient * dots * word)"""
    dp = {}
    cnt = defaultdict(int)
    for p, a in enumerate(s):
        if a > 0:
            cnt[a] += 1
            dp["x_%d_%d" % (a, cnt[a])] = p
    parts = []
    for tm in terms:
        S = E.start()
        S = E.word(S, s, tm["word"])
        assert L.state_text(L.RL.apply_word_state(s, tm["word"])) == tm["right_state"].replace("V", "")
        for nm, e in tm["dots"].items():
            S = E.dot(S, s, dp[nm], int(e))
        parts.append((L.fr_mod(Fraction(str(tm["coeff"]))), S))
    return E.lin(*parts)


def main():
    a = sys.argv[1:]
    # klrw's product recurses once per crossing of a braid word; the 2-cycles of D blocks at D_6 omega_6 exceed the
    # default limit of 1000 (log 42_logs/klrw_rel_D6_w6_pilot_FAILED_recursion.log)
    sys.setrecursionlimit(20000)
    mode, n = a[0], int(a[1])
    seed = int(a[a.index("--seed") + 1]) if "--seed" in a else 42
    case = a[a.index("--case") + 1] if "--case" in a else "D6_w6"
    rnd = random.Random(seed)
    src = open(os.path.join(HERE, "R26b_d2.py"), "rb").read()
    L.log("Lau copied from R26b_d2.py (current SHA-256 %s)" % hashlib.sha256(src).hexdigest())
    C = L.Case(case, Q=4, seed=42)
    E = C.E
    B = Builder(C.ct, L.state_text(C.st[C.cover]))
    L.log("%s: klrw algebra built (%d strands)" % (case, len(C.st[0])))
    st = Counter()
    t0 = time.time()
    r4 = [T for T in range(C.nW) if any(ln == 4 for _, _, ln in L.runs(C.st[T]))]
    L.log("%d of %d whole states have a run of length 4" % (len(r4), C.nW))
    if mode == "run4":
        for T in rnd.sample(r4, min(n, len(r4))):
            s = C.st[T]
            for (c, p0, ln) in L.runs(s):
                if ln != 4:
                    continue
                e = B.run_idem(s, c, p0, ln)
                ee = B.L.mul(e, e)
                st["e_4 != 0: %s" % bool(e)] += 1
                st["e_4 * e_4 = e_4 exactly: %s" % (B.L.lin((1, ee), (-1, e)) == {})] += 1
                e2 = B.run_idem(s, c, p0, ln, word=[p0 + x for x in (1, 2, 3, 1, 2, 1)])
                st["second reduced word of w_0 (s1 s2 s3 s1 s2 s1) gives the same element: %s" % (
                    B.L.lin((1, e), (-1, e2)) == {})] += 1
                bad = B.run_idem(s, c, p0, ln, expo=[3, 2, 0, 1])
                st["control (dot exponents 3,2,0,1): not idempotent: %s" % (
                    B.L.lin((1, B.L.mul(bad, bad)), (-1, bad)) != {})] += 1
                # walker: the operator of e_4 on V_s at the base points equals the walker's g-factor, and is idempotent
                Sk = walk_json(E, s, B.to_json(B.L.lin((1, e))))
                Sww = E.word(E.start(), s, [p0 + x for x in L.W0WORD[4]])
                for m in range(3):
                    Sww = E.dot(Sww, s, p0 + m, 3 - m)
                same = sdict(Sk) == sdict(Sww)
                st["walker operator of e_4 (V_s, base points) = klrw element's: %s" % same] += 1
            g = B.gdiv(s)
            st["g_s (all runs) idempotent exactly: %s" % (B.L.lin((1, B.L.mul(g, g)), (-1, g)) == {})] += 1
            B.L.pc.clear()
            B.L.clear_klrw()
            L.log("  type %d %s done (%.0f s): %s" % (T, L.state_text(s), time.time() - t0, dict(st)))
    elif mode == "pp":
        # push-pulls whose target has a run of length 4: random whole arrows U -> T into such states, and random
        # delta <= 2 cosets between such states and their neighbours
        arr = [(U, T) for T in r4 for U in C.inn[T] if C.whole[U]]
        for (U, T) in rnd.sample(arr, min(n, len(arr))):
            s, t = C.st[U], C.st[T]
            cos = [c for c in L.cosets(E.adj, s, t) if c["delta"] <= 2]
            c = rnd.choice(cos)
            inv = L.ncc_of(s, c["d"]) > 0
            x = B.pp(s, t, c["d"], left_g=False)
            Sk = walk_json(E, s, B.to_json(x))
            Sw = E.pp(E.start(), s, t, c["d"])
            ck, cw = E.classes(Sk, s), E.classes(Sw, s)
            ok = set(ck) == set(cw) and all((ck[k] == cw[k]).all() for k in ck)
            st["push-pull into a run-4 state (delta %d, %s inversion): klrw normal form = walker: %s" % (
                c["delta"], "with" if inv else "no", ok)] += 1
            st["klrw element != 0: %s" % bool(x)] += 1
            if len(x) >= 2 and st["control done"] == 0:
                k0 = next(iter(x))
                x2 = {k: v for k, v in x.items() if k != k0}
                ck2 = E.classes(walk_json(E, s, B.to_json(x2)), s)
                st["control (one klrw term dropped) detected: %s" % (not (set(ck2) == set(cw) and all(
                    (ck2[k] == cw[k]).all() for k in ck2)))] += 1
                st["control done"] += 1
            B.L.pc.clear()
            B.L.clear_klrw()
            L.log("  arrow %d -> %d (%d terms, %.0f s): %s" % (U, T, len(x), time.time() - t0, dict(st)))
    elif mode == "idem":
        # complement idempotents of 42_idem (Theorem 42.2), coefficients computed at parameters 1: build
        # g = sum_D gamma_D Phi_D (Phi_D = g_x psi_d psi_{w^x} g_x) in klrw, specialise the parameters to 1 (a ring
        # homomorphism), and check exactly: g != 0, g g = g, g_x g = g = g g_x, g b = 0 for the delta = 0 push-pull b to
        # the state of a whole summand (Theorem 42.2(c)); control: one coefficient changed -> g g != g.
        src = a[a.index("--from") + 1] if "--from" in a else os.path.join(L.DATA, "idem_D6_w6_sample.json.gz")
        rows = [r for r in L.jload(src)["rows"] if r.get("gamma")]
        dec = L.jload(os.path.join(L.DATA, "decomp_D6_w6.json.gz"))["rows"]
        if "--recut" in a:
            # the K > 0 types cut at their new state x' (42_recut.py): state and decomposition of P'_x'
            rc = json.load(open(os.path.join(L.DATA, "recut_D6_w6.json")))["rows"]
            for T, r in rc.items():
                if r["yi"]:
                    C.st[int(T)] = L.parse_state(r["state"])
                    dec[T] = dict(K=0, cls="recut (K > 0 source; new state x')", dec=r["dec"])
            rows = [r for r in rows if str(r["T"]) in rc]
            pick = sorted(rows, key=lambda r: r["n0"])[:n]
        else:
            mult = [r for r in rows if dec[str(r["T"])]["cls"].startswith("degree 0, a mult")]
            free = [r for r in rows if not dec[str(r["T"])]["cls"].startswith("degree 0, a mult")]
            mult.sort(key=lambda r: r["n0"])
            free.sort(key=lambda r: r["n0"])
            pick = mult[:max(1, n // 2)] + free[:n - max(1, n // 2)]
        z = tuple(0 for _ in B.L.PN)

        def one(x):
            out = defaultdict(lambda: QQ(0))
            for k, Pp in x.items():
                for pe, c in Pp.items():
                    out[k] += c
            return {k: {z: c} for k, c in out.items() if c}

        def mul1(x, y):
            return one(B.L.mul(x, y))
        for r in pick:
            T = r["T"]
            x = C.st[T]
            cls = dec[str(T)]["cls"]
            t1 = time.time()
            Ph = [one(B.pp(x, x, d, left_g=True)) for d in r["ds"]]
            gam = [Fraction(g) for g in r["gamma"]]
            g = one(B.L.lin(*[(QQ(str(c)), ph) for c, ph in zip(gam, Ph) if c]))
            st["[%s] g != 0" % cls] += int(bool(g))
            gg = mul1(g, g)
            st["[%s] g g = g exactly (parameters 1)" % cls] += int(B.L.lin((1, gg), (-1, g)) == {})
            gx = one(B.gdiv(x))
            st["[%s] g_x g = g = g g_x exactly" % cls] += int(B.L.lin((1, mul1(gx, g)), (-1, g)) == {} and
                                                             B.L.lin((1, mul1(g, gx)), (-1, g)) == {})
            Ws = [int(W) for W, p in dec[str(T)]["dec"].items() if int(W) < C.nW]
            if Ws:
                t = C.st[Ws[0]]
                c0 = [c for c in L.cosets(E.adj, x, t) if c["delta"] == 0]
                b = one(B.pp(x, t, c0[0]["d"], left_g=True))
                st["[%s] g b = 0 exactly (b: the delta = 0 push-pull to a whole summand's state)" % cls] += int(
                    mul1(g, b) == {})
                st["[%s] b != 0" % cls] += int(bool(b))
            j = next(i for i, c in enumerate(gam) if c)
            gam2 = list(gam)
            gam2[j] += 12345
            g2 = one(B.L.lin(*[(QQ(str(c)), ph) for c, ph in zip(gam2, Ph) if c]))
            st["[%s] control (one coefficient + 12345): g g != g" % cls] += int(B.L.lin((1, mul1(g2, g2)), (-1, g2)) != {})
            st["[%s] types" % cls] += 1
            B.L.pc.clear()
            B.L.clear_klrw()
            L.log("  type %d (n0 = %d, %s, %d klrw terms, %.0f s): %s" % (T, r["n0"], cls, len(g), time.time() - t1,
                                                                         dict(st)))
    elif mode == "rel":
        # relation blocks of a 42_rel run, exactly in klrw at parameters 1: every stored relation row r of the block
        # gives sum_U r_U Z_TU Z_UV == 0 (Z = the arrow elements of the run: push-pulls; complement ends g_T Phi g_U
        # with the run's idempotent coefficients); control: one coefficient of the row changed -> non-zero.
        src = a[a.index("--from") + 1] if "--from" in a else os.path.join(L.DATA, "rel_D6_w6_pilot.json.gz")
        if "--recut" in a:
            for T, r in json.load(open(os.path.join(L.DATA, "recut_D6_w6.json")))["rows"].items():
                if r["yi"]:
                    C.st[int(T)] = L.parse_state(r["state"])
        arrd, idem, res = {}, {}, {}
        for f in src.split(","):          # several parts of one run (same seeds, disjoint first types) may be merged
            R = L.jload(f)
            meta = R["meta"]
            arrd.update({tuple(int(v) for v in kk.split(",")): d for kk, d in meta["arrows"].items()})
            idem.update({int(T): g for T, g in meta["idem"].items()})
            res.update(R["res"])
        L.log("rel: %d blocks from %s" % (len(res), src))
        z = tuple(0 for _ in B.L.PN)

        def one(x):
            out = defaultdict(lambda: QQ(0))
            for k, Pp in x.items():
                for pe, c in Pp.items():
                    out[k] += c
            return {k: {z: c} for k, c in out.items() if c}
        gcache = {}

        def gel(T):
            if T not in gcache:
                x = C.st[T]
                g = idem[T]
                gcache[T] = one(B.L.lin(*[(QQ(str(Fraction(c))), one(B.pp(x, x, d, left_g=True)))
                                          for c, d in zip(g["gamma"], g["ds"]) if Fraction(c)]))
            return gcache[T]

        def Zel(T, U):
            x = one(B.pp(C.st[T], C.st[U], arrd[(T, U)], left_g=True))
            if not C.whole[T]:
                x = one(B.L.mul(gel(T), x))
            if not C.whole[U]:
                x = one(B.L.mul(x, gel(U)))
            return x
        want = {"W": n // 3, "C": n - 2 * (n // 3), "D": n // 3}
        cand = defaultdict(list)
        for key, rec in res.items():
            # only blocks whose own checks hold (later files override earlier ones: reruns of D / T = V blocks last)
            # and, for an informative control, 0 < #relations < k (with #relations = k every 2-path is 0 by itself)
            if rec["r"] and rec.get("cert") is not False and rec.get("idsame") is not False and \
                    len(rec["r"]) < len(rec["m"]):
                cand[rec["k"]].append((len(rec["m"]), key))
        for kind, m in want.items():
            # blocks with at most 6 middles (D blocks have about out-degree many: the smallest 3 * m of them)
            small = sorted(cand[kind])
            kmax = int(a[a.index("--kmax") + 1]) if "--kmax" in a else 6
            keys = [key for kk, key in small if kk <= kmax] if kind != "D" else [key for kk, key in small[:3 * m]]
            L.log("rel: %s blocks with relations: %d; candidates for the check: %d (k = %s)" % (
                kind, len(small), len(keys), sorted(set(len(res[x]["m"]) for x in keys))))
            for key in rnd.sample(sorted(keys), min(m, len(keys))):
                T, V = (int(v) for v in key.split(","))
                rec = res[key]
                t1 = time.time()
                paths = {U: one(B.L.mul(Zel(T, U), Zel(U, V))) for U in rec["m"]}
                ok = True
                for row in rec["r"]:
                    tot = one(B.L.lin(*[(QQ(str(Fraction(c))), paths[U]) for c, U in zip(row, rec["m"]) if Fraction(c)]))
                    ok = ok and tot == {}
                st["%s: every relation row vanishes exactly in klrw (parameters 1): %s" % (kind, ok)] += 1
                row = [Fraction(c) for c in rec["r"][0]]
                j = next(i for i, c in enumerate(row) if c)
                row[j] += 1
                tot = one(B.L.lin(*[(QQ(str(c)), paths[U]) for c, U in zip(row, rec["m"]) if c]))
                st["%s: control (one coefficient + 1) does not vanish: %s" % (kind, tot != {})] += 1
                B.L.pc.clear()
                B.L.clear_klrw()
                L.log("  block %s (%s, k = %d, %d relations, %.0f s): %s" % (key, kind, len(rec["m"]), len(rec["r"]),
                                                                           time.time() - t1, dict(st)))
    L.log("RESULT %s %s:" % (case, mode))
    for k, v in sorted(st.items()):
        L.log("   %6d  %s" % (v, k))


if __name__ == "__main__":
    main()
