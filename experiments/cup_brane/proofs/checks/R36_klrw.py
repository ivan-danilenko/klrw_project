"""
R36 -- d^2 = 0 at the ELEMENT level in klrw (ground truth), on sampled (source, target) components of the deliverable
36_data/kosz_CASE.json.gz.  Own code: klrw reached only through alg.py (the project's thin interface); nothing from 36_*,
R26b_*, R32_* imported.

Elements are built in klrw over the polynomial parameter ring, ONE GENERATOR AT A TIME (the idempotent of a run of
length 2 as x_p psi_p, i.e. r_c g; then the letters of psi_d and psi_{w^U} -- bubble-sort words of MY Move, R36_lib), and
evaluated at r = t = u = 1 only at the end (evaluation is a ring map compatible with the KLRW basis, 01 Thm A.5(iv); the
extra factors r_c of the rescaled idempotents become 1).  For each sampled component:
      sum_y c_xy c_yz  Phi'_{TU} Phi'_{UV}   evaluated at 1   ==  0 ?
Also: every klrw arrow used, evaluated at 1 and read through MY polynomial representation, equals my Phi_TU (exact,
test polynomials); negative control: the first component with >= 2 non-vanishing 2-paths, one sign flipped, must be
non-zero.

    sage -python R36_klrw.py CASE NCOMP [--seed S] [--min-inv K]
"""
import os
import sys
import time
import random
from fractions import Fraction
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R36_lib as RL  # noqa: E402
from alg import Alg  # noqa: E402
from sage.all import QQ  # noqa: E402

T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


class KL:
    def __init__(self, case, st, A):
        self.st = st
        self.A = A                                    # R36_lib.Arrows (for the moves / words)
        self.alg = Alg(list(RL.CT[case]), RL.state_text(st[0]), base=QQ)
        names = [str(g) for g in self.alg.D.gens()]
        self.names = names
        self.pidx = [i for i, nm in enumerate(names) if not nm.startswith("x_")]
        self.didx = [i for i, nm in enumerate(names) if nm.startswith("x_")]
        self.phi = {}
        self.nmul = 0

    def gprime(self, s):
        """r-rescaled idempotent: prod over runs of length 2 of x_p psi_p (p the left strand of the run)"""
        txt = RL.state_text(s)
        el = self.alg.e(txt)
        for (c, p0, ln) in RL.runs(s):
            if ln == 2:
                el = el * self.alg.dot(txt, p0 + 1) * self.alg.x(txt, p0 + 1)
                self.nmul += 2
        return el

    def letters(self, el, s, word):
        for i in word:
            el = el * self.alg.x(RL.state_text(s), i)
            self.nmul += 1
            s = RL.apply_word_state(s, [i])
        return el, s

    def Phi(self, T, U):
        if (T, U) not in self.phi:
            M = self.A.move(T, U)
            el = self.gprime(self.st[T])
            el, s1 = self.letters(el, self.st[T], M.wd)
            el, s2 = self.letters(el, s1, M.ww)
            assert s2 == self.st[U]
            el = el * self.gprime(self.st[U])
            self.phi[(T, U)] = el
        return self.phi[(T, U)]

    def at_one(self, el):
        """{(right state text, word, dot exponents): QQ} at parameters 1"""
        out = defaultdict(lambda: QQ(0))
        for b, poly in el:
            for exp, c in poly.dict().items():
                key = (str(b.right_state()), tuple(b.word()), tuple(exp[i] for i in self.didx))
                out[key] += QQ(c)
        return {k: v for k, v in out.items() if v}

    def to_json(self, el, s):
        """at parameters 1, as json terms for R36_lib.Arrows.act_json (dots named x_c_n at the LEFT state)"""
        out = []
        for b, poly in el:
            rs = " ".join(("W%d" % nd.node) if nd.is_framing() else str(nd.node) for nd in b.right_state())
            acc = defaultdict(lambda: QQ(0))
            for exp, c in poly.dict().items():
                acc[tuple(exp[i] for i in self.didx)] += QQ(c)
            for de, c in acc.items():
                if c:
                    out.append(dict(right_state=rs, word=list(b.word()),
                                    dots={self.names[self.didx[j]]: int(e) for j, e in enumerate(de) if e},
                                    coeff=str(c)))
        return out


def main():
    case = sys.argv[1]
    ncomp = int(sys.argv[2])
    seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 36036
    min_inv = int(sys.argv[sys.argv.index("--min-inv") + 1]) if "--min-inv" in sys.argv else ncomp // 2
    ty = RL.jload(os.path.join(RL.DATA36, "types_%s.json.gz" % case))
    st = [RL.parse_state(x) for x in ty["states"]]
    kz = RL.jload(os.path.join(RL.DATA36, "kosz_%s.json.gz" % case))
    A = RL.Arrows(case, st)
    summ = kz["summands"]
    outs = defaultdict(list)
    for (src, tgt, c, T, U) in kz["components"]:
        outs[src].append((tgt, Fraction(c), T, U))
    rnd = random.Random(seed)
    srcs = [x for x in range(len(summ)) if summ[x][1] >= 2]
    rnd.shuffle(srcs)
    chosen = []          # (x, z, {U: coeff}, has_inv)
    n_inv = 0
    for x in srcs:
        if len(chosen) >= ncomp:
            break
        T = summ[x][0]
        acc = defaultdict(lambda: defaultdict(Fraction))
        for (y, c1, _, U) in outs[x]:
            for (z, c2, _, V) in outs[y]:
                acc[z][U] += c1 * c2
        zs = sorted(acc)
        rnd.shuffle(zs)
        for z in zs[:3]:
            V = summ[z][0]
            vec = {U: c for U, c in acc[z].items() if c}
            if not vec:
                continue
            inv = any(A.move(T, U).ncc or A.move(U, V).ncc for U in vec)
            need_inv = (min_inv - n_inv) >= (ncomp - len(chosen))
            if need_inv and not inv:
                continue
            chosen.append((x, z, vec, inv))
            n_inv += inv
            if len(chosen) >= ncomp:
                break
    log("%s: %d components chosen (%d through an arrow with a same-colour inversion), %d 2-paths" % (
        case, len(chosen), n_inv, sum(len(v) for _, _, v, _ in chosen)))
    K = KL(case, st, A)
    stat = Counter()
    ctl_done = False
    checked_arrows = set()
    for n_, (x, z, vec, inv) in enumerate(chosen):
        T, V = summ[x][0], summ[z][0]
        tot = defaultdict(lambda: QQ(0))
        prods = {}
        for U, c in vec.items():
            for pair in ((T, U), (U, V)):
                if pair not in checked_arrows:
                    js = K.to_json(K.Phi(*pair), st[pair[0]])
                    tp = RL.test_polys(st[pair[0]])
                    ok = all(A.act_json(f, st[pair[0]], js) == A.act(f, *pair) for f in tp)
                    stat["klrw arrow at 1 = my Phi (my representation)" if ok else "KLRW ARROW != MY PHI"] += 1
                    checked_arrows.add(pair)
            p = K.at_one(K.Phi(T, U) * K.Phi(U, V))
            K.nmul += 1
            prods[U] = p
            for k, v in p.items():
                tot[k] += QQ(c) * v
        zero = not any(tot.values())
        stat["d^2 component = 0 in klrw (exact, parameters 1)" if zero else "d^2 component NON-ZERO in klrw"] += 1
        if inv:
            stat["... of which through an inversion arrow, = 0" if zero else "... inversion arrow, NON-ZERO"] += 1
        if not ctl_done:
            nz = [U for U in vec if prods[U]]
            if len(nz) >= 2:
                tot2 = defaultdict(lambda: QQ(0))
                for U, c in vec.items():
                    for k, v in prods[U].items():
                        tot2[k] += QQ(c) * (-1 if U == nz[0] else 1) * v
                stat["control (one sign flipped) detected" if any(tot2.values()) else "CONTROL NOT DETECTED"] += 1
                ctl_done = True
        if len(K.phi) > 400:
            K.phi.clear()
        if n_ % 25 == 24:
            log("   %d / %d components; %s; klrw multiplications %d" % (n_ + 1, len(chosen), dict(stat), K.nmul))
    log("RESULT %s klrw: %d components (%d through inversion arrows); %s" % (case, len(chosen), n_inv, dict(stat)))


if __name__ == "__main__":
    main()
