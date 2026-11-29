"""
R18: Prop. 5.2 / Prop. 6.1 of 18 on whole adjacent steps, with own two-stack envelopes in the sign convention of
PROOFS Prop. 6:  d(x (x) y) = (-1)^{|y|} d_1 x (x) y + x (x) d_2 y  (d_1, d_2 the one-stack tree formulas), and
G = lambda G_AB + mu G_BC + G_BB,
    G_AB = (-1)^{|U_Y|} (R^X (x) 1) iota,  G_BC = iota (1 (x) R^Y),
    G_BB = lambda (-1)^{|U_Y|} (H^X (x) 1) iota + mu iota (1 (x) H^Y),   iota = (-1)^{|U cap J|},
lambda = beta/g, mu = -alpha/g; one-stack data from R18_rec.onestack (own (Div*) solutions, own recursion).
Checks D_{J'} G + G D_J = 0 at every source of S_{J'}; G(empty -> empty) != 0 and its bijections; controls.

    sage -python R18_assembly.py TYPE RANK NODE STEP [STEP ...]
"""
import sys, os, re, itertools
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from R18_lib import One, log, fs, L6  # noqa
import R18_rec as RC  # noqa
import importlib
L12 = importlib.import_module("12_lib")
from cupbrane import make_algebra  # noqa: E402
from klrw.framed_dynkin import NodeInFramedQuiver  # noqa: E402
from sage.rings.rational_field import QQ  # noqa: E402


class Env:
    """two-stack envelope: left word (red kL), right word (red kR); vertices (UL, UR)"""

    def __init__(self, ct, KL, kL, wl, kR, wr):
        self.KL, self.ct, self.kL, self.wl, self.kR, self.wr = KL, ct, kL, tuple(wl), kR, tuple(wr)
        self.OL = One(ct, kL, wl) if wl else None
        self.OR = One(ct, kR, wr) if wr else None
        self.States = KL.KLRWBraid.KLRWstate_set
        self.Braid = KL.KLRWBraid
        self.D = KL.base()
        self.verts = [(UL, UR) for UL in L6.subsets(len(wl)) for UR in L6.subsets(len(wr))]
        self._c = {}

    def labels_L(self, UL):
        return self.OL.lab(UL) if self.OL else ("W",)

    def labels_R(self, UR):
        return self.OR.lab(UR) if self.OR else ("W",)

    def state(self, V):
        UL, UR = V
        nodes = [NodeInFramedQuiver(self.kL, framing=True) if x == "W" else NodeInFramedQuiver(self.wl[x - 1])
                 for x in self.labels_L(UL)]
        nodes += [NodeInFramedQuiver(self.kR, framing=True) if x == "W" else NodeInFramedQuiver(self.wr[x - 1])
                  for x in self.labels_R(UR)]
        return self.States._element_constructor_(tuple(nodes))

    def e(self, V):
        return self.KL.idempotent(self.state(V))

    def conv(self, O, el, Vt, side):
        """one-stack element of O (left or right stack) -> combined algebra, target vertex Vt"""
        nL = len(self.wl) + 1
        cntL = defaultdict(int)
        for c in self.wl:
            cntL[c] += 1
        imgs = []
        for g in O.D.gens():
            name = str(g)
            mt = re.match(r"x_(\d+)_(\d+)$", name)
            if mt and side == "R":
                c, i = int(mt.group(1)), int(mt.group(2))
                name = "x_%d_%d" % (c, i + cntL[c])
            imgs.append(self.D(name))
        rs = self.state(Vt)
        out = self.KL.zero()
        for braid, coeff in el:
            wd = tuple(int(l) + (nL if side == "R" else 0) for l in braid.word())
            out += self.KL.term(self.Braid._element_constructor_(rs, wd), self.D(coeff(*imgs)))
        return out

    def d(self, V):
        if V in self._c:
            return self._c[V]
        UL, UR = V
        out = defaultdict(lambda: self.KL.zero())
        sg = -1 if len(UR) % 2 else 1
        if self.OL:
            for J, el in self.OL.d(UL).items():
                out[(J, UR)] += sg * self.conv(self.OL, el, (J, UR), "L")
        if self.OR:
            for J, el in self.OR.d(UR).items():
                out[(UL, J)] += self.conv(self.OR, el, (UL, J), "R")
        self._c[V] = {k: v for k, v in out.items() if not v.is_zero()}
        return self._c[V]


def run_step(t, n, k, i, controls=True):
    P = L12.Poset.minuscule(t, n, k)
    J, p = P.adjacent_steps()[i]
    Kp = frozenset(P.elems) - frozenset(J) - {p}
    J_ = [P.colour[q] for q in P.linext(J)]
    K_ = [P.colour[q] for q in reversed(P.linext(Kp))]
    c = P.colour[p]
    kL, kR = P.kL, P.kR
    ct = [t, n]
    log("%s%d w%d step %d: left J.p = %s (red %d), right K'.p = %s (red %d)"
        % (t, n, k, i, "".join(map(str, J_ + [c])), kL, "".join(map(str, K_ + [c])), kR))
    X = RC.onestack(t, n, kL, J_ + [c], "X")
    Y = RC.onestack(t, n, kR, K_ + [c], "Y")
    log("   X datum: N=%d mu=%s alpha=%s, one-stack eq fails %d, R anti-chain fails %d" % (X["O"].N, X["mu"], X["alpha"], X["bad"], X["anti"]))
    log("   Y datum: N=%d mu=%s beta=%s,  one-stack eq fails %d, R anti-chain fails %d" % (Y["O"].N, Y["mu"], Y["alpha"], Y["bad"], Y["anti"]))
    KL = make_algebra(ct, [(kL, J_ + [c]), (kR, K_)], base=QQ)
    Ssrc = Env(ct, KL, kL, J_ + [c], kR, K_)          # S_{J'}
    Stgt = Env(ct, KL, kL, J_, kR, K_ + [c])          # S_J
    D = KL.base()
    al, be = D(str(X["alpha"])), D(str(Y["alpha"]))
    g = al.gcd(be)
    lam, mu = be // g, -(al // g)
    assert lam * al + mu * be == 0
    pL, pR = len(J_) + 1, len(K_) + 1
    OX, OY = X["O"], Y["O"]

    def G(V, iota_sign=True, ysign=True, mu_s=1):
        UL, UR = V
        out = defaultdict(lambda: KL.zero())
        sy = (-1 if len(UR) % 2 else 1) if ysign else 1

        def iota(ULp):
            return (-1 if (len(ULp) - 1) % 2 else 1) if iota_sign else 1
        if pL not in UL:                           # a -> b''
            for ULp, el in X["R"].get(UL, {}).items():
                tgt = (ULp - {pL}, UR)
                out[tgt] += lam * sy * iota(ULp) * Stgt_conv(OX, el, tgt, "L")
        else:                                      # b' -> c and b' -> b''
            for ULp, el in X["H"].get(UL, {}).items():
                tgt = (ULp - {pL}, UR)
                out[tgt] += lam * sy * iota(ULp) * Stgt_conv(OX, el, tgt, "L")
            for URp, el in Y["R"].get(UR, {}).items():
                tgt = (UL - {pL}, URp)
                out[tgt] += mu_s * mu * iota(UL) * Stgt_conv(OY, el, tgt, "R")
            for URp, el in Y["H"].get(UR, {}).items():
                tgt = (UL - {pL}, URp)
                out[tgt] += mu_s * mu * iota(UL) * Stgt_conv(OY, el, tgt, "R")
        return {k_: v for k_, v in out.items() if not v.is_zero()}

    def Stgt_conv(O, el, tgt, side):
        # the element lives on the strands of S_J; for side L the left block of S_J is J (p moved to the right
        # block), but the one-stack element of J.p ends with p up = last strand of the left block = first strand of
        # the right block of S_J: the same physical position, so the conversion uses the S_{J'} layout of the source
        return conv_mixed(O, el, tgt, side)

    def conv_mixed(O, el, tgt, side):
        nLsrc = len(J_) + 2          # strands of the left block of S_{J'} (J, p, W_L)
        cntL = defaultdict(int)
        for x in J_ + [c]:
            cntL[x] += 1
        cntLt = defaultdict(int)
        for x in J_:
            cntLt[x] += 1
        imgs = []
        for gg in O.D.gens():
            name = str(gg)
            mt = re.match(r"x_(\d+)_(\d+)$", name)
            if mt and side == "R":
                cc, ii = int(mt.group(1)), int(mt.group(2))
                name = "x_%d_%d" % (cc, ii + cntLt[cc])
            imgs.append(D(name))
        rs = Stgt.state(tgt)
        out = KL.zero()
        nLt = len(J_) + 1
        for braid, coeff in el:
            wd = tuple(int(l) + (nLt if side == "R" else 0) for l in braid.word())
            out += KL.term(KL.KLRWBraid._element_constructor_(rs, wd), D(coeff(*imgs)))
        return out

    def check(**kw):
        bad = 0
        for V in Ssrc.verts:
            acc = defaultdict(lambda: KL.zero())
            for u, a in Ssrc.d(V).items():
                for w_, b in G(u, **kw).items():
                    acc[w_] += a * b
            for v, a in G(V, **kw).items():
                for w_, b in Stgt.d(v).items():
                    acc[w_] += a * b
            bad += any(not x.is_zero() for x in acc.values())
        return bad
    nb = check()
    log("   lambda = %s, mu = %s ; D_{J'} G + G D_J = 0 fails at %d/%d sources" % (lam, mu, nb, len(Ssrc.verts)))
    G00 = G((frozenset(), frozenset())).get((frozenset(), frozenset()))
    if G00 is None:
        log("   G(empty -> empty) = 0  !!")
    else:
        terms = L6.terms_of if False else None
        nterms = sum(1 for _ in G00)
        log("   G(empty -> empty) != 0: %d klrw terms" % nterms)
    if controls:
        log("   control iota unsigned:           fails at %d" % check(iota_sign=False))
        log("   control no (-1)^{|U_Y|} on X:   fails at %d" % check(ysign=False))
        log("   control mu -> -mu:               fails at %d" % check(mu_s=-1))


if __name__ == "__main__":
    t, n, k = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    for s in sys.argv[4:]:
        run_step(t, n, k, int(s))
