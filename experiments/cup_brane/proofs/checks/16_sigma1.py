"""
16 -- the symmetry sigma = mirror o transpose (10 section 3, 12 section 3.3) on ONE stack.

sigma maps e_I A e_K to e_{K^c} A e_{I^c} (I^c = complement: the mirrored labelled state of I is that of I^c), word
reversed with letters i -> N - i (N = m + 1 strands), sign (-1) per crossing of two black strands of one colour, dots
moved to the other end with mirrored indices x_{c,k} -> x_{c, n_c + 1 - k}; it swaps C_L and C_R.  Vertex signs eps with
sigma(d(I -> J)) = eps(J^c) eps(I^c) d(J^c -> I^c) are determined along a spanning tree and checked on every component.

    python3 16_sigma1.py TYPE RANK RED WORD       # eps; is sigma(R_div) = eps R_div eps ?  sigma(H^Y_div) an X-datum ?
"""
import os
import sys
import importlib
from collections import defaultdict, Counter, deque

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
T = importlib.import_module("16_lib")
L6 = importlib.import_module("06_lib")
RU = importlib.import_module("16_rules")
log = T.log


class Sigma1:
    def __init__(self, O):
        self.O = O
        S = O.S
        self.m = O.m
        self.N = self.m + 1
        self.ncol = Counter(S.col(s) for s in range(1, self.m + 1))
        D = S.D
        names = D.variable_names()
        img = []
        for nm in names:
            if nm.startswith("x_"):
                _, c, k = nm.split("_")
                img.append(D("x_%s_%d" % (c, self.ncol[int(c)] + 1 - int(k))))
            else:
                img.append(D(nm))
        self.mir = D.hom(img) if hasattr(D, "hom") else None
        self._img = dict(zip(names, img))
        self.full = frozenset(range(1, self.m + 1))
        self.eps = None

    def comp(self, I):
        return self.full - frozenset(I)

    def dots(self, f):
        if self.mir is not None:
            return self.mir(f)
        return f.subs({self.O.S.D(n): v for n, v in self._img.items()})

    def element(self, x, I, K):
        """x in e_I A e_K  ->  sigma(x) in e_{K^c} A e_{I^c}"""
        S = self.O.S
        KL = S.KLRW
        Ic, Kc = self.comp(I), self.comp(K)
        out = KL.zero()
        for b, f in x:
            lab = list(S.labels(I))
            sgn = 1
            for letter in b.word():
                a1, a2 = lab[letter - 1], lab[letter]
                if a1 != "W" and a2 != "W" and S.col(a1) == S.col(a2):
                    sgn = -sgn
                lab[letter - 1], lab[letter] = a2, a1
            word = tuple(self.N - int(i) for i in reversed(b.word()))
            el = KL.element_from_braid(word, left_state=S.state(S.labels(Kc))) if word else S.eI(Kc)
            out += sgn * (el * (self.dots(f) * S.eI(Ic)))
        return out

    def find_eps(self):
        """eps on all vertices with sigma(d(I->J)) = eps(J^c) eps(I^c) d(J^c -> I^c); returns #inconsistent components"""
        O = self.O
        verts = list(L6.subsets(self.m))
        eps = {frozenset(): 1}
        # BFS on the (undirected) graph of components of d, with the relation eps(I^c) eps(J^c) = ratio
        ratio = {}
        bad = 0
        for I in verts:
            for J, x in O.S.d(I).items():
                sx = self.element(x, I, J)                   # J^c -> I^c
                y = O.S.d(self.comp(J)).get(self.comp(I))
                if y is None:
                    bad += 1
                    continue
                if sx == y:
                    ratio[(self.comp(J), self.comp(I))] = 1
                elif sx == -y:
                    ratio[(self.comp(J), self.comp(I))] = -1
                else:
                    bad += 1
        adj = defaultdict(list)
        for (A, B), r in ratio.items():
            adj[A].append((B, r))
            adj[B].append((A, r))
        q = deque([frozenset()])
        while q:
            A = q.popleft()
            for B, r in adj[A]:
                if B not in eps:
                    eps[B] = eps[A] * r
                    q.append(B)
        incons = sum(1 for (A, B), r in ratio.items() if eps.get(A, 0) * eps.get(B, 0) != r)
        self.eps = eps
        return bad, incons

    def map(self, M):
        """sigma of a map (dict I -> {K: x}) conjugated by eps: (eps sigma(M) eps)(K^c -> I^c)"""
        out = defaultdict(dict)
        for I, row in M.items():
            for K, x in row.items():
                Kc, Ic = self.comp(K), self.comp(I)
                y = self.eps[Kc] * self.eps[Ic] * self.element(x, I, K)
                out[Kc][Ic] = out[Kc][Ic] + y if Ic in out[Kc] else y
        return {A: {B: y for B, y in r.items() if not y.is_zero()} for A, r in out.items()}


def main(ct, red, word):
    W = RU.OneTwin(ct, red, word)
    O = W.O
    Sg = Sigma1(O)
    bad, inc = Sg.find_eps()
    log("word %s red %d: sigma(d) vs d: %d components without a +-match, %d sign inconsistencies" % ("".join(map(str, word)), red, bad, inc))
    R = {I: W.R(I) for I in O.CL()}
    sR = Sg.map(R)
    diff = sum(1 for I in O.CL() if T.addrows(sR.get(I, {}), R.get(I, {}), coeffs=[1, -1]))
    diffm = sum(1 for I in O.CL() if T.addrows(sR.get(I, {}), R.get(I, {}), coeffs=[1, 1]))
    log("  eps sigma(R_div) eps = R_div at all but %d sources (= -R_div: all but %d)" % (diff, diffm))
    H = {I: W.Hdiv(I) for I in O.CL()}
    sH = Sg.map(H)          # on C_R
    sR_f = lambda I: sR.get(I, {})
    sH_f = lambda I: sH.get(I, {})
    badX = 0
    for I in O.CR():
        lhs = T.addrows(T.compose(O.F, sR_f, I, O.zero), T.compose(O.dR, sH_f, I, O.zero), T.compose(sH_f, O.dR, I, O.zero))
        if T.addrows(lhs, {I: W.Q(I) * O.eI(I)}, coeffs=[1, -1]):
            badX += 1
    log("  (eps sigma(R) eps, eps sigma(H_div) eps) solves F R + [d_R, H] = Q at all but %d of %d C_R sources" % (badX, len(O.CR())))
    return Sg


if __name__ == "__main__" and sys.argv[1] != "testset":
    ct = [sys.argv[1], int(sys.argv[2])]
    main(ct, int(sys.argv[3]), [int(ch) for ch in sys.argv[4]])


class OneTwinXsigma:
    """Rule X' : H^X_div := eps sigma(H^Y_div) eps (Rule D mirrored), for the division edge R_div (sigma-invariant)"""

    def __init__(self, ct, red, word):
        self.WY = RU.OneTwin(ct, red, word)
        self.O = self.WY.O
        self.Sg = Sigma1(self.O)
        bad, inc = self.Sg.find_eps()
        assert bad == 0 and inc == 0, ("sigma(d) != eps d eps", bad, inc)
        self.a, self.z, self.zp, self.y, self.m = self.WY.a, self.WY.z, self.WY.zp, self.WY.y, self.WY.m
        self.B = self.WY.B
        self._H = None
        self.flip = None

    def R(self, I):
        return self.WY.R(I)

    def Q(self, I):
        return self.WY.Q(I)

    def Hdiv(self, I):
        if self._H is None:
            H = {J: self.WY.Hdiv(J) for J in self.O.CL()}
            self._H = self.Sg.map(H)
        return self._H.get(frozenset(I), {})

    def check_hdiv(self, sources=None):
        O = self.O
        bad = []
        for I in (sources or O.CR()):
            lhs = T.addrows(T.compose(O.F, self.R, I, O.zero), T.compose(O.dR, self.Hdiv, I, O.zero),
                            T.compose(self.Hdiv, O.dR, I, O.zero))
            if T.addrows(lhs, {I: self.Q(I) * O.eI(I)}, coeffs=[1, -1]):
                bad.append(I)
        return bad


def testset():
    import time
    words = {}
    for side in ("Y", "X"):
        for k, v in RU.testset_words(side, 1).items():
            words.setdefault(k, (v, set()))[1].add(side)
    res = []
    for (w, red), ((ct, tag), sides) in sorted(words.items(), key=lambda kv: (len(kv[0][0]), kv[0][0])):
        t0 = time.time()
        word = [int(ch) for ch in w]
        W = RU.OneTwin(ct, red, word)
        O = W.O
        Sg = Sigma1(O)
        bad, inc = Sg.find_eps()
        R = {I: W.R(I) for I in O.CL()}
        sR = Sg.map(R)
        rdiff = sum(1 for I in O.CL() if T.addrows(sR.get(I, {}), R.get(I, {}), coeffs=[1, -1]))
        X = OneTwinXsigma(ct, red, word)
        bx = len(X.check_hdiv())
        log("  %-11s red %d (sides %s): sigma(d) = eps d eps: %s; eps sigma(R_div) eps = R_div: %s; Rule X' (mirrored Rule D) fails at %d of %d [%.1fs]" % (
            w, red, "".join(sorted(sides)), bad == 0 and inc == 0, rdiff == 0, bx, len(O.CR()), time.time() - t0))
        res.append((w, bad == 0 and inc == 0, rdiff == 0, bx))
    log("SUMMARY sigma: %d one-twin words; sigma(d) ok %d; R_div sigma-invariant %d; Rule X' exact %d" % (
        len(res), sum(1 for r in res if r[1]), sum(1 for r in res if r[2]), sum(1 for r in res if r[3] == 0)))


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "testset":
    testset()
