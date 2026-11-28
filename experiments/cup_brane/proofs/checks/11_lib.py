"""
11_lib.py -- library for proofs/11_comparison_map.md (the comparison map G : C_Phi -> C).

    import importlib; L11 = importlib.import_module("11_lib")
    C = L11.Ctx(["A", 2], 1, (1, 1, 1))
    G = C.G_composite()                 # Gamma^(1) ... Gamma^(m)  (06 Remark 5.3, formula H or H+)
    B = C.brackets(I, J, G[I][J])       # labelled-basis expansion: dict tau -> rational function

Conventions: those of 06 (product ab = first a; brackets [tau]_{I->J} = D(std I -> tau^{-1} std J),
the strand starting in slot s of I ends in slot tau(s) of J; coefficients written at the source in the
labelled dots x_s, s = slot of the source vertex I).  klrw elements come from 06_lib (klrw basis braids,
dots at the left end, klrw names x_c_k = dot on the k-th strand of colour c from the left).  The
labelled calculus is 07_lab (fraction field of QQ[x_1..x_m, r, t, u]).
"""
import os
import sys
import json
import itertools
import importlib
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", ".."))
L6 = importlib.import_module("06_lib")
L7 = importlib.import_module("07_lab")
from formula import perm_sign  # noqa: E402
DATA = os.path.join(HERE, "11_data")


def subsets(m, size=None):
    return L6.subsets(m, size)


def cyc(tau):
    return L7.cycles(tau)


def fmt(I):
    return "{" + ",".join(map(str, sorted(I))) + "}"


class Ctx:
    def __init__(self, ct, red, word):
        self.ct, self.red, self.word = [ct[0], int(ct[1])], int(red), tuple(int(c) for c in word)
        self.S = L6.Setup(self.ct, self.red, self.word)
        self.Lb = L7.Lab(self.ct, self.red, self.word)
        self.m = len(self.word)
        self.P, self.F = self.Lb.P, self.Lb.F
        self._conv = {}
        self.knames = list(self.S.D.variable_names())

    def col(self, s):
        return self.word[s - 1]

    # ---------------------------------------------------------------- klrw -> labelled basis
    def _converter(self, lab):
        """images in Lb.P of the klrw variables, for dots read at the labelled state lab."""
        lab = tuple(lab)
        if lab not in self._conv:
            img = []
            st = self.S.state(lab)
            pos_of = {}
            for p in range(1, len(lab) + 1):
                if lab[p - 1] == "W":
                    continue
                v = str(self.S.dotvar(lab, p))
                pos_of[v] = lab[p - 1]
            for nm in self.knames:
                if nm.startswith("x_"):
                    img.append(self.Lb.x(pos_of[nm]) if nm in pos_of else None)
                elif nm.startswith("u_"):
                    c = int(nm.split("_")[1])
                    img.append(self.Lb.u() if c == self.red else None)
                else:
                    img.append(self.Lb.g[nm] if nm in self.Lb.g else None)
            self._conv[lab] = img
        return self._conv[lab]

    def conv_poly(self, lab, poly):
        img = self._converter(lab)
        out = self.P.zero()
        for e, c in poly.dict().items():
            mon = self.P(c)
            for k, a in enumerate(e):
                if a:
                    assert img[k] is not None, (self.knames[k], lab)
                    mon *= img[k] ** a
            out += mon
        return out

    def brackets(self, I, J, el):
        """element of e_I A e_J (klrw) -> dict tau -> coefficient (Lb.F), labelled basis, source dots."""
        I, J = frozenset(I), frozenset(J)
        src = self.Lb.std(I)
        out = defaultdict(lambda: self.F.zero())
        for braid, coeff in el:
            start = {src: self.F(self.conv_poly(src, coeff))}
            res = self.Lb.word_expand(src, tuple(int(a) for a in braid.word()), intertwine=False, start=start)
            for t, f in res.items():
                out[self.Lb.tau_of(I, J, t)] += f
        return {k: v for k, v in out.items() if v != 0}

    def mixed(self, I, J, el):
        """
        element of e_I A e_J without W-crossings -> dict (left word, tau) -> coefficient: the letters of
        each klrw basis braid on the left of W are kept as a psi-word (dots at the source), those on the
        right of W are expanded in the labelled calculus (brackets of the right block).
        """
        I, J = frozenset(I), frozenset(J)
        src = self.Lb.std(I)
        w = src.index("W") + 1          # position of W (1-based)
        out = defaultdict(lambda: self.F.zero())
        for braid, coeff in el:
            word = tuple(int(a) for a in braid.word())
            assert all(a != w - 1 and a != w for a in word), "W crossing"
            left = tuple(a for a in word if a < w)
            right = tuple(a for a in word if a > w)
            start = {src: self.F(self.conv_poly(src, coeff))}
            res = self.Lb.word_expand(src, right, intertwine=False, start=start)
            for t, f in res.items():
                t2 = list(t)
                for a in left:
                    t2[a - 1], t2[a] = t2[a], t2[a - 1]
                out[(left, self.Lb.tau_of(I, J, tuple(t2)))] += f
        return {k: v for k, v in out.items() if v != 0}

    def crosses_W(self, I, J, tau):
        """strands that change side of W."""
        return [s for s in range(1, self.m + 1) if (s in I) != (tau[s - 1] in J)]

    # ---------------------------------------------------------------- maps
    def G_composite(self, plus=False, verts=None):
        """Gamma^(1) ... Gamma^(m) with the formula of Conjecture H (plus: H+), klrw elements."""
        old = L6.SHARED
        L6.SHARED = plus
        try:
            V = list(subsets(self.m)) if verts is None else list(verts)
            G = {I: {I: self.S.eI(I)} for I in V}
            for k in range(1, self.m + 1):
                cache = {}
                new = {}
                for I, row in G.items():
                    acc = defaultdict(lambda: self.S.KLRW.zero())
                    for J, g in row.items():
                        if J not in cache:
                            cache[J] = L6.step_formula_row(self.S, J, k)
                        for K, h in cache[J].items():
                            acc[K] += g * h
                    new[I] = {K: v for K, v in acc.items() if not v.is_zero()}
                G = new
        finally:
            L6.SHARED = old
        return G

    def is_chain_map(self, G, d=None):
        """d_Phi G == G d (d default: tree formula).  G: dict I -> dict J -> element.  Returns failing (I, K)."""
        d = self.S.d if d is None else d
        return L6.is_chain_map(self.S, self.S.dPhi, lambda I: G.get(frozenset(I), {}), d, verts=list(G))

    # ---------------------------------------------------------------- bracket form of a whole map
    def bracket_form(self, G):
        """dict I -> list of (J, tau, coeff)."""
        out = {}
        for I, row in G.items():
            lst = []
            for J, el in row.items():
                for tau, f in sorted(self.brackets(I, J, el).items()):
                    lst.append((J, tau, f))
            out[I] = lst
        return out


# -------------------------------------------------------------------- formatting / storage
def poly_str(f):
    try:
        return str(f.factor())
    except Exception:
        return str(f)


def is_poly(f):
    return f.denominator().is_constant()


def save_bracket_form(path, C, BF, extra=None):
    """JSON lines: one record per (I, J, tau)."""
    with open(path, "w") as fh:
        head = {"type": C.ct, "red": C.red, "word": "".join(map(str, C.word))}
        if extra:
            head.update(extra)
        fh.write(json.dumps({"header": head}) + "\n")
        for I in sorted(BF, key=lambda I: (len(I), sorted(I))):
            for J, tau, f in BF[I]:
                fh.write(json.dumps({"I": sorted(I), "J": sorted(J), "tau": list(tau), "cycles": cyc(tau),
                                     "poly": bool(is_poly(f)), "coeff": str(f), "factored": poly_str(f)}) + "\n")
