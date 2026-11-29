"""
R19 -- Rule X' (16 Sec 3.2': eps sigma(Rule D) eps) versus Rule X (16 Sec 3.2) on F1 words, with my own implementation of
sigma = mirror o transpose (16 Sec 3.2', from its text): an anti-automorphism e_I A e_K -> e_{K^c} A e_{I^c}; a braid word
(i_1..i_l) from the left state s_0 is sent to (N-i_l, ..., N-i_1) from mirror(s_l) (N = number of strands), with a sign -1
for each crossing of two black strands of one colour; the dots (written at the left end) are mirrored (position p ->
N+1-p) and put at the right end.  Vertex signs eps(J) = (-1)^{sum_{i in J}(m - i + N_i)} (R16's closed form).
Checks:  sigma(d) = eps d eps on every component of the tree differential (validates sigma and eps);
         sigma(R) = eps R eps (edge self-dual);  Rule X' = Rule X at every source (prediction of my hand argument, R19 Sec B.1).
Controls: sigma without the same-colour sign; eps omitted.
    sage -python R19_sigma.py TYPE RANK RED WORD
"""
import sys, os, importlib
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RL = importlib.import_module("R19_lib")
L = RL.L


class Sigma:
    def __init__(self, W, cc_sign=True):
        self.W, self.S = W, W.S
        self.cc_sign = cc_sign
        self.N = W.m + 1
        self.gens = list(self.S.D.gens())

    def _state_cols(self, st):
        return tuple(st)

    def apply(self, el):
        S, N = self.S, self.N
        KL = S.KLRW
        out = KL.zero()
        for braid, coeff in el:
            s0 = braid.left_state()
            word = tuple(braid.word())
            states = [tuple(s0)]
            for i in word:
                cur = list(states[-1]); cur[i - 1], cur[i] = cur[i], cur[i - 1]
                states.append(tuple(cur))
            assert tuple(states[-1]) == tuple(braid.right_state())
            sign = 1
            for k, i in enumerate(word):
                st = states[k]
                u, v = st[i - 1], st[i]
                if self.cc_sign and u == v and not u.is_framing():
                    sign = -sign
            # new element: from mirror(s_l) apply N - i_l, ..., N - i_1
            Stt = S.States
            mir = lambda st: Stt._element_constructor_(tuple(reversed(tuple(st))))
            new = KL.idempotent(mir(states[-1]))
            for k in range(len(word) - 1, -1, -1):
                new = new * KL.element_from_braid((N - word[k],), left_state=mir(states[k + 1]))
            # dots: variable of (colour c, k-th strand of colour c from the left) in s0 -> (c, M+1-k) in mirror(s0)
            st0 = tuple(s0)
            sub = {}
            for p in range(1, N + 1):
                node = st0[p - 1]
                if node.is_framing():
                    continue
                idx = s0.index_among_same_color(p - 1)
                v = S.D.dot_variable(node, idx).monomial
                ms = mir(s0)
                idx2 = ms.index_among_same_color(N - p)
                v2 = S.D.dot_variable(ms[N - p], idx2).monomial
                sub[v] = v2
            f2 = coeff.subs(sub) if sub else coeff
            out += sign * (new * (f2 * KL.idempotent(mir(s0))))
        return out


def eps_vertex(W, J):
    m, word = W.m, W.word
    tot = 0
    for i in J:
        Ni = sum(1 for s in range(1, i) if word[s - 1] == word[i - 1])
        tot += m - i + Ni
    return -1 if tot % 2 else 1


def comp_flip(W, rowfun, verts, sig, use_eps=True):
    """eps sigma(M) eps: for M with components I -> K, returns dict K^c -> {I^c: element}."""
    full = frozenset(range(1, W.m + 1))
    out = defaultdict(dict)
    for I in verts:
        for K, v in rowfun(I).items():
            Kc, Ic = full - K, full - I
            s = eps_vertex(W, Kc) * eps_vertex(W, Ic) if use_eps else 1
            out[Kc][Ic] = s * sig.apply(v)
    return out


def main(ct, red, word):
    W = RL.F1Word(ct, red, word)
    print("word %s (%s red %d): a=%d z=%s z'=%s linkers %s free %s" % (
        "".join(map(str, word)), "".join(map(str, ct)), red, W.a, W.z, W.zp, W.linkers, W.free))
    V, CL, CR = W.verts(), W.CL(), W.CR()
    for cc_sign, use_eps, tag in ((True, True, ""), (False, True, "CONTROL no same-colour sign: "), (True, False, "CONTROL no eps: ")):
        sig = Sigma(W, cc_sign)
        # sigma(d) = eps d eps
        sd = comp_flip(W, lambda I: W.d(I), V, sig, use_eps)
        nb = 0; ncomp = 0
        for I in V:
            for J, v in W.d(I).items():
                ncomp += 1
                w = sd.get(I, {}).get(J)
                if w is None or not (w - v).is_zero():
                    nb += 1
        # components of sigma(d) not in d
        extra = sum(1 for I in sd for J in sd[I] if J not in W.d(I) and not sd[I][J].is_zero())
        print("  %ssigma(d) = eps d eps: %d of %d components differ, %d extra" % (tag, nb, ncomp, extra))
        sR = comp_flip(W, lambda I: W.R_closed(I), CL, sig, use_eps)
        nbR = sum(1 for I in CL if RL.add(W, (1, W.R_closed(I)), (-1, sR.get(I, {}))))
        print("  %ssigma(R) = eps R eps: fails at %d/%d sources" % (tag, nbR, len(CL)))
        sH = comp_flip(W, lambda I: W.ruleD(I), CL, sig, use_eps)
        nbX = sum(1 for I in CR if RL.add(W, (1, W.ruleX(I)), (-1, sH.get(I, {}))))
        print("  %sRule X' = Rule X: differ at %d/%d sources" % (tag, nbX, len(CR)))


if __name__ == "__main__":
    t, rank, red, word = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), tuple(int(ch) for ch in sys.argv[4])
    main([t, rank], red, word)
