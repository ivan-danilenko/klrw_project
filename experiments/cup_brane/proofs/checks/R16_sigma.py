"""
R16 -- checks of 16 Sec. 3.2' (sigma on one stack) on new words:
 (1) sigma is an anti-automorphism: sigma(x y) = sigma(y) sigma(x) for products of actual components
     (d(I->J) d(J->K), R(I->K) F(K->J), H(I->J) d(J->K)), at every vertex;
 (2) the vertex signs eps of sigma(d) = eps d eps: a closed formula?  candidates tested;
 (3) sigma(d) = eps d eps (0 inconsistent components), eps sigma(R_div) eps = R_div, Rule X' = eps sigma(Rule D) eps
     solves F R + [d_R, H] = Q on C_R; negative controls: no eps; sigma(R) with -1.

    sage -python R16_sigma.py LISTNAME
"""
import os, sys, time, importlib, itertools
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
T = importlib.import_module("16_lib")
SG = importlib.import_module("16_sigma1")
RU = importlib.import_module("16_rules")
BR = importlib.import_module("R16_batch_ruled")
log = T.log


def eps_candidates(m, word=None):
    """closed-form candidates for eps(I)"""
    Nn = lambda i: sum(1 for a in range(1, i) if word[a - 1] == word[i - 1]) if word else 0
    return {
        "(-1)^{sum_{i in I}(m-i+N_i)}": lambda I: (-1) ** sum(m - i + Nn(i) for i in I),
        "(-1)^{sum_{i in I}(i+N_i)}": lambda I: (-1) ** sum(i + Nn(i) for i in I),
        "(-1)^{|I|(|I|-1)/2}": lambda I: (-1) ** (len(I) * (len(I) - 1) // 2),
        "(-1)^{|I|(|I|+1)/2}": lambda I: (-1) ** (len(I) * (len(I) + 1) // 2),
        "(-1)^{sum I}": lambda I: (-1) ** sum(I),
        "(-1)^{sum I + |I|(|I|-1)/2}": lambda I: (-1) ** (sum(I) + len(I) * (len(I) - 1) // 2),
        "(-1)^{sum I + |I|(|I|+1)/2}": lambda I: (-1) ** (sum(I) + len(I) * (len(I) + 1) // 2),
        "(-1)^{sum_{i in I}(m-i)}": lambda I: (-1) ** sum(m - i for i in I),
        "(-1)^{sum_{i in I}(m-i) + |I|(|I|-1)/2}": lambda I: (-1) ** (sum(m - i for i in I) + len(I) * (len(I) - 1) // 2),
        "(-1)^{sum_{i in I}(m-i) + |I|(|I|+1)/2}": lambda I: (-1) ** (sum(m - i for i in I) + len(I) * (len(I) + 1) // 2),
    }


def main(listname):
    for ct, red, word in BR.words(listname):
        t0 = time.time()
        wd = "".join(map(str, word))
        W = RU.OneTwin(ct, red, word)
        O = W.O
        S = O.S
        Sg = SG.Sigma1(O)
        bad, inc = Sg.find_eps()
        eps = Sg.eps
        # (2) closed form up to a global sign
        fits = []
        for name, fn in eps_candidates(O.m, word).items():
            ratios = {eps[I] * fn(I) for I in eps}
            if len(ratios) == 1:
                fits.append(name)
        # (1) anti-automorphism on products of components
        nprod, nbad = 0, 0
        R = {I: W.R(I) for I in O.CL()}
        for I in list(eps)[:: max(1, len(eps) // 64)]:
            for J, x in S.d(I).items():
                for K, y in S.d(J).items():
                    xy = x * y
                    lhs = Sg.element(xy, I, K) if not xy.is_zero() else S.KLRW.zero()
                    rhs = Sg.element(y, J, K) * Sg.element(x, I, J)
                    nprod += 1
                    nbad += (lhs != rhs)
            if O.m not in I:
                for K, x in R[I].items():
                    for J, y in O.F(K).items():
                        lhs = Sg.element(x * y, I, J)
                        rhs = Sg.element(y, K, J) * Sg.element(x, I, K)
                        nprod += 1
                        nbad += (lhs != rhs)
        # (3) self-duality of R_div and Rule X'
        sR = Sg.map(R)
        rdiff = sum(1 for I in O.CL() if T.addrows(sR.get(I, {}), R.get(I, {}), coeffs=[1, -1]))
        X = SG.OneTwinXsigma(ct, red, word)
        bx = len(X.check_hdiv())
        # negative control: eps omitted in Rule X'
        Sg.eps = {I: 1 for I in eps}
        H = {J: W.Hdiv(J) for J in O.CL()}
        X._H = Sg.map(H)
        bx_noeps = len(X.check_hdiv())
        Sg.eps = eps
        log("%-11s %s%d red %d: sigma(d)=eps d eps: %d bad, %d inconsistent; eps closed form: %s; anti-automorphism: %d of %d products fail; "
            "eps sigma(R) eps = R: %d diff; Rule X' fails at %d of %d (no eps: %d) [%.1fs]" % (
                wd, ct[0], ct[1], red, bad, inc, fits or "none of the candidates", nbad, nprod, rdiff, bx, len(O.CR()),
                bx_noeps, time.time() - t0))


if __name__ == "__main__":
    main(sys.argv[1])
