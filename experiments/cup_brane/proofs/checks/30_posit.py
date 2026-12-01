"""
30 (fixer after R30) -- consistency check of a consequence of Proposition 30.7' (the bypass of WebCB Thm 7.4).

    python3 30_posit.py CASE BIG          (CASE, BIG as in R30_cyclo.py; plain python3, < 1 min for the cases below)

Prop. 30.7' proves, for a tensor product V(l_1) (x) ... (x) V(l_k) of simple modules with dominant labels (finite simply-
laced type), that the class of every self-dual indecomposable projective of the cyclotomic tensor product algebra lies in
    e + v^-1 Z_{>=0}[v^-1] . S          (S = pure tensors of the factors' canonical bases, e in S),
and that these classes ARE Lusztig's canonical basis.  Hence a checkable consequence on the quantum side alone:

  (P)  every coefficient of every element of Lusztig's canonical basis on the pure tensors is in Z_{>=0}[v^-1],
       the coefficient at its leading pure tensor being 1.

(P) is also in the literature (WebCB Cor. 8.8; in type A it is Lusztig's positivity), so it tests conventions (coproduct,
q vs v, direction of the lattice), not the new argument.  Test object: W = T (x) V(omega) (x) V(omega*) of R30_cyclo.py
(T = tensor product of fundamental modules realising V(BIG)), i.e. the cyclotomic algebra with all labels minuscule.

Control (N): the inverse expansion (pure tensors in the canonical basis: inverse tensor-product KL polynomials) must
contain negative coefficients somewhere; if it did not, the sign test would be vacuous.

Prediction recorded in this docstring before the first run: (P) holds in sl_4 w_2 (BIG = 1,2,1) and sl_5 w_2
(BIG = 1,2,2,1); (N) finds negative coefficients in both.

Nothing of R30_cyclo.py is modified; its classes Minu, Tensor and canonical_basis are imported read-only.
"""
import sys
import os
import importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("R30_cyclo", os.path.join(HERE, "R30_cyclo.py"))
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)


def main():
    case = sys.argv[1]
    big = tuple(int(x) for x in sys.argv[2].split(","))
    n, kw, kws = R.CASES[case]
    C = R.cartan_A(n)
    V, Vs = R.Minu(C, kw), R.Minu(C, kws)
    nu = V.d[V.low]
    mods = []
    for i, m in enumerate(big):
        mods += [R.Minu(C, i)] * m
    mods += [V, Vs]
    TS = R.Tensor(C, mods, nu)
    basis = TS.basis_at(nu)
    R.log("case %s, BIG = %s: %d factors, weight space of dim %d" % (case, big, len(mods), len(basis)))
    cb, key, A, bad = R.canonical_basis(TS, basis)
    R.log("canonical basis: %d elements; triangularity violations %d" % (len(cb), bad))
    nb_bar = sum(1 for b in cb.values() if not R.veq(TS.psi(b), b))
    # (P) positivity and the lattice direction
    n_coef = n_neg = n_posexp = n_lead = 0
    for e, b in cb.items():
        if b.get(e) != R.ONE:
            n_lead += 1
        for t, c in b.items():
            for d, a in c.items():
                n_coef += 1
                if a < 0:
                    n_neg += 1
                if t != e and d >= 0:
                    n_posexp += 1
    R.log("(P) Psi(b) = b failures %d; leading coefficient != 1: %d; coefficients checked %d: negative %d, "
          "non-negative exponent off the diagonal %d" % (nb_bar, n_lead, n_coef, n_neg, n_posexp))
    # (N) control: inverse expansion of pure tensors in the canonical basis
    inv_neg = inv_tot = 0
    for e in basis:
        ex = R.expand_in_cb({e: dict(R.ONE)}, cb, key)
        for t, c in ex.items():
            for d, a in c.items():
                inv_tot += 1
                if a < 0:
                    inv_neg += 1
    R.log("(N) inverse expansion (pure tensors in the canonical basis): %d coefficients, %d negative" % (inv_tot, inv_neg))
    ok = nb_bar == 0 and n_lead == 0 and n_neg == 0 and n_posexp == 0 and bad == 0
    R.log("RESULT {'(P) holds': %s, '(N) control detects signs': %s}" % (ok, inv_neg > 0))


if __name__ == "__main__":
    main()
