"""
22 -- what klrw can do with the exported complex (22_load.to_klrw): which operations of klrw's own classes run on the
pipeline's output, and what they give.  (glue/patches.py is installed: it replaces the Gurobi calls of klrw by exact
enumeration / an integer solver, as glue/glue.py does; klrw itself is not modified.)

    sage -python 22_klrw_ops.py 22_data/brane_A2_w1.json.gz [--tensor] [--braid] [--ext]
"""
import os
import sys
import time
import importlib
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
GL = os.path.abspath(os.path.join(HERE, "..", "..", "glue"))
sys.path.insert(0, GL)
import patches  # noqa: E402

patches.install()
LD = importlib.import_module("22_load")
UK = importlib.import_module("22_unknot")
log = LD.log


def attempt(name, f):
    t0 = time.time()
    try:
        r = f()
        log("OK   %-60s %s [%.0fs]" % (name, r, time.time() - t0))
        return True, r
    except Exception as e:
        log("FAIL %-60s %s: %s [%.0fs]" % (name, type(e).__name__, str(e)[:300], time.time() - t0))
        traceback.print_exc(limit=3)
        return False, str(e)


if __name__ == "__main__":
    path = sys.argv[1]
    L = LD.load(path)
    raw = L["raw"]
    C = LD.to_klrw(L)
    ct, node = raw["cartan"], raw["kL"]
    log("== %s: KLRWPerfectComplex with %d projectives" % (os.path.basename(path), len(L["proj"])))
    attempt("shift C[1, 0] and its differential", lambda: type(C[1, 0]).__name__)
    attempt("Hom(cup, cap) homology (link homology of the unknot)", lambda: UK.poincare(C, ct, node)[0])
    if "--ext" in sys.argv:
        def ext0():
            H = C.hom_set(C)
            E = H.homology()
            return "dim Ext^0(cup, cup) in degree 0 = %d (basis of the homology of the Hom complex, klrw)" % len(E.basis)
        attempt("Hom_K(cup, cup) in degree 0: homology (klrw hom_set().homology())", ext0)

        def ext_shift(h):
            def f():
                H = C[h, 0].hom_set(C)
                return "dim = %d" % len(H.homology().basis)
            return f
        for h in (-2, -1, 1, 2):
            attempt("homology of Hom(cup[%d], cup) in equivariant degree 0" % h, ext_shift(h))
    if "--tensor" in sys.argv:
        attempt("tensor product cup @ cup (two bridges side by side)", lambda: "%d projectives" % sum(
            r for _, r in (C @ C).component_rank_iter()))
    if "--braid" in sys.argv:
        from klrw.braiding_functor import BraidingFunctor
        from sage.all import ZZ
        glue = [a.split("=", 1)[1] for a in sys.argv if a.startswith("--glue=")]
        if glue:
            CZ, _ = UK.glue_complex(glue[0], base=ZZ)
            log("   the EXISTING CODE's brane %s, over ZZ with inverted parameters" % glue[0])
        else:
            LZ = LD.load(path, base=ZZ, invertible=True)
            CZ = LD.to_klrw(LZ)
            log("   rebuilt over ZZ with inverted parameters (as standard_ebranes; every coefficient is an integer)")
        res = {}

        def braided():
            B = BraidingFunctor(1)(CZ)
            res["B"] = B
            n = sum(r for _, r in B.component_rank_iter())
            return "%d projectives" % n
        ok, _ = attempt("BraidingFunctor(1) (the two red strands crossed), over ZZ", braided)
        if ok:
            from klrw.simple_module import EBrane, KLRWPerfectComplexToEbrane_Homset
            from sage.all import RootSystem, QQ, LaurentPolynomialRing
            B = res["B"]

            def hom_braided():
                Phi = RootSystem(ct)
                W = Phi.weight_lattice()
                lam = W.fundamental_weight(node)
                dual = W.fundamental_weight(Phi.cartan_type().opposition_automorphism()[node])
                out = {}
                for name, col in (("lambda", lam), ("lambda*", dual)):
                    H = KLRWPerfectComplexToEbrane_Homset(B, EBrane(col))
                    hom = H.homology(base_ring=QQ)
                    R = LaurentPolynomialRing(ZZ, 2, ["t", "q"])
                    t, q = R.gens()
                    out[name] = sum((g.ngens() * t ** int(gr[0]) * q ** int(gr[1]) for gr, g in hom.items()), R.zero())
                return out
            attempt("Hom(braided cup, cap) homology (unknot with one crossing)", hom_braided)
