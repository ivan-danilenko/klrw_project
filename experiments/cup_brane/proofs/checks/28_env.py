"""
28 -- what klrw can and cannot do in THIS environment without glue/patches.py (which front 28 does not install):
Sage version, gurobipy, klrw's Laurent (invertible-parameter) algebra, BraidingFunctor(1) on the smallest brane
(sl_3 omega_1) over the polynomial algebra, and the operations that do run (KLRWPerfectComplex, @, Hom to an E-brane).

    sage -python 28_env.py > 28_logs/env.log 2>&1
"""
import os
import sys
import time
import importlib
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L22 = importlib.import_module("22_load")

import sage.all  # noqa: E402
from sage.all import ZZ, QQ, RootSystem, version  # noqa: E402


def attempt(name, f):
    t0 = time.time()
    try:
        r = f()
        print("OK   %-75s %s [%.1fs]" % (name, r, time.time() - t0), flush=True)
    except Exception as e:
        print("FAIL %-75s %s: %s [%.1fs]" % (name, type(e).__name__, str(e)[:200], time.time() - t0), flush=True)
        tb = traceback.extract_tb(e.__traceback__)
        for fr in tb[-3:]:
            print("       at %s:%d in %s" % (os.path.relpath(fr.filename, os.path.join(HERE, "..", "..", "..", "..")), fr.lineno, fr.name))


print("Sage:", version())
attempt("import gurobipy (klrw.homotopy.solve_system, perfect_complex_corrections.solve_system)", lambda: __import__("gurobipy"))
path = os.path.join(HERE, "22_data", "brane_A2_w1.json.gz")
attempt("klrw KLRWAlgebra with invertible parameters (22_load.load(..., invertible=True))",
        lambda: L22.load(path, base=ZZ, invertible=True) and "built")
Lp = L22.load(path, base=ZZ)
C = L22.to_klrw(Lp)
attempt("KLRWPerfectComplex of the sl_3 omega_1 brane over ZZ[params] (polynomial)", lambda: "%d projectives" % sum(r for _, r in C.component_rank_iter()))
attempt("tensor product C @ C", lambda: "%d projectives" % sum(r for _, r in (C @ C).component_rank_iter()))


def hom():
    from klrw.simple_module import EBrane, KLRWPerfectComplexToEbrane_Homset
    lam = RootSystem(["A", 2]).weight_lattice().fundamental_weight(1)
    H = KLRWPerfectComplexToEbrane_Homset(C, EBrane(lam)).homology(base_ring=QQ)
    return {k: v.ngens() for k, v in H.items() if v.ngens()}


attempt("KLRWPerfectComplexToEbrane_Homset(C, EBrane).homology()", hom)


def braid():
    from klrw.braiding_functor import BraidingFunctor
    B = BraidingFunctor(1)(C)
    return "%d projectives" % sum(r for _, r in B.component_rank_iter())


attempt("BraidingFunctor(1)(C) over ZZ[params] (polynomial)", braid)


def homset():
    return len(C.hom_set(C).homology().basis)


attempt("C.hom_set(C).homology() (graded basis by klrw's ILP)", homset)
