"""
10 -- the degrees of the parameters r_c, t_cc', u_c are linearly independent in the klrw grading
group (exact rank); hence (Proposition 5.3 of 10_gluing_normal_form.md) the parameter monomial of a
homogeneous term is determined by its component, its braid and its dots.

    sage -python 10_paramdeg.py A3_w2 D4_w1 A4_w2 D4_w3 A5_w2 D5_w1
"""
import sys, os, importlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("10_lib")
from sage.all import matrix, QQ
for case in sys.argv[1:]:
    C = L.Case(case)
    names = [n for n in C.names if not n.startswith("x_")]
    M = matrix(QQ, [C.mdeg({n: 1})._vector_() for n in names])
    print(case, ": %d parameters, rank of their degree vectors %d" % (len(names), M.rank()), flush=True)
