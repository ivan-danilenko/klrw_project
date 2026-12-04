"""R40 probe: learn the klrw element API with invertible parameters (Laurent ring). Tiny; run under the watchdog."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "glue"))
import patches
patches.install()
from alg import Alg
from sage.rings.rational_field import QQ
from sage.rings.integer_ring import ZZ

A = Alg(["A", 2], "1 2", invertible=True)
D = A.D
print("dot algebra:", D, type(D))
print("gens:", D.gens())
t12 = A.t(1, 2); t21 = A.t(2, 1)
print("t12, 1/t12:", t12, ~t12 if hasattr(t12, "__invert__") else None)
psi = A.x("1 2", 1)
b = psi * A.x("2 1", 1)
print("bigon:", b)
for braid, coeff in b:
    print(" braid", braid, "word", braid.word(), "left", braid.left_state(), "right", braid.right_state(), "coeff", coeff, type(coeff))
x = A.dot("1 2", 1)
print("dot:", x)
el = (t12 / t21) * psi
print("scaled:", el)
for braid, coeff in el:
    print(" coeff", coeff, coeff.parent())
    print(" dict", coeff.dict() if hasattr(coeff, "dict") else None)
A3 = Alg(["A", 2], "1 1 2", invertible=True)
w = A3.word("1 1 2", (1, 2, 1))
print("word 121 on 112:", w)
for braid, coeff in w:
    print(" braid word", braid.word(), "left", braid.left_state(), coeff)
print("variable names:", D.variable_names())
