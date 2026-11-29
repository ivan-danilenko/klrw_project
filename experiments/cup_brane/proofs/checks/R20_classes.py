"""R20 -- the class of the H_0 state W_L w W_R (w a linear extension) under psi^2 = 1 swaps: size and members."""
import os, sys, importlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import R20_lib as R
LD = importlib.import_module("15_load")
from degree_model import edges as dynkin_edges
for path, st in [("15_data/brane_A3_w2.json", "(W2, V2, V1, V3, V2, W2)"), ("15_data/brane_D4_w1.json", "(W1, V1, V2, V4, V3, V2, V1, W1)"),
                 ("15_data/brane_A4_w2.json", "(W2, V2, V3, V1, V2, V4, V3, W3)")]:
    br = LD.load_brane(path)
    K = br["ctx"].KLRW
    e0 = br["env"][0].state(frozenset())
    states = R.all_states(K, [x for x in e0 if not x.is_framing()], [x for x in e0 if x.is_framing()])
    cls = R.isomorphic_classes(states, dynkin_edges(list(br["raw"]["cartan"])), None)
    c = [c for c in cls if any(str(x) == st for x in c)][0]
    R.log(path, "states", len(states), "classes", len(cls), "; class of", st, "has", len(c), "states:", sorted(str(x) for x in c))
