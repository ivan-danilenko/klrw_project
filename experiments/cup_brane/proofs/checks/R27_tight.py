"""
R27 -- tight monomials of (f (x) V (x) V*)_0 from the referee's own canonical basis (R27_logs/cb_CASE.json): states s with
m_s in B (one element, coefficient 1), compared class by class with front 26's whole states (26_data/whole_CASE.json).
    python3 R27_tight.py CASE
"""
import sys, os, json
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
case = sys.argv[1]
cb = json.load(open(os.path.join(HERE, "R27_logs", "cb_%s.json" % case)))
st = cb["states"]
tight = {s: int(list(ex)[0]) for s, ex in st.items() if len(ex) == 1 and list(ex.values())[0] == {"0": 1}}
cls = Counter(tight.values())
wh = json.load(open(os.path.join(HERE, "26_data", "whole_%s.json" % case)))
agree = 0
for c in wh["classes"]:
    k = tight.get(c["member"])
    if k is not None and cls[k] == c["nstates"]:
        agree += 1
print("%s: tight states %d in %d classes; 26's whole states %d in %d classes; 26's classes whose member is tight with "
      "the same class size: %d / %d; set of tight states = union of 26's classes (by size): %s"
      % (case, len(tight), len(cls), wh["nwhole"], len(wh["classes"]), agree, len(wh["classes"]),
         sum(cls.values()) == wh["nwhole"]))
# f-monomials (all black strands left of both reds) that are tight
fl = [s for s in tight if s.split()[-2].startswith("W") and s.split()[-1].startswith("W")]
print("  tight states with all black strands left of both red strands (monomials of f): %d" % len(fl))
