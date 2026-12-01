"""27 round 2: (c) the non-monomial elements of B (27_cb_mono.py) vs the images of 26's complement types under the
bijection of 27_cb_cmp26.py (27_data/cb_bij26_CASE.json).   python3 27_cb_monocheck.py CASE"""
import json, sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
case = sys.argv[1]
b = json.load(open(os.path.join(HERE, "27_data", "cb_bij26_%s.json" % case)))
m = json.load(open(os.path.join(HERE, "27_data", "cb_mono_%s.json" % case)))
img = set(b["type_to_b"][str(i)] for i in b["complement_types"])
nm = set(m["nonmonomial"])
print("%s: non-monomial elements %d, images of 26's complements %d, equal: %s; whole types mapped to monomial "
      "elements: %d / %d" % (case, len(nm), len(img), nm == img,
                             sum(1 for i, k in b["type_to_b"].items() if int(i) not in b["complement_types"]
                                 and k in set(m["monomial"])), len(b["type_to_b"]) - len(b["complement_types"])))
