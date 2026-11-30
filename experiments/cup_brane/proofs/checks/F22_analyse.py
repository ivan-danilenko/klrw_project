"""
F22 (fixer of R22) -- summary of the Round 3 results for one brane, and the cross-check of Lemma R3.4 (supports of the
Delta_k) against the Delta-dimensions computed by Singular at every class (DDIM lines of the module complex):
every class outside U_k Supp(Delta_k) must have all Delta-dimensions 0, every class inside must have one > 0.

    sage -python F22_analyse.py TAG [SPEC]        (needs F22_data/h3_<TAG>_<SPEC>.json and modcx_<TAG>_<SPEC>*.json)
"""
import os
import sys
import json
import gzip
import glob
import importlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
MX = importlib.import_module("F22_modcx")


def main(tag, spec="one"):
    raw = json.load(gzip.open(os.path.join(HERE, "22_data", "brane_%s.json.gz" % tag), "rt"))
    h3 = json.load(open(os.path.join(HERE, "F22_data", "h3_%s_%s.json" % (tag, spec))))
    classes, cid = MX.all_classes(raw)
    sup, nst = MX.support_classes(raw, h3, cid)
    sup = set(sup)
    print("%s [%s]: H3 all_ok %s (%d stack words); %d classes, %d meet the supports of the Delta_k" % (
        tag, spec, h3["all_ok"], len(h3["words"]), len(classes), len(sup)))
    for p in sorted(glob.glob(os.path.join(HERE, "F22_data", "modcx_%s_%s*.json" % (tag, spec)))):
        mc = json.load(open(p))
        rows = mc["rows"]
        ok = sum(r["ok"] for r in rows)
        out_bad = [r for r in rows if r["class"] not in sup and any(v != 0 for v in r["delta_dims"].values())]
        in_zero = [r for r in rows if r["class"] in sup and not any(v > 0 for v in r["delta_dims"].values())]
        Lrows = [r for r in rows if r["L_class"]]
        print("   %s: %d classes tested (%d in the support, %d outside), all ok: %s (%d ok); L class: %s; "
              "Lemma R3.4 cross-check: outside the support all Delta = 0: %s, inside some Delta > 0: %s; negctrl: %s" % (
                  os.path.basename(p), len(rows), sum(r["class"] in sup for r in rows),
                  sum(r["class"] not in sup for r in rows), ok == len(rows), ok,
                  [(r["exact_pos"], r["h0"]) for r in Lrows], not out_bad, not in_zero, mc.get("negctrl")))
        if out_bad or in_zero:
            print("      violations:", [(r["class"], r["delta_dims"]) for r in (out_bad + in_zero)[:5]])


if __name__ == "__main__":
    main(*sys.argv[1:])
