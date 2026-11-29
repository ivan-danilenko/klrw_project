"""
16 -- print the one-stack maps (R, H) of a test-set record (16_data/onestack_*.json) by move pattern.

    python3 16_show.py 16_data/onestack_brane_A3_w2.json [component-substring] [Y|X] [R|H]
"""
import os
import sys
import json
import importlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
T = importlib.import_module("16_lib")
KH = importlib.import_module("14_khom")
log = T.log


def describe_map(O, M, maxshow=None):
    S = O.S
    n = 0
    for I, row in sorted(M.items(), key=lambda t: (len(t[0]), sorted(t[0]))):
        for K, el in sorted(row.items(), key=lambda t: (len(t[0]), sorted(t[0]))):
            for line in KH.describe(S, I, K, el):
                log("   %s -> %s : %s" % (sorted(I), sorted(K), line))
                n += 1
                if maxshow and n >= maxshow:
                    return


def load_side(path, comp=None, side="Y"):
    raw = json.load(open(path))
    ct = raw["ct"]
    out = []
    for r in raw["results"]:
        if "record" not in r:
            continue
        rec = r["record"]
        if comp and comp not in rec["tag"]:
            continue
        s = rec[side]
        if "word" not in s:
            continue
        O = T.onestack(ct, s["red"], [int(ch) for ch in s["word"]])
        R = T.map_from_json(O, r["maps"][side]["R"])
        H = T.map_from_json(O, r["maps"][side]["H"])
        out.append((rec, s, O, R, H))
    return out


if __name__ == "__main__":
    path = sys.argv[1]
    comp = sys.argv[2] if len(sys.argv) > 2 else None
    side = sys.argv[3] if len(sys.argv) > 3 else "Y"
    what = sys.argv[4] if len(sys.argv) > 4 else "RH"
    for rec, s, O, R, H in load_side(path, comp, side):
        log("%s side %s: word %s red %s N=%s mu0=%s b=%s" % (rec["tag"], side, s["word"], s["red"], s["N"], s["mu0"], s.get("b")))
        if "R" in what:
            log(" R:")
            describe_map(O, R)
        if "H" in what:
            log(" H:")
            describe_map(O, H)
