"""
23, round 4 (repair R5 of R23c) -- the merge of the Gr(3,6)/456 pieces into 23_data/gr36_all_456.json, as a script (round 3
had assembled the file by hand).

Pieces (23 section 14.4): parts a (supports <= 7), b, c (support 8), d2 (support 9, minor strata), e (support 9, generic
stratum with C = AB), all in the chart at 456; part f (the stratum "only p_123 = det A vanishes"), computed in the chart at
124, where it is a support-8 stratum with one component K = {a2_2 = 0}.  Translation of part f (the only hand step of round 3,
now explicit and checked): in the chart at 124 the coordinate a2_2 is p_123 / p_124 (R23c section 2.2), so its zero set is the
Plucker hyperplane {p_123 = 0}, which in the chart at 456 is {det A = 0}.  The script asserts that part f consists of exactly
that one component (dim 8, K = [a2_2]) and writes the det-A component in 456-chart coordinates.

    python3 23_gr36merge.py [--write OUT]     (default: compare with the stored 23_data/gr36_all_456.json)
"""
import os
import sys
import json

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "23_data")
PARTS = ["gr36_part_a.json", "gr36_part_b.json", "gr36_part_c.json", "gr36_part_d2.json", "gr36_part_e.json"]
DET = ("a0_0*a1_1*a2_2 - a0_0*a1_2*a2_1 - a0_1*a1_0*a2_2 + a0_1*a1_2*a2_0 + a0_2*a1_0*a2_1 - a0_2*a1_1*a2_0")


def main():
    comps = []
    head = None
    for f in PARTS:
        P = json.load(open(os.path.join(D, f)))
        assert P["tag"] == "A_3_6_456_char32003", f
        head = head or {k: P[k] for k in ("tag", "n", "N", "anames")}
        comps.extend(P["comps"])
    Fp = json.load(open(os.path.join(D, "gr36_part_f_chart124.json")))
    assert Fp["tag"] == "A_3_6_124_char32003" and len(Fp["comps"]) == 1
    c = Fp["comps"][0]
    assert c["K"] == ["a2_2"] and c["dimK"] == 8, c
    comps.append({"support": head["anames"], "forest": 5, "dimK": 8, "smooth": False, "K": [DET], "ell_known": [1, 1, 1],
                  "note": "stratum M={det}: computed in the chart at 124 (23_logs/gr36_part_f_chart124.log): one component, "
                          "K = {p_123 = 0} = {det A = 0}; local IH at 456 = H*(P^2) by the small resolution {(A, l): l in ker A}"})
    keys = [json.dumps(sorted(x["K"])) for x in comps]
    assert len(set(keys)) == len(keys), "duplicate components"
    out = dict(head, comps=comps, parts=PARTS + ["gr36_part_f_chart124.json (det divisor, entered by hand in 456-chart coordinates)"])
    print("merged %d components (%s + 1 from part f)" % (len(comps), " + ".join(
        str(len(json.load(open(os.path.join(D, f)))["comps"])) for f in PARTS)))
    a = sys.argv[1:]
    if "--write" in a:
        json.dump(out, open(a[a.index("--write") + 1], "w"))
        print("written")
    else:
        S = json.load(open(os.path.join(D, "gr36_all_456.json")))
        same = json.dumps(S, sort_keys=True) == json.dumps(out, sort_keys=True)
        print("identical to the stored 23_data/gr36_all_456.json: %s" % same)
        if not same:
            sk = set(json.dumps(x, sort_keys=True) for x in S["comps"])
            ok = set(json.dumps(x, sort_keys=True) for x in out["comps"])
            print("   components only stored: %d, only merged: %d" % (len(sk - ok), len(ok - sk)))


if __name__ == "__main__":
    main()
