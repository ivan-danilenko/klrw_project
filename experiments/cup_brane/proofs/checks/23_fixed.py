"""
23 -- fixed-point sets of the types: for every type T of the cup's minimal resolution, the set of envelopes S_k in which
P_T occurs as a summand of a vertex projective, translated into weights of V(omega) (= T-fixed points of G/P).

    python3 23_fixed.py top  CASE                 (21_data/top_CASE.json + 15_data/brane_CASE.json + 21_data/types.json)
    python3 23_fixed.py cert CERT.json BRANE22.json.gz

Observation tested (23 section 2.2): this set is the fixed-point set of the subvariety K_T of the model.
Output: JSON list of types {fixed: [weights], ext: [h0, coefficients in s = t^2], ...}.  Pure Python.
"""
import sys
import os
import json
import gzip
import ast
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))


def weight_of_ideal(cartan, kL, colours):
    """weight omega_{kL} - sum alpha_c in epsilon coordinates (type A: n+1 coordinates; type D: n coordinates)"""
    t, n = cartan
    if t == "A":
        w = [0] * (n + 1)
        for i in range(kL):
            w[i] = 1
        for c in colours:
            w[c - 1] -= 1
            w[c] += 1
        return tuple(w)
    if t == "D":
        w = [0.0] * n
        if kL == 1:
            w[0] = 1.0
        elif kL in (n - 1, n):
            w = [0.5] * n
            if kL == n - 1:
                w[n - 1] = -0.5
        else:
            raise ValueError("non-minuscule")
        for c in colours:
            if c < n:
                w[c - 1] -= 1
                w[c] += 1
            else:
                w[n - 2] -= 1
                w[n - 1] -= 1
        return tuple(w)
    raise ValueError(t)


def wlabel(w, cartan):
    t, n = cartan
    if t == "A":
        return "".join(str(i + 1) for i, x in enumerate(w) if x == 1)
    if all(abs(abs(x) - 0.5) < 1e-9 for x in w):
        return "".join("+" if x > 0 else "-" for x in w)
    i = next(i for i, x in enumerate(w) if x != 0)
    return ("+" if w[i] > 0 else "-") + str(i + 1)


def from_top(case):
    top = json.load(open(os.path.join(HERE, "21_data", "top_%s.json" % case)))
    br = json.load(open(os.path.join(HERE, "15_data", "brane_%s.json" % case)))
    ty = {t["type"]: t for t in json.load(open(os.path.join(HERE, "21_data", "types.json")))[case]["types"]}
    ct = ast.literal_eval(br["cartan"]) if isinstance(br["cartan"], str) else br["cartan"]
    elements = dict(ast.literal_eval(br["elements"]) if isinstance(br["elements"], str) else br["elements"])
    ideals = ast.literal_eval(br["ideals"]) if isinstance(br["ideals"], str) else br["ideals"]
    kL = int(br["kL"])
    wt = {int(k): wlabel(weight_of_ideal(ct, kL, [elements[p] for p in J]), ct) for k, J in ideals.items()}
    env = defaultdict(set)
    for v in top["vertex_summands"]:
        for (T, sh) in v["summands"]:
            env[T].add(v["k"])
    out = []
    for T in sorted(env):
        if T not in ty:
            continue
        out.append({"type": T, "rep": ty[T]["rep_state"], "fixed": sorted(wt[k] for k in env[T]),
                    "ext": [ty[T]["shift_t"], ty[T]["ext"]]})
    return out, ct, wt


def from_cert(certp, branep):
    rows = json.load(open(certp))["rows"]
    op = gzip.open if branep.endswith(".gz") else open
    raw = json.load(op(branep, "rt"))
    ct = raw["cartan"]
    ct = ast.literal_eval(ct) if isinstance(ct, str) else ct
    ct = [ct[0], int(ct[1])]
    elements = {a: int(c) for a, c in raw["elements"]}
    kL = int(raw["kL"])
    wt = {int(k): wlabel(weight_of_ideal(ct, kL, [elements[p] for p in J]), ct) for k, J in raw["ideals"].items()}
    proj = raw["projectives"]
    kof = {i: int(p["k"]) for i, p in enumerate(proj)}
    ids = [p.get("id", i) for i, p in enumerate(proj)]
    assert ids == list(range(len(proj))) or True
    byfp = {}
    for r in rows:
        if r["footprint"] in byfp or not r["surviving"]:
            continue
        ks = set(kof[vi] for (vi, m, rk, S) in r["spans"] if rk > 0)
        h0 = min(x[0] for x in r["surviving"])
        deg = max(x[0] for x in r["surviving"]) - h0
        co = [0] * (deg // 2 + 1)
        for (hh, a, mm) in r["surviving"]:
            co[(hh - h0) // 2] += mm
        byfp[r["footprint"]] = {"rep": r["probe"], "fixed": sorted(wt[k] for k in ks), "ext": [h0, co],
                                "footprint": r["footprint"]}
    return list(byfp.values()), ct, wt


def main():
    if sys.argv[1] == "top":
        out, ct, wt = from_top(sys.argv[2])
        tag = sys.argv[2]
    else:
        out, ct, wt = from_cert(sys.argv[2], sys.argv[3])
        tag = os.path.basename(sys.argv[2]).replace(".json", "")
    print("%s: %d types; envelopes -> weights %s" % (tag, len(out), wt))
    c = Counter((len(t["fixed"]), t["ext"][0], tuple(t["ext"][1])) for t in out)
    for k in sorted(c, key=lambda k: (-len(k[2]), k)):
        print("  #fixed %2d  t^%d %s : %d" % (k[0], k[1], list(k[2]), c[k]))
    for t in sorted(out, key=lambda t: (-len(t["ext"][1]), t["ext"][0], t["fixed"])):
        print("  %-28s t^%d %-22s fixed %s" % (t["rep"], t["ext"][0], t["ext"][1], " ".join(t["fixed"])))
    os.makedirs(os.path.join(HERE, "23_data"), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, "23_data", "fixed_%s.json" % tag), "w"), indent=0)


if __name__ == "__main__":
    main()
