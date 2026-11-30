"""
23, round 6 -- the labelled test of the model on the whole sl_6 omega_3 cup (23 section 20):

  G2  types (21_data/r8_types_A5_w3.json: envelopes with survivors F_T, d_T = 9 - h_0) <-> components of Lambda
      (23_data/gr36_components.json, from 23_gr36glue.py: fixed-point set, dim K), by the key (fixed-point set, dim);
  G3  P1 at the smooth fixed points: one survivor of T in envelope J, at cup degree h = N + 2r - d,
      r = number of repelling basis exchanges at p_J (exchange i -> j with j < i; cocharacter <lambda, eps_i> = i);
  and lists, for the singular (component, fixed point) pairs, the KLRW survivors (for G4, 23_gr36eta.py).

    python3 23_gr36match.py [--out 23_data/gr36_match.json]

Pure Python.  Dictionary envelope k -> fixed point: the weight of J_k (23 section 20.0), recomputed here from the poset.
"""
import sys
import os
import json
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
N = 9


def envelope_points(d):
    col = dict((e, c) for e, c in d["elements"])
    out = {}
    for k, J in d["ideals"].items():
        w = Counter({1: 1, 2: 1, 3: 1})
        for e in J:
            c = col[e]
            w[c] -= 1
            w[c + 1] += 1
        assert all(v in (0, 1) for v in w.values())
        out[int(k)] = "".join(str(i) for i in sorted(i for i in w if w[i] > 0))
    return out


def main():
    a = sys.argv[1:]
    d = json.load(open(os.path.join(HERE, "21_data", "r8_types_A5_w3.json")))
    G = json.load(open(os.path.join(HERE, "23_data", "gr36_components.json")))
    E = envelope_points(d)
    if "--twist" in a:      # negative controls: a wrong dictionary (complement, i -> 7 - i, or both)
        tw = a[a.index("--twist") + 1]
        f = {"comp": lambda S: "".join(sorted(set("123456") - set(S))),
             "sigma": lambda S: "".join(sorted(str(7 - int(x)) for x in S)),
             "sigmacomp": lambda S: "".join(sorted(str(7 - int(x)) for x in set("123456") - set(S)))}[tw]
        E = {k: f(v) for k, v in E.items()}
        print("CONTROL: dictionary twisted by %s" % tw)
    print("dictionary envelope -> fixed point: %s" % " ".join("%d:%s" % (k, E[k]) for k in sorted(E)))
    comps = G["comps"]
    ckey = {}
    for ci, c in enumerate(comps):
        ckey.setdefault((tuple(sorted(c["fixed"])), c["dimK"]), []).append(ci)
    tkey = {}
    for r in d["rows"]:
        F = tuple(sorted(E[int(k)] for k in r["fixed_points"]))
        tkey.setdefault((F, N - r["ext"][0]), []).append(r["tid"])
    both = set(ckey) & set(tkey)
    print("G2: %d types, %d components; distinct keys %d / %d; common keys %d; keys with multiplicity > 1: types %d, "
          "components %d; multiplicities equal on common keys: %s" % (
              len(d["rows"]), len(comps), len(tkey), len(ckey), len(both),
              sum(1 for v in tkey.values() if len(v) > 1), sum(1 for v in ckey.values() if len(v) > 1),
              all(len(tkey[x]) == len(ckey[x]) for x in both)))
    only_t = [x for x in tkey if x not in ckey]
    only_c = [x for x in ckey if x not in tkey]
    print("    keys only among types: %d; only among components: %d" % (len(only_t), len(only_c)))
    match = {}
    for x in both:
        if len(tkey[x]) == 1 and len(ckey[x]) == 1:
            match[tkey[x][0]] = ckey[x][0]
    print("    bijection type -> component on unique keys: %d of %d types" % (len(match), len(d["rows"])))
    rows = {r["tid"]: r for r in d["rows"]}
    Einv = {v: k for k, v in E.items()}
    # G3
    g3 = Counter()
    fails = []
    sing = []
    for tid, ci in sorted(match.items()):
        r, c = rows[tid], comps[ci]
        M = set(c["fixed"])
        dK = c["dimK"]
        for p in c["fixed"]:
            k = Einv[p]
            surv = r["env"].get(str(k), {}).get("surviving", [])
            obs = sorted((h, m) for h, a_, m in surv)
            if p in c["smooth_at"]:
                rr = 0
                P_ = set(int(x) for x in p)
                for i in P_:
                    for j in range(1, 7):
                        if j in P_ or j >= i:
                            continue
                        T2 = "".join(str(x) for x in sorted(P_ - {i} | {j}))
                        rr += T2 in M
                pred = [(N + 2 * rr - dK, 1)]
                ok = (obs == pred)
                g3[ok] += 1
                if not ok:
                    fails.append((tid, p, obs, pred))
            else:
                sing.append(dict(tid=tid, comp=ci, point=p, envelope=k, survivors=obs))
        # envelopes with survivors outside the fixed-point set (impossible if keys agree; checked)
        extra = [k for k in r["env"] if E[int(k)] not in M and r["env"][k].get("surviving")]
        assert not extra
    print("G3 (P1 at smooth points): %d pairs hold, %d fail" % (g3[True], g3[False]))
    for f in fails[:20]:
        print("    FAIL type %d at %s: survivors %s, predicted %s" % f)
    nsurv = Counter(sum(m for h, m in s["survivors"]) for s in sing)
    print("singular (type, fixed point) pairs: %d; by total number of survivors: %s" % (len(sing), sorted(nsurv.items())))
    if "--out" in a:
        json.dump(dict(dictionary=E, match={str(t): c for t, c in match.items()}, singular=sing,
                       g3=dict(hold=g3[True], fail=g3[False])), open(a[a.index("--out") + 1], "w"), indent=0)


if __name__ == "__main__":
    main()
