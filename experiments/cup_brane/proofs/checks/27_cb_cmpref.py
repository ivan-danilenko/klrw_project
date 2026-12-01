"""
27 round 2 -- validation of 27_cb_run.py against the referee's independent code R27_cb.py (R27_logs/cb_CASE.json):
for every state s of the block, the expansion of m_s in my canonical basis and in the referee's must agree after a
bijection of the two bases; the bijection is read off from the states with m_s = one basis element (coefficient 1).
Also: E_k and the pure-tensor coefficients agree under the bijection.

    sage -python 27_cb_cmpref.py CASE
"""
import sys, os, json, importlib, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("27_cb_lib")


def main():
    case = sys.argv[1]
    t0 = time.time()
    ld = L.Loaded(case, HERE, log=lambda *a: None)
    ref = json.load(open(os.path.join(HERE, "R27_logs", "cb_%s.json" % case)))
    rst = ref["states"]
    states = sorted(rst)
    mine, bad, _ = ld.expand_states(states)
    print("%s: %d states (all of the referee's), my expansions interpolated, inconsistent: %d (%.0f s)"
          % (case, len(states), bad, time.time() - t0))
    # bijection from tight states
    mp = {}
    conflict = 0
    for s, my in zip(states, mine):
        r = {int(k): {int(e): c for e, c in dd.items()} for k, dd in rst[s].items()}
        if len(r) == 1 and list(r.values())[0] == {0: 1} and len(my) == 1 and list(my.values())[0] == {0: 1}:
            k_ref, k_my = list(r)[0], list(my)[0]
            if mp.get(k_ref, k_my) != k_my:
                conflict += 1
            mp[k_ref] = k_my
    tight_mismatch = sum(1 for s, my in zip(states, mine)
                         if (len(rst[s]) == 1 and list(rst[s].values())[0] == {"0": 1})
                         != (len(my) == 1 and list(my.values())[0] == {0: 1}))
    print("bijection from tight states: %d of %d referee elements mapped; conflicts %d; injective %s; states tight in "
          "one basis but not the other: %d" % (len(mp), ref["dim"], conflict, len(set(mp.values())) == len(mp),
                                               tight_mismatch))
    agree = 0
    for s, my in zip(states, mine):
        r = {mp.get(int(k), -1): {int(e): c for e, c in dd.items()} for k, dd in rst[s].items()}
        if r == my:
            agree += 1
    print("expansion of m_s in the two bases equal under the bijection: %d / %d states" % (agree, len(states)))
    d = ld.d
    eE = sum(1 for k_ref, k_my in mp.items() if ref["E"][k_ref] == d["E"][k_my])
    print("E_k equal under the bijection: %d / %d" % (eE, len(mp)))
    envok = 0
    tot = 0
    for a in ref["env"]:
        for k_ref, k_my in mp.items():
            tot += 1
            if ref["env"][a][k_ref] == d["env"][a][k_my]:
                envok += 1
    print("pure-tensor coefficients d_{lambda,k} equal under the bijection: %d / %d" % (envok, tot))
    print("done (%.0f s)" % (time.time() - t0))


if __name__ == "__main__":
    main()
