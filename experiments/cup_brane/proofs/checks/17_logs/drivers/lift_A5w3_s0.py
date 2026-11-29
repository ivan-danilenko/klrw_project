import sys, importlib, time, json, os
sys.path.insert(0, "/Users/marco/Documents/-research/klrw_project/experiments/cup_brane/proofs/checks")
LF = importlib.import_module("17_lift")
T = importlib.import_module("16_lib")
ct, red, w = ["A",5], 3, "345234123"
for nu in sys.argv[1:]:
    st, Lf, res = LF.run(ct, red, [int(c) for c in w], nu, joint=1, store=True)
    print(res, flush=True)
    ok, k = LF.lift_k(st, Lf.R, nu)
    if ok:
        nk = sum(len(list(e)) for r in k.values() for e in r.values())
        print("k terms", nk, flush=True)
        json.dump(dict(ct=ct, red=red, word=w, nu=nu, k=T.map_to_json(k)), open("17_data/liftk_A5_%s_red%d_nu%s.json" % (w, red, nu.replace("*","").replace("^","")), "w"))
