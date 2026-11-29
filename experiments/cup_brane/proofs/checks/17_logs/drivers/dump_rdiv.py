import sys, importlib, json
sys.path.insert(0, "/Users/marco/Documents/-research/klrw_project/experiments/cup_brane/proofs/checks")
RU = importlib.import_module("16_rules")
T = importlib.import_module("16_lib")
ct = [sys.argv[1], int(sys.argv[2])]; red = int(sys.argv[3]); w = sys.argv[4]
W = RU.OneTwin(ct, red, [int(c) for c in w])
R = {I: W.R(I) for I in W.O.CL()}
json.dump(dict(ct=ct, red=red, word=w, nu="1", R=T.map_to_json(R)), open("17_data/rdiv14_%s_red%d.json" % (w, red), "w"))
print("a", W.a, "z", W.z, "zp", W.zp)
