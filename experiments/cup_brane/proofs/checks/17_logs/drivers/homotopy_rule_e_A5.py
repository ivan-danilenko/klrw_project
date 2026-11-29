import sys, importlib, json, time
sys.path.insert(0, "/Users/marco/Documents/-research/klrw_project/experiments/cup_brane/proofs/checks")
L = importlib.import_module("17_lib"); T = importlib.import_module("16_lib"); LF = importlib.import_module("17_lift")
RF = importlib.import_module("17_rule_e_formula")
E = RF.RuleE(["A",5], 3, [int(c) for c in "345234123"], z=6)
st = E.st
R6 = T.map_from_json(st.O, json.load(open("17_data/lift_A5_345234123_red3_nur_42t_4_3t_4_5.json"))["R"])
for sg in (1, -1):
    diff = lambda I: T.addrows(E.R(I), {K: sg * x for K, x in R6.get(I, {}).items()}, coeffs=[1, -1])
    G = LF.GenLifter(st, st.CL(), st.CR(), 2, st.o_R + st.mdeg("r_4^2*t_4_3*t_4_5"), st.dL, st.dR, -1, diff)
    t0 = time.time(); ok = G.run(False)
    print("RuleE(z=6) - (%+d) R_lift(nu_6) = d_L g - g d_R: %s [%.1fs]" % (sg, "SOLVABLE (homotopic)" if ok else "not solvable", time.time() - t0), flush=True)
