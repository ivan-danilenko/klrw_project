import sys, importlib, json
sys.path.insert(0, "/Users/marco/Documents/-research/klrw_project/experiments/cup_brane/proofs/checks")
L = importlib.import_module("17_lib"); T = importlib.import_module("16_lib"); RF = importlib.import_module("17_rule_e_formula")
SH = importlib.import_module("16_show")
E = RF.RuleE(["A",5], 3, [int(c) for c in "345234123"], z=6)
st = E.st; D = st.S.D
(rec, s, O2, Rdata, H), = SH.load_side("16_data/onestack_first_A5_w3_s0.json", None, "Y")
for sg in (1, -1):
    diff = sum(1 for I in st.CL() if T.addrows(Rdata.get(I, {}), {K: sg * D("r_2^2*t_2_1*t_2_3") * x for K, x in E.R(I).items()}, coeffs=[1, -1]))
    print("stored true edge (sl_6 w3 s0) == %+d * r_2^2 t_21 t_23 * RuleE(z=6) at all but %d of %d sources" % (sg, diff, len(st.CL())), flush=True)
E2 = RF.RuleE(["D",5], 4, [int(c) for c in "4352341235"])
R = T.map_from_json(E2.st.O, json.load(open("17_data/lift_D5_4352341235_red4_nur_32t_3_2t_3_4.json"))["R"])
diff = sum(1 for I in E2.st.CL() if T.addrows(R.get(I, {}), E2.R(I), coeffs=[1, -1]))
print("D_5 w5 s0: lifted edge == RuleE at all but %d of %d sources" % (diff, len(E2.st.CL())), flush=True)
