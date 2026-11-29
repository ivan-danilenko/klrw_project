import sys, importlib, json, time
sys.path.insert(0, "/Users/marco/Documents/-research/klrw_project/experiments/cup_brane/proofs/checks")
L = importlib.import_module("17_lib"); T = importlib.import_module("16_lib"); LF = importlib.import_module("17_lift")
st = L.Stack(["A",5], 3, [int(c) for c in "345234123"])
O, D = st.O, st.S.D
R6 = T.map_from_json(O, json.load(open("17_data/lift_A5_345234123_red3_nur_42t_4_3t_4_5.json"))["R"])
R8 = T.map_from_json(O, json.load(open("17_data/lift_A5_345234123_red3_nur_22t_2_1t_2_3.json"))["R"])
n6, n8 = D("r_4^2*t_4_3*t_4_5"), D("r_2^2*t_2_1*t_2_3")
for sg in (1, -1):
    diff = lambda I: T.addrows({K: n8 * x for K, x in R6.get(I, {}).items()}, {K: sg * n6 * x for K, x in R8.get(I, {}).items()}, coeffs=[1, -1])
    G = LF.GenLifter(st, st.CL(), st.CR(), 2, st.off_psi + st.mdeg("r_4^2*t_4_3*t_4_5*r_2^2*t_2_1*t_2_3") - st.mdeg("t_4_3") + st.mdeg("t_4_3"), st.dL, st.dR, -1, diff)
    # degree of g: that of nu6 nu8 R, plus the shift between R (|K|=|I|+1) and g (|K|=|I|+2): g d_R has R's degree
    G.off = st.o_R + st.mdeg("r_4^2*t_4_3*t_4_5*r_2^2*t_2_1*t_2_3")
    t0 = time.time()
    ok = G.run(False)
    print("nu_8 R(nu_6) - (%+d) nu_6 R(nu_8) = d_L g - g d_R: %s [%.1fs]" % (sg, "SOLVABLE (homotopic)" if ok else "not solvable", time.time() - t0), flush=True)
