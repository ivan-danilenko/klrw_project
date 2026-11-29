import sys, importlib, time, json
sys.path.insert(0, "/Users/marco/Documents/-research/klrw_project/experiments/cup_brane/proofs/checks")
L = importlib.import_module("17_lib")
T = importlib.import_module("16_lib")
RD = importlib.import_module("17_rdiv")
SH = importlib.import_module("16_show")
st = L.Stack(["A",5], 3, [int(c) for c in "345234123"])
O, D = st.O, st.S.D
(rec, s, O2, Rdata, H), = SH.load_side("16_data/onestack_first_A5_w3_s0.json", None, "Y")
assert O2 is O
for nu, other in [("r_4^2*t_4_3*t_4_5", "r_2^2*t_2_1*t_2_3"), ("r_2^2*t_2_1*t_2_3", "r_4^2*t_4_3*t_4_5")]:
    tag = nu.replace("*","").replace("^","")
    R = T.map_from_json(O, json.load(open("17_data/lift_A5_345234123_red3_nu%s.json" % tag))["R"])
    k = T.map_from_json(O, json.load(open("17_data/liftk_A5_345234123_red3_nu%s.json" % tag))["k"])
    Dv = RD.Division(st, lambda I: k.get(I, {}), nu)
    nd, an = Dv.check()
    same = sum(1 for I in st.CL() if T.addrows(Dv.R(I)[0], R.get(I, {}), coeffs=[1, -1]))
    print("nu=%s: (nu Psi - d_L k + k d_R)/zeta' non-divisible at %d, anti-chain defects %d, quotient != lifted R at %d of %d" % (nu, len(nd), len(an), same, len(st.CL())), flush=True)
    nd2, _ = RD.Division(st, lambda I: {K: -x for K, x in k.get(I, {}).items()}, nu).check()
    print("   negative control (k -> -k): non-divisible at %d" % len(nd2), flush=True)
    for sg in (1, -1):
        diff = sum(1 for I in st.CL() if T.addrows(Rdata.get(I, {}), {K: sg * D(other) * x for K, x in R.get(I, {}).items()}, coeffs=[1, -1]))
        print("   stored edge (mu0 = %s) == %+d * %s * R_lift at all but %d sources" % (s["mu0"], sg, other, diff), flush=True)
