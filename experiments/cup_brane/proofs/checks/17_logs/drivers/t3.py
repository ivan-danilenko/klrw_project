import sys, importlib, time
sys.path.insert(0, "/Users/marco/Documents/-research/klrw_project/experiments/cup_brane/proofs/checks")
L = importlib.import_module("17_lib")
st = L.Stack(["A", 3], 2, [2,1,3,2,1,3,2])
for nu in ["r_1*t_1_2", "r_3*t_3_2", "r_1^2*t_1_2", "r_3^2*t_3_2", "r_1*t_1_2*r_3*t_3_2"]:
    st.division(nu)
