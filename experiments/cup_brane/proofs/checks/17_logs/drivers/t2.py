import sys, importlib, time
sys.path.insert(0, "/Users/marco/Documents/-research/klrw_project/experiments/cup_brane/proofs/checks")
L = importlib.import_module("17_lib")
st = L.Stack(["A", 2], 1, [1,2,1,1,2])
for nu in ["1", "r_1", "t_1_2", "r_1*t_1_2", "r_1^2*t_1_2", "r_1*t_1_2^2", "r_1*t_1_2*t_2_1", "r_1^2*u_1", "r_1^2*t_1_2*u_1", "r_1^2*t_1_2^2", "r_1^3*t_1_2*u_1", "r_1^2*r_2*t_1_2*u_1"]:
    st.division(nu)
