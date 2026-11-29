import sys, importlib, time
sys.path.insert(0, "/Users/marco/Documents/-research/klrw_project/experiments/cup_brane/proofs/checks")
L = importlib.import_module("17_lib")
st = L.Stack(["A", 3], 2, [2,1,3,2,1,3,2])
print("N", st.N, "same", st.same, "o_R", st.o_R)
for nu in ["1", "r_1^2*t_1_2", "r_3^2*t_3_2", "r_1^2*t_1_2*r_3^2*t_3_2"]:
    st.edge_test(nu, dims=True, want_solution=False)
