import sys, importlib
sys.path.insert(0, "/Users/marco/Documents/-research/klrw_project/experiments/cup_brane/proofs/checks")
L = importlib.import_module("17_lib")
for w in ["2112132", "2112312", "2123132"]:
    st = L.Stack(["A", 3], 2, [int(c) for c in w])
    st.edge_test("1", dims=True, want_solution=False)
    st.division("1")
