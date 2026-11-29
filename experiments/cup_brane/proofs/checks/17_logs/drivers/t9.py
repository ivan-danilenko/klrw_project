import sys, importlib
sys.path.insert(0, "/Users/marco/Documents/-research/klrw_project/experiments/cup_brane/proofs/checks")
LF = importlib.import_module("17_lift")
LF.scan_h0(["D",5], 4, [int(c) for c in "4352341235"],
   ["1", "r_3", "t_3_5", "r_3*t_3_5", "r_3^2", "r_3^2*t_3_5", "r_3*t_3_2", "r_3*t_3_4", "r_3^2*t_3_2*t_3_4", "r_3^2*t_3_4*t_3_5", "r_3^2*t_3_2*t_3_5", "r_3^4*t_3_2^2*t_3_4^2"])
LF.scan_h0(["A",5], 3, [int(c) for c in "345234123"],
   ["1", "r_4*t_4_3", "r_2*t_2_3", "r_4", "t_4_3", "r_4^2*t_4_3", "r_4^2*t_4_3*t_4_5", "r_2^2*t_2_1*t_2_3", "r_4*t_4_3*r_2*t_2_3"])
