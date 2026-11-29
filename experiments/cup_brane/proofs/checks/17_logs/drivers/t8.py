import sys, importlib
sys.path.insert(0, "/Users/marco/Documents/-research/klrw_project/experiments/cup_brane/proofs/checks")
RD = importlib.import_module("17_rdiv")
RD.run_ruleNF(["A",3], 2, [int(c) for c in "213221"], verbose=2)
