import sys, importlib, time
sys.path.insert(0, "/Users/marco/Documents/-research/klrw_project/experiments/cup_brane/proofs/checks")
RD = importlib.import_module("17_rdiv")
t0=time.time()
RD.run_ruleK(["D",5], 4, [int(c) for c in "4352341235"], negctrl=False, verbose=3)
print("done %.1f" % (time.time()-t0))
