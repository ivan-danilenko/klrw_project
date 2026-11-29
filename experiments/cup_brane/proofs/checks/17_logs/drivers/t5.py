import sys, importlib
sys.path.insert(0, "/Users/marco/Documents/-research/klrw_project/experiments/cup_brane/proofs/checks")
RD = importlib.import_module("17_rdiv")
for ct, red, w in [(["A",2],1,"12112"), (["A",2],2,"21221"), (["A",3],1,"123223"), (["A",3],2,"212231"), (["A",3],2,"213221")]:
    RD.run_ruleK(ct, red, [int(c) for c in w], negctrl=True)
