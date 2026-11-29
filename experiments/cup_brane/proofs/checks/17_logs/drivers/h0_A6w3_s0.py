import sys, importlib, time
sys.path.insert(0, "/Users/marco/Documents/-research/klrw_project/experiments/cup_brane/proofs/checks")
L = importlib.import_module("17_lib"); CP = importlib.import_module("17_campaign"); H0 = importlib.import_module("17_h0scan")
ct, red, w = ["A",6], int(sys.argv[1].split(":")[1]) if ":" in sys.argv[1] else 4, sys.argv[1].split(":")[0]
st = L.Stack(ct, red, [int(c) for c in w])
for nu in sys.argv[2:]:
    t0 = time.time()
    ok = CP.h0_mono(st, nu)
    print("%s nu=%s: levels <= 1, monotone ansatz (all strands): %s [%.1fs]" % (w, nu, "SOLVABLE" if ok else "not solvable", time.time()-t0), flush=True)
