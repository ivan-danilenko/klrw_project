import sys, importlib, time
sys.path.insert(0, "/Users/marco/Documents/-research/klrw_project/experiments/cup_brane/proofs/checks")
L = importlib.import_module("17_lib"); CP = importlib.import_module("17_campaign")
ct = [sys.argv[1], int(sys.argv[2])]; red = int(sys.argv[3]); w = sys.argv[4]
st = L.Stack(ct, red, [int(c) for c in w])
for nu in sys.argv[5:]:
    t0 = time.time()
    ok = CP.h0_mono(st, nu)
    print("%s red %d nu=%s: levels <= 1, monotone: %s [%.1fs]" % (w, red, nu, "SOLVABLE" if ok else "not solvable", time.time()-t0), flush=True)
