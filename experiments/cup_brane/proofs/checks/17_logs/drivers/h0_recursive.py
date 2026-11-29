import sys, importlib, time
sys.path.insert(0, "/Users/marco/Documents/-research/klrw_project/experiments/cup_brane/proofs/checks")
L = importlib.import_module("17_lib"); CP = importlib.import_module("17_campaign")
ct = [sys.argv[1], int(sys.argv[2])]; red = int(sys.argv[3])
for w in sys.argv[4:]:
    word = [int(c) for c in w]
    t0 = time.time()
    cands = CP.nu_recursive(ct, red, word)
    st = L.Stack(ct, red, word)
    D = st.S.D
    for nu in sorted(set(cands)):
        ok = CP.h0_mono(st, nu)
        divs = []
        for v in D(nu).variables():
            q = D(nu) // v
            divs.append(not CP.h0_mono(st, str(q)))
        print("%s red %d: recursive nu = %s: %s; proper divisors fail %d/%d [%.1fs]" % (w, red, nu, "SOLVABLE" if ok else "not solvable", sum(divs), len(divs), time.time() - t0), flush=True)
