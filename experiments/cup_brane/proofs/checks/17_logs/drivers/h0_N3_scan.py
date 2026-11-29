import sys, importlib, time, itertools
sys.path.insert(0, "/Users/marco/Documents/-research/klrw_project/experiments/cup_brane/proofs/checks")
L = importlib.import_module("17_lib"); CP = importlib.import_module("17_campaign")
ct = [sys.argv[1], int(sys.argv[2])]; red = int(sys.argv[3]); w = sys.argv[4]; base = sys.argv[5]; params = sys.argv[6].split(","); maxd = int(sys.argv[7])
st = L.Stack(ct, red, [int(c) for c in w])
D = st.S.D
found = []
t0 = time.time()
for d in range(0, maxd + 1):
    for comb in itertools.combinations_with_replacement(params, d):
        mono = base + ("*" + "*".join(comb) if comb else "")
        md = D(mono)
        if any(md.quo_rem(D(f))[1].is_zero() for f in found):
            continue
        ok = CP.h0_mono(st, mono)
        if ok:
            found.append(mono)
            print("  %s: nu = %s SOLVABLE (levels <= 1, monotone) [%.1fs]" % (w, mono, time.time() - t0), flush=True)
print("SCAN %s red %d: multiples of %s by monomials of degree <= %d in %s: minimal solvable %s [%.1fs]" % (w, red, base, maxd, params, found, time.time() - t0), flush=True)
