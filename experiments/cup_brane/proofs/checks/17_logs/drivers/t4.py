import sys, importlib
sys.path.insert(0, "/Users/marco/Documents/-research/klrw_project/experiments/cup_brane/proofs/checks")
KS = importlib.import_module("17_ksparse")
RD = importlib.import_module("17_rdiv")
L = importlib.import_module("17_lib")
for ct, red, w in [(["A",2],2,"21221"), (["A",3],1,"123223"), (["A",3],2,"212231"), (["A",3],2,"213221")]:
    st = L.Stack(ct, red, [int(c) for c in w])
    a = st.same[0]
    lk = RD.linkers_of_arc(st.S, a, st.m)
    nu = RD.nu_nf(st, lk[0])
    print("=== %s red %d: a=%d linkers %s nu(z=%d) = %s" % (w, red, a, lk, lk[0], nu), flush=True)
    KS.run(ct, red, [int(c) for c in w], nu, store=True, verbose=(w in ("123223",)))
