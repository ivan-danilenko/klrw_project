import sys, importlib, time
sys.path.insert(0, "/Users/marco/Documents/-research/klrw_project/experiments/cup_brane/proofs/checks")
LF = importlib.import_module("17_lift")
L = importlib.import_module("17_lib")
SP = importlib.import_module("17_sparse")
def h0_full(st, nu, joint=1, maxdots=6):
    Lf = LF.Lifter(st, nu, maxdots, monotone=False)
    CL = sorted(st.CL(), key=lambda I: (len(I), sorted(I)))
    block = [I for I in CL if len(I) <= joint]
    var, cols, rhs, fixed = Lf.build(block, fix_bare=True)
    if fixed is None:
        return None, 0
    n = len(var)
    cols2 = [dict() if j in fixed else cols[j] for j in range(n)]
    x = SP.exact_on_support(None, cols2, rhs, [j for j in range(n) if j not in fixed])
    return x is not None, n
for ct, red, w, nus in [(["D",5],4,"4352341235", ["1","r_3*t_3_5","r_3*t_3_2","r_3*t_3_4","r_3^2*t_3_4*t_3_5","r_3^2*t_3_2*t_3_5","r_3^2*t_3_2*t_3_4"]),
                        (["A",5],3,"345234123", ["1","r_4*t_4_3","r_2*t_2_3","r_4^2*t_4_3","r_4*t_4_3*r_2*t_2_3","r_4^2*t_4_3*t_4_5","r_2^2*t_2_1*t_2_3"])]:
    st = L.Stack(ct, red, [int(c) for c in w])
    for nu in nus:
        t0 = time.time()
        ok, n = h0_full(st, nu)
        print("  h0 (all bijections, <= 6 dots) %s nu=%-24s: %s (%d unknowns) [%.1fs]" % (w, nu, "SOLVABLE" if ok else "not solvable", n, time.time()-t0), flush=True)
