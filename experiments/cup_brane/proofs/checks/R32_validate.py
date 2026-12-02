"""
R32 -- validation of the referee's own polynomial representation (R32_lib.Rep, 01 Def. A.2) against klrw products
computed by R26b's code (chunks SCRATCH/R26b_full, read-only):  for random 2-paths T -> U -> W of the stored complex,
    op(product alpha_TU alpha_UW) == op(alpha_TU) then op(alpha_UW)       (exact; parameters kept if --params)
with alpha = the rep arrows (first stored component of each type pair in 26_data/kosz26*).  Negative controls:
  (n1) 2 x product must be detected;  (n2) a WRONG representation (t_ab and t_ba exchanged in the bigon; only with
  --params) must be detected;  (n3) r_c -> -r_c in the same-colour letter (only with --params).

    sage -python R32_validate.py CASE N [--params]
"""
import os
import sys
import random
import pickle
import time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R32_lib as L  # noqa: E402

T0 = time.time()


def main():
    case, N = sys.argv[1], int(sys.argv[2])
    keep = "--params" in sys.argv
    cx = L.jload(os.path.join(HERE, "26_data", L.KOSZ[case]))
    summ = {s["id"]: s for s in cx["summands"]}
    state = {}
    for s in cx["summands"]:
        state.setdefault(s["type"], L.parse_state(s["state"]))
    rep = {}
    for c in cx["differential"]:
        T, U = summ[c["src"]]["type"], summ[c["tgt"]]["type"]
        rep.setdefault((T, U), c["element"])
    pref, nch = L.R26B[case]
    random.seed(32032)
    chunks = random.sample(range(nch), min(2, nch))
    paths = {}
    PN = None
    for ch in chunks:
        z = pickle.load(open(os.path.join(L.SCRATCH, "R26b_full", "%s_chunk_%03d_of_%03d.pkl" % (pref, ch, nch)), "rb"))
        PN = z["PN"]
        ks = sorted(z["res"])
        for k in random.sample(ks, min(N, len(ks))):
            paths[k] = z["res"][k]
        del z
    from alg import Alg
    A = Alg(list(L.CT[case]), L.state_text(state[0]))
    DN = [str(g) for g in A.D.gens() if str(g).startswith("x_")]
    sample = sorted(paths)[:N]
    Lp = len(state[0])
    R = L.Rep(case, Lp, keep=keep)
    ok = bad = n1 = 0
    for (T, U, W) in sample:
        op = R.from_r26b(state[T], paths[(T, U, W)], DN, PN)
        a = R.from_json(state[T], rep[(T, U)])
        b = R.from_json(state[U], rep[(U, W)])
        ab = R.comp(a, b)
        if R.equal(op, ab):
            ok += 1
        else:
            bad += 1
            if bad <= 3:
                print("MISMATCH", (T, U, W), flush=True)
        if op and not R.equal(R.lin((2, op)), ab):
            n1 += 1
    nz = sum(1 for k in sample if paths[k])
    print("[%6.1fs] %s (%s): %d 2-paths: %d equal, %d mismatches (%d non-zero products); control 2x product detected at "
          "%d of %d non-zero" % (time.time() - T0, case, "parameters kept" if keep else "parameters 1", len(sample), ok,
                                 bad, nz, n1, nz), flush=True)
    if keep:
        # wrong representations
        for label, patch in (("t_ab <-> t_ba in the bigon", "t"), ("r_c -> -r_c in the same-colour letter", "r")):
            R2 = L.Rep(case, Lp, keep=True)
            if patch == "t":
                orig = R2.Q

                def Qw(a, b, yl, yr, orig=orig, R2=R2):
                    if a > 0 and b > 0 and a != b and (a, b) in R2.adj:
                        return R2.t(b, a) * yl + R2.t(a, b) * yr
                    return orig(a, b, yl, yr)
                R2.Q = Qw
            else:
                origr = R2.r
                R2.r = lambda c, origr=origr: -origr(c)
            det = tot = 0
            for (T, U, W) in sample:
                op = R2.from_r26b(state[T], paths[(T, U, W)], DN, PN)
                ab = R2.comp(R2.from_json(state[T], rep[(T, U)]), R2.from_json(state[U], rep[(U, W)]))
                if not op and not ab:
                    continue
                tot += 1
                det += (not R2.equal(op, ab))
            print("   control (%s): detected at %d of %d non-zero 2-paths" % (label, det, tot), flush=True)


if __name__ == "__main__":
    main()
