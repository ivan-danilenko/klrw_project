"""
R35 -- element-level check IN KLRW of front 35 §7 (D_6 w6 cover): with a = e psi_d psi_{w^t} g_t, b = g_t psi_{d^-1} e
(reduced words: right insertion; all parameters kept), compute the klrw product b*a and compare it with lambda * g_t,
lambda = 2 r_3^3 r_4^3 r_5 r_6 t_32^2 t_34 t_43 t_45 t_46 t_54 t_64 (the value of 35 §7 and of R35_d6.py).  Equality
b a = lambda g_t in the algebra implies that eps = a b / lambda is an idempotent element (eps^2 = a (b a) b / lambda^2).
Control: lambda negated (difference non-zero).

    sage -python R35_klrw_d6.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import R35_lib as L  # noqa: E402
from R35_klrw import KB, LE  # noqa: E402

T0 = time.time()


def log(*a):
    import resource
    print("[%7.1fs]" % (time.time() - T0), *a,
          "{%.2f GB}" % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30), flush=True)


def main():
    ct = ("D", 6)
    adj = L.dynkin_adj(ct)
    sc = L.parse("W6 6 4 3 2 1 5 4 3 2 6 4 3 5 4 6 W6")
    t = L.parse("W6 2 1 4 6 6 4 3 3 3 2 5 5 4 4 6 W6")
    D0 = [c for c in L.double_cosets(adj, sc, t) if c["delta"] == 0]
    d = D0[0]["d"]
    K = KB(ct, sc)
    log("algebra built")
    a = K.word(sc, L.word_right_insertion(d)) * K.word(t, L.word_right_insertion(L.block_rev(t, d, sc))) * K.gidem(t)
    log("a built: %d terms" % len(list(a.el)))
    b = K.gidem(t) * K.word(t, L.word_right_insertion(L.inverse(d)))
    log("b built: %d terms" % len(list(b.el)))
    ba = b * a
    log("b*a computed: %d terms, exponents %s" % (len(list(ba.el)), dict(ba.ex)))
    lam_ex = {"r_3": 3, "r_4": 3, "r_5": 1, "r_6": 1, "t_3_2": 2, "t_3_4": 1, "t_4_3": 1, "t_4_5": 1, "t_4_6": 1,
              "t_5_4": 1, "t_6_4": 1}
    gt = K.gidem(t)
    lg = LE(2 * gt.el, {k: gt.ex.get(k, 0) + lam_ex.get(k, 0) for k in set(gt.ex) | set(lam_ex)})
    z, _ = K.combine([(1, ba), (-1, lg)])
    log("b a - lambda g_t == 0 in klrw: %s" % (z == 0))
    z2, _ = K.combine([(1, ba), (1, lg)])
    log("control (lambda negated): b a + lambda g_t == 0? %s (detected = %s)" % (z2 == 0, z2 != 0))
    log("done")


if __name__ == "__main__":
    main()
