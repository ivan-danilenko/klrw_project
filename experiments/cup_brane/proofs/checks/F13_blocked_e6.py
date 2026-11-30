"""
F13 extension, second test: rule (B) of F13_blocked.py at the five sources I_0 + {x}, x in {1,5,8,9,13}, of the
E_6 w_1 15-slot word (I_0 = {7,11,12,14,15}), where 13's l1-minimal solved correction also has a term (signs
-,+,+,+,-); these sources are not vertices of the stored piece E6w1_15__7-11-12-14-15.  For each source: is the
division at step 15 exact with and without (B), and does (B) give the solved term?

    sage -python F13_blocked_e6.py [rule=B|none]
"""
import sys, os, importlib, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", ".."))
FB = importlib.import_module("F13_blocked")
F = importlib.import_module("F13_rec")
from fast import braid_for       # noqa: E402

WORD = (1, 3, 4, 2, 5, 4, 3, 1, 6, 5, 4, 2, 3, 4, 5)


def main(argv):
    opts = dict(a.split("=", 1) for a in argv if "=" in a)
    FB.RULE["rule"] = opts.get("rule", "B")
    F.OPT["shortcut"] = 1
    F.OPT["checkT"] = 0
    t0 = time.time()
    R = FB.BRec(["E", 6], 1, WORD, shortcut=True)
    m = R.m
    sigma = list(range(1, m + 1))
    for a, b in ((2, 7), (3, 11), (4, 12), (6, 14), (10, 15)):
        sigma[a - 1], sigma[b - 1] = b, a
    mono = R.S.D("t_4_3") * R.S.D("t_4_2") * R.S.D("t_3_4") * R.S.D("t_2_4") * R.S.D("r_5") * R.S.D("r_3") \
        * R.S.D("r_2") * R.S.D("t_4_5") ** 2 * R.S.D("r_4") ** 4
    print("== F13_blocked_e6 rule %s" % FB.RULE["rule"], flush=True)
    for src, sg in FB.E6_SOLVED:
        I = frozenset(src)
        before = sum(len(v) for v in R.nondiv.values())
        R.D(m, I)
        J = frozenset(sigma[x - 1] for x in I)
        _, _, braid = braid_for(R.S.cube, I, J, tuple(sigma))
        solved = R.S.KLRW.term(braid, sg * (R.S.D("x_5_2") - R.S.D("x_5_3")) * mono)
        added = R.B_rows.get((m, I), {}).get(J, R.zero)
        what = ("EXACTLY the solved term" if (added - solved).is_zero() else
                ("minus the solved term" if (added + solved).is_zero() else
                 ("nothing" if added.is_zero() else "something else")))
        nd15 = [K for (I2, K) in R.nondiv.get(m, []) if frozenset(I2) == I]
        print("   source %s: step-15 non-divisible components at this source %d (all steps, cumulative %d -> %d); "
              "(B) adds %s  [%.0fs]" % (sorted(I), len(nd15), before, sum(len(v) for v in R.nondiv.values()), what,
                                       time.time() - t0), flush=True)
    F.report_common(R, t0)
    FB.print_B(R)
    nd = {k: len(v) for k, v in R.nondiv.items() if v}
    print("RESULT e6 sources rule %s: nondiv %s  [%.0fs]" % (FB.RULE["rule"], nd or 0, time.time() - t0), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
