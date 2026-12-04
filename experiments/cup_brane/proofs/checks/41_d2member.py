"""
41 -- an independent recomputation (own code; nothing imported from 39) of the LINEAR half of d^2 = 0 for the complex
39_data/kosz_CASE.json.gz: for every source summand x of level h >= 2 with type T0 in a range and every target z two
levels down (type T2), the coefficient vector v(T1) = sum_{y of type T1} c_xy c_yz over the middle types must lie in
the row space of the stored relations R~(T0, T2) (39_data/rel_CASE.json.gz) -- EXACTLY (rational arithmetic: v is
orthogonal to a basis of the right kernel of R~, computed over Q).  Together with the certificate R~ subset R
(41_cert.py, every block), this gives d^2(x)_z = sum_T1 v(T1) Z_T0T1 Z_T1T2 = 0 in A.
Control (--ctl-double): one component (the first with source level >= 2 in the range) doubled in memory: some d^2
components must fail.

    python3 41_d2member.py CASE --types a:b [--ctl-double]
"""
import os
import sys
import time
import importlib
from fractions import Fraction
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("41_lib")


def frac(c):
    return Fraction(c) if "/" in c else int(c)


def right_kernel(rows, n):
    """basis of {k in Q^n : R k = 0} for rows R (lists of Fractions), as integer vectors (exact)"""
    M = [[Fraction(x) for x in r] for r in rows]
    piv = []
    r = 0
    for c in range(n):
        pr = next((i for i in range(r, len(M)) if M[i][c] != 0), None)
        if pr is None:
            continue
        M[r], M[pr] = M[pr], M[r]
        iv = 1 / M[r][c]
        M[r] = [x * iv for x in M[r]]
        for i in range(len(M)):
            if i != r and M[i][c] != 0:
                f = M[i][c]
                M[i] = [x - f * y for x, y in zip(M[i], M[r])]
        piv.append(c)
        r += 1
    free = [j for j in range(n) if j not in piv]
    out = []
    for j in free:
        k = [Fraction(0)] * n
        k[j] = Fraction(1)
        for i, c in enumerate(piv):
            k[c] = -M[i][j]
        D = 1
        for x in k:
            D = L.lcm(D, x.denominator)
        out.append([int(x * D) for x in k])
    return out


def main():
    a = sys.argv[1:]
    case = a[0]
    lo, hi = (int(x) for x in a[a.index("--types") + 1].split(":"))
    ctl = "--ctl-double" in a
    t0 = time.time()
    kp = os.path.join(L.DATA39, "kosz_%s.json.gz" % case)
    rp = os.path.join(L.DATA39, "rel_%s.json.gz" % case)
    L.log("complex %s (SHA-256 %s); relations %s (SHA-256 %s)" % (kp, L.sha(kp), rp, L.sha(rp)))
    kz = L.jload(kp)
    summ = kz["summands"]
    typ = [s[0] for s in summ]
    lev = [s[1] for s in summ]
    outc = defaultdict(list)
    done_ctl = False
    for (s, t, c, T0, T1) in kz["components"]:
        assert typ[s] == T0 and typ[t] == T1 and lev[t] == lev[s] - 1
        cc = frac(c)
        if ctl and not done_ctl and lo <= T0 < hi and lev[s] >= 2:
            cc = 2 * cc
            done_ctl = True
            L.log("CONTROL: component %d -> %d (types %d -> %d) doubled" % (s, t, T0, T1))
        outc[s].append((t, cc))
    del kz
    rel = L.jload(rp)
    L.log("loaded (%.0f s): %d summands" % (time.time() - t0, len(summ)))
    kers = {}
    st = Counter()
    srcs = sorted((x for x in range(len(summ)) if lo <= typ[x] < hi and lev[x] >= 2), key=lambda x: (typ[x], x))
    lastT0 = None
    for i, x in enumerate(srcs):
        T0 = typ[x]
        if T0 != lastT0:
            kers.clear()          # the kernels of the blocks (T0, *) are needed only while T0 is the source type
            lastT0 = T0
        acc = defaultdict(lambda: defaultdict(int))
        for (y, c1) in outc[x]:
            T1 = typ[y]
            for (z, c2) in outc[y]:
                acc[z][T1] += c1 * c2
        for z, v in acc.items():
            st["(source, target) components"] += 1
            v = {T1: c for T1, c in v.items() if c != 0}
            if not v:
                st["coefficient vector identically zero"] += 1
                continue
            T2 = typ[z]
            key = "%d,%d" % (T0, T2)
            if key not in kers:
                Us = [int(u) for u in rel["mids"][key]]
                ui = {U: j for j, U in enumerate(Us)}
                rows = []
                for row in rel["rel"].get(key, []):
                    r = [Fraction(0)] * len(Us)
                    for U, c in row:
                        r[ui[int(U)]] = Fraction(c)
                    rows.append(r)
                kers[key] = (ui, right_kernel(rows, len(Us)))
            ui, K = kers[key]
            ok = all(T1 in ui for T1 in v)
            if ok:
                for k in K:
                    if sum(c * k[ui[T1]] for T1, c in v.items()) != 0:
                        ok = False
                        break
            st["non-zero coefficient vector lies in R~(T0, T2) exactly: %s" % ok] += 1
            if not ok and st["printed failures"] < 10:
                st["printed failures"] += 1
                L.log("  FAIL: source %d (type %d, level %d) -> target %d (type %d): %s" % (x, T0, lev[x], z, T2, v))
        if (i + 1) % 20000 == 0:
            L.log("  %d / %d sources (%.0f s): %s" % (i + 1, len(srcs), time.time() - t0, dict(st)))
    L.log("RESULT %s d^2 membership, source types %d..%d%s:" % (case, lo, hi, " CONTROL" if ctl else ""))
    for k, v in sorted(st.items()):
        L.log("   %10d  %s" % (v, k))


if __name__ == "__main__":
    main()
