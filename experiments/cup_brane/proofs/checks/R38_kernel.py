"""
R38 -- is the identity component NOT injective on B_2(T,T) at a whole state where (HI) fails?  (38's P32.2 at the type.)

Elements: the basis of 38 Theorem 38.2 restricted to what the proof of Theorem 38.4 leaves open -- {e_1(R) g_s} and
{Psi_D : D a delta = 2 self coset in the Bruhat down-set of the non-involutive ones} (a kernel element must have all its
<=-maximal cosets non-involutive), or (--full) all delta = 2 cosets.  Identity components (pruned computation,
R38_lib.id_component_mod, validated in R38_prune_check.py; left idempotent omitted, which does not change them) at
random points, parameters 1, modulo a prime.  For each of two primes:
  (1) rank of the evaluation matrix at m = #elements + 6 points; left kernel (basis);
  (2) support of each kernel vector; are its <=-maximal cosets among the non-involutive ones (as the proof of Theorem
      38.4 requires for any kernel element)?
  (3) the kernel combination re-evaluated at 40 FRESH random points (other seed): does it vanish there?  (A non-zero
      rational function of degree D vanishes at a random point of F_p^n with probability <= D/p -- Schwartz-Zippel.)
  (4) control: the same combination with one coefficient changed must not vanish at the fresh points.

    python3 R38_kernel.py CASE "STATE" [--full]
"""
import os
import sys
import time
import random
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R38_lib as L  # noqa: E402
T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


def left_kernel(rows, p):
    """basis of {x : x . rows = 0} over F_p (rows: list of lists)"""
    r, c = len(rows), len(rows[0])
    # solve M^T x = 0: augment rows as columns
    A = [[rows[i][j] % p for i in range(r)] for j in range(c)]      # c x r
    piv_cols = []
    rk = 0
    for col in range(r):
        piv = next((i for i in range(rk, c) if A[i][col]), None)
        if piv is None:
            continue
        A[rk], A[piv] = A[piv], A[rk]
        inv = pow(A[rk][col], p - 2, p)
        A[rk] = [(x * inv) % p for x in A[rk]]
        for i in range(c):
            if i != rk and A[i][col]:
                f = A[i][col]
                A[i] = [(a - f * b) % p for a, b in zip(A[i], A[rk])]
        piv_cols.append(col)
        rk += 1
    free = [j for j in range(r) if j not in piv_cols]
    basis = []
    for fcol in free:
        x = [0] * r
        x[fcol] = 1
        for k, pc in enumerate(piv_cols):
            x[pc] = (-A[k][fcol]) % p
        basis.append(x)
    return rk, basis


def main():
    name, stext = sys.argv[1], sys.argv[2]
    cs = L.case(name)
    s = L.parse(stext)
    n = len(s)
    cos = [D for D in L.double_cosets(cs.adj, s, s) if D["delta"] == 2]
    bad = [D for D in cos if any(D["d"][D["d"][p]] != p for p in range(n))]
    down = cos if "--full" in sys.argv else [D for D in cos if any(L.bruhat_leq(D["d"], B["d"]) for B in bad)]
    rr = [(p0, ln) for (_, p0, ln) in L.runs(s)]
    labels = ["e1(run@%d)" % p0 for (p0, _) in rr] + ["Psi%s" % ("*" if D in bad else "") for D in down]
    log("# %s %s: %d delta=2 cosets, %d non-involutive, %d used; %d runs; elements %d" % (
        name, L.text(s), len(cos), len(bad), len(down), len(rr), len(rr) + len(down)))
    gens_list = []
    for D in down:
        gens_list.append(None)
    for prime, seedA, seedB in ((L.PR, 11, 12), ((1 << 31) - 1, 21, 22)):
        L.PR = prime
        par1 = L.ParamsMod(cs, ones=True)

        def evaluate(Ps):
            rows = [[sum(P[p] for p in range(p0, p0 + ln)) % prime for P in Ps] for (p0, ln) in rr]
            for D in down:
                sc, gens = L.pushpull_mod(s, s, D["d"], par1, left_g=False)
                rows.append(L.id_component_mod(s, gens, Ps, par1, sc))
            return rows
        rndA, rndB = random.Random(seedA), random.Random(seedB)
        m = len(rr) + len(down) + 6
        PsA = [L.rand_point_mod(n, rndA) for _ in range(m)]
        rows = evaluate(PsA)
        rk, ker = left_kernel(rows, prime)
        log("prime %d: rank %d of %d elements at %d points; kernel dimension %d" % (prime, rk, len(rows), m, len(ker)))
        PsB = [L.rand_point_mod(n, rndB) for _ in range(40)]
        rowsB = evaluate(PsB)
        for kv in ker:
            supp = [i for i, x in enumerate(kv) if x]
            sD = [down[i - len(rr)] for i in supp if i >= len(rr)]
            maxi = [D for D in sD if not any(D2 is not D and L.bruhat_leq(D["d"], D2["d"]) for D2 in sD)]
            log("   kernel vector: support %d elements (%d run sums, %d Psi_D; non-involutive in support: %d); "
                "<=-maximal cosets of the support: %d, all non-involutive: %s" % (
                    len(supp), sum(1 for i in supp if i < len(rr)), len(sD), sum(1 for D in sD if D in bad),
                    len(maxi), all(D in bad for D in maxi)))
            van = all(sum(kv[i] * rowsB[i][j] for i in range(len(kv))) % prime == 0 for j in range(40))
            log("   (3) combination vanishes at 40 fresh points: %s" % van)
            kv2 = list(kv)
            i0 = supp[0]
            kv2[i0] = (kv2[i0] + 1) % prime
            van2 = all(sum(kv2[i] * rowsB[i][j] for i in range(len(kv2))) % prime == 0 for j in range(40))
            log("   (4) control (one coefficient changed) vanishes: %s" % van2)
            if prime == (1 << 31) - 1:
                small = [(labels[i], kv[i] if kv[i] < prime // 2 else kv[i] - prime) for i in supp]
                log("   coefficients (mod 2^31-1, centred): %s" % small)
    log("done")


if __name__ == "__main__":
    main()
