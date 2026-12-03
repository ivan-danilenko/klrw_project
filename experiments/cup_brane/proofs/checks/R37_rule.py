"""
R37 -- independent recomputation of 37's local rule at whole pairs (T != V, T, V and every middle whole), with the
referee's own code (R37_lib; representation of R32_lib; nothing from 37_*):
  * Delta2 = the delta = 2 double cosets s_T -> s_V (own enumeration, validated by brute force: R37_validate.py);
  * Psi_D = g_T psi_d psi_{w^V} g_V and Phi_TU = Psi of the unique delta = 1 coset, ALWAYS by bubble-sort words and the
    STORED idempotents g_json (no closed formula, no formula idempotent);
  * coordinates: x(U) solving  op(Phi_TU Phi_UV) = sum_D x_D(U) op(Psi_D)  on ALL components (union of keys), not only
    at the run-minimal representatives -- an inconsistent system would refute the operator identity;
      - parameters 1: exact over Q at 2 random integer points (x must agree);
      - --params: the parameters kept symbolic; b keys chosen at a random point, the b x b system solved over
        Q(y, r, t, u), then the identity verified on every key symbolically and x checked free of y;
  * also 37's own certificate: N = components of the Psi_D at the run-minimal representatives, det N(p) != 0;
  * R_rule(T,V) = left kernel of X = (x_D(U)); compared with R31's stored R(T,V) (canonical normalisation, params 1)
    and, with --params, with the relation space computed from R26b's klrw products with the parameters KEPT
    (R31_lib.load_products(laurent=True), canonical arrows through R31_lib.Complex.canonical_scalars);
  * b = 0: the 2-path operators are computed and checked to be ZERO (not assumed);
  * controls: (n1) one non-zero coordinate of a path in the stored support negated -> kernel must change;
    (n2) one Psi_D replaced by the push-pull of a wrong coset (delta != 2) -> the solve must fail for a path with
    x_D != 0; (n3) one non-zero 2-path dropped (replaced by 0) -> kernel must change; vacuous cases counted separately.
Restartable: one JSON line per finished pair in R37_data/rule_<tag>.jsonl (skipped on restart).

    sage -python R37_rule.py CASE [--params] [--sample K] [--seed S] [--allF] [--tag NAME] [--limit N]
"""
import os
import sys
import time
import json
import random
from collections import Counter
from fractions import Fraction
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R37_lib as L  # noqa: E402
RL = L.RL
T0 = time.time()


def log(*a):
    import resource
    print("[%7.1fs]" % (time.time() - T0), *a,
          "{%.2f GB}" % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30), flush=True)


# ---------------------------------------------------------------------------------------------- parameters kept
def stored_params(case, R):
    """(T, V) -> (Us, list of rows over R.F): relation space of the canonical 2-paths with the parameters kept, from
    R26b's Laurent products (R31_lib), as rows of a kernel basis over Q(params)"""
    import R31_lib as R31
    from sage.all import matrix
    X = R31.Complex(case)
    can, _ = X.canonical_scalars()
    P1, PL, PN, keyid = R31.load_products(case, laurent=True)

    def mono(m):
        out = R.one
        for nm, e in m:
            out *= R.par[nm] ** int(e)
        return out
    mids = {}
    for (T, U, V) in PL:
        mids.setdefault((T, V), []).append(U)
    out = {}
    for (T, V), Us in mids.items():
        if T == V:
            continue
        Us = sorted(Us)
        keys = sorted(set(k for U in Us for k in PL[(T, U, V)]))
        rows = []
        for U in Us:
            c1, m1 = can[(T, U)]
            c2, m2 = can[(U, V)]
            sc = R.F(c1.numerator * c2.numerator) / R.F(c1.denominator * c2.denominator) * mono(m1) * mono(m2)
            vec = []
            for kk in keys:
                tot = R.zero
                for pe, cc in PL[(T, U, V)].get(kk, {}).items():
                    term = R.F(cc.numerator) / R.F(cc.denominator)
                    for nm, e in zip(PN, pe):
                        if e:
                            term *= R.par[nm] ** int(e)
                    tot += term
                vec.append(tot / sc)
            rows.append(vec)
        M = matrix(R.F, rows) if keys else matrix(R.F, len(Us), 0)
        out[(T, V)] = (Us, [list(v) for v in M.left_kernel().basis()] if keys else
                       [[R.one if i == j else R.zero for j in range(len(Us))] for i in range(len(Us))])
    return out


def same_space_F(F, A, B, k):
    from sage.all import matrix
    a = matrix(F, A) if A else matrix(F, 0, k)
    b = matrix(F, B) if B else matrix(F, 0, k)
    if a.rank() != b.rank():
        return False
    return a.nrows() == 0 or a.stack(b).rank() == a.rank()


def is_signed_monomial(R, x):
    """x in Q(params) (no y): 0 or +-1 times a Laurent monomial in the parameters?"""
    if x == 0:
        return True
    n, d = x.numerator(), x.denominator()
    return len(n.monomials()) == 1 and len(d.monomials()) == 1 and abs(n.coefficients()[0] / d.coefficients()[0]) == 1


def solve_symbolic(R, psis, path, rnd):
    """x in Q(params)^b with path = sum x_D psi_D on every key, or None (inconsistent / not constant)"""
    from sage.all import matrix, vector, QQ
    keys = sorted(set(k for op in psis for k in op) | set(path))
    b = len(psis)
    for _ in range(50):
        p = [rnd.randint(-10 ** 4, 10 ** 4) for _ in range(R.L)]
        pv = [rnd.randint(2, 10 ** 4) for _ in R.pn]
        try:
            Mn = matrix(QQ, [[QQ(L.ev(R, op.get(k, R.zero), p, pv)) for op in psis] for k in keys])
            break
        except ZeroDivisionError:
            continue
    piv = Mn.transpose().pivots()            # independent rows of Mn
    if len(piv) < b:
        return None, "singular"
    sel = [keys[i] for i in piv[:b]]
    Ms = matrix(R.F, [[op.get(k, R.zero) for op in psis] for k in sel])
    cs = vector(R.F, [path.get(k, R.zero) for k in sel])
    x = Ms.solve_right(cs)
    ys = set(R.R.gens()[:R.L])
    for xx in x:
        if xx and (set(xx.numerator().variables()) & ys or set(xx.denominator().variables()) & ys):
            return None, "x depends on y"
    for k in keys:
        lhs = sum((x[j] * psis[j].get(k, R.zero) for j in range(b)), R.zero)
        if lhs != path.get(k, R.zero):
            return None, "identity fails on a key"
    return list(x), "ok"


# ---------------------------------------------------------------------------------------------- main
def main():
    case = sys.argv[1]
    keep = "--params" in sys.argv
    tag = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else (case + ("_params" if keep else "_p1"))
    C = L.Case(case, keep=keep)
    R = C.R
    rel = L.load_rel(case)
    P = C.pairs()
    allpairs = sorted(pr for pr, Us in P.items() if C.whole_pair(pr[0], pr[1], Us))
    pairs = list(allpairs)
    if "--sample" in sys.argv:
        K = int(sys.argv[sys.argv.index("--sample") + 1])
        seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 3737
        rnd0 = random.Random(seed)
        chosen = set(rnd0.sample(allpairs, min(K, len(allpairs))))
        if "--allF" in sys.argv:              # every pair with b = k >= 2 (shape F), from the cosets alone
            for (T, V) in allpairs:
                k = len(P[(T, V)])
                if k >= 2 and sum(1 for c in C.cos(T, V) if c["delta"] == 2) == k:
                    chosen.add((T, V))
        pairs = sorted(chosen)
    if "--bmin" in sys.argv:                  # only the pairs with b = #(delta = 2) >= bmin (from the cosets alone)
        bmin = int(sys.argv[sys.argv.index("--bmin") + 1])
        pairs = [(T, V) for (T, V) in pairs if sum(1 for c in C.cos(T, V) if c["delta"] == 2) >= bmin]
    if "--limit" in sys.argv:
        pairs = pairs[:int(sys.argv[sys.argv.index("--limit") + 1])]
    outp = os.path.join(HERE, "R37_data", "rule_%s.jsonl" % tag)
    done = set()
    if os.path.exists(outp) or os.path.exists(outp + ".gz"):
        # a compressed (finished) run is read too; a rerun then appends to a new uncompressed .jsonl
        for line in L.open_jsonl(outp):
            try:
                r = json.loads(line)
                done.add((r["T"], r["V"]))
            except Exception:
                pass
    log("%s (%s): %d whole pairs of %d pairs; %d selected; %d already done (%s)" % (
        case, "parameters kept" if keep else "parameters 1", len(allpairs), len(P), len(pairs), len(done), outp))
    sp = stored_params(case, R) if keep else None
    if keep:
        log("stored relations with parameters (R26b Laurent products) built for %d pairs" % len(sp))
    rnd = random.Random(373737)
    fh = open(outp, "a")
    t_last = time.time()
    for ip, (T, V) in enumerate(pairs):
        if (T, V) in done:
            continue
        Us = P[(T, V)]
        k = len(Us)
        cs = C.cos(T, V)
        D2 = [c for c in cs if c["delta"] == 2]
        b = len(D2)
        rec = {"T": T, "V": V, "U": Us, "k": k, "b": b, "mindelta": min(c["delta"] for c in cs),
               "ncc2": [c["ncc"] for c in D2]}
        mv_ok = all(C.arrow_coset(T, U)[1] and C.arrow_coset(U, V)[1] for U in Us)
        rec["moves_ok"] = mv_ok
        rec["inv_moves"] = sum(1 for U in Us if C.arrow_coset(T, U)[0]["ncc"] or C.arrow_coset(U, V)[0]["ncc"])
        st = L.stored_rel(rel, T, V, Us)
        paths = [C.path(T, U, V) for U in Us]
        rec["zero_paths"] = [i for i, pa in enumerate(paths) if not pa]
        rec["phi_nonzero"] = all(C.phi(T, U) and C.phi(U, V) for U in Us)
        if b == 0:
            X = [[] for _ in Us]
            rec["status"] = "b=0, all paths zero" if all(not pa for pa in paths) else "b=0 BUT a path is non-zero"
            ker = [[Fraction(int(i == j)) for j in range(k)] for i in range(k)]
            kerF = [[R.one if i == j else R.zero for j in range(k)] for i in range(k)] if keep else None
        else:
            psis = [C.pushpull(T, V, c["d"]) for c in D2]
            rec["psi_nonzero"] = all(bool(p) for p in psis)
            # 37's certificate: components at the run-minimal representatives
            keys = [tuple(c["d"]) for c in D2]
            from sage.all import matrix, QQ
            pv = [rnd.randint(2, 10 ** 4) for _ in R.pn] if keep else None
            for _t in range(100):
                p = [rnd.randint(-10 ** 6, 10 ** 6) for _ in range(R.L)]
                try:
                    Nn = matrix(QQ, [[QQ(L.ev(R, op.get(kk, R.zero), p, pv)) for kk in keys] for op in psis])
                    break
                except ZeroDivisionError:
                    continue
            rec["detN_nonzero"] = Nn.det() != 0
            rec["N_diag"] = all(Nn[i, j] == 0 for i in range(b) for j in range(b) if i != j)
            if keep:
                X = []
                statuses = []
                for pa in paths:
                    x, why = solve_symbolic(R, psis, pa, rnd)
                    statuses.append(why)
                    X.append(x)
                rec["status"] = "ok" if all(s == "ok" for s in statuses) else "FAIL: " + ",".join(sorted(set(statuses)))
                if rec["status"] != "ok":
                    fh.write(json.dumps(rec) + "\n")
                    fh.flush()
                    continue
                rec["monomial"] = all(is_signed_monomial(R, x) for row in X for x in row)
                rec["X"] = [[str(x) for x in row] for row in X]
                X1 = [[L.ev(R, x, [0] * R.L, [1] * len(R.pn)) if x else Fraction(0) for x in row] for row in X]
                kerF = [list(v) for v in matrix(R.F, X).left_kernel().basis()]
                ker = L.left_kernel(X1, k)
                X = X1
            else:
                sols = [L.solve_points(R, psis, pa, 2, rnd)[0] for pa in paths]
                bad = [i for i, s in enumerate(sols) if any(x is None or x == "singular" for x in s)]
                if bad:
                    rec["status"] = "FAIL: identity inconsistent or singular at %s" % bad
                    fh.write(json.dumps(rec) + "\n")
                    fh.flush()
                    continue
                const = all(s[0] == s[1] for s in sols)
                rec["status"] = "ok" if const else "FAIL: x differs between points"
                X = [s[0] for s in sols]
                rec["X"] = [[str(x) for x in row] for row in X]
                ker = L.left_kernel(X, k)
            rec["rankX"] = len(Us) - len(ker)
            # control (n2): wrong coset
            wrong = [c for c in cs if c["delta"] != 2]
            used = [j for j in range(b) if any(row[j] for row in X)]
            if wrong and used and not keep:
                j = used[0]
                cw = sorted(wrong, key=lambda c: (abs(c["delta"] - 2), c["d"]))[0]
                psis2 = list(psis)
                psis2[j] = C.pushpull(T, V, cw["d"])
                i = next(i for i, row in enumerate(X) if row[j])
                s2 = L.solve_points(R, psis2, paths[i], 1, rnd)[0][0]
                rec["n2"] = "detected" if (s2 is None or s2 == "singular" or s2 != X[i]) else "NOT detected"
            elif not keep:
                rec["n2"] = "vacuous (no other coset or no non-zero coordinate)"
            # control (n2b): psi_{w^V} omitted in one Psi_D with a merge (f_V > 0)
            if used and not keep:
                j = next((j for j in used if L.fU(C.st[T], C.st[V], D2[j]["d"]) > 0), None)
                if j is None:
                    rec["n2b"] = "vacuous (no merge in a used coset)"
                else:
                    psis2 = list(psis)
                    psis2[j] = C.pushpull(T, V, D2[j]["d"], omit_w=True)
                    i = next(i for i, row in enumerate(X) if row[j])
                    s2 = L.solve_points(R, psis2, paths[i], 1, rnd)[0][0]
                    rec["n2b"] = "detected" if (s2 is None or s2 == "singular" or s2 != X[i]) else "NOT detected"
        eq = L.same_space(ker, st, k)
        rec["eq_stored_p1"] = eq
        if keep:
            Us2, rowsF = sp[(T, V)]
            assert Us2 == Us
            rec["eq_stored_params"] = same_space_F(R.F, kerF, rowsF, k)
        # controls (n1), (n3) on the stored support
        supp = sorted(set(i for row in st for i, x in enumerate(row) if x))
        if b and 0 < len(st) < k and supp:
            i0 = next((i for i in supp if any(x for x in X[i])), None)
            if i0 is None:
                rec["n1"] = rec["n3"] = "vacuous (support paths zero)"
            else:
                Xc = [list(r) for r in X]
                j0 = next(j for j, x in enumerate(Xc[i0]) if x)
                Xc[i0][j0] = -Xc[i0][j0]
                rec["n1"] = "detected" if not L.same_space(L.left_kernel(Xc, k), st, k) else "NOT detected"
                Xd = [list(r) for r in X]
                Xd[i0] = [Fraction(0)] * b
                rec["n3"] = "detected" if not L.same_space(L.left_kernel(Xd, k), st, k) else "NOT detected"
        else:
            rec["n1"] = rec["n3"] = "vacuous (stored R is 0 or everything)"
        fh.write(json.dumps(rec, default=str) + "\n")
        fh.flush()
        if time.time() - t_last > 60:
            t_last = time.time()
            log("  pair %d / %d" % (ip + 1, len(pairs)))
    fh.close()
    summarize(outp, keep, set(pairs))


def summarize(outp, keep, want):
    st = Counter()
    vals = Counter()
    shapes = Counter()
    for line in L.open_jsonl(outp):
        r = json.loads(line)
        if (r["T"], r["V"]) not in want:
            continue
        st["pairs"] += 1
        st["status: " + r["status"]] += 1
        st["min delta >= 1" if r["mindelta"] >= 1 else "min delta <= 0"] += 1
        st["moves ok (one delta=1 coset, min delta >= 1)" if r["moves_ok"] else "moves NOT ok"] += 1
        st["Phi != 0 at all arrows used" if r["phi_nonzero"] else "a Phi is ZERO"] += 1
        if r["b"]:
            st["b > 0"] += 1
            st["Psi_D all non-zero" if r.get("psi_nonzero") else "a Psi_D is zero"] += 1
            st["37's certificate det N(p) != 0" if r.get("detN_nonzero") else "det N(p) = 0"] += 1
            if any(r["ncc2"]):
                st["b > 0 with an inversion coset"] += 1
                st["   ... N diagonal" if r.get("N_diag") else "   ... N not diagonal"] += 1
            if r["inv_moves"]:
                st["b > 0 with an inversion move"] += 1
            if "rankX" in r:
                st["rank X = b" if r["rankX"] == r["b"] else "rank X != b"] += 1
            if keep and "monomial" in r:
                st["coordinates signed Laurent monomials" if r["monomial"] else "a coordinate NOT a signed monomial"] += 1
            for row in r.get("X", []):
                for x in row:
                    vals[x if not keep else ("0" if x == "0" else ("-mono" if x.startswith("-") else "+mono"))] += 1
        k, b = r["k"], r["b"]
        shp = "Z" if b == 0 else ("P" if b == 1 else ("F" if b == k else ("C" if b == k - 1 else "other")))
        shapes["%s k=%d" % (shp, k)] += 1
        st["R_rule = stored R (params 1)" if r.get("eq_stored_p1") else "R_rule != stored R (params 1)"] += 1
        if keep:
            st["R_rule = stored R with parameters kept" if r.get("eq_stored_params") else
               "R_rule != stored R with parameters kept"] += 1
        for c in ("n1", "n2", "n2b", "n3"):
            if c in r:
                st["control %s: %s" % (c, r[c])] += 1
    log("RESULT %s" % outp)
    for kk, vv in sorted(st.items()):
        log("   %s: %d" % (kk, vv))
    log("   coordinate values: %s" % dict(vals))
    log("   shapes: %s" % dict(sorted(shapes.items())))


if __name__ == "__main__":
    main()
