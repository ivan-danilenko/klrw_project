"""
R32 -- does Rule 32.8 + R31's linear certificate close the gap (32 §6(iv) says: "not directly ... no uncovered type has
all its neighbours covered")?  The relevant question is not whether ALL neighbours are covered, but whether R31's
certificate at an uncovered type T can be built from the affected pairs whose OTHER end is already known.

At a pair (T, W), T != W, the degree-3 relation rows are R(T,V) (x) alpha_VW and alpha_TU (x) R(U,W); the only diagonal
relations among them are D(T) (x) alpha_TW and alpha_TW (x) D(W).  So Z_W (R31 §5.3: the combinations d of 2-cycles at T
with d (x) alpha_TW in the span of the OTHER rows) needs, besides the off-diagonal relations, only D(W); likewise Z'_X at
(X, T) needs only D(X).  Scheme (off-diagonal relations assumed known, e.g. from the data or from Conj. 31.3 + signs):
  known := covered types (Rule 32.8) + types with dim D(T) = 0 (dim D(T) = |N(T)| - [q^2]C'_TT is known from C');
  repeat: for every unknown T, the certificate of R31 using ONLY pairs (T,W), (X,T) with W, X known:
            D(T) = sum of those Z_W inside D(T)   or   D(T) = intersection of those Z_W containing D(T)
          (which Z_W lie inside / contain D(T) is read off from [q^3]C' by R31's formula; here decided with the true D);
          certified types become known.
Data: R31's relation spaces (R31_ruleg.build on R31_data/rel_CASE.json.gz), read-only; exact over Q (R31_lib).
NOTE: this decides only whether the LINEAR certificate propagates; it does not reconstruct D(T) blindly.

    python3 R32_combo.py CASE
"""
import os
import sys
import time
from fractions import Fraction
from collections import defaultdict, Counter
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from R31_lib import rank, left_kernel, rref  # noqa: E402
from R31_ruleg import build  # noqa: E402
import R32_lib as L  # noqa: E402

T0 = time.time()


def span_rows(vs):
    return rref(vs)[1]


def intersect(A, B):
    if not A or not B:
        return []
    vecs = list(A) + [{k: -c for k, c in b.items()} for b in B]
    out = []
    for r in left_kernel(vecs):
        v = defaultdict(Fraction)
        for i, a in r.items():
            if i < len(A):
                for k, c in A[i].items():
                    v[k] += a * c
        v = {k: c for k, c in v.items() if c}
        if v:
            out.append(v)
    return span_rows(out)


def main():
    case = sys.argv[1]
    arrows, mids, Rel, bits = build(case)
    out, inn = defaultdict(list), defaultdict(list)
    for (x, y) in arrows:
        out[x].append(y)
        inn[y].append(x)
    terms = L.jload(os.path.join(HERE, "26_data", "terms_%s.json" % case))
    whole = [bool(t["member"]) for t in terms["types"]]
    n = len(whole)
    covered = set(T for T in range(n) if whole[T] and all(whole[U] for U in out[T]))
    Dof = {T: [r for r, _ in Rel.get((T, T), [])] for T in range(n)}
    known = set(covered) | set(T for T in range(n) if not Dof[T])
    if "--norule" in sys.argv:          # control: without Rule 32.8 (only the types with D(T) = 0 known at the start)
        known = set(T for T in range(n) if not Dof[T])
        covered = set()
    start = len(known)

    def pair_rows(T, W):
        ps = sorted(set((U, V) for U in out[T] for V in out[U] if W in out[V]))
        idx = {p: i for i, p in enumerate(ps)}
        rows = []
        for V in sorted(set(v for _, v in ps)):
            for (r, _) in Rel.get((T, V), []):
                row = {idx[(U, V)]: c for U, c in r.items() if (U, V) in idx}
                if row:
                    rows.append((row, ("L", V)))
        for U in sorted(set(u for u, _ in ps)):
            for (r, _) in Rel.get((U, W), []):
                row = {idx[(U, V)]: c for V, c in r.items() if (U, V) in idx}
                if row:
                    rows.append((row, ("R", U)))
        return ps, idx, rows

    Zcache = {}

    def Zof(T, pr):
        if (T, pr) in Zcache:
            return Zcache[(T, pr)]
        x, y = pr
        NT = sorted(out[T])
        ps, idx, rows = pair_rows(x, y)
        if x == T:
            other = [r for r, tag in rows if tag != ("L", T)]
            E = [{idx[(U, T)]: Fraction(1)} if (U, T) in idx else {} for U in NT]
        else:
            other = [r for r, tag in rows if tag != ("R", T)]
            E = [{idx[(T, U)]: Fraction(1)} if (T, U) in idx else {} for U in NT]
        ker = left_kernel(other + E)
        Zw = span_rows([{NT[i - len(other)]: c for i, c in r.items() if i >= len(other)} for r in ker])
        Zw = [z for z in Zw if z]
        Zcache[(T, pr)] = Zw
        return Zw

    rounds = []
    while True:
        new = []
        for T in range(n):
            if T in known:
                continue
            D = Dof[T]
            dD = len(span_rows(D))
            pairs = [(T, W) for W in out[T] if W in known] + [(X, T) for X in inn[T] if X in known]
            Zs = [Zof(T, pr) for pr in pairs]
            inside = [v for Zw in Zs if Zw and rank(D + Zw) == dD for v in Zw]
            cert = rank(inside) == dD
            if not cert:
                cont = [Zw for Zw in Zs if Zw and rank(Zw + D) == len(Zw)]
                if cont:
                    I = cont[0]
                    for Zw in cont[1:]:
                        I = intersect(I, Zw)
                    cert = len(I) == dD
            if cert:
                new.append(T)
        rounds.append(len(new))
        known |= set(new)
        print("[%6.1fs] round %d: %d newly certified" % (time.time() - T0, len(rounds), len(new)), flush=True)
        if not new:
            break
    unc = [T for T in range(n) if T not in known]
    print("%s: %d types; covered by Rule 32.8: %d; with D(T) = 0: %d; known at start: %d; certified by R31's certificate "
          "from known neighbours: %d (rounds %s); still unknown: %d (complements %d, whole %d)" % (
              case, n, len(covered), sum(1 for T in range(n) if not Dof[T]), start, len(known) - start, rounds, len(unc),
              sum(1 for T in unc if not whole[T]), sum(1 for T in unc if whole[T])))
    # control: the same scheme starting from the types with D(T) = 0 only (no rule) -- how far does R31 alone get?
    print("   uncovered types with at least one covered neighbour: %d of %d" % (
        sum(1 for T in range(n) if T not in covered and any(U in covered for U in out[T])), n - len(covered)))


if __name__ == "__main__":
    main()
