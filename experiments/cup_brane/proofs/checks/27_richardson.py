"""
27 -- the components K of the zero fibre (front 23's geometric data), grouped by the pair (p_min(K), p_max(K)) of their
Bruhat-minimal and Bruhat-maximal T-fixed points; test:

  (R1)  #{K : p_min(K) = p, p_max(K) = p'} = P(mu_p - mu_p')     (P = Kostant partition function)

and print, for each pair, the multiset of (dim K, IP(K)) for the q-refinement search.

Data: 23_data/hyp_A4.json, hyp_A5.json, hyp_A6.json (Gr(2,4..6)), hyp_D4.json, hyp_D5.json (Q^6, Q^8),
      ip_A_3_6.json (Gr(3,6)), ip_Dq_6.json (Q^10)   [formats: 23 sections 9.2, 20, 23].

    python3 27_richardson.py [--show]
"""
import sys, os, json, importlib.util
from collections import Counter, defaultdict
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("lib27", os.path.join(HERE, "27_lib.py"))
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)


def solve(A, b):
    """A: list of columns (simple roots in eps coords), b vector; least squares exact via normal equations (Fractions)"""
    n = len(A)
    M = [[Fraction(sum(A[i][k] * A[j][k] for k in range(len(b)))) for j in range(n)] + [Fraction(sum(A[i][k] * b[k] for k in range(len(b))))] for i in range(n)]
    for c in range(n):
        p = next(r for r in range(c, n) if M[r][c] != 0)
        M[c], M[p] = M[p], M[c]
        pv = M[c][c]
        M[c] = [x / pv for x in M[c]]
        for r in range(n):
            if r != c and M[r][c] != 0:
                f = M[r][c]
                M[r] = [a - f * bb for a, bb in zip(M[r], M[c])]
    x = [M[i][n] for i in range(n)]
    # verify
    for k in range(len(b)):
        assert sum(x[i] * A[i][k] for i in range(n)) == b[k]
    return x


def setup_A(n):
    roots = []
    for i in range(n - 1):
        v = [0] * n; v[i] = 1; v[i + 1] = -1
        roots.append(v)
    def wt(label):
        S = [int(ch) for ch in label]
        v = [0] * n
        for s in S:
            v[s - 1] += 1
        return v
    def leq(a, b):            # Gale order, a <= b means a is closer to the top 12..k
        sa = sorted(int(c) for c in a); sb = sorted(int(c) for c in b)
        return all(x <= y for x, y in zip(sa, sb))
    return ("A", n - 1), roots, wt, leq


def setup_D(n):
    roots = []
    for i in range(n - 1):
        v = [0] * n; v[i] = 1; v[i + 1] = -1
        roots.append(v)
    v = [0] * n; v[n - 2] = 1; v[n - 1] = 1
    roots.append(v)
    def wt(label):
        s = 1 if label[0] == "+" else -1
        j = int(label[1:])
        v = [0] * n; v[j - 1] = s
        return v
    def rank(label):          # |J|: +1:0, +2:1, ..., +n: n-1, -n: n-1, -(n-1): n, ..., -1: 2n-2
        s = 1 if label[0] == "+" else -1
        j = int(label[1:])
        return j - 1 if s > 0 else 2 * n - 1 - j
    def leq(a, b):
        if a == b:
            return True
        ra, rb = rank(a), rank(b)
        if ra == rb:
            return False
        return ra < rb       # chain except the incomparable pair +-n
    return ("D", n), roots, wt, leq


def load(fn):
    d = json.load(open(os.path.join(HERE, "23_data", fn)))
    comps = d["comps"]
    if isinstance(comps, dict):
        comps = list(comps.values())
    out = []
    for c in comps:
        fixed = c.get("fixed") or list(c.get("per", c.get("eta")).keys())
        ip = c.get("IP") or c.get("ip")
        out.append((fixed, c["dimK"], tuple(ip)))
    return out


CASES = [
    ("Gr(2,4)", "hyp_A4.json", lambda: setup_A(4)),
    ("Gr(2,5)", "hyp_A5.json", lambda: setup_A(5)),
    ("Gr(2,6)", "hyp_A6.json", lambda: setup_A(6)),
    ("Gr(3,6)", "ip_A_3_6.json", lambda: setup_A(6)),
    ("Q^6", "hyp_D4.json", lambda: setup_D(4)),
    ("Q^8", "hyp_D5.json", lambda: setup_D(5)),
    ("Q^10", "ip_Dq_6.json", lambda: setup_D(6)),
]


def analyse(name, fn, setup, show=False):
    (typ, rk), roots, wt, leq = setup()
    C = L.cartan(typ, rk)
    P = L.make_qkostant(L.positive_roots(C))
    comps = load(fn)
    groups = defaultdict(list)
    for fixed, dimK, ip in comps:
        mins = [p for p in fixed if all(leq(p, q) for q in fixed)]
        maxs = [p for p in fixed if all(leq(q, p) for q in fixed)]
        assert len(mins) == 1 and len(maxs) == 1, (name, fixed)
        groups[(mins[0], maxs[0])].append((dimK, ip))
    labels = sorted({p for f, _, _ in comps for p in f})
    ok = bad = 0
    detail = []
    for a in labels:
        for b in labels:
            if not leq(a, b):
                continue
            beta = solve(roots, [x - y for x, y in zip(wt(a), wt(b))])
            assert all(x.denominator == 1 and x >= 0 for x in beta)
            beta = tuple(int(x) for x in beta)
            pq = P(beta)
            cnt = len(groups.get((a, b), []))
            if cnt == sum(pq):
                ok += 1
            else:
                bad += 1
                detail.append((a, b, beta, cnt, sum(pq)))
            if show:
                print("   ", a, b, beta, "P_q", pq, "components", cnt, sorted(groups.get((a, b), [])))
    extra = [k for k in groups if not leq(*k)]
    print("%-8s components %5d  pairs (p_min <= p_max): %3d  count = P(mu_min - mu_max): %3d  differ: %d %s"
          % (name, len(comps), ok + bad, ok, bad, detail[:5]))
    return groups


if __name__ == "__main__":
    show = "--show" in sys.argv
    for name, fn, st in CASES:
        analyse(name, fn, st, show=show and name in sys.argv)
