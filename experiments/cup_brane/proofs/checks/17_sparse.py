"""
17 -- sparse linear algebra for the discovery solvers: exact mod-p elimination with fixed (zeroed) columns, greedy
batch sparsification of a chosen set of unknowns, and an exact rational re-solve on the final support.

A system is given as  cols[j] = {row: int}  (column-major), rhs = {row: int};  solve  sum_j x_j cols[j] = rhs.
Every solution returned by `exact_on_support` is exact over QQ (sage), and the callers re-verify the maps they
assemble by direct composition, so the mod-p steps are only used to *search*.
"""
import time
import heapq
from collections import defaultdict

PRIME = 2147483647


def solve_mod_p(ncols, cols, rhs, zero=(), p=PRIME, priority=None):
    """returns a solution list mod p (non-pivot unknowns 0) or None if inconsistent.
    zero: columns forced to 0.  priority(c): smaller = preferred as pivot."""
    zero = set(zero)
    rows = defaultdict(dict)
    for k in range(ncols):
        if k in zero:
            continue
        for r, v in cols[k].items():
            v = int(v) % p
            if v:
                rows[r][k] = v
    b = {r: int(v) % p for r, v in rhs.items() if int(v) % p}
    for r in b:
        if r not in rows:
            return None
    pr = priority or (lambda c: 0)
    store = {r: (dict(rw), b.get(r, 0)) for r, rw in rows.items()}
    heap = [(len(rw), i, r) for i, (r, (rw, _)) in enumerate(store.items())]
    heapq.heapify(heap)
    pivots, order = {}, []
    while heap:
        _, _, r = heapq.heappop(heap)
        rw, bv = store.pop(r)
        while True:
            hit = [c for c in rw if c in pivots]
            if not hit:
                break
            for c in hit:
                if c not in rw:
                    continue
                f = rw[c]
                prow, pb = pivots[c]
                for c2, v2 in prow.items():
                    nv = (rw.get(c2, 0) - f * v2) % p
                    if nv:
                        rw[c2] = nv
                    else:
                        rw.pop(c2, None)
                bv = (bv - f * pb) % p
        if not rw:
            if bv:
                return None
            continue
        c0 = min(rw, key=lambda c: (pr(c), len(cols[c]), c))
        inv = pow(rw[c0], p - 2, p)
        rw = {c: (v * inv) % p for c, v in rw.items()}
        bv = (bv * inv) % p
        pivots[c0] = (rw, bv)
        order.append(c0)
    x = {}
    for c in reversed(order):
        rw, bv = pivots[c]
        s = bv
        for c2, v2 in rw.items():
            if c2 != c:
                s = (s - v2 * x.get(c2, 0)) % p
        x[c] = s
    solve_mod_p.npivots = len(pivots)
    solve_mod_p.nfree = ncols - len(zero)
    return [x.get(k, 0) for k in range(ncols)]


def sparsify(ncols, cols, rhs, candidates, keep=(), log=None, p=PRIME, priority=None):
    """greedy batch zeroing of the unknowns in `candidates` (an ordered list: first = most wanted to vanish).
    Returns the set of candidate columns that must stay (possibly) non-zero, and a mod-p solution."""
    t0 = time.time()
    zero = set()
    sol = solve_mod_p(ncols, cols, rhs, zero, p, priority)
    if sol is None:
        return None, None
    support = [c for c in candidates if sol[c]]
    # try to zero everything outside the current support first (free)
    zero = set(c for c in candidates if not sol[c])
    batches = [support]
    nsolve = 1
    while batches:
        bt = batches.pop(0)
        if not bt:
            continue
        trial = zero | set(bt)
        s2 = solve_mod_p(ncols, cols, rhs, trial, p, priority)
        nsolve += 1
        if s2 is not None:
            zero = trial
            sol = s2
            # columns that became zero for free
            zero |= set(c for c in candidates if not sol[c])
            continue
        if len(bt) == 1:
            continue
        h = len(bt) // 2
        batches = [bt[:h], bt[h:]] + batches
    keepset = [c for c in candidates if c not in zero]
    if log:
        log("   sparsify: %d candidates -> %d kept, %d mod-p solves [%.1fs]" % (len(candidates), len(keepset), nsolve, time.time() - t0))
    return keepset, sol


def exact_on_support(nrows_keys, cols, rhs, support):
    """exact rational solution restricted to the columns `support` (sage); returns dict col -> QQ or None"""
    from sage.matrix.constructor import matrix
    from sage.modules.free_module_element import vector
    from sage.rings.rational_field import QQ
    rows = sorted({r for c in support for r in cols[c]} | set(rhs))
    ri = {r: i for i, r in enumerate(rows)}
    A = matrix(QQ, len(rows), len(support), sparse=True)
    for j, c in enumerate(support):
        for r, v in cols[c].items():
            A[ri[r], j] = v
    b = vector(QQ, len(rows), sparse=True)
    for r, v in rhs.items():
        b[ri[r]] = v
    try:
        y = A.solve_right(b)
    except ValueError:
        return None
    # rows outside `rows` involve no support column and no rhs: fine
    return {c: y[j] for j, c in enumerate(support) if y[j]}


def system_columns(sysm):
    """14_solve.System -> (ncols, cols, rhs): rhs = -constant terms (eqs store constants at var -1 with sum = 0)"""
    cols = [dict() for _ in range(sysm.nvars)]
    rhs = {}
    for key, row in sysm.eqs.items():
        for v, c in row.items():
            if c == 0:
                continue
            if v == -1:
                rhs[key] = -c
            else:
                cols[v][key] = c
    return sysm.nvars, cols, rhs
