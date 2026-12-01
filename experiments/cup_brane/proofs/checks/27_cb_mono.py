"""
27 round 2 -- (c) how many elements of the canonical basis B of VV_0 are monomial, i.e. equal to m_s for some state s?
Quantum group only (no input from 26).

Reduction to commutation classes.  F_i F_j = F_j F_i for non-adjacent i != j, and a red letter commutes with a black j
with <omega, alpha_j^v> = 0 (resp. omega*) on the quantum side (Delta(F_j)(y (x) v_omega) = F_j y (x) v_omega when
F_j v_omega = 0 and K~_{-j} v_omega = v_omega).  Within a commutation class, two consecutive occurrences of a letter can be
made adjacent iff every letter between them commutes with it; merging all such pairs gives a run-maximal representative
s*, and any other representative s has m_s = (product of quantum binomials) * m_{s*}, which lies in B only if all binomials
are 1, i.e. m_s = m_{s*}.  So {m_s : s state} cap B = {m_{s*} : classes} cap B.

Enumerates the classes (lexicographic normal forms, DFS), forms s*, computes m_{s*} at two points and compares with the
columns of the canonical basis at the same points (hash, then full vector equality at both points; then exact equality
at all points for the matches, by interpolation of the B-expansion).

    sage -python 27_cb_mono.py CASE
"""
import sys, os, importlib, time, json, gzip
from collections import defaultdict
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("27_cb_lib")
p = L.PRIME


def main():
    case = sys.argv[1]
    t0 = time.time()

    def log(*a):
        print(*a, "(%.0f s)" % (time.time() - t0), flush=True)

    ld = L.Loaded(case, HERE, log=lambda *a: None)
    cs = ld.cs
    n = cs.n
    RL, RR = n, n + 1

    def comm(a, b):
        if a == b:
            return False
        if a >= n and b >= n:
            return False
        if a >= n:
            return (cs.V.lam[0][b] if a == RL else cs.W.lam[0][b]) == 0
        if b >= n:
            return comm(b, a)
        return cs.C[a][b] == 0

    cnt = list(cs.nu) + [1, 1]
    classes = []
    word = []

    def dfs():
        if sum(cnt) == 0:
            classes.append(tuple(word))
            return
        for a in range(n + 2):
            if cnt[a] == 0 or (a == RR and cnt[RL] > 0):
                continue
            ok = True
            for x in reversed(word):
                if not comm(x, a):
                    break
                if x > a:
                    ok = False
                    break
            if not ok:
                continue
            cnt[a] -= 1
            word.append(a)
            dfs()
            word.pop()
            cnt[a] += 1
    dfs()
    log("%s: %d commutation classes of states (lexicographic normal forms)" % (case, len(classes)))

    def runmax(w):
        w = list(w)
        changed = True
        while changed:
            changed = False
            for j in range(len(w)):
                a = w[j]
                if a >= n:
                    continue
                k = j - 1
                while k >= 0 and comm(w[k], a):
                    k -= 1
                if k >= 0 and w[k] == a and k < j - 1:
                    x = w.pop(j)
                    w.insert(k + 1, x)
                    changed = True
                    break
        return tuple(w)

    reps = [runmax(c) for c in classes]

    def to_state(w):
        return tuple("R" if x >= n else x for x in w)
    parsed = [to_state(w) for w in reps]
    nmerged = sum(1 for a, b in zip(classes, reps) if a != b)
    log("run-maximal representatives formed (%d classes changed by merging)" % nmerged)
    # vectors at two points
    rv = np.random.default_rng(3).integers(1, p, size=(3, ld.dim), dtype=np.int64)    # three random functionals
    hits = []
    for k in (0, 1):
        Vk = ld.eng.vectors(parsed, k)[ld.perm]
        Pk = ld.P_at(k)
        hb = L.matmul_mod(rv, Pk)
        hs = L.matmul_mod(rv, Vk)
        col = {tuple(int(x) for x in hb[:, j]): j for j in range(ld.dim)}
        assert len(col) == ld.dim, "hash collision among basis columns"
        hk = {}
        for i in range(len(parsed)):
            j = col.get(tuple(int(x) for x in hs[:, i]))
            if j is not None and np.array_equal(Vk[:, i], Pk[:, j]):
                hk[i] = j
        hits.append(hk)
    both = {i: j for i, j in hits[0].items() if hits[1].get(i) == j}
    log("classes with m_{s*} equal to a canonical basis element at both points: %d (point 0: %d, point 1: %d)"
        % (len(both), len(hits[0]), len(hits[1])))
    # exact confirmation for one representative per hit element
    firstrep = {}
    for i, j in both.items():
        firstrep.setdefault(j, i)
    reps_str = [" ".join((cs.red_left if (x == "R" and parsed[i][:q].count("R") == 0) else
                          cs.red_right if x == "R" else str(x + 1)) for q, x in enumerate(parsed[i]))
                for i in firstrep.values()]
    exps, bad, _ = ld.expand_states(reps_str)
    exact_ok = sum(1 for (j, i), e in zip(firstrep.items(), exps) if e == {j: {0: 1}})
    mono = set(both.values())
    log("monomial elements of B: %d of %d; non-monomial: %d.  Exact confirmation (interpolated B-expansion of one "
        "representative per element = that element): %d / %d (inconsistent interpolations %d)"
        % (len(mono), ld.dim, ld.dim - len(mono), exact_ok, len(firstrep), bad))
    nonmono = sorted(set(range(ld.dim)) - mono)
    lab = ld.elab
    byblock = defaultdict(int)
    for j in nonmono:
        a, b, beta, jj = lab[j]
        byblock[sum(beta)] += 1
    log("non-monomial elements by ht beta of their label: %s" % dict(sorted(byblock.items())))
    def tostr(st):
        out_, r = [], 0
        for x in st:
            if x == "R":
                out_.append(cs.red_left if r == 0 else cs.red_right)
                r += 1
            else:
                out_.append(str(x + 1))
        return " ".join(out_)
    out = {"case": case, "classes": len(classes), "monomial": sorted(mono), "nonmonomial": nonmono,
           "rep_of": {str(j): " ".join(str(x) for x in parsed[i]) for j, i in firstrep.items()},
           "tight_classes": [[tostr(parsed[i]), int(j)] for i, j in sorted(both.items())]}
    fn = os.path.join(HERE, "27_data", "cb_mono_%s.json" % case)
    json.dump(out, open(fn, "w"))
    log("written %s" % fn)


if __name__ == "__main__":
    main()
