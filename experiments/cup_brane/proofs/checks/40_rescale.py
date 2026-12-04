"""
40 -- test of the rescaling isomorphism F_p : A_1 -> A_p of 40_main_theorem.md, Theorem 40.5 (general simply-laced
tree, any red labels), through klrw with ALL parameters kept as polynomial variables.  Written for front 40; imports
nothing from 36_* (the only project import is checks/alg.py, the one-line klrw interface).

F_p:  e(s) -> e(s),  x_{q,s} -> lam_{s_q} x_{q,s},  psi_{i,s} -> nu(s_i, s_{i+1}) psi_{i,s}, with
   lam_root = 1, lam_{c'} = lam_c * t_{c'c} / t_{cc'} along the edges of the tree, away from the root;
   nu(c, c)   = mu_c = 1 / (lam_c r_c);
   nu(a, b)   = A_ab = lam_a / t_ab   if a ~ b and a < b (integer order of the colours);   1 if a ~ b and a > b;
   nu(k, W_k) = B_k = lam_k / u_k     (black k immediately left of a red strand of colour k);  nu = 1 otherwise.

Modes (one per run):
  selftest : the relations (A2)-(A6) of A_R (CONVENTIONS §3 / 01 Def. A.1) with their parameters, checked in klrw on
             every state of the case (validates the relation list used below, signs included); plus the run
             idempotents  (x_1 psi_1)^2 = r x_1 psi_1  and  (x_1^2 x_2 psi_{121})^2 = r^3 x_1^2 x_2 psi_{121}  on runs.
  image    : for every relation of A_1 (all parameters 1) on every state, the image under F_p (scalars as Laurent
             monomials, denominators cleared by one common monomial, which is a non-zero-divisor on the free
             R-module A_R) is 0 in A_R.  This is the statement "F_p is a well-defined algebra map" (Theorem 40.5).
  image with --control NAME (negative controls, must FAIL somewhere): ratio (edge ratio inverted in lam),
             B (B_k = 1/u_k, lam_k dropped), mu (mu_c = 1/r_c, lam_c dropped), sign (nu(c,c) = -mu_c);
             positive control: split (the other split of A_ab and B_k between the two orientations; must pass).

  grading  : (pure combinatorics, no klrw; added about 18:28) Theorem 40.5(d): for random words w (crossings and dots) read
             from every state s of the case, with F(w) = m_w * w,  deg(m_w) + deg(w) = n(w)(q + delta_root/2) + J(s,t),
             J(s,t) = sum_e (delta_root/2 - eps_e)(N_e(s) - N_e(t))  (multidegrees of CONVENTIONS §4; t = target state).
             Control: --control J0 drops J (must fail somewhere).

    sage -python 40_rescale.py CASE MODE [--control NAME]
Output: one line per relation family with counts, and a final line "RESULT: PASS" / "RESULT: FAIL".
"""
import os
import sys
import time
import itertools
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from alg import Alg  # noqa: E402

# CASE: (cartan type, black colours (multiset), red labels left to right, root of the tree)
CASES = {
    # D_4, trivalent node 2 with all three neighbours present; root = the trivalent node; red of colour 1 (lam_1 != 1)
    "D4a": (["D", 4], [1, 2, 3, 4], ["W1"], 2),
    # D_4, red of colour 2 (the trivalent node), root 3 (so lam_2 != 1): (2,1,2) defect, (2,W2,2) defect, run 2 2
    "D4b": (["D", 4], [2, 1, 2], ["W2"], 3),
    # D_4, two red strands of different colours, black colour 2 adjacent to both red colours, (2,4,2) defect
    "D4c": (["D", 4], [2, 4, 2], ["W1", "W3"], 1),
    # A_3, red of colour 2, root 1: (1,2,1) defect, run 1 1, black 3
    "A3a": (["A", 3], [1, 2, 1, 3], ["W2"], 1),
    # A_3, run of length 3 of colour 2 next to a red strand of colour 2, root 1 (lam_2 != 1)
    "A3b": (["A", 3], [2, 2, 2], ["W2"], 1),
    # A_2, two red strands (omega_1, omega_2 = omega_1*), the sl_3 cup block, root 2
    "A2c": (["A", 2], [1, 2], ["W1", "W2"], 2),
}


def adjacency(ct):
    typ, n = ct
    E = set()
    if typ == "A":
        for i in range(1, n):
            E.add((i, i + 1))
    elif typ == "D":
        for i in range(1, n - 1):
            E.add((i, i + 1))
        E.add((n - 2, n))
    elif typ == "E":
        # Bourbaki: 1-3-4-5-6(-7-8), 2-4
        for (a, b) in [(1, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 8), (2, 4)]:
            if a <= n and b <= n:
                E.add((a, b))
    adj = set()
    for (a, b) in E:
        adj.add((a, b))
        adj.add((b, a))
    return adj


def is_red(tok):
    return isinstance(tok, str)


def colour(tok):
    return int(tok[1:]) if is_red(tok) else tok


def states(black, reds):
    """all states: arrangements of the black multiset, red strands in their fixed order"""
    n = len(black) + len(reds)
    out = set()
    for redpos in itertools.combinations(range(n), len(reds)):
        for perm in set(itertools.permutations(black)):
            s, it_b, it_r = [], iter(perm), iter(reds)
            for p in range(n):
                s.append(next(it_r) if p in redpos else next(it_b))
            out.add(tuple(s))
    return sorted(out, key=str)


def sstr(s):
    return " ".join(str(t) for t in s)


class Scalars:
    """Laurent monomials {param name: exponent}; names 'r_c', 't_c_d', 'u_c'."""

    def __init__(self, ct, root, control=None):
        self.adj = adjacency(ct)
        self.control = control
        n = ct[1]
        lam = {root: {}}
        todo = [root]
        while todo:
            c = todo.pop()
            for (a, b) in sorted(self.adj):
                if a == c and b not in lam:
                    ratio = {"t_%d_%d" % (b, a): 1, "t_%d_%d" % (a, b): -1}   # t_{c'c} / t_{cc'}
                    if control == "ratio":
                        ratio = {k: -v for k, v in ratio.items()}
                    lam[b] = mul(lam[a], ratio)
                    todo.append(b)
        assert len(lam) == n
        self.lam = lam

    def nu(self, a, b):
        ctl = self.control
        if not is_red(a) and not is_red(b):
            if a == b:
                if ctl == "mu":
                    return {"r_%d" % a: -1}
                m = inv(mul(self.lam[a], {"r_%d" % a: 1}))
                if ctl == "sign":
                    return ("neg", m)
                return m
            if (a, b) in self.adj:
                lo, hi = min(a, b), max(a, b)
                A = mul(self.lam[lo], {"t_%d_%d" % (lo, hi): -1})     # A_{lo,hi} = lam_lo / t_{lo hi}
                left_gets = (a < b) if ctl != "split" else (a > b)
                return A if left_gets else {}
            return {}
        if is_red(a) and is_red(b):
            raise ValueError("red-red crossing")
        blk, red, black_left = (a, b, True) if is_red(b) else (b, a, False)
        k = colour(red)
        if blk != k:
            return {}
        Bk = {"u_%d" % k: -1} if ctl == "B" else mul(self.lam[k], {"u_%d" % k: -1})
        on_left = black_left if ctl != "split" else (not black_left)
        return Bk if on_left else {}


def mul(m1, m2):
    out = dict(m1)
    for k, v in m2.items():
        out[k] = out.get(k, 0) + v
        if out[k] == 0:
            del out[k]
    return out


def inv(m):
    return {k: -v for k, v in m.items()}


class Ev:
    def __init__(self, ct, black, reds):
        toks = [str(c) for c in black] + list(reds)
        self.A = Alg(ct, " ".join(toks))
        self.cache = {}

    def param(self, name):
        p = name.split("_")
        if p[0] == "r":
            return self.A.r(int(p[1]))
        if p[0] == "t":
            return self.A.t(int(p[1]), int(p[2]))
        return self.A.u(int(p[1]))

    def mono(self, m):
        out = 1
        for k, v in m.items():
            assert v >= 0
            out = out * self.param(k) ** v
        return out

    def letter(self, s, let):
        key = (s, let)
        if key not in self.cache:
            kind, i = let
            if kind == "p":
                self.cache[key] = self.A.word(sstr(s), (i,))
            else:
                self.cache[key] = self.A.dot(sstr(s), i)
        return self.cache[key]

    def word(self, s, word, scal):
        """the element of the word read from s, and its F-scalar (Laurent monomial, sign)"""
        el = self.A.e(sstr(s))
        m, sign = {}, 1
        cur = list(s)
        for let in word:
            kind, i = let
            el = el * self.letter(tuple(cur), let)
            if scal is not None:
                if kind == "p":
                    nu = scal.nu(cur[i - 1], cur[i])
                    if isinstance(nu, tuple):
                        sign = -sign
                        nu = nu[1]
                    m = mul(m, nu)
                else:
                    m = mul(m, scal.lam[cur[i - 1]])
            if kind == "p":
                cur[i - 1], cur[i] = cur[i], cur[i - 1]
        return el, m, sign


def relations(s, adj):
    """relations of A_R on the state s, as (family, [(coeff, word, paramfactor)]) with paramfactor a monomial dict
    multiplying the term in A_R (the parameters of the relation); at the point 1 every paramfactor is 1."""
    n = len(s)
    out = []
    P = lambda i: ("p", i)   # noqa: E731
    X = lambda i: ("x", i)   # noqa: E731
    ok = lambda i: not (is_red(s[i - 1]) and is_red(s[i]))  # noqa: E731  (crossing at i defined)
    for i in range(1, n):
        if not ok(i):
            continue
        a, b = s[i - 1], s[i]
        # (A4)
        if not is_red(a) and not is_red(b) and a == b:
            out.append(("A4same1", [(1, [X(i), P(i)], {}), (-1, [P(i), X(i + 1)], {}), (-1, [], {"r_%d" % a: 1})]))
            out.append(("A4same2", [(1, [P(i), X(i)], {}), (-1, [X(i + 1), P(i)], {}), (-1, [], {"r_%d" % a: 1})]))
        else:
            if not is_red(a):
                out.append(("A4diff", [(1, [X(i), P(i)], {}), (-1, [P(i), X(i + 1)], {})]))
            if not is_red(b):
                out.append(("A4diff", [(1, [X(i + 1), P(i)], {}), (-1, [P(i), X(i)], {})]))
        # (A5)
        if not is_red(a) and not is_red(b):
            if a == b:
                terms = [(1, [P(i), P(i)], {})]
            elif (a, b) in adj:
                terms = [(1, [P(i), P(i)], {}), (-1, [X(i)], {"t_%d_%d" % (a, b): 1}),
                         (-1, [X(i + 1)], {"t_%d_%d" % (b, a): 1})]
            else:
                terms = [(1, [P(i), P(i)], {}), (-1, [], {})]
        else:
            blk_pos = i if is_red(b) else i + 1
            blk = s[blk_pos - 1]
            k = colour(b if is_red(b) else a)
            if blk == k:
                terms = [(1, [P(i), P(i)], {}), (-1, [X(blk_pos)], {"u_%d" % k: 1})]
            else:
                terms = [(1, [P(i), P(i)], {}), (-1, [], {})]
        out.append(("A5", terms))
        # (A3) dots away from the crossing
        for p in range(1, n + 1):
            if p not in (i, i + 1) and not is_red(s[p - 1]):
                out.append(("A3", [(1, [X(p), P(i)], {}), (-1, [P(i), X(p)], {})]))
        # (A2)
        for j in range(i + 2, n):
            if ok(j):
                out.append(("A2", [(1, [P(i), P(j)], {}), (-1, [P(j), P(i)], {})]))
    # (A6)
    for i in range(1, n - 1):
        a, b, c = s[i - 1], s[i], s[i + 1]
        if sum(1 for t in (a, b, c) if is_red(t)) > 1:
            continue
        C = None
        if not is_red(a) and not is_red(b) and not is_red(c) and a == c and (a, b) in adj:
            C = {"r_%d" % a: 1, "t_%d_%d" % (a, b): 1}
        elif not is_red(a) and is_red(b) and a == c and colour(b) == a:
            C = {"r_%d" % a: 1, "u_%d" % a: 1}
        terms = [(1, [P(i), P(i + 1), P(i)], {}), (-1, [P(i + 1), P(i), P(i + 1)], {})]
        if C is not None:
            terms.append((-1, [], C))
        out.append(("A6" if C is None else "A6defect", terms))
    return out


def check(ev, s, terms, scal, mode):
    """mode selftest: sum coeff*paramfactor*word = 0 in A_R.  mode image: sum coeff*F(word) = 0 (paramfactor -> 1)."""
    data = []
    for (cf, word, pf) in terms:
        el, m, sign = ev.word(s, word, scal if mode == "image" else None)
        if mode == "selftest":
            m = dict(pf)
        data.append((cf * sign, el, m))
    keys = set(k for (_, _, m) in data for k in m)
    lo = {k: min(m.get(k, 0) for (_, _, m) in data) for k in keys}
    tot = 0
    for (cf, el, m) in data:
        shift = {k: m.get(k, 0) - lo[k] for k in keys}
        tot = tot + cf * ev.mono(shift) * el
    return tot == 0


def idempotent_checks(ev, s, log):
    """(x_1 psi_1)^2 = r x_1 psi_1 on runs of length 2, (x_1^2 x_2 psi_121)^2 = r^3 (...) on runs of length 3"""
    res = []
    n = len(s)
    for i in range(1, n):
        if not is_red(s[i - 1]) and s[i - 1] == s[i]:
            c = s[i - 1]
            g, _, _ = ev.word(s, [("x", i), ("p", i)], None)
            res.append(("idem2", g * g == ev.param("r_%d" % c) * g))
    for i in range(1, n - 1):
        if not is_red(s[i - 1]) and s[i - 1] == s[i] == s[i + 1]:
            c = s[i - 1]
            g, _, _ = ev.word(s, [("x", i), ("x", i), ("x", i + 1), ("p", i), ("p", i + 1), ("p", i)], None)
            res.append(("idem3", g * g == ev.param("r_%d" % c) ** 3 * g))
    return res


def gadd(a, b, k=1):
    out = dict(a)
    for key, v in b.items():
        out[key] = out.get(key, 0) + k * v
        if out[key] == 0:
            del out[key]
    return out


def param_degree(name):
    """multidegree of a parameter (CONVENTIONS §4) as {symbol: Fraction}"""
    from fractions import Fraction as Fr
    p = name.split("_")
    if p[0] == "r":
        return {"sig%s" % p[1]: Fr(1), "del%s" % p[1]: Fr(1)}
    if p[0] == "t":
        a, b = sorted((int(p[1]), int(p[2])))
        return {"eps%d_%d" % (a, b): Fr(2), "del%s" % p[1]: Fr(-1)}
    return {"eps%sW" % p[1]: Fr(2), "del%s" % p[1]: Fr(-1)}


def gen_degree(kind, a, b, adj):
    """multidegree of a generator: kind 'x' (dot on label a) or 'p' (crossing, left label a, right label b)"""
    from fractions import Fraction as Fr
    if kind == "x":
        return {"q": Fr(2), "del%d" % a: Fr(1)}, 2
    if not is_red(a) and not is_red(b):
        if a == b:
            return {"q": Fr(-2), "sig%d" % a: Fr(1)}, -2
        if (a, b) in adj:
            lo, hi = sorted((a, b))
            return {"q": Fr(1), "eps%d_%d" % (lo, hi): Fr(1)}, 1
        return {}, 0
    blk, red = (a, b) if is_red(b) else (b, a)
    if blk == colour(red):
        return {"q": Fr(1), "eps%dW" % blk: Fr(1)}, 1
    return {}, 0


def N_e(s, adj):
    """N_e(s) for every framed edge e"""
    out = defaultdict(int)
    n = len(s)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = s[i], s[j]
            if not is_red(a) and not is_red(b) and a < b and (a, b) in adj:
                out["eps%d_%d" % (a, b)] += 1
            if not is_red(a) and is_red(b) and colour(b) == a:
                out["eps%dW" % a] += 1
    return out


def grading_check(ct, black, reds, root, control, nwords=40, maxlen=6, seed=40):
    import random
    from fractions import Fraction as Fr
    rnd = random.Random(seed)
    adj = adjacency(ct)
    scal = Scalars(ct, root, None)
    sts = states(black, reds)
    cnt = [0, 0]
    first = []
    for s in sts:
        for _ in range(nwords):
            cur = list(s)
            m, deg, n = {}, {}, 0
            L = rnd.randint(1, maxlen)
            for _ in range(L):
                if rnd.random() < 0.3:
                    blacks = [i for i in range(len(cur)) if not is_red(cur[i])]
                    i = rnd.choice(blacks)
                    m = mul(m, scal.lam[cur[i]])
                    d, nn = gen_degree("x", cur[i], None, adj)
                else:
                    ok = [i for i in range(len(cur) - 1) if not (is_red(cur[i]) and is_red(cur[i + 1]))]
                    i = rnd.choice(ok)
                    nu = scal.nu(cur[i], cur[i + 1])
                    m = mul(m, nu)
                    d, nn = gen_degree("p", cur[i], cur[i + 1], adj)
                    cur[i], cur[i + 1] = cur[i + 1], cur[i]
                deg = gadd(deg, d)
                n += nn
            for name, e in m.items():
                deg = gadd(deg, param_degree(name), e)
            rho = {"del%d" % root: Fr(1, 2)}
            want = gadd({"q": Fr(n)}, rho, n)
            if control != "J0":
                Ns, Nt = N_e(s, adj), N_e(tuple(cur), adj)
                for e in set(Ns) | set(Nt):
                    diff = Ns.get(e, 0) - Nt.get(e, 0)
                    want = gadd(want, gadd(rho, {e: Fr(-1)}), diff)
            # compare after dropping zero coefficients (first version compared {} with {'q': 0}: a script bug,
            # logs of that version kept as rescale_*_grading_v1_bug.log)
            okk = ({k: v for k, v in deg.items() if v != 0} == {k: v for k, v in want.items() if v != 0})
            cnt[0 if okk else 1] += 1
            if not okk and len(first) < 3:
                first.append((sstr(s), sstr(cur), deg, want))
    print("grading    pass %5d  fail %5d" % (cnt[0], cnt[1]))
    for f in first:
        print("# first failures:", f)
    print("RESULT: %s" % ("PASS" if cnt[1] == 0 else "FAIL"))


def main():
    args = sys.argv[1:]
    case, mode = args[0], args[1]
    control = None
    if "--control" in args:
        control = args[args.index("--control") + 1]
    ct, black, reds, root = CASES[case]
    t0 = time.time()
    print("# 40_rescale.py case=%s type=%s black=%s reds=%s root=%s mode=%s control=%s" %
          (case, ct, black, reds, root, mode, control), flush=True)
    if mode == "grading":
        grading_check(ct, black, reds, root, control)
        return
    ev = Ev(ct, black, reds)
    scal = Scalars(ct, root, control)
    print("# lam:", {c: scal.lam[c] for c in sorted(scal.lam)}, flush=True)
    adj = adjacency(ct)
    sts = states(black, reds)
    print("# states:", len(sts), flush=True)
    cnt = defaultdict(lambda: [0, 0])
    first_fail = []
    for s in sts:
        for fam, terms in relations(s, adj):
            okk = check(ev, s, terms, scal, mode)
            cnt[fam][0 if okk else 1] += 1
            if not okk and len(first_fail) < 5:
                first_fail.append((sstr(s), fam, terms))
        if mode == "selftest":
            for fam, okk in idempotent_checks(ev, s, None):
                cnt[fam][0 if okk else 1] += 1
                if not okk and len(first_fail) < 5:
                    first_fail.append((sstr(s), fam, None))
    for fam in sorted(cnt):
        print("%-10s pass %5d  fail %5d" % (fam, cnt[fam][0], cnt[fam][1]))
    for f in first_fail:
        print("# first failures:", f)
    nfail = sum(v[1] for v in cnt.values())
    npass = sum(v[0] for v in cnt.values())
    print("# total relation instances: %d pass, %d fail; %.1f s" % (npass, nfail, time.time() - t0))
    print("RESULT: %s" % ("PASS" if nfail == 0 else "FAIL"))


if __name__ == "__main__":
    main()
