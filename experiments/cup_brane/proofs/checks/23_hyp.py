"""
23, round 2 -- the model's prediction for SINGLE envelopes: hyperbolic stalks of IC(K) at the torus-fixed points.

    python3 23_hyp.py A N        (sl_N omega_2, X = Gr(2,N); components K(L, pi) of 23_rank2.py)
    python3 23_hyp.py D N        (D_N omega_1, X = Q^{2N-2}; components K(F, H, pi) of 23_modelD.py)
    options: --json OUT   --onered (also the one-red-strand prediction P2 of 23 section 9)

Conventions (23 section 9.1).  Cocharacter lambda: type A <lambda, eps_i> = i; type D <lambda, eps_i> = i - n - 1.  A
tangent weight chi at a fixed point is ATTRACTING if <lambda, chi> > 0, REPELLING if < 0.  With these choices the repelling
set of the fixed point p_J has dimension |J| (it is the Schubert cell X_J^o; checked below for every fixed point) and the
fixed point of J = emptyset (the highest weight) is attracting in every direction.

For a T-stable K and p in K^T:  eta_{K,p}(t) = sum_i dim H^i_c(K cap X_J^o ; IC(K)) t^i  (IC(K) = C[dim K] on the smooth
locus) = the hyperbolic localisation of IC(K) at p (Braden 2003).  Computed from the local structure of K at p, which in
both models is a product  (smooth germ) x prod (affine cone over a smooth projective variety Y):
   smooth germ of dim d with r repelling weights:            t^{2r - d};
   cone C(Y) of dim d over Y (blow-up resolution Tot O(-1) -> C(Y), proper, T-equivariant; hyperbolic localisation
   commutes with proper push-forward, Braden):  eta = sum_{y in Y^T} t^{2 r_y - d}  -  t^{-d} (H_Y(t^2) - l(t^2)),
   r_y = repelling weights of T_y Y (+) O(-1)_y, H_Y = Poincare polynomial of Y, l = local IH (IC stalk) of the cone
   (decomposition theorem: pi_* C[d] = IC (+) skyscraper of graded dimension t^{-d}(H_Y - l)).
   Type A, block B not containing a, b:  Y = Segre P^1 x P^{|B|-1} (2 x |B| matrices of rank <= 1), l = 1 + s.
   Type D, block B not containing |k|:  Y = smooth quadric Q_B in P^{2|B|-1}, l = 1 + s^{|B|-1}.
Self-check (asserted): sum_p eta_{K,p}(t) = t^{-dim K} IP(K; t^2) for every K (Kirwan / BB decomposition of IH via
hyperbolic localisation), which ties the local models to Lemmas 3.3 / 4.2.

Prediction P1:  sum_h dim Ext^h(Delta_J, L_T) t^h = t^{N - |J|} eta_{K_T, p_J}(t).
Prediction P2 (one red strand, stack word of J): types <-> K with p_J in K inside the Schubert variety X_J, Ext = eta.
Pure Python.
"""
import sys
import os
import json
import itertools
import importlib.util
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fn))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


R2 = _load("rank2", "23_rank2.py")
MD = _load("modelD", "23_modelD.py")


# ---------- Laurent polynomials in t as Counter {exponent: coefficient} ----------
def lmul(a, b):
    r = Counter()
    for i, x in a.items():
        for j, y in b.items():
            r[i + j] += x * y
    return Counter({k: v for k, v in r.items() if v})


def ladd(a, b, sg=1):
    r = Counter(a)
    for k, v in b.items():
        r[k] += sg * v
    return Counter({k: v for k, v in r.items() if v})


def mono(e, c=1):
    return Counter({e: c})


def from_s(coeffs, shift=0):
    """polynomial in s = t^2 (coefficient list) times t^shift"""
    return Counter({shift + 2 * j: c for j, c in enumerate(coeffs) if c})


def fmt(p):
    if not p:
        return "0"
    return " + ".join(("%d" % c if c != 1 else "") + "t^%d" % e for e, c in sorted(p.items()))


# ---------- local factors ----------
def eta_smooth(weights_sign):
    """weights_sign: list of +1 (attracting) / -1 (repelling)"""
    d = len(weights_sign)
    r = sum(1 for w in weights_sign if w < 0)
    return mono(2 * r - d)


def eta_cone(fixed_data, d, HY, l):
    """fixed_data: list of r_y (repelling weights of T_y Tot O(-1)); HY, l coefficient lists in s"""
    tot = Counter()
    for r in fixed_data:
        tot[2 * r - d] += 1
    sky = ladd(from_s(HY, -d), from_s(l, -d), -1)
    assert all(v > 0 for v in sky.values()), "skyscraper part not effective"
    out = ladd(tot, sky, -1)
    assert all(v > 0 for v in out.values()), ("negative hyperbolic stalk", fixed_data, d, HY, l, out)
    return out


def sign(x):
    assert x != 0
    return 1 if x > 0 else -1


# ---------- type A: Gr(2, n) ----------
def gr_A(n):
    lam = {i: i for i in range(n)}          # <lambda, eps_i>, 0-based i
    def att(i, r):                          # sign of the weight eps_i - eps_r
        return sign(lam[i] - lam[r])
    comps = R2.model(n)
    N = 2 * (n - 2)
    out = []
    for c in comps:
        blocks = [tuple(b) for b in c["blocks"]]
        blk = {}
        for j, b in enumerate(blocks):
            for i in b:
                blk[i] = j
        d = c["dimK"]
        per = {}
        for a, b in itertools.combinations(sorted(blk), 2):
            if blk[a] == blk[b]:
                continue
            Ja = a + b - 1                  # |J| for e_a ^ e_b (0-based a < b): (a) + (b - 1)
            # check: repelling weights of T_p Gr(2,n) = |J|
            rep = sum(1 for i in range(n) if i not in (a, b) for r in (a, b) if att(i, r) < 0)
            assert rep == Ja, (a, b, rep, Ja)
            smooth = []
            cones = []
            for j, B in enumerate(blocks):
                if a in B:
                    smooth += [att(i, a) for i in B if i != a]            # x_i, i in B_a \ a
                elif b in B:
                    smooth += [att(i, b) for i in B if i != b]            # y_i, i in B_b \ b
                elif len(B) == 1:
                    i = B[0]
                    smooth += [att(i, a), att(i, b)]
                else:
                    cones.append(B)
            eta = eta_smooth(smooth)
            dd = len(smooth)
            for B in cones:
                m = len(B)
                # Segre P^1 x P^{m-1} in P(C^{2 x m}); entry (r, i) has weight eps_i - eps_r
                fd = []
                for r in (a, b):
                    ro = b if r == a else a
                    for i in B:
                        rr = 0
                        rr += 1 if att(r, ro) < 0 else 0                  # T P^1: entry (ro, i) - (r, i) = eps_r - eps_ro
                        rr += sum(1 for i2 in B if i2 != i and att(i2, i) < 0)   # T P^{m-1}: eps_i2 - eps_i
                        rr += 1 if att(i, r) < 0 else 0                   # fibre O(-1): eps_i - eps_r
                        fd.append(rr)
                HY = R2.pmul([1, 1], [1] * m)
                eta = lmul(eta, eta_cone(fd, m + 1, HY, [1, 1]))
                dd += m + 1
            assert dd == d, (c, a, b, dd, d)
            per["%d%d" % (a + 1, b + 1)] = (Ja, eta)
        out.append(dict(kind="A", desc="loops %s blocks %s" % ([i + 1 for i in c["loops"]], [[i + 1 for i in B] for B in blocks]),
                        dimK=d, codim=c["codim"], ip=c["ip"], per=per))
    return out, N


# ---------- type D: Q^{2n-2} ----------
def gr_D(n):
    lam = {}
    for i in range(1, n + 1):
        lam[i] = i - n - 1
        lam[-i] = -(i - n - 1)
    def att(l, k):                          # sign of eps_l - eps_k (eps_{-i} = -eps_i)
        return sign(lam[l] - lam[k])
    comps = MD.model(n)
    N = 2 * n - 2
    out = []
    for c in comps:
        d = c["dimK"]
        F = set(c["F"])
        H = dict(c["H"])                    # j -> sign of the surviving coordinate
        blocks = [tuple(b) for b in c["blocks"]]
        per = {}
        for lab in c["fixed"]:
            k = int(lab)                    # "+3" -> 3, "-3" -> -3
            j = abs(k)
            Jk = (j - 1) if k > 0 else (2 * n - 1 - j)
            rep = sum(1 for l in lam if l not in (k, -k) and att(l, k) < 0)
            assert rep == Jk, (k, rep, Jk)
            smooth = []
            cones = []
            for h, sg in H.items():
                if sg * h != k:
                    smooth.append(att(sg * h, k))
            for B in blocks:
                if j in B:
                    smooth += [att(s_ * i, k) for i in B if i != j for s_ in (1, -1)]
                else:
                    cones.append(B)
            eta = eta_smooth(smooth)
            dd = len(smooth)
            for B in cones:
                m = len(B)
                coords = [s_ * i for i in B for s_ in (1, -1)]
                fd = []
                for l in coords:
                    rr = sum(1 for l2 in coords if l2 not in (l, -l) and att(l2, l) < 0)   # T_{e_l} Q_B
                    rr += 1 if att(l, k) < 0 else 0                                       # fibre: weight of y_l/y_k
                    fd.append(rr)
                HY = [1] * (2 * m - 1)
                HY[m - 1] += 1
                lB = [0] * m
                lB[0] += 1
                lB[m - 1] += 1
                eta = lmul(eta, eta_cone(fd, 2 * m - 1, HY, lB))
                dd += 2 * m - 1
            assert dd == d, (c, k, dd, d)
            per[lab] = (Jk, eta)
        out.append(dict(kind="D", desc="F %s H %s blocks %s" % (sorted(F), sorted(H.items()), [list(B) for B in blocks]),
                        dimK=d, codim=c["codim"], ip=c["ip"], per=per, fixed=c["fixed"]))
    return out, N


def check_bb(comps):
    bad = 0
    for c in comps:
        tot = Counter()
        for p, (Jp, eta) in c["per"].items():
            tot = ladd(tot, eta)
        want = from_s(c["ip"], -c["dimK"])
        if tot != want:
            bad += 1
            print("  BB CHECK FAILED", c["desc"], fmt(tot), "vs", fmt(want))
    return bad


def main():
    kind, n = sys.argv[1], int(sys.argv[2])
    comps, N = gr_A(n) if kind == "A" else gr_D(n)
    bad = check_bb(comps)
    print("%s n=%d: %d components; BB/Kirwan check sum_p eta_{K,p} = t^{-dim K} IP(K): %d failures" % (
        kind, n, len(comps), bad))
    # per envelope (fixed point): predicted minimal resolution of Delta_J
    env = defaultdict(list)
    for ci, c in enumerate(comps):
        for p, (Jp, eta) in c["per"].items():
            env[p].append((ci, Jp, lmul(mono(N - Jp), eta)))
    tot_all = 0
    byh_all = Counter()
    print("predicted minimal resolutions of the standard modules Delta_J (P1):")
    for p in sorted(env, key=lambda q: (env[q][0][1], q)):
        Jp = env[p][0][1]
        byh = Counter()
        for ci, _, pol in env[p]:
            for e, cc in pol.items():
                byh[e - 0] += cc
        tot = sum(byh.values())
        tot_all += tot
        for e, cc in byh.items():
            byh_all[e] += cc
        nsing = sum(1 for ci, _, pol in env[p] if sum(pol.values()) > 1)
        print("  p=%-6s |J|=%2d: %3d types (%d with more than one term), %4d summands; Ext^h(Delta_J, -) summands by h "
              "(h = 0..): %s" % (p, Jp, len(env[p]), nsing, tot, [byh[h] for h in range(0, max(byh) + 1)]))
    print("sum over all envelopes: %d summands (P1': = the cup's total iff no cancellation between envelopes); "
          "sum_J t^{|J|} Ext(Delta_J) by h: %s" % (tot_all, None))
    cupbyh = Counter()
    for c in comps:
        for j, cc in enumerate(c["ip"]):
            cupbyh[c["codim"] + 2 * j] += cc
    print("cup total %d, by h %s" % (sum(cupbyh.values()), [cupbyh[h] for h in range(2 * N + 1)]))
    # distribution of the shapes eta
    shapes = Counter()
    for c in comps:
        for p, (Jp, eta) in c["per"].items():
            shapes[tuple(sorted(eta.items()))] += 1
    print("distinct local shapes eta (normalised to lowest exponent 0): %s" % dict(Counter(
        tuple((e - min(dict(s)), cc) for e, cc in s) for s in shapes.elements())))
    out = None
    if "--json" in sys.argv:
        out = sys.argv[sys.argv.index("--json") + 1]
        json.dump(dict(kind=kind, n=n, N=N, comps=[dict(desc=c["desc"], dimK=c["dimK"], codim=c["codim"], ip=c["ip"],
                                                       per={p: [Jp, sorted(eta.items())] for p, (Jp, eta) in c["per"].items()})
                                                  for c in comps]), open(out, "w"), indent=0)
    if "--onered" in sys.argv:
        # P2: types of the one-stack cube of J: K with p_J in K and K^T inside {p_J' : J' subset J}
        # (K inside the Schubert variety X_J <=> all its fixed points lie in X_J, for these K: K is the closure of its
        # intersection with ... ; we use the fixed-point criterion, exact for T-stable closed K with K^T in X_J? see text)
        # the Bruhat order on fixed points = inclusion of order ideals; computed from the poset of weights
        print("one-red prediction P2 (K with p_J in K, all fixed points of K below p_J in the Bruhat order):")
        bru = bruhat(kind, n)
        for p in sorted(env, key=lambda q: (env[q][0][1], q)):
            Jp = env[p][0][1]
            ks = []
            for ci, c in enumerate(comps):
                if p in c["per"] and all(bru(q, p) for q in c["per"]):
                    ks.append((ci, c["per"][p][1]))
            byh = Counter()
            for ci, eta in ks:
                for e, cc in eta.items():
                    byh[e] += cc
            print("  p=%-6s |J|=%2d: %3d types, %4d summands, by h %s; Ext classes %s" % (
                p, Jp, len(ks), sum(byh.values()), [byh[h] for h in range(0, max(byh) + 1)] if byh else [],
                dict(Counter(fmt(eta) for ci, eta in ks))))


def bruhat(kind, n):
    """q <= p in the Bruhat order of the fixed points (= weights; inclusion of order ideals)"""
    if kind == "A":
        def le(q, p):
            a, b = sorted(int(x) for x in q)
            c, d = sorted(int(x) for x in p)
            return a <= c and b <= d
        return le
    order = list(range(1, n + 1)) + [-i for i in range(n, 0, -1)]
    pos = {l: i for i, l in enumerate(order)}
    def le(q, p):
        a, b = int(q), int(p)
        if a == b:
            return True
        if {a, b} == {n, -n}:
            return False
        return pos[a] < pos[b]
    return le


if __name__ == "__main__":
    main()
