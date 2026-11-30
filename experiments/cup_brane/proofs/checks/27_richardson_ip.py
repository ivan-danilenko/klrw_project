"""
27 -- the Richardson types: for every pair of fixed points p <= p' (Bruhat order of the minuscule G/P) the Richardson
variety R(p, p') = X_{p'} cap X^{p} is a component of the model (it is the unique component of maximal dimension ht(beta)
in the Richardson pair, 27 section 4).  Its IH Poincare polynomial by Kazhdan-Lusztig polynomials:

   IP(R(u, w))(s) = sum_{u <= x <= w} P_{x,w}(s) * s^{l(x) - l(u)} * Pop_{u,x}(1/s),        Pop_{u,x} = P_{w0 x, w0 u}

(hyperbolic localisation + the local product structure of Richardson varieties, Knutson-Woo-Yong; stalk of the
Kazhdan-Lusztig variety times costalk of the opposite one), P = parabolic KL polynomials of the minuscule G/P (Schubert
stalks), computed here from scratch: module induced from the trivial H_J-module on the orbit W.omega, Soergel's
normalisation  C_s M_mu = M_{s mu} + v^{+-1} M_mu  /  (v + v^-1) M_mu,  KL basis self-dual with off-diagonal coefficients
in v Z[v];  P_{nu,mu}(q) from m_{nu,mu}(v) = v^{l(mu)-l(nu)} P_{nu,mu}(v^-2).

Test: against the IP of the top-dimensional component of each Richardson pair in 23's data (7 complete cases), and the
number of Richardson types.

    python3 27_richardson_ip.py
"""
import os, sys, json, importlib.util, io, contextlib
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("lib27", os.path.join(HERE, "27_lib.py"))
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
spec = importlib.util.spec_from_file_location("r27", os.path.join(HERE, "27_richardson.py"))
R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)


def ladd(a, b, c=1):
    out = dict(a)
    for k, x in b.items():
        out[k] = out.get(k, 0) + c * x
        if out[k] == 0:
            del out[k]
    return out


def lmul(a, b):
    out = {}
    for i, x in a.items():
        for j, y in b.items():
            out[i + j] = out.get(i + j, 0) + x * y
    return {k: x for k, x in out.items() if x}


class Minuscule:
    def __init__(self, typ, rank, k):
        self.C = L.cartan(typ, rank)
        n = rank
        self.n = n
        start = tuple(1 if i == k else 0 for i in range(n))     # fundamental-weight coordinates
        ell = {start: 0}
        fr = [start]
        while fr:
            new = []
            for mu in fr:
                for i in range(n):
                    if mu[i] == 1:
                        nu = self.s(i, mu)
                        if nu not in ell:
                            ell[nu] = ell[mu] + 1
                            new.append(nu)
            fr = new
        self.ell = ell
        self.W = sorted(ell, key=lambda m: ell[m])
        self.N = max(ell.values())
        self.bottom = self.W[-1]

    def s(self, i, mu):
        return tuple(mu[j] - mu[i] * self.C[i][j] for j in range(self.n))

    def kl(self):
        """underline M_mu as dict nu -> Laurent poly (dict exp -> coeff)"""
        KL = {self.W[0]: {self.W[0]: {0: 1}}}
        for mu in self.W[1:]:
            # find s with s mu shorter (pairing -1): mu = s mu', mu' = s mu
            i = next(i for i in range(self.n) if mu[i] == -1)
            mup = self.s(i, mu)
            prod = {}
            def vadd(key, poly):
                r = ladd(prod.get(key, {}), poly)
                if r:
                    prod[key] = r
                elif key in prod:
                    del prod[key]
            for nu, c in KL[mup].items():
                p = nu[i]
                if p == 1:          # s nu longer
                    vadd(self.s(i, nu), c)
                    vadd(nu, lmul(c, {1: 1}))
                elif p == -1:
                    vadd(self.s(i, nu), c)
                    vadd(nu, lmul(c, {-1: 1}))
                else:
                    vadd(nu, lmul(c, {1: 1, -1: 1}))
            # prod is a dict nu -> poly ; but ladd on nested dicts: rebuild properly
            KL[mu] = prod
            # subtract v^0 parts with lower KL elements
            changed = True
            while changed:
                changed = False
                for nu in sorted(KL[mu], key=lambda m: -self.ell[m]):
                    if nu == mu:
                        continue
                    c0 = KL[mu][nu].get(0, 0)
                    if c0:
                        for z, cz in KL[nu].items():
                            KL[mu][z] = ladd(KL[mu].get(z, {}), cz, -c0)
                            if not KL[mu][z]:
                                del KL[mu][z]
                        changed = True
                        break
        self.KLb = KL
        P = {}
        for mu, d in KL.items():
            for nu, c in d.items():
                # m(v) = v^{l(mu)-l(nu)} P(v^-2)
                dl = self.ell[mu] - self.ell[nu]
                poly = defaultdict(int)
                for e, x in c.items():
                    k2 = dl - e
                    assert k2 % 2 == 0 and k2 >= 0, (mu, nu, c)
                    poly[k2 // 2] += x
                P[(nu, mu)] = [poly[j] for j in range(max(poly) + 1)] if poly else []
        self.P = P
        return P

    def w0(self, mu):
        # w0 mu: the unique weight of the orbit with ell = N - ell(mu) on the same "position": use -w0 = diagram auto:
        # w0 mu = - iota(mu)  in fundamental-weight coordinates, iota = permutation of nodes
        return self._w0[mu]


def ladd_nested(a, b):
    pass


def run():
    out = []
    for name, fn, st in R.CASES:
        (typ, rk), roots, wt, leq = st()
        k = {"Gr(2,4)": 1, "Gr(2,5)": 1, "Gr(2,6)": 1, "Gr(3,6)": 2}.get(name, 0)
        M = Minuscule(typ, rk, k)
        P = M.kl()
        # identify weights (fundamental coords) with fixed-point labels via the beta (simple-root) coordinate from the top
        C = M.C
        def beta_of_mu(mu):
            # omega - mu in simple roots: solve C^T beta = omega - mu (fundamental coords); C symmetric
            from fractions import Fraction
            om = M.W[0]
            rhs = [om[i] - mu[i] for i in range(M.n)]
            x = R.solve([list(r) for r in C], rhs)
            return tuple(int(v) for v in x)
        with contextlib.redirect_stdout(io.StringIO()):
            groups = R.analyse(name, fn, st)
        labels = sorted({p for key in groups for p in key})
        top = [p for p in labels if all(leq(p, x) for x in labels)][0]
        lab_of_beta = {}
        for p in labels:
            c = R.solve(roots, [a - b for a, b in zip(wt(top), wt(p))])
            lab_of_beta[tuple(int(x) for x in c)] = p
        lab = {mu: lab_of_beta[beta_of_mu(mu)] for mu in M.W}
        mu_of = {v: k2 for k2, v in lab.items()}
        # w0 on the orbit: the order-reversing involution of the Bruhat order on weights: w0 mu = mu' with
        # beta(mu') = nu_top_bottom - iota(beta(mu)); simplest: w0 mu = -iota(mu) where -w0 = iota on fundamental coords
        t_ = typ
        def iota_f(mu):
            mu = list(mu)
            if t_ == "A":
                return tuple(reversed(mu))
            if t_ == "D" and rk % 2 == 1:
                mu[rk - 2], mu[rk - 1] = mu[rk - 1], mu[rk - 2]
            return tuple(mu)
        w0 = {}
        for mu in M.W:
            img = tuple(-x for x in iota_f(mu))
            w0[mu] = img if img in M.ell else None
        if any(v is None for v in w0.values()):
            # omega not self-dual: w0 maps the orbit of omega to itself as -iota(omega*)... handle via the bottom
            pass
        def Pget(a, b):
            return P.get((a, b), [])
        ok = bad = 0
        for (pmin, pmax), lst in groups.items():
            u, w = mu_of[pmin], mu_of[pmax]
            # IP(R(u,w)) = sum_{u <= x <= w} P_{x,w}(s) s^{l(x)-l(u)} P_{w0 x, w0 u}(1/s)
            ip = defaultdict(int)
            for x in M.W:
                if (x, w) in P and (u, x) in P or (x == w and (u, x) in P) or (x == u and (x, w) in P):
                    pass
                pxw = Pget(x, w) if x != w else [1]
                if x != w and not pxw:
                    continue
                if w0[x] is None or w0[u] is None:
                    continue
                pop = Pget(w0[x], w0[u]) if x != u else [1]
                if x != u and not pop:
                    continue
                d2 = M.ell[x] - M.ell[u]
                for i, a in enumerate(pxw):
                    for j, b in enumerate(pop):
                        ip[i + d2 - j] += a * b
            ipl = [ip[i] for i in range(max(ip) + 1)] if ip else []
            dims = max(d for d, _ in lst)
            top_ip = [list(ipK) for d, ipK in lst if d == dims]
            if len(top_ip) == 1 and list(top_ip[0]) == ipl:
                ok += 1
            else:
                bad += 1
                if bad <= 3:
                    print("   mismatch", name, pmin, pmax, "formula", ipl, "top component(s)", top_ip)
        print("%-8s Richardson pairs %d: IP(top component) = KL formula for %d, differ %d" % (name, ok + bad, ok, bad))
        out.append((name, ok, bad))
    return out


if __name__ == "__main__":
    run()
