"""
R22 -- referee's INDEPENDENT D^2 = 0 check of a 22 brane file (format 22-brane-v1), with its own reading of the JSON
and its own product routine: the faithful polynomial representation of 01_foundations Def. A.6 / Thm. A.5(v),
implemented here from the formulas (no klrw, no project code in the check).

    sage -python R22_dsq.py check FILE [--negctrl] [--max N]      # D^2 = 0 via the representation
    sage -python R22_dsq.py validate FILE [N]                      # conventions: rho(a*b) = rho(b) o rho(a) vs klrw

Representation (right action, first-then products).  V_s = Q[params, y_1..y_n] (one variable per position of the
state s; the variables at red positions are inert).  On f in V_s:
    f . x_p    = y_p f                                    (x_{c,i} = i-th black strand of colour c from the left of s)
    f . psi_i  = r_c (f - s_i f)/(y_i - y_{i+1})          if s_i = s_{i+1} = c black
               = s_i f                                    if key(s_i) < key(s_{i+1})
               = Q_t(i) * s_i f                           if key(s_i) > key(s_{i+1}), t = target state
    Q_t(i) = t_{ab} y_i + t_{ba} y_{i+1} (a = t_i, b = t_{i+1} black, adjacent), u_a y_i (b red of colour a),
             u_b y_{i+1} (a red of colour b), 1 otherwise;  key = colour, red strands last.
A term [word, monomial, coeff] of an entry s -> t acts by f -> (coeff * monomial(y) * f) . psi_{w_1} . psi_{w_2} ...

Exactness of the zero test.  An element T of e(s) A e(w) acts on K = Frac Q[params, y] as sum_pi a_pi pi (pi the
colour-preserving bijections s -> w keeping the red strands in order); writing pi = pi_0 g, g in G = prod_c S_{m_c}
(permutations of the black positions of colour c of s), T is K^G-linear.  The Artin monomials
prod_c prod_j y_{c,j}^{a_j}, 0 <= a_j <= j-1 (y_{c,j} = j-th black position of colour c in s) form a K^G-basis of K
(Galois with group G).  So T = 0 on V_s iff T(e) = 0 for these prod_c m_c! test monomials e, and by faithfulness
(01 Thm. A.5(v), over the polynomial parameter ring, a domain) T = 0 in the algebra.  Every step is exact polynomial
arithmetic over Q[params, y] (the divided differences divide exactly; asserted).
"""
import sys
import json
import gzip
import time
import random
import itertools
from collections import defaultdict

from sage.all import PolynomialRing, QQ


def read(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as fh:
        raw = json.load(fh)
    assert raw.get("format") == "22-brane-v1"
    return raw


def adjacency(cartan):
    t, n = cartan[0], int(cartan[1])
    E = set()
    if t == "A":
        E = {frozenset((i, i + 1)) for i in range(1, n)}
    elif t == "D":
        E = {frozenset((i, i + 1)) for i in range(1, n - 1)} | {frozenset((n - 2, n))}
    elif t == "E":
        # Bourbaki: 1-3-4-5-6(-7-8), 2-4
        E = {frozenset(e) for e in [(1, 3), (3, 4), (4, 5), (5, 6), (2, 4)] + [(6, 7), (7, 8)][:n - 6]}
    else:
        raise ValueError(t)
    return E


def tok(x):
    """'W2' -> ('W', 2) red; 'V3' -> ('V', 3) black"""
    return (x[0], int(x[1:]))


class Rep:
    def __init__(self, raw):
        self.raw = raw
        self.adj = adjacency(raw["cartan"])
        self.n = max(len(p["state"]) for p in raw["projectives"])
        self.pnames = [v for v in raw["variables"] if not v.startswith("x_")]
        self.R = PolynomialRing(QQ, self.pnames + ["y%d" % (i + 1) for i in range(self.n)])
        g = self.R.gens()
        self.P = {nm: g[i] for i, nm in enumerate(self.pnames)}
        self.y = list(g[len(self.pnames):])
        self.gens = list(g)
        self.yoff = len(self.pnames)
        self._swapimg = {}
        for i in range(1, self.n):
            im = list(g)
            im[self.yoff + i - 1], im[self.yoff + i] = im[self.yoff + i], im[self.yoff + i - 1]
            self._swapimg[i] = im
        self.states = [tuple(tok(x) for x in p["state"]) for p in raw["projectives"]]
        self.ndiv = 0

    def par(self, name):
        return self.P[name] if name in self.P else None

    def swap(self, f, i):
        return f(*self._swapimg[i])

    def Q(self, t, i):
        """bigon polynomial of the state t at positions i, i+1 (1-based)"""
        (ka, a), (kb, b) = t[i - 1], t[i]
        yi, yj = self.y[i - 1], self.y[i]
        if ka == "V" and kb == "V":
            assert a != b
            if frozenset((a, b)) in self.adj:
                return self.P["t_%d_%d" % (a, b)] * yi + self.P["t_%d_%d" % (b, a)] * yj
            return self.R.one()
        if ka == "V" and kb == "W":
            return self.P["u_%d" % a] * yi if a == b else self.R.one()
        if ka == "W" and kb == "V":
            return self.P["u_%d" % b] * yj if a == b else self.R.one()
        raise ValueError("two red strands cross")

    @staticmethod
    def key(c):
        return (1, c[1]) if c[0] == "W" else (0, c[1])

    def psi(self, s, i, f):
        a, b = s[i - 1], s[i]
        t = list(s)
        t[i - 1], t[i] = b, a
        t = tuple(t)
        if a[0] == "V" and a == b:
            num = f - self.swap(f, i)
            q, rem = num.quo_rem(self.y[i - 1] - self.y[i])
            assert rem == 0, "divided difference not exact"
            self.ndiv += 1
            return t, self.P["r_%d" % a[1]] * q
        if self.key(a) < self.key(b):
            return t, self.swap(f, i)
        return t, self.Q(t, i) * self.swap(f, i)

    def mono(self, s, mono):
        """dot monomial {x_c_i: e, param: e} -> polynomial in V_s"""
        m = self.R.one()
        for v, e in mono.items():
            e = int(e)
            if v.startswith("x_"):
                _, c, i = v.split("_")
                pos = [q for q in range(len(s)) if s[q] == ("V", int(c))][int(i) - 1]
                m *= self.y[pos] ** e
            else:
                m *= self.P[v] ** e
        return m

    def act_terms(self, s, t, terms, f):
        """f . (entry s -> t)"""
        out = self.R.zero()
        for word, mono, cf in terms:
            st, g = s, QQ(cf) * self.mono(s, mono) * f
            for l in word:
                st, g = self.psi(st, l, g)
            assert st == t, "a word does not lead from the source state to the target state"
            out += g
        return out

    def tests(self, s):
        """Artin monomials: prod over colours c of prod_j y_{c,j}^{a_j}, 0 <= a_j <= j - 1"""
        by = defaultdict(list)
        for q, c in enumerate(s):
            if c[0] == "V":
                by[c[1]].append(q)
        lists = []
        for c, pos in sorted(by.items()):
            opts = []
            for ex in itertools.product(*[range(j) for j in range(1, len(pos) + 1)]):
                m = self.R.one()
                for q, a in zip(pos, ex):
                    m *= self.y[q] ** a
                opts.append(m)
            lists.append(opts)
        out = []
        for combo in itertools.product(*lists):
            m = self.R.one()
            for x in combo:
                m *= x
            out.append(m)
        return out


def build(raw):
    E = {}
    out = defaultdict(list)
    for s, t, terms in raw["differential"]:
        E[(s, t)] = terms
        out[s].append(t)
    return E, out


def dsq_bad(rep, E, out, s, checked=None, kof=None):
    """targets w with (D^2)(s -> w) != 0 (by the representation, all test monomials)"""
    st = rep.states
    bad = set()
    for e in rep.tests(st[s]):
        acc = defaultdict(lambda: rep.R.zero())
        for t in out[s]:
            g = rep.act_terms(st[s], st[t], E[(s, t)], e)
            if g == 0:
                continue
            for w in out[t]:
                if checked is not None and not (kof[w] == kof[s] or (kof[s], kof[w]) in checked):
                    continue
                acc[w] += rep.act_terms(st[t], st[w], E[(t, w)], g)
        bad |= {w for w, x in acc.items() if x != 0}
    return sorted(bad)


def main_check(path, args):
    t0 = time.time()
    raw = read(path)
    rep = Rep(raw)
    E, out = build(raw)
    kof = {p["id"]: p["k"] for p in raw["projectives"]}
    partial = raw.get("max_order") is not None or raw.get("only_edges") is not None
    checked = set(tuple(x) for x in raw["checked_pairs"]) if partial else None
    # structural checks of my own: h lowered by one, every entry non-empty
    hh = {p["id"]: p["h"] for p in raw["projectives"]}
    assert all(hh[t] == hh[s] - 1 for (s, t) in E), "an entry does not lower h by one"
    assert all(E[k] for k in E), "an empty entry"
    # shape of a twisted complex over the order ideals: every envelope has all 2^N vertices U (subsets of P),
    # h = |J_k| + |U|, the colours of every state are those of P plus the two red strands, and every entry goes from
    # S_k to S_m with J_m a subset of J_k (envelope entries: m = k) -- so the levels |J_k| filter the complex
    names = [q for q, _ in raw["elements"]]
    col = dict((q, c) for q, c in raw["elements"])
    J = {int(k): set(v) for k, v in raw["ideals"].items()}
    per = defaultdict(set)
    for p in raw["projectives"]:
        assert set(p["U"]) <= set(names) and p["h"] == len(J[p["k"]]) + len(p["U"]), "bad vertex %s" % p["id"]
        per[p["k"]].add(tuple(sorted(p["U"])))
        st = sorted(x for x in p["state"])
        assert st == sorted(["V%d" % col[q] for q in names] + ["W%d" % raw["kL"], "W%d" % raw["kR"]]), "bad state"
    if raw.get("piece") is None and raw.get("level_interval") is None:
        assert all(len(v) == 2 ** len(names) for v in per.values()) and set(per) == set(J), "missing vertices"
    for (s, t) in E:
        assert J[kof[t]] <= J[kof[s]], "entry %d -> %d goes from S_%d to S_%d, not to a smaller ideal" % (s, t, kof[s], kof[t])
    print("shape: %d envelopes x %s vertices, every entry from S_k to S_m with J_m <= J_k, h = |J_k| + |U|: OK" % (
        len(per), sorted(set(len(v) for v in per.values()))), flush=True)
    srcs = [p["id"] for p in raw["projectives"]]
    if "--envs" in args:
        ks = set(int(z) for z in args[args.index("--envs") + 1].split(","))
        srcs = [s for s in srcs if kof[s] in ks]
    if "--maxU" in args:
        mu = int(args[args.index("--maxU") + 1])
        srcs = [s for s in srcs if len(raw["projectives"][s]["U"]) <= mu]
    if "--max" in args:
        srcs = random.Random(1).sample(srcs, min(len(srcs), int(args[args.index("--max") + 1])))
    ntests = sum(len(rep.tests(rep.states[s])) for s in srcs)
    print("%s: %d projectives, %d entries, %d sources to check, %d test monomials in all; variables %s" % (
        path, len(raw["projectives"]), len(E), len(srcs), ntests, rep.R.variable_names()), flush=True)
    bad = []
    tl = time.time()
    for i, s in enumerate(srcs):
        b = dsq_bad(rep, E, out, s, checked, kof)
        if b:
            bad.append((s, b))
        if time.time() - tl > 60 or "--verbose" in args:
            print("   %d of %d sources [%.0fs], defects so far %d" % (i + 1, len(srcs), time.time() - t0, len(bad)), flush=True)
            tl = time.time()
    print("D^2 = 0 by the polynomial representation (exact over Q[params], Artin test monomials): %s at %d of %d sources "
          "[%.0fs; %d divided differences]" % ("PASS" if not bad else "FAIL at %d: %s" % (len(bad), bad[:5]), len(srcs),
                                               len(raw["projectives"]), time.time() - t0, rep.ndiv), flush=True)
    if "--negctrl" in args:
        rng = random.Random(7)
        keys = sorted(k for k in E if kof[k[0]] != kof[k[1]])
        for trial in range(3):
            s, t = rng.choice(keys)
            E2 = dict(E)
            terms = [list(x) for x in E[(s, t)]]
            j = rng.randrange(len(terms))
            terms[j] = [terms[j][0], terms[j][1], str(2 * QQ(terms[j][2]))]
            E2[(s, t)] = terms
            preds = [s] + [a for (a, z) in E if z == s]
            det = any(dsq_bad(rep, E2, out, a, checked, kof) for a in preds)
            print("negative control %d (term %d of the gluing entry %d -> %d doubled): %s" % (
                trial, j, s, t, "detected" if det else "NOT DETECTED"), flush=True)
        # an envelope coefficient sign flipped
        keys = sorted(k for k in E if kof[k[0]] == kof[k[1]])
        s, t = rng.choice(keys)
        E2 = dict(E)
        terms = [list(x) for x in E[(s, t)]]
        terms[0] = [terms[0][0], terms[0][1], str(-QQ(terms[0][2]))]
        E2[(s, t)] = terms
        preds = [s] + [a for (a, z) in E if z == s]
        det = any(dsq_bad(rep, E2, out, a, checked, kof) for a in preds)
        print("negative control (sign of an envelope term %d -> %d flipped): %s" % (s, t, "detected" if det else "NOT DETECTED"),
              flush=True)
    return 0 if not bad else 2


def main_validate(path, args):
    """conventions: for random composable pairs of entries (a: s -> t, b: t -> w) and random dot monomials m,
    rho((m a) * b)(f) = rho(b)(rho(m a)(f)) where * is klrw's product, f random polynomials"""
    import os
    import importlib
    HERE = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, HERE)
    LD = importlib.import_module("22_load")
    raw = read(path)
    rep = Rep(raw)
    L = LD.load(path)
    K = L["K"]
    Dalg = K.base()
    E, out = build(raw)
    rng = random.Random(3)
    pairs = [(s, t, w) for (s, t) in E for w in out[t]]
    N = int(args[0]) if args else 200
    nok = nbad = 0
    names = list(Dalg.variable_names())
    for _ in range(N):
        s, t, w = rng.choice(pairs)
        a, b = L["E"][(s, t)], L["E"][(t, w)]
        # random dot monomial in the dots of the source state, times a random parameter
        st = rep.states[s]
        dots = [v for v in names if v.startswith("x_")]
        mono = {}
        for v in rng.sample(dots, min(2, len(dots))):
            _, c, i = v.split("_")
            if sum(1 for x in st if x == ("V", int(c))) >= int(i):
                mono[v] = rng.randint(0, 2)
        pv = rng.choice(rep.pnames)
        mono[pv] = mono.get(pv, 0) + 1
        mk = Dalg.one()
        for v, e in mono.items():
            mk *= Dalg(v) ** e
        # (m a): multiply the coefficient of every term of a by m (dots of the source state, placed before the braid)
        am = K.zero()
        for br, cf in a:
            am += K.term(br, cf * mk)
        c = am * b
        terms_am = [[list(br.word()), {names[i]: int(e) for i, e in enumerate(ex) if e}, str(q)]
                    for br, cf in am for ex, q in cf.iterator_exp_coeff()]
        terms_c = [[list(br.word()), {names[i]: int(e) for i, e in enumerate(ex) if e}, str(q)]
                   for br, cf in c for ex, q in cf.iterator_exp_coeff()]
        for f in [rep.R.one(), rep.y[rng.randrange(rep.n)] ** 2 * rep.y[rng.randrange(rep.n)] + rep.P[rng.choice(rep.pnames)]]:
            lhs = rep.act_terms(rep.states[s], rep.states[w], terms_c, f)
            rhs = rep.act_terms(rep.states[t], rep.states[w], E[(t, w)],
                                rep.act_terms(rep.states[s], rep.states[t], terms_am, f))
            if lhs == rhs:
                nok += 1
            else:
                nbad += 1
                print("MISMATCH", s, t, w, mono, flush=True)
    print("validate: rho(klrw product) = composite of rho at %d of %d tests (%d composable pairs sampled, with random "
          "dot/parameter monomials and test polynomials)" % (nok, nok + nbad, N), flush=True)
    return 0 if not nbad else 2


if __name__ == "__main__":
    mode, path = sys.argv[1], sys.argv[2]
    sys.exit(main_check(path, sys.argv[3:]) if mode == "check" else main_validate(path, sys.argv[3:]))
