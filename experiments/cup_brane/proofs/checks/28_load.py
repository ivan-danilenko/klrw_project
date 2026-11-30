"""
28 -- LOADER for the stored MINIMAL resolutions of the cup (front 26: 26_data/kosz26*_CASE.json[.gz]; front 23:
23_data/kosz_CASE.json, 23_data/closed_A3_w2.json), and -- with the same object -- for the branes of front 22
(22_data/brane_*.json.gz, all idempotents trivial).  Everything is exact over Q[params^{+-1}] (klrw's polynomial KLRW
algebra over Q is used only to multiply parameter-free basis terms; parameter monomials, also negative ones, are kept as
exponent vectors, as 23_laur.py does).  No glue/patches.py, no klrw Laurent algebra (broken under Sage 10.7 without
that patch), no Gurobi.

    sage -python 28_load.py 26_data/kosz26_A3_w2.json [--check all|N] [--klrw] [--negctrl]
    sage -python 28_load.py 22_data/brane_A3_w2.json.gz --brane [--check N]

What a summand is.  A stored summand is (state s, idempotent g in e_s A e_s, homological degree h); the module is the
indecomposable projective A*g (left module, components act by right multiplication P_a -> P_b, products first-then).
Choice (28_using_minres.md, section 1): the object is the pair (s, g) and Hom / tensor are implemented for it directly,
    Hom_A(A g, M) = g M,     N (x)_A A g = N g,
so no complex of state projectives is ever needed.  For klrw's interfaces, which know only state projectives A e_s,
`state_complex()` exports the complex P^st with the SAME states and entries (entries lie in g_src A g_tgt, checked):
P^st = P (+) Q with Q = (+)_i A(e_{s_i} - g_i)[h_i] and ZERO differential on Q (exact identity of complexes over the
Laurent ring / at non-zero parameters); any additive functor F then gives F(P^st) = F(P) (+) F(Q), and F(Q) is removed
summand by summand (28_hom.py does this for klrw's Hom to an E-brane).

Gradings.  The files store no shifts; they are recovered here.  klrw convention (22_load): an entry src -> tgt is
homogeneous of degree eq(tgt) - eq(src); eq of the h = 0 summand (the cover P'_c) is 0; P'_T<h> (generator in internal
degree h + o_T) has eq = -(h + o_T).  `gradings()` propagates eq from the cover through the entries (ordinary degree,
dots 2, crossing -(alpha_i, alpha_j), parameters 0), checks consistency at every entry, and checks LINEARITY: for every
type T, h + eq is the same for all summands of type T (the offset -o_T).

Checks run by the CLI:  (1) every braid starts / ends at the stated states; (2) g^2 = g for every distinct idempotent
(exact, Laurent); (3) sandwich: g_src * a = a = a * g_tgt for every entry a (all, or a sample); (4) d^2 = 0 over the
Laurent ring at all / sampled sources; (5) gradings consistent + linearity; (6) --klrw: the exported state complex P^st
(polynomial after a diagonal rescaling by parameter monomials, a conjugation over the Laurent ring) is accepted by
klrw's KLRWPerfectComplex (its constructor asserts d^2 = 0); (7) --negctrl: one entry doubled is caught by (4).
"""
import os
import sys
import json
import gzip
import time
import random
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
for p in (HERE, ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

import sage.all  # noqa: F401,E402
from sage.rings.rational_field import QQ  # noqa: E402
from sage.combinat.root_system.cartan_type import CartanType  # noqa: E402
from klrw.framed_dynkin import FramedDynkinDiagram_with_dimensions, NodeInFramedQuiver  # noqa: E402
from klrw.klrw_algebra import KLRWAlgebra  # noqa: E402

T0 = time.time()

# case tag -> (Cartan type, minuscule node).  The red strands are read from the states.
CASES = {"A2_w1": (["A", 2], 1), "A3_w2": (["A", 3], 2), "A4_w2": (["A", 4], 2), "A5_w2": (["A", 5], 2),
         "A5_w3": (["A", 5], 3), "D4_w1": (["D", 4], 1), "D4_w3": (["D", 4], 3), "D5_w1": (["D", 5], 1),
         "D5_w5": (["D", 5], 5), "D6_w1": (["D", 6], 1)}


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


def node(tok):
    """'W2' -> red strand of colour 2; 'V2' or '2' -> black strand of colour 2"""
    if tok[0] == "W":
        return NodeInFramedQuiver(int(tok[1:]), framing=True)
    return NodeInFramedQuiver(int(tok[1:]) if tok[0] == "V" else int(tok))


def tok_of(nd):
    return ("W%d" % nd.node) if nd.is_framing() else ("V%d" % nd.node)


class FastDegree:
    """ordinary degree of a stored term without klrw: sum over the crossings of -(colour, colour') (black-black: minus
    the Cartan matrix entry; red W_k with black k: +1; other red-black pairs: 0) + 2 * (number of dots).  The braid is
    KLRWBraid(right_state, word); its strands are traced from the right state by applying the letters in reverse
    order (validated against klrw's degree on every entry of the small files: `MinRes.check_fast_degrees`)."""

    def __init__(self, cartan):
        ct = CartanType(cartan)
        cm = ct.cartan_matrix()
        idx = list(ct.index_set())
        self.a = {(i, j): int(cm[idx.index(i), idx.index(j)]) for i in idx for j in idx}

    def pair(self, x, y):
        rx, ry = x[0] == "W", y[0] == "W"
        cx, cy = int(x.lstrip("WV")), int(y.lstrip("WV"))
        if rx and ry:
            raise ValueError("two red strands cross")
        if rx or ry:
            return 1 if cx == cy else 0
        return -self.a[(cx, cy)]

    def term(self, right_state_text, word, dots):
        st = [t if t[0] in "WV" else "V" + t for t in right_state_text.split()]
        d = 0
        for i in reversed(word):
            d += self.pair(st[i - 1], st[i])
            st[i - 1], st[i] = st[i], st[i - 1]
        return d + 2 * sum(int(e) for e in dots.values()), " ".join(st)


def read_json(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as fh:
        return json.load(fh)


# ---------------------------------------------------------------------------------------------------------------------
# exact arithmetic over Q[params^{+-1}]
# ---------------------------------------------------------------------------------------------------------------------

class Ctx:
    """The KLRW algebra of one block (klrw, polynomial, over Q, all three scalings on -- klrw's full multigrading) and
    Laurent elements over it.  A Laurent element is a dict {(braid, dexp): {pexp: c}}: braid a klrw KLRWBraid, dexp the
    exponents of the dots (dot variables in klrw's order, dots at the LEFT state), pexp the exponents of the parameters
    (may be negative), c in Q.  The element is sum c * params^pexp * dots^dexp * braid."""

    def __init__(self, cartan, letters):
        self.cartan = list(cartan)
        DD = FramedDynkinDiagram_with_dimensions(CartanType(self.cartan))
        for t in letters:
            DD[node(t)] += 1
        self.K = KLRWAlgebra(QQ, DD, dot_scaling=True, edge_scaling=True, vertex_scaling=True,
                             invertible_parameters=False, warnings=True)
        self.D = self.K.base()
        self.G = self.K.grading_group
        self.names = [str(g) for g in self.D.gens()]
        self.PIDX = [i for i, nm in enumerate(self.names) if not nm.startswith("x_")]
        self.DIDX = [i for i, nm in enumerate(self.names) if nm.startswith("x_")]
        self.PN = [self.names[i] for i in self.PIDX]
        self.DN = [self.names[i] for i in self.DIDX]
        self.GEN = dict(zip(self.names, self.D.gens()))
        self.St = self.K.KLRWBraid.KLRWstate_set
        self.Braid = self.K.KLRWBraid
        self.zero_p = tuple([0] * len(self.PN))
        self.zero_d = tuple([0] * len(self.DN))
        self._pc = {}
        self._bdeg = {}
        self._mono_cache = {}
        self.nprod = 0

    # -- states, braids, basic elements
    def state(self, text):
        toks = text.split() if isinstance(text, str) else list(text)
        return self.St._element_constructor_(tuple(node(t) for t in toks))

    def state_text(self, st):
        return " ".join(tok_of(nd) for nd in st)

    def braid(self, right_state, word):
        return self.Braid._element_constructor_(right_state, tuple(word))

    def idem(self, st):
        b = self.braid(st, ())
        return {(b, self.zero_d): {self.zero_p: QQ(1)}}

    def basis_el(self, b, dexp):
        return {(b, tuple(dexp)): {self.zero_p: QQ(1)}}

    def dmono(self, dexp):
        m = self.D.one()
        for nm, e in zip(self.DN, dexp):
            if e:
                m *= self.GEN[nm] ** e
        return m

    def pmono(self, pexp):
        """polynomial parameter monomial (all exponents >= 0)"""
        m = self.D.one()
        for nm, e in zip(self.PN, pexp):
            assert e >= 0
            if e:
                m *= self.GEN[nm] ** e
        return m

    def parse(self, terms):
        """stored terms (23/26 format: right_state, word, dots, coeff, laurent) -> Laurent element"""
        out = defaultdict(lambda: defaultdict(lambda: QQ(0)))
        for t in terms:
            b = self.braid(self.state(t["right_state"].replace("V", "")), t["word"])
            dexp = tuple(int(t.get("dots", {}).get(nm, 0)) for nm in self.DN)
            pexp = tuple(int(t.get("laurent", {}).get(nm, 0)) for nm in self.PN)
            out[(b, dexp)][pexp] += QQ(t["coeff"])
        return clean(out)

    def to_terms(self, x):
        out = []
        for (b, de), P in x.items():
            for pe, c in P.items():
                out.append(dict(right_state=self.state_text(b.right_state()), word=list(b.word()),
                                dots={nm: int(e) for nm, e in zip(self.DN, de) if e}, coeff=str(c),
                                laurent={nm: int(e) for nm, e in zip(self.PN, pe) if e}))
        return out

    # -- products
    def bprod(self, k1, k2):
        key = (k1, k2)
        r = self._pc.get(key)
        if r is None:
            (b1, d1), (b2, d2) = k1, k2
            if b1.right_state() != b2.left_state():
                r = ()
            else:
                z = self.K.term(b1, self.dmono(d1)) * self.K.term(b2, self.dmono(d2))
                self.nprod += 1
                res = []
                for b, poly in z:
                    for exp, c in poly.dict().items():
                        res.append(((b, tuple(exp[i] for i in self.DIDX)), tuple(exp[i] for i in self.PIDX), QQ(c)))
                r = tuple(res)
            self._pc[key] = r
            if len(self._pc) > 400000:
                self.clear_caches()
        return r

    def clear_caches(self):
        """klrw's product caches grow without bound (22_pipeline.md, Round 2)"""
        self._pc.clear()
        for f in (self.K.product_on_basis, self.K.right_base_action._act_on_bases_):
            try:
                f.clear_cache()
            except AttributeError:
                pass

    def mul(self, x, y):
        out = defaultdict(lambda: defaultdict(lambda: QQ(0)))
        for k1, P1 in x.items():
            for k2, P2 in y.items():
                if k1[0].right_state() != k2[0].left_state():
                    continue
                for k, pe, c in self.bprod(k1, k2):
                    for p1, c1 in P1.items():
                        for p2, c2 in P2.items():
                            out[k][tuple(a + b + d for a, b, d in zip(pe, p1, p2))] += c * c1 * c2
        return clean(out)

    # -- degrees
    def braid_degree(self, b):
        d = self._bdeg.get(b)
        if d is None:
            d = self.K.term(b, self.D.one()).degree(check_if_homogeneous=True)
            self._bdeg[b] = d
        return d

    def key_degree(self, key):
        """ordinary degree of dots^dexp * braid"""
        b, de = key
        return int(self.braid_degree(b).ordinary_grading()) + 2 * sum(de)

    def degree(self, x):
        """ordinary degree of a homogeneous Laurent element (parameters have ordinary degree 0); None if not homogeneous"""
        ds = set(self.key_degree(k) for k in x)
        return ds.pop() if len(ds) == 1 else None

    # -- evaluation at a point of (Q^x)^params
    def point(self, values=None, seed=None):
        """values: dict name -> non-zero rational; default all 1; seed: random non-zero rationals"""
        if seed is not None:
            rng = random.Random(seed)
            values = {nm: QQ(rng.choice([-1, 1]) * rng.randint(1, 9)) / rng.randint(1, 7) for nm in self.PN}
        values = values or {}
        return tuple(QQ(values.get(nm, 1)) for nm in self.PN)

    def at(self, x, pt):
        """Laurent element -> {(braid, dexp): value at the point pt}"""
        out = {}
        for k, P in x.items():
            v = QQ(0)
            for pe, c in P.items():
                m = QQ(1)
                for a, e in zip(pt, pe):
                    if e:
                        m *= a ** e
                v += c * m
            if v:
                out[k] = v
        return out


def clean(x):
    return {k: {p: c for p, c in v.items() if c} for k, v in x.items() if any(c for c in v.values())}


def add(x, y, s=1):
    out = defaultdict(lambda: defaultdict(lambda: QQ(0)))
    for z, f in ((x, 1), (y, s)):
        for k, P in z.items():
            for p, c in P.items():
                out[k][p] += f * c
    return clean(out)


def equal(x, y):
    return not add(x, y, -1)


# ---------------------------------------------------------------------------------------------------------------------
# the complex
# ---------------------------------------------------------------------------------------------------------------------

class MinRes:
    """A bounded complex of projectives  P_h = (+)_i A g_i  (i in by_h[h]), d lowering h by one.
    summands[i]: dict(id, h, type, state (klrw), text, g (Laurent idempotent; None = e_s), eq (ordinary, from gradings())).
    entries: dict (src, tgt) -> Laurent element in e_{s_src} A e_{s_tgt} (right multiplication P_src -> P_tgt).
    Entries are parsed lazily: `entry(src, tgt)`; `raw_entries` keeps the stored terms."""

    def __init__(self):
        self.summands = []
        self.raw_entries = {}
        self._entries = {}
        self.by_h = defaultdict(list)
        self.out = defaultdict(list)
        self.inc = defaultdict(list)

    # -- constructors
    @classmethod
    def from_minres_file(cls, path, case=None):
        raw = read_json(path)
        self = cls()
        self.path = path
        self.kind = "minres"
        self.source = raw.get("source", "")
        self.case = case or raw.get("case")
        if self.case is None:  # 23_data/closed_A3_w2.json has no case key
            self.case = "A3_w2" if "A3_w2" in os.path.basename(path) else None
        self.cartan, self.node = CASES[self.case]
        letters = raw["summands"][0]["state"].split()
        self.ctx = Ctx(self.cartan, letters)
        C = self.ctx
        idem_cache = {}
        for s in raw["summands"]:
            st = C.state(s["state"].replace("V", ""))
            key = json.dumps(s["idempotent"], sort_keys=True)
            if key not in idem_cache:
                g = C.parse(s["idempotent"])
                idem_cache[key] = None if equal(g, C.idem(st)) else g
            g = idem_cache[key]
            self.summands.append(dict(id=s["id"], h=int(s["h"]), type=s.get("type", s.get("component")),
                                      state=st, text=s["state"], g=g, gkey=key))
        for e in raw["differential"]:
            self.raw_entries[(int(e["src"]), int(e["tgt"]))] = e["element"]
        self._index()
        return self

    @classmethod
    def from_brane_file(cls, path):
        """a 22 brane file (format 22-brane-v1): state projectives, polynomial coefficients; g = e_s everywhere"""
        raw = read_json(path)
        assert raw.get("format") == "22-brane-v1"
        self = cls()
        self.path = path
        self.kind = "brane"
        self.source = "22 brane"
        ct, kL = raw["cartan"], raw["kL"]
        self.case = "%s%d_w%d" % (ct[0], ct[1], kL)
        self.cartan, self.node = list(ct), kL
        self.ctx = Ctx(self.cartan, raw["projectives"][0]["state"])
        C = self.ctx
        self.brane_eq = {}
        for p in raw["projectives"]:
            st = C.state(p["state"])
            self.summands.append(dict(id=p["id"], h=int(p["h"]), type=None, state=st, text=" ".join(p["state"]),
                                      g=None, gkey=None))
            self.brane_eq[p["id"]] = p["eq"]
        pos = {nm: i for i, nm in enumerate(C.PN)}
        for s, t, terms in raw["differential"]:
            conv = []
            tgt_text = " ".join(raw["projectives"][t]["state"])
            for word, mono, cf in terms:
                dots = {v: e for v, e in mono.items() if v.startswith("x_")}
                lau = {v: e for v, e in mono.items() if not v.startswith("x_")}
                assert all(v in pos for v in lau)
                conv.append(dict(right_state=tgt_text, word=word, dots=dots, coeff=cf, laurent=lau))
            self.raw_entries[(s, t)] = conv
        self._index()
        return self

    def _index(self):
        for s in self.summands:
            self.by_h[s["h"]].append(s["id"])
        for (s, t) in self.raw_entries:
            self.out[s].append(t)
            self.inc[t].append(s)
        assert all(self.summands[i]["id"] == i for i in range(len(self.summands)))
        h0 = self.by_h[min(self.by_h)]
        self.cover = h0[0] if len(h0) == 1 else None

    # -- access
    def entry(self, s, t):
        x = self._entries.get((s, t))
        if x is None:
            x = self.ctx.parse(self.raw_entries[(s, t)])
            self._entries[(s, t)] = x
        return x

    def g(self, i):
        """the idempotent of summand i (e_s when trivial)"""
        g = self.summands[i]["g"]
        return g if g is not None else self.ctx.idem(self.summands[i]["state"])

    def length(self):
        return max(self.by_h) - min(self.by_h)

    def stats(self):
        nt = sum(len(v) for v in self.raw_entries.values())
        ng = sum(1 for s in self.summands if s["g"] is not None)
        return dict(case=self.case, kind=self.kind, summands=len(self.summands), entries=len(self.raw_entries),
                    terms=nt, nontrivial_idempotents=ng, by_h=[len(self.by_h[h]) for h in sorted(self.by_h)],
                    types=len(set(s["type"] for s in self.summands)) if self.kind == "minres" else None)

    # -- checks
    def check_braids(self):
        bad = []
        for (s, t) in self.raw_entries:
            x = self.entry(s, t)
            for (b, _) in x:
                if b.left_state() != self.summands[s]["state"] or b.right_state() != self.summands[t]["state"]:
                    bad.append((s, t))
                    break
        return bad

    def check_idempotents(self):
        """g^2 = g, exact over the Laurent ring, for every distinct non-trivial idempotent"""
        seen = {}
        bad = []
        for s in self.summands:
            if s["g"] is None or s["gkey"] in seen:
                continue
            g = s["g"]
            ok = equal(self.ctx.mul(g, g), g) and all(b.left_state() == s["state"] == b.right_state() for b, _ in g)
            seen[s["gkey"]] = ok
            if not ok:
                bad.append(s["id"])
        return len(seen), bad

    def check_sandwich(self, sample=None, seed=3):
        """g_src * a = a = a * g_tgt for every (sampled) entry with a non-trivial idempotent at either end"""
        keys = [k for k in self.raw_entries if self.summands[k[0]]["g"] is not None or self.summands[k[1]]["g"] is not None]
        if sample is not None and len(keys) > sample:
            keys = random.Random(seed).sample(keys, sample)
        bad = []
        for n, (s, t) in enumerate(keys):
            a = self.entry(s, t)
            if self.summands[s]["g"] is not None and not equal(self.ctx.mul(self.summands[s]["g"], a), a):
                bad.append((s, t, "left"))
            if self.summands[t]["g"] is not None and not equal(self.ctx.mul(a, self.summands[t]["g"]), a):
                bad.append((s, t, "right"))
            if n % 2000 == 1999:
                self.ctx.clear_caches()
        return len(keys), bad

    def dsq_at(self, s, E=None):
        acc = defaultdict(dict)
        for t in self.out[s]:
            a = (E or {}).get((s, t)) or self.entry(s, t)
            for w in self.out[t]:
                b = (E or {}).get((t, w)) or self.entry(t, w)
                acc[w] = add(acc[w], self.ctx.mul(a, b))
        return [w for w, x in acc.items() if x]

    def check_dsq(self, sample=None, seed=11):
        srcs = [i for i in range(len(self.summands)) if self.out[i]]
        if sample is not None and len(srcs) > sample:
            srcs = random.Random(seed).sample(srcs, sample)
        bad = []
        for n, s in enumerate(srcs):
            if self.dsq_at(s):
                bad.append(s)
            if n % 200 == 199:
                self.ctx.clear_caches()
        return len(srcs), bad

    # -- gradings
    def fast_degree(self, s, t):
        """ordinary degree of the stored entry s -> t without klrw (None if the terms disagree or a braid does not start
        at the source state)"""
        if not hasattr(self, "_fd"):
            self._fd = FastDegree(self.cartan)
        src = " ".join(x if x[0] in "WV" else "V" + x for x in self.summands[s]["text"].split())
        ds = set()
        for term in self.raw_entries[(s, t)]:
            d, left = self._fd.term(term["right_state"], term["word"], term.get("dots", {}))
            if left != src:
                return None
            ds.add(d)
        return ds.pop() if len(ds) == 1 else None

    def check_fast_degrees(self):
        """the combinatorial degree against klrw's degree, at every entry"""
        bad = [k for k in self.raw_entries if self.fast_degree(*k) != self.ctx.degree(self.entry(*k))]
        return len(self.raw_entries), bad

    def gradings(self, fast=False):
        """eq (ordinary) of every summand by propagation from the cover (eq = 0) through the entries:
        deg(entry) = eq(tgt) - eq(src).  Returns (number of inconsistent entries, linearity violations, offsets by type).
        For a brane, eq is also read from the file (ordinary part) and compared.  fast = True: entry degrees from the
        stored terms without building klrw elements (FastDegree; for the large files)."""
        C = self.ctx
        deg = {}
        inhomog = []
        for k in self.raw_entries:
            d = self.fast_degree(*k) if fast else C.degree(self.entry(*k))
            if d is None:
                inhomog.append(k)
            deg[k] = d
        eq = {}
        start = self.cover if self.cover is not None else self.by_h[min(self.by_h)][0]
        eq[start] = 0
        stack = [start]
        while stack:
            i = stack.pop()
            for t in self.out[i]:
                if t not in eq and deg[(i, t)] is not None:
                    eq[t] = eq[i] + deg[(i, t)]
                    stack.append(t)
            for s in self.inc[i]:
                if s not in eq and deg[(s, i)] is not None:
                    eq[s] = eq[i] - deg[(s, i)]
                    stack.append(s)
        missing = [i for i in range(len(self.summands)) if i not in eq]
        incons = [k for k, d in deg.items() if d is not None and k[0] in eq and k[1] in eq and eq[k[1]] - eq[k[0]] != d]
        for i, s in enumerate(self.summands):
            s["eq"] = eq.get(i)
        lin_bad = []
        offs = {}
        if self.kind == "minres":
            for s in self.summands:
                if s["eq"] is None:
                    continue
                o = -(s["h"] + s["eq"])
                if s["type"] in offs and offs[s["type"]] != o:
                    lin_bad.append(s["id"])
                offs.setdefault(s["type"], o)
        file_bad = []
        if self.kind == "brane":
            lab = {repr(l): l for l in C.G.basis().keys()}
            for s in self.summands:
                e = self.brane_eq[s["id"]]
                g = C.G.sum_of_terms((lab[a], int(v)) for a, v in e.items()) if e else C.G.zero()
                if s["eq"] is not None and int(g.ordinary_grading()) != s["eq"]:
                    file_bad.append(s["id"])
        return dict(inhomogeneous=inhomog, missing=missing, inconsistent=incons, linearity_violations=lin_bad,
                    offsets=offs, brane_eq_mismatch=file_bad)

    # -- export to klrw (state projectives only)
    def rescaling(self):
        """integer exponent vectors m_i (one per summand) with m_src - m_tgt + pexp >= 0 for every term of every entry:
        the diagonal rescaling e_i -> params^{m_i} e_i (a conjugation by units over the Laurent ring) makes every entry
        polynomial.  The complex is graded by h with entries h -> h-1, so the constraints form a DAG: always solvable."""
        n = len(self.ctx.PN)
        m = {}
        for h in sorted(self.by_h):
            for i in self.by_h[h]:
                best = [None] * n
                for t in self.out[i]:
                    for P in self.entry(i, t).values():
                        for pe in P:
                            for a in range(n):
                                v = m[t][a] - pe[a]
                                best[a] = v if best[a] is None else max(best[a], v)
                m[i] = tuple(0 if b is None else b for b in best)
        return m

    def state_complex(self):
        """klrw's KLRWPerfectComplex  P^st = (+)_i A e_{s_i}[h_i] with the stored entries rescaled to polynomials
        (all scalings on, parameters not inverted, over Q).  Equivariant degrees: klrw multigrading, propagated from
        the cover through the rescaled entries.  P^st = P (+) Q,  Q = (+)_i A(e_{s_i} - g_i)[h_i] with zero
        differential (over the Laurent ring / at non-zero parameters)."""
        from sage.matrix.constructor import matrix
        from klrw.perfect_complex import KLRWPerfectComplex, KLRWIrreducibleProjectiveModule
        C = self.ctx
        K = C.K
        m = self.rescaling()
        el = {}
        for (s, t) in self.raw_entries:
            x = K.zero()
            for (b, de), P in self.entry(s, t).items():
                for pe, c in P.items():
                    q = tuple(a + ms - mt for a, ms, mt in zip(pe, m[s], m[t]))
                    x += K.term(b, c * C.pmono(q) * C.dmono(de))
            el[(s, t)] = x
        mdeg = {}
        start = self.cover if self.cover is not None else self.by_h[min(self.by_h)][0]
        mdeg[start] = C.G.zero()
        stack = [start]
        while stack:
            i = stack.pop()
            for t in self.out[i]:
                if t not in mdeg:
                    mdeg[t] = mdeg[i] + el[(i, t)].degree(check_if_homogeneous=True)
                    stack.append(t)
            for s in self.inc[i]:
                if s not in mdeg:
                    mdeg[s] = mdeg[i] - el[(s, i)].degree(check_if_homogeneous=True)
                    stack.append(s)
        bad = [k for k, x in el.items() if x.degree(check_if_homogeneous=True) != mdeg[k[1]] - mdeg[k[0]]]
        assert not bad, "rescaled entries not homogeneous of degree eq(tgt) - eq(src): %s" % bad[:5]
        by_h = defaultdict(list)
        pos = {}
        for s in self.summands:
            pos[s["id"]] = len(by_h[s["h"]])
            by_h[s["h"]].append(KLRWIrreducibleProjectiveModule(s["state"], mdeg[s["id"]]))
        ent = defaultdict(dict)
        for (s, t), x in el.items():
            ent[self.summands[s]["h"]][(pos[t], pos[s])] = x
        diff = {h: matrix(K.opposite, len(by_h[h - 1]), len(by_h[h]), e, sparse=True) for h, e in ent.items()}
        cx = KLRWPerfectComplex(ring=K, projectives=dict(by_h), differential=diff, differential_degree=-1)
        return cx, pos, mdeg


def load(path, brane=False):
    return MinRes.from_brane_file(path) if brane else MinRes.from_minres_file(path)


if __name__ == "__main__":
    path = sys.argv[1]
    args = sys.argv[2:]
    nsample = None
    if "--check" in args:
        v = args[args.index("--check") + 1]
        nsample = None if v == "all" else int(v)
    R = load(path, brane="--brane" in args)
    log("%s: %s" % (os.path.basename(path), json.dumps(R.stats())))
    log("source: %s" % R.source)
    bad = R.check_braids()
    log("(1) every braid goes from the source state to the target state: %s" % ("PASS" if not bad else "FAIL %s" % bad[:5]))
    n, bad = R.check_idempotents()
    log("(2) g^2 = g over the Laurent ring for the %d distinct non-trivial idempotents: %s" % (n, "PASS" if not bad else "FAIL %s" % bad[:5]))
    n, bad = R.check_sandwich(sample=nsample)
    log("(3) entries in g_src A g_tgt (g a = a = a g) at %d entries with a non-trivial idempotent: %s" % (n, "PASS" if not bad else "FAIL %s" % bad[:5]))
    n, bad = R.check_dsq(sample=nsample)
    log("(4) d^2 = 0 over Q[params^{+-1}] at %d sources: %s [%d klrw products so far]" % (n, "PASS" if not bad else "FAIL at %s" % bad[:5], R.ctx.nprod))
    n, bad = R.check_fast_degrees()
    log("(5a) combinatorial entry degrees (FastDegree, no klrw) = klrw's degrees at %d entries: %s" % (n, "PASS" if not bad else "FAIL %s" % bad[:5]))
    gr = R.gradings()
    log("(5) gradings: inhomogeneous entries %d, summands not reached %d, inconsistent entries %d, linearity violations %d, "
        "brane eq mismatches %d; offsets o_T by value: %s" % (
            len(gr["inhomogeneous"]), len(gr["missing"]), len(gr["inconsistent"]), len(gr["linearity_violations"]),
            len(gr["brane_eq_mismatch"]), dict(sorted(defaultdict(int, {o: list(gr["offsets"].values()).count(o) for o in set(gr["offsets"].values())}).items()))))
    if "--negctrl" in args:
        keys = sorted(k for k in R.raw_entries if R.out[k[1]])
        s, t = random.Random(5).choice(keys)
        E2 = {(s, t): add(R.entry(s, t), R.entry(s, t))}
        preds = [s] + list(R.inc[s])
        det = any(R.dsq_at(a, E2) for a in preds)
        log("(7) negative control (entry %d -> %d doubled): %s" % (s, t, "detected" if det else "NOT DETECTED"))
    if "--klrw" in args:
        t0 = time.time()
        cx, pos, mdeg = R.state_complex()
        log("(6) klrw KLRWPerfectComplex of the state complex P^st built (constructor asserts d^2 = 0): ranks %s [%.0fs]" % (
            {str(g): r for g, r in cx.component_rank_iter()}, time.time() - t0))
