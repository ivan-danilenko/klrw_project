"""
23, round 5 -- Laurent objects over Q[params^{+-1}] for an arbitrary case: the helper functions of R21b_minres.py (parse,
clean, mul, add, at_one, state, dmono; klrw products of parameter-free basis terms, parameter monomials added to Laurent
exponents), copied without change of method, but for the algebra given by init(cartan, word) instead of the fixed sl_4
omega_2 algebra.  Element = {(klrw braid, dot exponent tuple at the LEFT state): {parameter exponent tuple: rational}}.

    L = importlib.import_module("23_laur"); L.init(["D", 4], "1 1 W1 2 3 4 2 W1")
"""
import os
import sys
import time
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from alg import Alg  # noqa: E402
from sage.all import QQ  # noqa: E402

T0 = time.time()
A = K = Dr = None
NAMES = PIDX = DIDX = PN = DN = GEN = None
_PC = {}


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


def init(ct, word):
    global A, K, Dr, NAMES, PIDX, DIDX, PN, DN, GEN
    A = Alg(list(ct), word, base=QQ)
    K, Dr = A.K, A.D
    NAMES = [str(g) for g in Dr.gens()]
    PIDX = [i for i, nm in enumerate(NAMES) if not nm.startswith("x_")]
    DIDX = [i for i, nm in enumerate(NAMES) if nm.startswith("x_")]
    PN = [NAMES[i] for i in PIDX]
    DN = [NAMES[i] for i in DIDX]
    GEN = dict(zip(NAMES, Dr.gens()))
    _PC.clear()


def state(text):
    return A.state(text.replace("V", ""))


def dmono(dexp):
    m = Dr.one()
    for nm, e in zip(DN, dexp):
        if e:
            m *= GEN[nm] ** e
    return m


def clean(x):
    return {k: {p: c for p, c in v.items() if c} for k, v in x.items() if any(c for c in v.values())}


def parse(terms):
    out = defaultdict(lambda: defaultdict(lambda: QQ(0)))
    for t in terms:
        b = K.KLRWBraid._element_constructor_(state(t["right_state"]), tuple(t["word"]))
        dexp = tuple(int(t["dots"].get(nm, 0)) for nm in DN)
        pexp = tuple(int(t["laurent"].get(nm, 0)) for nm in PN)
        out[(b, dexp)][pexp] += QQ(t["coeff"])
    return clean(out)


def bprod(k1, k2):
    key = (k1, k2)
    if key not in _PC:
        (b1, d1), (b2, d2) = k1, k2
        if b1.right_state() != b2.left_state():
            _PC[key] = []
        else:
            z = K.term(b1, dmono(d1)) * K.term(b2, dmono(d2))
            res = []
            for b, poly in z:
                for exp, c in poly.dict().items():
                    res.append(((b, tuple(exp[i] for i in DIDX)), tuple(exp[i] for i in PIDX), QQ(c)))
            _PC[key] = res
        if len(_PC) > 3000000:
            _PC.clear()
    return _PC[key]


def mul(x, y):
    out = defaultdict(lambda: defaultdict(lambda: QQ(0)))
    for k1, P1 in x.items():
        for k2, P2 in y.items():
            for k, pe, c in bprod(k1, k2):
                for p1, c1 in P1.items():
                    for p2, c2 in P2.items():
                        pp = tuple(a + b + d for a, b, d in zip(pe, p1, p2))
                        out[k][pp] += c * c1 * c2
    return clean(out)


def add(x, y, s=1):
    out = defaultdict(lambda: defaultdict(lambda: QQ(0)))
    for z, f in ((x, 1), (y, s)):
        for k, P in z.items():
            for p, c in P.items():
                out[k][p] += f * c
    return clean(out)


def scal(x, c):
    return clean({k: {p: c * v for p, v in P.items()} for k, P in x.items()})


def at_one(x):
    out = defaultdict(lambda: QQ(0))
    for k, P in x.items():
        for p, c in P.items():
            out[k] += c
    return {k: c for k, c in out.items() if c}


def idem(s):
    """e_s as a Laurent object"""
    (b, _), = list(K.idempotent(s))
    return {(b, tuple([0] * len(DN))): {tuple([0] * len(PN)): QQ(1)}}


def braid(s, word):
    b = K.KLRWBraid._element_constructor_(s, tuple(word)) if False else None
    el = K.element_from_braid(tuple(word), left_state=s)
    out = defaultdict(lambda: defaultdict(lambda: QQ(0)))
    for bb, poly in el:
        for exp, c in poly.dict().items():
            out[(bb, tuple(exp[i] for i in DIDX))][tuple(exp[i] for i in PIDX)] += QQ(c)
    return clean(out)


def dot(s, pos):
    el = A.dot(" ".join(("W%d" % nd.node) if nd.is_framing() else str(nd.node) for nd in s), pos)
    out = defaultdict(lambda: defaultdict(lambda: QQ(0)))
    for bb, poly in el:
        for exp, c in poly.dict().items():
            out[(bb, tuple(exp[i] for i in DIDX))][tuple(exp[i] for i in PIDX)] += QQ(c)
    return clean(out)


def mono(pexp):
    """the Laurent monomial prod p^e as an exponent tuple (pexp: dict name -> exponent)"""
    return tuple(int(pexp.get(nm, 0)) for nm in PN)


def mono_mul(x, pexp):
    return clean({k: {tuple(a + b for a, b in zip(p, pexp)): v for p, v in P.items()} for k, P in x.items()})


def fmt_state(s):
    return " ".join(("W%d" % nd.node) if nd.is_framing() else str(nd.node) for nd in s)


def json_state(s):
    return " ".join(("W%d" % nd.node) if nd.is_framing() else ("V%d" % nd.node) for nd in s)


def terms_json(x):
    out = []
    for (b, de), P in x.items():
        for pe, c in P.items():
            out.append(dict(right_state=json_state(b.right_state()), word=list(b.word()),
                            dots={nm: int(e) for nm, e in zip(DN, de) if e}, coeff=str(c),
                            laurent={nm: int(e) for nm, e in zip(PN, pe) if e}))
    return out
