"""
09 §11: the generator on a NEW case, without dump and without solver.

    sage -python 09_newcase.py TYPE RANK NODE M      e.g.  D 5 1 4

Envelopes are built from the tree formula (formula.Stack with two punctures, global numbering,
NOTES §2 "two punctures"; basis braids of klrw), for the ideals J' = first M elements and J = first
M-1 elements of the minuscule word (a linear extension of the poset), the right stack word being the
complement read from the end (innermost = maximal element).  Then Rule 11.1 is applied and D^2 = 0
is checked on the cone, and the renormalised bigon F^X G_AB ~ lambda e_X x_p (non-triviality).
"""
import sys, os, importlib, itertools, time
from collections import defaultdict, Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
L = importlib.import_module("09_lib")
GEN = importlib.import_module("09_generator")
SQ = importlib.import_module("09_square")
from cupbrane import make_algebra, Cube, minuscule_word  # noqa
from fast import braid_for  # noqa
from formula import Stack  # noqa
from sample_verify import element as tree_element  # noqa
from sage.all import CartanType, QQ  # noqa


class NewBrane(L.Brane):
    def __init__(self, ct, node, M):
        self.ct = list(ct)
        self.E = L.dynkin_edges(self.ct)
        word = list(minuscule_word(self.ct, node))
        self.kL = node
        self.kR = CartanType(self.ct).opposition_automorphism()[node]
        n = len(word)
        self.elems = ["p%d" % (i + 1) for i in range(n)]
        self.colour = {"p%d" % (i + 1): c for i, c in enumerate(word)}
        # poset order from the heap of the word: p_i < p_j iff a chain of equal/adjacent colours
        below = {q: set() for q in self.elems}
        for j in range(n):
            for i in range(j):
                ci, cj = word[i], word[j]
                if ci == cj or frozenset((ci, cj)) in self.E:
                    below["p%d" % (j + 1)].add("p%d" % (i + 1))
        changed = True
        while changed:
            changed = False
            for q in self.elems:
                new = set(below[q])
                for z in list(below[q]):
                    new |= below[z]
                if new != below[q]:
                    below[q] = new; changed = True
        self.below = below
        reds = [NodeInFramed(self.kL), NodeInFramed(self.kR)]
        self.KLRW = make_algebra(self.ct, [(self.kL, word[:M]), (self.kR, word[M:])], base=QQ)
        self.Dalg = self.KLRW.base()
        self.G = self.KLRW.grading_group
        self._State = self.KLRW.KLRWBraid.KLRWstate_set
        self._mono_cache = {}
        self.ideal = {1: frozenset(self.elems[:M]), 0: frozenset(self.elems[:M - 1])}
        self.V = []
        self.by_env = defaultdict(list)
        self.d = defaultdict(dict)
        self.dd = -1
        for env, m in ((1, M), (0, M - 1)):
            lw = word[:m]
            rw = list(reversed(word[m:]))          # innermost first (maximal element first)
            P = [(self.kL, lw), (self.kR, rw)]
            cube = Cube(self.KLRW, P, build=False)
            names = self.elems[:m] + list(reversed(self.elems[m:]))   # global slot s -> element
            st = Stack(self.ct, lw + rw, puncture=[0] * len(lw) + [1] * len(rw))
            idx = {}
            for eps in itertools.product(range(2), repeat=n):
                v = L.Vertex()
                v.idx = len(self.V); v.env = env; v.eps = eps; v.hdeg = sum(eps)
                v.state = cube.state(eps)
                labs = []
                for x in cube.labels(eps):
                    if isinstance(x, tuple):
                        labs.append("WL" if x[1] == 0 else "WR")
                    else:
                        labs.append(names[x])
                v.labels = tuple(labs)
                v.st = {}
                for s_ in range(n):
                    nm = names[s_]
                    if s_ < m:
                        v.st[nm] = "BL" if eps[s_] else "A"
                    else:
                        v.st[nm] = "C" if eps[s_] else "BR"
                v.degree = self.G.zero()
                self.V.append(v); self.by_env[env].append(v.idx)
                idx[frozenset(s_ + 1 for s_ in range(n) if eps[s_])] = v.idx
            cache = {}
            for I, vi in idx.items():
                out = defaultdict(lambda: self.KLRW.zero())
                for term in st.terms_from(I):
                    out[idx[term[0]]] += tree_element(cube, st, I, term, cache)
                self.d[vi] = {w: x for w, x in out.items() if not x.is_zero()}
        self.d = dict(self.d)
        self.vindex = {(v.env, v.eps): v.idx for v in self.V}


def NodeInFramed(c):
    from klrw.framed_dynkin import NodeInFramedQuiver
    return NodeInFramedQuiver(c, framing=True)


if __name__ == "__main__":
    t, r, node, M = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    t0 = time.time()
    B = NewBrane([t, r], node, M)
    print("built", len(B.V), "vertices in %.1fs" % (time.time() - t0), flush=True)
    for env in (0, 1):
        D2 = B.compose(B.env_d(env), B.env_d(env))
        print("  envelope", env, "d^2 = 0:", B.is_zero(D2), flush=True)
    (p,) = B.ideal[1] - B.ideal[0]
    print("moving element", p, "colour", B.colour[p], "word", [B.colour[q] for q in B.elems])
    pr = GEN.predicted(B, 1, 0)
    print("prediction:", pr and {k: (str(v) if not isinstance(v, list) else [str(x) for x in v]) for k, v in pr.items()})
    # run the generator without the dump comparison
    B.component = lambda k, l, _orig=B.component: _orig(k, l)
    res = None
    try:
        res = GEN.generate(B, 1, 0)
    except Exception as e:
        print("generator error:", repr(e))
    if isinstance(res, dict):
        res = {k: v for k, v in res.items() if k != "G"}
    print("result:", res, "[%.1fs]" % (time.time() - t0))
