"""
08 -- term generator for the normal form N_T (proofs/08_cyclic_normal_form.md, §6) and tests.

    sage -python 08_gen.py compare 08_data/FILE_dotted_R3.json [...]     generator vs stored N_T, component by component
    sage -python 08_gen.py sample TYPE RANK RED WORD SAMPLES [SEED]       d^2 e_I = 0 at random vertices (cube never built)
    sage -python 08_gen.py vertices TYPE RANK RED WORD I1;I2;...          d^2 e_I = 0 at the given vertices (I = 3,5,6)

The generator (everything is computed as 2 * d, because ../../cycle3.py returns twice the cyclic element):
  * tree terms: formula.Stack.terms_from(I) (klrw basis braid, sign, monomial);
  * cyclic terms: for every mover j in I and every connected unblocked configuration F at (I, j) whose link
    graph has exactly one cycle (../../cycle.py configurations, max_b1 = 1), the element
    ../../cycle3.cyclic_element(..., variant="mix") (NOTES.md §6: spanning trees x bigon, dots at the
    touching points of the time-ordered drawing);
  * copies (rule C of §6): see `copies` below.
"""
import os
import sys
import time
import json
import random
import importlib
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from cupbrane import make_algebra, Cube  # noqa: E402
from fast import braid_for, exp_for  # noqa: E402
from formula import Stack  # noqa: E402
import cycle as CY  # noqa: E402
import cycle3 as CY3  # noqa: E402

C8 = importlib.import_module("08_comb")


class Gen:
    def __init__(self, ct, red, word, copies=True, cyclic=True, copy_rule=None):
        self.ct = [ct[0], int(ct[1])]
        self.red = int(red)
        self.word = tuple(int(c) for c in word)
        P = [(self.red, self.word)]
        self.K = make_algebra(self.ct, P)
        self.cube = Cube(self.K, P, build=False)
        self.stack = Stack(self.ct, self.word)
        self.W = C8.WordData(self.ct, self.red, self.word)
        self.D = self.K.base()
        self.m = len(self.word)
        self.use_copies = copies
        self.use_cyclic = cyclic
        self.copy_rule = copy_rule or os.environ.get("COPY_RULE", "above")
        self.cache = {}
        self._rows = {}
        self._extra = {}
        self.stats = defaultdict(int)

    def mono(self, mono):
        if mono not in self.cache:
            self.cache[mono] = self.D.monomial(*exp_for(self.K, mono)) if mono else self.D.one()
        return self.cache[mono]

    def basis(self, I, J, sigma):
        _, _, braid = braid_for(self.cube, I, J, tuple(sigma))
        return self.K.monomial(braid)

    def row(self, I):
        """{J: 2 * d(I -> J)}"""
        I = frozenset(I)
        if I in self._rows:
            return self._rows[I]
        out = defaultdict(lambda: self.K.zero())
        for J, sigma, mono, sign in self.stack.terms_from(I):
            out[J] += self.D(2 * sign) * self.mono(mono) * self.basis(I, J, sigma)
            self.stats["tree"] += 1
        if self.use_cyclic:
            for j in sorted(I):
                for F, links in CY.configurations(self.stack, I, j, max_b1=1).items():
                    if len(links) == len(F):
                        continue
                    J = (I - {j} - {b for a, b in F}) | {a for a, b in F}
                    el = CY3.cyclic_element(self.cube, self.stack, I, j, F, links, self.cache, "mix")
                    out[J] += el
                    self.stats["cyclic"] += 1
                    if self.use_copies:
                        for J2, el2 in self.copies(I, j, F, links, J):
                            out[J2] += el2
                            self.stats["copies"] += 1
        res = {J: x for J, x in out.items() if not x.is_zero()}
        self._rows[I] = res
        return res

    def copies(self, I, j, F, links, J):
        """Rule C (conjectural, §6): for a cyclic configuration (j, F) with a pair p of the mover's colour
        and a_p = j + 1, two copies of the diagram of (j, F): from I' = I - j + a_p to J, and from I to
        J' = J - a_p + j, each with coefficient  -(1/2) (coefficient of the mover's dot) * r_{c(j)}
        (here: times 2, as everything)."""
        out = []
        cj = self.W.c(j)
        sigma = list(self.W.slots)
        for a, b in F:
            sigma[a - 1], sigma[b - 1] = b, a
        mover_coef = self.D.zero()
        for subset, parent in CY.spanning_trees(F, links):
            (extra,) = [i for i in range(len(links)) if i not in subset]
            x, y = links[extra][0], links[extra][1]
            if "m" not in (x, y):
                continue
            other = y if x == "m" else x
            co = self.W.c(other[0])
            mover_coef += self.D(self.stack.sign(I, j, F, parent)) * self.mono(self.stack.monomial(parent)) * self.D("t_%d_%d" % (cj, co))
        for a, b in F:
            if self.W.c(a) != cj:
                continue
            if self.copy_rule == "adjacent" and a != j + 1:
                continue
            if self.copy_rule == "above" and a < j:
                continue
            r = self.D("r_%d" % cj)
            # source copy: I' = I - j + a
            Ip = frozenset(I - {j} | {a})
            sp = list(sigma)
            sp[a - 1], sp[j - 1] = sigma[j - 1], sigma[a - 1]
            out.append((J, -mover_coef * r * self.basis(Ip, J, sp), Ip))
            # target copy: J' = J - a + j
            Jp = frozenset(J - {a} | {j})
            tau = {j: a, a: j}
            st = [tau.get(x, x) for x in sigma]
            out.append((Jp, -mover_coef * r * self.basis(I, Jp, st), I))
        # source copies belong to the row of I'; we store them in a side table
        res = []
        for J2, el, src in out:
            if src == I:
                res.append((J2, el))
            else:
                self._extra.setdefault(src, []).append((J2, el))
        return res

    def full_row(self, I):
        """row(I) plus the source copies generated from other vertices (needs all vertices I'' with
        I = I'' - j + a: those are I'' = I - a + j for j = a - 1)."""
        I = frozenset(I)
        r = dict(self.row(I))
        # find the vertices whose source copies land at I: I'' = I - a + (a-1), a in I, a-1 not in I
        for a in I:
            for j in range(1, a):
                if j in I or self.W.c(j) != self.W.c(a):
                    continue
                if self.copy_rule == "adjacent" and j != a - 1:
                    continue
                I2 = frozenset(I - {a} | {j})
                self.row(I2)
        for J2, el in self._extra.get(I, []):
            r[J2] = r.get(J2, self.K.zero()) + el
        return {J: x for J, x in r.items() if not x.is_zero()}

    def check_vertex(self, I):
        total = defaultdict(lambda: self.K.zero())
        n = 0
        for J, x in self.full_row(I).items():
            for K, y in self.full_row(J).items():
                total[K] += x * y
                n += 1
        bad = [K for K, v in total.items() if not v.is_zero()]
        return n, bad, total


def compare(path, copies=True, verbose=True):
    data = json.load(open(path))
    G = Gen(data["cartan_type"], data["red"], data["word"], copies=copies)
    stored = defaultdict(lambda: G.K.zero())
    for src, tgt, sg, mono, c in data["terms"]:
        I, J = frozenset(src), frozenset(tgt)
        e = G.D(2 * c)
        for nm, p in mono.items():
            e *= G.D(nm) ** p
        stored[I, J] += e * G.basis(I, J, sg)
    import itertools
    nbad = 0
    ncomp = 0
    bad = []
    for k in range(1, G.m + 1):
        for c in itertools.combinations(range(1, G.m + 1), k):
            I = frozenset(c)
            row = G.full_row(I)
            for J in set(row) | {J for (I2, J) in stored if I2 == I}:
                ncomp += 1
                diff = row.get(J, G.K.zero()) - stored.get((I, J), G.K.zero())
                if not diff.is_zero():
                    nbad += 1
                    bad.append((I, J, diff))
    if verbose:
        print("%s red %d %s: components %d, differing from the stored N_T: %d  (tree %d, cyclic %d, copies %d)" % (
            G.ct, G.red, "".join(map(str, G.word)), ncomp, nbad, G.stats["tree"], G.stats["cyclic"], G.stats["copies"]), flush=True)
        for I, J, diff in bad[:6]:
            print("    %s -> %s : 2*(gen - stored) = %s" % (sorted(I), sorted(J), diff))
    return ncomp, nbad, bad


def sample(ct, red, word, samples, seed=0, sizes=None, verbose=True):
    G = Gen(ct, red, word)
    rng = random.Random(seed)
    fails = 0
    t0 = time.time()
    m = len(word)
    for k in range(samples):
        size = rng.randint(2, m) if sizes is None else rng.choice(sizes)
        I = frozenset(rng.sample(range(1, m + 1), size))
        t1 = time.time()
        n, bad, _ = G.check_vertex(I)
        fails += bool(bad)
        if verbose:
            print("  sample %3d: I = %s: %d products, d^2 e_I = 0: %s  [%.0fs]" % (k, sorted(I), n, not bad, time.time() - t1), flush=True)
    print("RESULT %s%d red %d %s: %d samples, %d failures [%.0fs]" % (ct[0], ct[1], red, "".join(map(str, word)), samples, fails, time.time() - t0), flush=True)
    return fails


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "compare":
        for p in sys.argv[2:]:
            compare(p, copies="--nocopies" not in sys.argv)
    elif mode == "sample":
        ct = [sys.argv[2], int(sys.argv[3])]
        sample(ct, int(sys.argv[4]), [int(c) for c in sys.argv[5]], int(sys.argv[6]), int(sys.argv[7]) if len(sys.argv) > 7 else 0)
    elif mode == "full":
        # d^2 e_I = 0 for every vertex of the cube; lines "TYPE RANK RED WORD" from a file or one word
        import itertools
        specs = []
        if len(sys.argv) == 3:
            for line in open(sys.argv[2]):
                line = line.split("#")[0].split()
                if len(line) >= 4:
                    specs.append(([line[0], int(line[1])], int(line[2]), line[3]))
        else:
            specs = [([sys.argv[2], int(sys.argv[3])], int(sys.argv[4]), sys.argv[5])]
        for ct, red, w in specs:
            t0 = time.time()
            G = Gen(ct, red, [int(c) for c in w], copies="--nocopies" not in sys.argv)
            m = len(w)
            bad = []
            for k in range(1, m + 1):
                for c in itertools.combinations(range(1, m + 1), k):
                    n, b, _ = G.check_vertex(frozenset(c))
                    if b:
                        bad.append((sorted(c), [sorted(K) for K in b]))
            print("FULL %s%d red %d %s: vertices with d^2 e_I != 0: %d  (cyclic elements %d, copies %d) [%.0fs] %s" % (
                ct[0], ct[1], red, w, len(bad), G.stats["cyclic"], G.stats["copies"], time.time() - t0, bad[:3]), flush=True)
    elif mode == "targeted":
        # d^2 e_I = 0 at vertices near the minimal cyclic configurations:
        # I = {j} u {b_p} u S (S random among the other slots, a_p excluded), plus optionally one a_p
        ct = [sys.argv[2], int(sys.argv[3])]
        red, w = int(sys.argv[4]), [int(c) for c in sys.argv[5]]
        samples = int(sys.argv[6])
        seed = int(sys.argv[7]) if len(sys.argv) > 7 else 0
        rng = random.Random(seed)
        G = Gen(ct, red, w, copies="--nocopies" not in sys.argv)
        confs = G.W.minimal_cyclic()
        print("type", ct, "red", red, "word", "".join(map(str, w)), "minimal cyclic configurations", confs, flush=True)
        fails = 0
        t0 = time.time()
        for k in range(samples):
            j, F = confs[k % len(confs)]
            base = {j} | {b for a, b in F}
            As = [a for a, b in F]
            others = [x for x in range(1, len(w) + 1) if x not in base and x not in As]
            S = {x for x in others if rng.random() < 0.5}
            I = set(base) | S
            mode2 = rng.choice(["plain", "plain", "a", "drop"])
            if mode2 == "a":
                I.add(rng.choice(As))
            elif mode2 == "drop" and S:
                pass
            I = frozenset(I)
            t1 = time.time()
            n, bad, _ = G.check_vertex(I)
            fails += bool(bad)
            print("  sample %3d (config mover %d, %s): I = %s: %d products, d^2 e_I = 0: %s %s [%.0fs]" % (
                k, j, mode2, sorted(I), n, not bad, [sorted(K) for K in bad][:3], time.time() - t1), flush=True)
        print("RESULT targeted %s%d red %d %s: %d samples, %d failures; cyclic elements %d, copies %d [%.0fs]" % (
            ct[0], ct[1], red, "".join(map(str, w)), samples, fails, G.stats["cyclic"], G.stats["copies"], time.time() - t0), flush=True)
    elif mode == "vertices":
        ct = [sys.argv[2], int(sys.argv[3])]
        G = Gen(ct, int(sys.argv[4]), [int(c) for c in sys.argv[5]])
        for spec in sys.argv[6].split(";"):
            I = frozenset(int(x) for x in spec.split(","))
            n, bad, tot = G.check_vertex(I)
            print("I = %s: %d products, d^2 e_I = 0: %s %s" % (sorted(I), n, not bad, [sorted(K) for K in bad][:5]))
