"""
14 -- discovery solver (one stack, 06_lib): linear systems for unknown maps between cube vertices in the
complete homogeneous ansatz (klrw basis braids x monomials).  Used only for discovery; the final
generator is solver-free.

    from 14_solve import Unknown, System
"""
import os
import sys
import importlib
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L6 = importlib.import_module("06_lib")
O14 = importlib.import_module("14_onestack")


def coords(el):
    out = {}
    for braid, coeff in el:
        for exp, c in coeff.iterator_exp_coeff():
            out[(braid.left_state(), braid.right_state(), braid.word(), exp)] = c
    return out


class Unknown:
    """an unknown map: components (I, K) -> list of basis elements (each a KLRW element)"""

    def __init__(self, name, S, comps, offset, restrict=None):
        self.name = name
        self.S = S
        self.basis = {}
        for (I, K) in comps:
            deg = S.deg(I) - S.deg(K) + offset
            b = S.basis(I, K, deg)
            if restrict is not None:
                b = [x for x in b if restrict(I, K, x)]
            if b:
                self.basis[(I, K)] = b
        self.index = []
        for IK, b in self.basis.items():
            for i in range(len(b)):
                self.index.append((IK, i))
        self.n = len(self.index)

    def row(self, I):
        """symbolic row: list of (K, element, variable index)"""
        out = []
        base = 0
        return out


class System:
    """sum of (known elements) + sum over variables (coefficient * element) = 0, component by component"""

    def __init__(self, unknowns):
        self.unknowns = unknowns
        self.offsets = {}
        off = 0
        for u in unknowns:
            self.offsets[u.name] = off
            off += u.n
        self.nvars = off
        self.eqs = defaultdict(lambda: defaultdict(lambda: 0))   # key -> var -> coeff  (var = -1: constant)
        self.keys = {}

    def _key(self, comp, k):
        kk = (comp, k)
        if kk not in self.keys:
            self.keys[kk] = len(self.keys)
        return self.keys[kk]

    def add_known(self, comp, el, sign=1):
        for k, c in coords(el).items():
            self.eqs[self._key(comp, k)][-1] += sign * c

    def add_var(self, comp, var, el, sign=1):
        for k, c in coords(el).items():
            self.eqs[self._key(comp, k)][var] += sign * c

    def var(self, u, IK, i):
        return self.offsets[u.name] + self._pos(u, IK, i)

    def _pos(self, u, IK, i):
        if not hasattr(u, "_posmap"):
            u._posmap = {x: j for j, x in enumerate(u.index)}
        return u._posmap[(IK, i)]

    def solve(self):
        from sage.matrix.constructor import matrix
        from sage.modules.free_module_element import vector
        from sage.rings.rational_field import QQ
        rows = sorted(self.eqs)
        A = matrix(QQ, len(rows), self.nvars, sparse=True)
        b = vector(QQ, len(rows), sparse=True)
        for i, key in enumerate(rows):
            for v, c in self.eqs[key].items():
                if c == 0:
                    continue
                if v == -1:
                    b[i] = -c
                else:
                    A[i, v] = c
        try:
            x = A.solve_right(b)
        except ValueError:
            return None, A, b
        return x, A, b

    def assemble(self, u, x):
        """the map of unknown u from a solution vector: dict (I, K) -> element"""
        out = {}
        o = self.offsets[u.name]
        for j, (IK, i) in enumerate(u.index):
            c = x[o + j]
            if c:
                out[IK] = out[IK] + c * u.basis[IK][i] if IK in out else c * u.basis[IK][i]
        return out


def sparsify(sysm, A, b, x):
    """greedy: drop variables while the system stays solvable"""
    from sage.modules.free_module_element import vector
    active = [i for i in range(len(x)) if x[i] != 0]
    changed = True
    while changed:
        changed = False
        for i in list(active):
            trial = [j for j in active if j != i]
            Asub = A.matrix_from_columns(trial)
            try:
                y = Asub.solve_right(b)
            except ValueError:
                continue
            active = trial
            x = vector(x.base_ring(), len(x), sparse=True)
            for j, val in zip(trial, y):
                x[j] = val
            changed = True
            break
    return x
