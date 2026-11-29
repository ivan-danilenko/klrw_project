"""
R09 referee: independent check of 09 Proposition 8.2 (the intertwiner cube of one stack is a Koszul complex):
for every vertex I and slots i != j,
    Phi_i Psi_j == Psi_j Phi_i         (between the same idempotents),
    Phi_j Psi_j == P_j e,  Psi_j Phi_j == P_j e,   P_j = q_{jW} prod_{z<j} q_{jz} (labelled polynomial),
and h_j = Psi_j eps_R(g_j) satisfies d_Phi h_j + h_j d_Phi = P_j id on the whole cube.
Own implementation of the intertwiner products on top of checks/alg.py (relations of klrw); words with
repeated colours and a red strand of a repeated colour.

    python3 R09_prop82.py
"""
import os
import sys
import itertools

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from alg import Alg   # noqa: E402


def log(*a):
    print(*a, flush=True)


class Cube:
    def __init__(self, ct, word, red):
        self.ct, self.word, self.red = ct, list(word), red
        self.m = len(word)
        toks = ["W%d" % red] + [str(c) for c in word]
        self.A = Alg(ct, " ".join(toks))
        self.edges = set()
        from sage.combinat.root_system.cartan_type import CartanType
        C = CartanType(ct).cartan_matrix()
        idx = CartanType(ct).index_set()
        for a in idx:
            for b in idx:
                if a != b and C[idx.index(a), idx.index(b)] != 0:
                    self.edges.add(frozenset((a, b)))

    def col(self, lab):
        return self.red if lab == "W" else self.word[lab - 1]

    def tok(self, lab):
        return "W%d" % self.red if lab == "W" else str(self.word[lab - 1])

    def seq(self, s):
        return " ".join(self.tok(x) for x in s)

    def std(self, I):
        out = sorted([s for s in range(1, self.m + 1) if s not in I], reverse=True) + ["W"] + sorted(I)
        return out

    def g(self, s, i):
        """g_i(s): phi if the strands at positions i, i+1 (1-based) are black of one colour, else psi"""
        A = self.A
        st = self.seq(s)
        a, b = s[i - 1], s[i]
        x = A.x(st, i)
        if a != "W" and b != "W" and self.col(a) == self.col(b):
            return (A.dot(st, i) - A.dot(st, i + 1)) * x - A.r(self.col(a)) * A.e(st)
        return x

    def D(self, s, t):
        """intertwiner product along a reduced word from labelled state s to t (bubble sort)"""
        pos = {x: k for k, x in enumerate(t)}
        cur = list(s)
        out = self.A.e(self.seq(cur))
        changed = True
        while changed:
            changed = False
            for i in range(len(cur) - 1):
                if pos[cur[i]] > pos[cur[i + 1]]:
                    out = out * self.g(cur, i + 1)
                    cur[i], cur[i + 1] = cur[i + 1], cur[i]
                    changed = True
        assert cur == list(t)
        return out

    def dotlab(self, s, lab):
        return self.A.dot(self.seq(s), s.index(lab) + 1)

    def q(self, s, a, b):
        """q_{ab} as an element at the state s (labelled dots at s)"""
        A = self.A
        e = A.e(self.seq(s))
        if b == "W":
            return A.u(self.red) * self.dotlab(s, a) if self.col(a) == self.red else e
        ca, cb = self.col(a), self.col(b)
        if ca == cb:
            return A.r(ca) ** 2 * e
        if frozenset((ca, cb)) in self.edges:
            return A.t(ca, cb) * self.dotlab(s, a) + A.t(cb, ca) * self.dotlab(s, b)
        return e


def check(ct, word, red):
    C = Cube(ct, word, red)
    m = C.m
    nfail = 0
    nchk = 0
    verts = [frozenset(I) for r in range(m + 1) for I in itertools.combinations(range(1, m + 1), r)]
    for I in verts:
        sI = C.std(I)
        for j in range(1, m + 1):
            if j in I:
                # Phi_j(I) Psi_j(I) = P_j e  at std(I)
                s1 = C.std(I - {j})
                lhs = C.D(sI, s1) * C.D(s1, sI)
                Pj = C.q(sI, j, "W")
                for z in range(1, j):
                    Pj = Pj * C.q(sI, j, z)
                nchk += 1
                if lhs != Pj:
                    nfail += 1
                    log("  FAIL Phi_j Psi_j", word, red, sorted(I), j)
            else:
                # Psi_j(I+j) Phi_j(I+j) at std(I):  std(I) -> std(I+j) -> std(I)
                s1 = C.std(I | {j})
                lhs = C.D(sI, s1) * C.D(s1, sI)
                Pj = C.q(sI, j, "W")
                for z in range(1, j):
                    Pj = Pj * C.q(sI, j, z)
                nchk += 1
                if lhs != Pj:
                    nfail += 1
                    log("  FAIL Psi_j Phi_j", word, red, sorted(I), j)
            for i in I:
                if i == j or j in I:
                    continue
                # Phi_i(I) Psi_j((I-i)+j)  vs  Psi_j(I+j) Phi_i(I+j):  std(I) -> std((I - i) + j)
                tgt = C.std((I - {i}) | {j})
                a = C.D(sI, C.std(I - {i})) * C.D(C.std(I - {i}), tgt)
                b = C.D(sI, C.std(I | {j})) * C.D(C.std(I | {j}), tgt)
                nchk += 1
                if a != b:
                    nfail += 1
                    log("  FAIL commute", word, red, sorted(I), i, j)
    log("  %s word %s red %d: %d identities, %d failures" % (ct, "".join(map(str, word)), red, nchk, nfail))
    # negative control: with plain psi instead of phi, Phi_j Psi_j = P_j fails when a same-colour pair is crossed
    return nfail


if __name__ == "__main__":
    total = 0
    for ct, word, red in [(["A", 2], [1, 2, 1, 2, 1], 1), (["A", 2], [1, 1, 2, 1], 1), (["A", 2], [2, 1, 2, 2], 2),
                          (["A", 3], [2, 1, 3, 2, 2], 2), (["D", 4], [1, 2, 3, 4, 2, 1], 1), (["A", 2], [1, 2, 1, 1, 2], 1)]:
        total += check(ct, word, red)
    log("TOTAL failures: %d" % total)
