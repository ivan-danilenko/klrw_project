"""
23 -- arrows of the basic algebra predicted by the sheaf model: dim Ext^1(L_T, L_T') = dim Ext^1(IC(K_T), IC(K_T'))
for T != T', computed as for pointwise pure IC sheaves (Kazhdan-Lusztig mu-function):
    Ext^1 != 0  iff  K' in K (or K in K') with codim c odd, and the local IH of the bigger one along the smaller one
                     has a non-zero coefficient at s^{(c-1)/2}; the dimension is that coefficient.
Here: c = 1 (inclusion of a divisor; coefficient 1), or the vertex strata of the model's singularities:
  type A (Gr(2,n)): K' = Z_j (block j of size 2 turned into loops), c = 3, local IH 1 + s;
  type D (Q^{2n-2}): K' = S_B (block B zeroed), c = 2|B| - 1, local IH 1 + s^{|B|-1} (only if S_B is a type).
Compared with the number of arrows (dim B_1) computed in 21 section 2.2 (180, 1126, 948).

    python3 23_arrows.py
Pure Python.
[After R23 (R8):] in type A the inclusion K' in K is tested on fixed-point sets.  This is exact for the rank-2 strata
(R23 section 6): K(L', pi') in K(L, pi) iff N' in N and pi' is coarser than pi restricted to N', iff K'^T in K^T.  In type
D the fixed-point proxy is false (the join J(Q_12, Q_34) is a divisor of Q^6 with the same fixed points); there the script
uses the stated rule (all divisors), the 946 -> 948 bug fix of 23 section 5.
"""
import os
import itertools
import importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fn))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


R2 = load("rank2", "23_rank2.py")
M2 = load("match2", "23_match2.py")
MD = load("modelD", "23_modelD.py")


def typeA(n):
    mod = R2.model(n)
    F = [frozenset(M2.fixed_of(t)) for t in mod]
    key = {}
    for i, t in enumerate(mod):
        key[(tuple(t["loops"]), tuple(sorted(tuple(b) for b in t["blocks"])))] = i
    inc = sum(1 for i, j in itertools.permutations(range(len(mod)), 2)
              if F[j] < F[i] and mod[j]["dimK"] == mod[i]["dimK"] - 1)
    mu = 0
    for i, t in enumerate(mod):
        if len(t["blocks"]) < 3:
            continue
        for b in t["blocks"]:
            if len(b) == 2:
                loops = tuple(sorted(set(t["loops"]) | set(b)))
                rest = tuple(sorted(tuple(c) for c in t["blocks"] if c != b))
                assert (loops, rest) in key
                mu += 1
    return len(mod), inc, mu


def typeD(n):
    mod = MD.model(n)
    F = [frozenset(t["fixed"]) for t in mod]
    keyd = {}
    for i, t in enumerate(mod):
        keyd[(tuple(t["F"]), tuple(t["H"]), tuple(sorted(t["blocks"])))] = i
    inc = sum(1 for i, j in itertools.permutations(range(len(mod)), 2)
              if F[j] <= F[i] and mod[j]["dimK"] == mod[i]["dimK"] - 1 and contained(mod[j], mod[i]))
    mu_type = mu_all = 0
    for i, t in enumerate(mod):
        for b in t["blocks"]:
            Fn = tuple(sorted(set(t["F"]) | set(b)))
            rest = tuple(sorted(c for c in t["blocks"] if c != b))
            if not rest and not t["H"]:
                continue                      # S_B empty
            mu_all += 1
            if (Fn, tuple(t["H"]), rest) in keyd:
                mu_type += 1
    return len(mod), inc, mu_type, mu_all


def contained(small, big):
    """K(small) in K(big) for the type-D family: support inclusion and every quadric condition of big holds on small:
    each block of big, restricted to the full pairs of small, is a union of blocks of small (or the block's pairs are
    all degenerate in small, where q_B reduces to products y_j y_-j that vanish)"""
    if not set(small["fixed"]) <= set(big["fixed"]):
        return False
    Psmall = {j for b in small["blocks"] for j in b}
    blk = {}
    for k, b in enumerate(small["blocks"]):
        for j in b:
            blk[j] = k
    for B in big["blocks"]:
        inside = [j for j in B if j in Psmall]
        # q_B restricted to small = sum over full pairs of small in B; must vanish identically on K(small):
        # true iff these pairs form a union of whole blocks of small
        ks = {blk[j] for j in inside}
        for k in ks:
            if not set(small["blocks"][k]) <= set(inside):
                return False
    return True


def main():
    for n, comp in [(4, 180), (5, 1126)]:
        N, inc, mu = typeA(n)
        print("sl_%d omega_2: %d types; codim-1 inclusions %d, mu-pairs %d -> predicted arrows 2(%d+%d) = %d; computed %d"
              % (n, N, inc, mu, inc, mu, 2 * (inc + mu), comp))
    N, inc, mut, mua = typeD(4)
    print("D_4 omega_1: %d types; codim-1 inclusions %d, mu-pairs with S_B a type %d (all S_B: %d) -> predicted arrows "
          "%d (or %d); computed 948" % (N, inc, mut, mua, 2 * (inc + mut), 2 * (inc + mua)))


if __name__ == "__main__":
    main()
