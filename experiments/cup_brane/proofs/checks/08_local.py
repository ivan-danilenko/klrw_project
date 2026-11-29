"""
08 -- N_T on a local piece of a big stack, and comparison with the generator (proofs/08_cyclic_normal_form.md, §6).

    sage -python 08_local.py TYPE RANK RED WORD "I1;I2;..." [--save NAME]

The piece is the set P of vertices reachable from the given top vertices by homogeneous basis elements
of homological degree -1 (any r-degree, dots allowed): closed under every possible term, so
d^2 = 0 on P is a self-contained system.  On P: tree terms with <= 2 pairs fixed, complete dotted
ansatz at r >= 3 (as 08_dotted.py), deferred-kernel solver (08_solve.complete).  Then every
component of the solution is compared with the generator 08_gen.Gen.
"""
import os
import sys
import time
import json
import importlib
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
A8 = importlib.import_module("08_alg")
C8 = importlib.import_module("08_comb")
S8 = importlib.import_module("08_solve")
D8 = importlib.import_module("08_dotted")
G8 = importlib.import_module("08_gen")
from sage.all import QQ  # noqa: E402


def closure(W, tops):
    seen = set(tops)
    front = list(tops)
    while front:
        new = []
        for I in front:
            for c in W.candidates(-1, sources=[I], dots=True):
                if c[1] not in seen:
                    seen.add(c[1])
                    new.append(c[1])
        front = new
    return seen


def run_dotfree(ct, red, word, tops, procs=12, verbose=True, monotone=False):
    """dot-free completion of delta_0 + delta_1 on the piece (as 08_solve.py)."""
    t0 = time.time()
    C = A8.Ctx(ct, red, word)
    W = C.W
    P = closure(W, [frozenset(t) for t in tops])
    base = []
    for I in P:
        for J, sigma, mono, sign in W.tree_terms(I):
            if C8.rdeg(mono) <= 1:
                base.append((I, J, sigma, mono, sign))
    cands = W.candidates(-1, sources=list(P), rmin=2, monotone=monotone)
    if verbose:
        print("%s%d red %d %s: piece of %d vertices from %s; dot-free candidates r>=2: %s [%.0fs]" % (
            ct[0], ct[1], red, "".join(map(str, word)), len(P), [sorted(t) for t in tops],
            dict(sorted(Counter(C8.rdeg(c[3]) for c in cands).items())), time.time() - t0), flush=True)
    res = S8.complete(C, cands, base, verbose=verbose, procs=procs)
    print("  DOT-FREE on the piece: status %s, kernel %d [%.0fs]" % (res["status"], len(res["K"]), time.time() - t0), flush=True)
    if res["status"] == "solved":
        tree = {}
        for I in P:
            for J, sigma, mono, sign in W.tree_terms(I):
                tree[(I, J, sigma, mono)] = sign
        sol = {cands[i]: v for i, v in res["p"].items()}
        extra = [(k, v) for k, v in sol.items() if tree.get(k) != v]
        miss = [k for k in tree if C8.rdeg(k[3]) >= 2 and k not in sol]
        print("  extra terms %d, tree terms of r>=2 missing %d" % (len(extra), len(miss)))
        for k, v in sorted(extra, key=lambda kv: (C8.rdeg(kv[0][3]), sorted(kv[0][0])))[:40]:
            print("    " + S8.fmt_term(C, k, v))
    return res


def run(ct, red, word, tops, save=None, procs=12, verbose=True, monotone=False):
    t0 = time.time()
    C = A8.Ctx(ct, red, word)
    W = C.W
    P = closure(W, [frozenset(t) for t in tops])
    base = []
    for I in P:
        for J, sigma, mono, sign in W.tree_terms(I):
            if C8.rdeg(mono) <= 2:
                base.append((I, J, sigma, mono, sign))
    cands = []
    for (I, J, s, mono, a) in W.candidates(-1, sources=list(P), rmin=3, dots=True, monotone=monotone):
        for dm in D8.dot_monomials(C, I, a):
            cands.append((I, J, s, mono, dm))
    if verbose:
        print("%s%d red %d %s: piece of %d vertices from %s; base terms %d; candidates r>=3: %s [%.0fs]" % (
            ct[0], ct[1], red, "".join(map(str, word)), len(P), [sorted(t) for t in tops], len(base),
            dict(sorted(Counter(C8.rdeg(c[3]) for c in cands).items())), time.time() - t0), flush=True)
    els = [(c[0], c[1], D8.element(C, c)) for c in cands]
    rdegs = [C8.rdeg(c[3]) for c in cands]
    res = S8.complete(C, None, base, verbose=verbose, procs=procs, els=els, rdegs=rdegs, start=3)
    print("  status %s, kernel %d [%.0fs]" % (res["status"], len(res["K"]), time.time() - t0), flush=True)
    if res["status"] != "solved":
        return res, None
    sol = defaultdict(lambda: C.K.zero())
    for (I, J, s, mono, sign) in base:
        sol[I, J] += C.term(I, J, s, mono, sign)
    for i, v in res["p"].items():
        I, J, el = els[i]
        sol[I, J] += C.D(v) * el
    kern = []
    for kv in res["K"]:
        km = defaultdict(lambda: C.K.zero())
        for i, v in kv.items():
            I, J, el = els[i]
            km[I, J] += C.D(v) * el
        kern.append(km)
    G = G8.Gen(ct, red, word)
    diffs = []
    for I in sorted(P, key=lambda x: (-len(x), sorted(x))):
        row = G.full_row(I)
        for J in set(row) | {J for (I2, J) in sol if I2 == I}:
            if J not in P:
                continue
            d = row.get(J, C.K.zero()) - 2 * sol.get((I, J), C.K.zero())
            if not d.is_zero():
                diffs.append((I, J, d))
    print("  generator vs N_T on the piece: %d differing components (kernel of N_T: %d)" % (len(diffs), len(kern)), flush=True)
    for I, J, d in diffs[:30]:
        print("   %s -> %s :" % (sorted(I), sorted(J)))
        for braid, coeff in d:
            sg = W.sigma_from_word(I, J, [int(a) for a in braid.word()])
            print("        (gen - N_T)*2: %s  %s   %s" % (coeff, W.cycle_str(sg), W.describe(I, J, sg)))
    if kern:
        for km in kern[:4]:
            print("   kernel vector:", [(sorted(I), sorted(J)) for (I, J), x in km.items() if not x.is_zero()][:8])
    if save:
        terms = []
        for (I, J), x in sol.items():
            for braid, coeff in x:
                sg = W.sigma_from_word(I, J, [int(a) for a in braid.word()])
                for e, c in coeff.dict().items():
                    mono = {C.names[p]: int(v) for p, v in enumerate(e) if v}
                    terms.append([sorted(I), sorted(J), list(sg), mono, int(c) if QQ(c).denominator() == 1 else str(c)])
        path = os.path.join(A8.DATA, save + ".json")
        json.dump(dict(cartan_type=list(ct), red=red, word=list(word), piece_tops=[sorted(t) for t in tops],
                       vertices=[sorted(v) for v in P], kernel_dim=len(kern), n_terms=len(terms), terms=terms,
                       basis="klrw basis braid (fast.braid_for), dots at the left end, klrw names x_c_k; terms [src, tgt, sigma, {name: power}, coeff]",
                       what="N_T on a local piece: tree terms with <= 2 pairs + complete dotted ansatz at r >= 3"),
                  open(path, "w"), indent=0)
        print("  saved", path)
    return res, diffs


if __name__ == "__main__":
    ct = [sys.argv[1], int(sys.argv[2])]
    red = int(sys.argv[3])
    word = [int(c) for c in sys.argv[4]]
    tops = [frozenset(int(x) for x in t.split(",")) for t in sys.argv[5].split(";")]
    save = sys.argv[sys.argv.index("--save") + 1] if "--save" in sys.argv else None
    if "--dotfree" in sys.argv:
        run_dotfree(ct, red, word, tops)
    else:
        run(ct, red, word, tops, save=save, monotone="--monotone" in sys.argv)
