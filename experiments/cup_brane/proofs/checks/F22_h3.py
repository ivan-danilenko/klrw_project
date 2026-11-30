"""
F22 (fixer of R22) -- H3 for a 22 brane file: every envelope block is exact in homological degrees >= 1 at EVERY
state, by induction on the stack words (22_pipeline.md, Round 3, Prop. R3.3).  Three computations:

  (A) separation [exact, over Q[r,t,u], term by term, no klrw product]: every envelope block of the FILE equals
      (-1)^{|U_R|} iota_L(d_{w_L}) + iota_R(d_{w_R}), where d_w is the tree differential of the one-stack cube C(w)
      (06_lib.Setup: ONE red strand), iota_L keeps braid words and dots, iota_R shifts the letters by |w_L| + 1 and
      the dot indices x_c_i by the number of colour-c strands of w_L (Prop. 6 of PROOFS.md); the states of the file
      are the concatenated one-stack states;
  (B) cone [exact, over Q[r,t,u], term by term]: for every prefix w_j = w_{j-1}.c (last slot m = j, outermost) of
      every stack word: no component of C(w_j) goes from a vertex without m to one with m; on the vertices without m
      d = iota_{c|.}(d') (strand m added at the far left: letters + 1, colour-c dot indices + 1); on the vertices with
      m, the components between them are -iota_{.|c}(d') (strand m added at the far right) (PROOFS.md Thm. 12(b));
  (C) recursion [Singular, exact over Q, parameters 1 ("one") or random non-zero integers ("rand")]: by Lemma R3.2
      (Mackey) and the long exact sequence of 0 -> C_L -> C(w_j) -> C_R -> 0, if C(w_{j-1}) is exact in degrees >= 1
      at every state then so is C(w_j) iff the connecting map
          H_1(C_R)(s) = e(s)P_{m} / im(d: P_{i,m} -> P_{m})  -->  H_0(C_L)(s) = e(s)P_{} / im(d: P_{i} -> P_{}),
          [v] -> [v . X],  X = d({m} -> {}),
      is injective at every state s; both sides vanish unless s arises by inserting a strand of colour c into a
      state of Supp H_0(C(w_{j-1})).  These candidate states are grouped into isomorphism classes (swaps with
      psi^2 = 1: distinct non-adjacent black colours, black and red of different colours) and one state per class is
      tested; H_0(C(w_j)) = coker of the map, its dimension is computed at the same states, giving Supp H_0(C(w_j)).
      Base: w_0 = empty word, C = A e(W) = the ground field, Supp = {(W)}.
      Control in every test (non-vacuity / negative control): X replaced by 0 must be non-injective wherever
      H_1(C_R)(s) != 0 (reported per prefix).

    sage -python F22_h3.py FILE.json.gz [--spec one|rand] [--seed N] [--only-words] [--skip-separation]
Log to stdout; JSON to F22_data/h3_<tag>_<spec>.json (supports included, for F22_modcx.py).
--spec formal keeps the parameters as polynomial variables (Q[r,t,u]): there the one-stack cubes with a repeated
colour are NOT exact (20 section 1.4), so the recursion must report non-injective maps -- a negative control on
real data (over Q[r,t,u] H_0 is infinite-dimensional; "Supp" then means H_0 != 0).
"""
import os
import sys
import json
import gzip
import time
import random
import importlib
from collections import defaultdict, Counter
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
for _p in (ROOT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
L20 = importlib.import_module("20_lib")
L6 = L20.L6
from cupbrane import NodeInFramedQuiver  # noqa: E402
from degree_model import edges as dynkin_edges  # noqa: E402


def log(*a):
    print(*a, flush=True)


def peak_gb():
    import resource
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1024.0 ** 3 if sys.platform == "darwin" else r / 1024.0 ** 2


# ------------------------------------------------------------------------------------------ term dictionaries
def tdict(x, names):
    """klrw element -> {(braid word, ((variable, exponent), ...)): Fraction}"""
    out = {}
    for b, cf in x:
        w = tuple(int(a) for a in b.word())
        for e, q in cf.iterator_exp_coeff():
            mono = tuple(sorted((names[i], int(a)) for i, a in enumerate(e) if a))
            key = (w, mono)
            out[key] = out.get(key, 0) + Fraction(str(q))
    return {k: v for k, v in out.items() if v}


def embed(td, shift, dshift, sign=1):
    """the image of a term dictionary under adding strands: letters + shift, dot indices x_c_i -> x_c_{i + dshift[c]}"""
    out = {}
    for (w, mono), q in td.items():
        w2 = tuple(a + shift for a in w)
        m2 = []
        for v, a in mono:
            if v.startswith("x_"):
                _, c, i = v.split("_")
                v = "x_%s_%d" % (c, int(i) + dshift.get(int(c), 0))
            m2.append((v, a))
        key = (w2, tuple(sorted(m2)))
        out[key] = out.get(key, 0) + sign * q
    return {k: v for k, v in out.items() if v}


def neg(td):
    return {k: -v for k, v in td.items()}


# ------------------------------------------------------------------------------------------ one-stack cubes
class Words:
    """06_lib one-stack cubes, memoised by (red, colour word); term dictionaries of d at every vertex"""

    def __init__(self, ct):
        self.ct = list(ct)
        self.S = {}
        self.T = {}

    def setup(self, red, word):
        key = (red, tuple(word))
        if key not in self.S:
            self.S[key] = L6.Setup(self.ct, red, tuple(word))
        return self.S[key]

    def dterms(self, red, word):
        """{I: {I2: term dict}} at every vertex of C(word) (the empty word: one vertex, d = 0)"""
        key = (red, tuple(word))
        if not word:
            return {frozenset(): {}}
        if key not in self.T:
            S = self.setup(red, word)
            names = list(S.D.variable_names())
            out = {}
            for I in L6.subsets(len(word)):
                out[I] = {I2: tdict(x, names) for I2, x in S.d(I).items() if not x.is_zero()}
            self.T[key] = out
        return self.T[key]

    def drop(self, red, word):
        self.S.pop((red, tuple(word)), None)


def cone_check(W, red, word):
    """(B) for word = w'.c: returns (ok, message, number of F-components)"""
    m = len(word)
    c = word[-1]
    d = W.dterms(red, word)
    dp = W.dterms(red, word[:-1])
    bad = []
    nF = 0
    for I, row in d.items():
        if m not in I:
            # states: labels(word, I) = (m,) + labels(word', I) by definition (06_lib.Setup.labels)
            for I2 in row:
                if m in I2:
                    bad.append(("C_L not a subcomplex", sorted(I), sorted(I2)))
            exp = {I2: embed(td, 1, {c: 1}) for I2, td in dp[I].items()}
            if {I2: td for I2, td in row.items()} != {I2: td for I2, td in exp.items() if td}:
                bad.append(("C_L != 1 (x) C'", sorted(I)))
        else:
            I0 = I - {m}
            inner = {I2 - {m}: td for I2, td in row.items() if m in I2}
            exp = {I2: neg(embed(td, 0, {})) for I2, td in dp[I0].items()}
            if inner != {k: v for k, v in exp.items() if v}:
                bad.append(("C_R != -(C' (x) 1)", sorted(I)))
            nF += sum(1 for I2 in row if m not in I2)
    if frozenset([m]) in d and set(d[frozenset([m])]) != {frozenset()}:
        bad.append(("components out of {m} other than X", sorted(d[frozenset([m])])))
    return (not bad), bad[:5], nF


def labels(m, I):
    """06_lib.Setup.labels: slots not in I from the outermost (m) down, the red strand, the slots in I upwards"""
    return tuple([s for s in range(m, 0, -1) if s not in I] + ["W"] + [s for s in range(1, m + 1) if s in I])


def state_names(red, word, I):
    return ["W%d" % red if x == "W" else "V%d" % word[x - 1] for x in labels(len(word), I)]


# ------------------------------------------------------------------------------------------ states and classes
def swappable(a, b, E, red):
    """tokens: int = black colour, 'W' = the red strand (colour red)"""
    if a == "W" and b == "W":
        return False
    if a == "W" or b == "W":
        bl = b if a == "W" else a
        return bl != red
    if a == b:
        return False
    return frozenset((a, b)) not in E


def class_of(s, E, red):
    seen = {s}
    todo = [s]
    while todo:
        t = todo.pop()
        for p in range(len(t) - 1):
            if swappable(t[p], t[p + 1], E, red):
                u = t[:p] + (t[p + 1], t[p]) + t[p + 2:]
                if u not in seen:
                    seen.add(u)
                    todo.append(u)
    return frozenset(seen)


# ------------------------------------------------------------------------------------------ the recursion step (C)
def spec_values(D, spec, seed):
    params = [str(g) for g in D.gens() if not str(g).startswith("x_")]
    dots = [str(g) for g in D.gens() if str(g).startswith("x_")]
    if spec == "one":
        return {p: 1 for p in params}, dots
    if spec == "formal":                                  # Q[r,t,u]: the negative control on real data (20 section 1.4)
        return {}, params + dots
    vals = {}
    for p in params:
        rng = random.Random("%s:%s" % (seed, p))          # by NAME: the same value for the same parameter everywhere
        vals[p] = rng.choice([x for x in range(-9, 10) if x])
    return vals, dots


def kstate(S, tok):
    return S.States._element_constructor_(tuple(NodeInFramedQuiver(S.red, framing=True) if x == "W" else NodeInFramedQuiver(x)
                                                for x in tok))


def step_script(S, reps, spec, seed):
    """Singular script testing injectivity at the states reps (token tuples) for C(word), word = S.word"""
    K, D = S.KLRW, S.D
    m = S.m
    vals, keep = spec_values(D, spec, seed)
    P0, PM = frozenset(), frozenset([m])
    V1 = [frozenset([i]) for i in range(1, m)]
    R2 = [frozenset([i, m]) for i in range(1, m)]
    lines = ["ring R = 0, (%s), dp;" % ",".join(keep), "option(redSB);", "option(noredefine);"]

    def basis(s, U):
        return list(L20.braids(K, s, S.state(S.labels(U))))

    def mat(name, rows_idx, nrows, cols):
        nc = max(len(cols), 1)
        lines.append("matrix %s[%d][%d];" % (name, nrows, nc))
        for ci, col in enumerate(cols):
            for r, p in col.items():
                t = L20.poly_to_singular(p, D, vals, keep)
                if t != "0":
                    lines.append("%s[%d,%d] = %s;" % (name, r + 1, ci + 1, t))

    def images(s, U, U2, idx2):
        x = S.d(U).get(U2)
        cols = []
        for b in basis(s, U):
            col = defaultdict(lambda: 0)
            if x is not None:
                for b2, cf in K.monomial(b) * x:
                    col[idx2[b2]] += cf
            cols.append(col)
        return cols

    sizes = []
    for n, tok in enumerate(reps):
        s = kstate(S, tok)
        B0 = basis(s, P0)
        BM = basis(s, PM)
        i0 = {b: i for i, b in enumerate(B0)}
        iM = {b: i for i, b in enumerate(BM)}
        AL = [col for U in V1 for col in images(s, U, P0, i0)]
        AR = [col for U in R2 for col in images(s, U, PM, iM)]
        X = images(s, PM, P0, i0)
        r0, rm = len(B0), len(BM)
        sizes.append((r0, rm, len(AL), len(AR)))
        mat("AL%d" % n, i0, r0, AL)
        mat("AR%d" % n, iM, rm, AR)
        mat("X%d" % n, i0, r0, X)
        lines += [
            "module ML%d = AL%d; module MR%d = AR%d; module MX%d = X%d;" % (n, n, n, n, n, n),
            "module SR%d = std(MR%d); module SL%d = std(ML%d);" % (n, n, n, n),
            "module KK%d = modulo(MX%d, ML%d);" % (n, n, n),
            "int inj%d = (size(reduce(KK%d, SR%d)) == 0);" % (n, n, n),
            "int chn%d = (size(reduce(module(X%d * AR%d), SL%d)) == 0);" % (n, n, n, n),
            # negative control: X replaced by 0 -> injective only if H_1(C_R)(s) = 0
            "int inz%d = (size(reduce(freemodule(%d), SR%d)) == 0);" % (n, rm, n),
            "module HH%d = std(ML%d + MX%d); int vd%d = vdim(HH%d);" % (n, n, n, n, n),
            "if (size(HH%d) == 0 or rank(HH%d) < %d) { vd%d = -1; }" % (n, n, r0, n),
            'print("T %d " + string(inj%d) + " " + string(chn%d) + " " + string(inz%d) + " " + string(vd%d));' % (n, n, n, n, n),
            "kill ML%d, MR%d, MX%d, SR%d, SL%d, KK%d, HH%d, inj%d, chn%d, inz%d, vd%d, AL%d, AR%d, X%d;" % ((n,) * 14),
        ]
    lines.append('print("END");')
    lines.append("quit;")
    return "\n".join(lines), sizes


def run_singular(script, timeout=7200):
    import subprocess
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".sing", delete=False) as f:
        f.write(script)
        path = f.name
    try:
        out = subprocess.run([L20.SINGULAR, "-q", "--no-rc", path], capture_output=True, text=True, timeout=timeout)
    finally:
        os.unlink(path)
    res = {}
    end = False
    for line in out.stdout.splitlines():
        w = line.split()
        if w and w[0] == "T":
            res[int(w[1])] = dict(inj=w[2] == "1", chain=w[3] == "1", inj_with_X0=w[4] == "1", h0=int(w[5]))
        if w and w[0] == "END":
            end = True
    err = out.stderr.strip()
    return res, end, err


def recursion(W, red, word, E, spec, seed, memo, batch=40):
    """(C) along the prefixes of word; memo[(red, prefix)] = record with 'supp' (list of token tuples) and dims"""
    word = tuple(word)
    recs = []
    for j in range(len(word) + 1):
        pre = word[:j]
        key = (red, pre)
        if key in memo:
            recs.append(memo[key])
            continue
        t0 = time.time()
        if j == 0:
            rec = dict(word=list(pre), red=red, supp=[("W",)], h0={"('W',)": 1}, ok=True, tested=0, candidates=1)
            memo[key] = rec
            recs.append(rec)
            continue
        prev = memo[(red, word[:j - 1])]
        c = pre[-1]
        okc, badc, nF = cone_check(W, red, pre)
        cand = set()
        for s in prev["supp"]:
            s = tuple(s)
            for p in range(len(s) + 1):
                cand.add(s[:p] + (c,) + s[p:])
        classes = []
        covered = set()
        for s in sorted(cand, key=str):
            if s in covered:
                continue
            cl = class_of(s, E, red)
            covered |= cl
            classes.append(cl)
        reps = [min(cl, key=str) for cl in classes]
        S = W.setup(red, pre)
        res = {}
        allsizes = []
        err = ""
        for b0 in range(0, len(reps), batch):
            chunk = reps[b0:b0 + batch]
            scr, sizes = step_script(S, chunk, spec, seed)
            allsizes += sizes
            r, end, e = run_singular(scr)
            if not end or len(r) != len(chunk) or e:
                err = (err + " " + (e or "incomplete Singular answer"))[:300]
            for n, v in r.items():
                res[b0 + n] = v
        inj = all(res.get(n, {}).get("inj") for n in range(len(reps)))
        noninj = [str(reps[n]) for n in range(len(reps)) if n in res and not res[n]["inj"]]
        chain = all(res.get(n, {}).get("chain") for n in range(len(reps)))
        nontriv = [n for n in range(len(reps)) if n in res and not res[n]["inj_with_X0"]]
        ctrl = all(not res[n]["inj_with_X0"] for n in nontriv)       # tautological; the count is what matters
        supp, h0 = [], {}
        for n, cl in enumerate(classes):
            v = res.get(n, {}).get("h0")
            if v is None or (v < 0 and spec != "formal"):
                err = (err + " H_0 infinite or missing at %s" % (reps[n],))[:400]
            if v:
                supp += sorted(cl, key=str)
                h0[str(reps[n])] = v
        ok = okc and inj and chain and not err and len(res) == len(reps)
        rec = dict(word=list(pre), red=red, letter=c, cone_ok=okc, cone_bad=badc, F_components=nF,
                   candidates=len(cand), classes_tested=len(reps), injective_all=inj, non_injective=noninj, chain_all=chain,
                   tests_nontrivial=len(nontriv), supp=supp, supp_classes=len(h0), h0=h0, error=err, ok=ok,
                   max_sizes=[max(x[i] for x in allsizes) for i in range(4)] if allsizes else None,
                   seconds=round(time.time() - t0, 1))
        memo[key] = rec
        recs.append(rec)
        log("   %s red %d prefix %-12s | cone %s (F: %d) | candidates %d in %d classes | injective %s, chain %s, "
            "non-trivial tests %d (X=0 fails there) | Supp H_0: %d states in %d classes, dims %s | %s [%.0fs, %.2f GB]" % (
                "".join(map(str, word)), red, "".join(map(str, pre)), okc, nF, len(cand), len(reps),
                inj if inj else "False at %d classes %s" % (len(noninj), noninj[:4]), chain,
                len(nontriv), len(supp), len(h0), sorted(Counter(h0.values()).items()), "OK" if ok else "FAIL " + str(badc) + err,
                time.time() - t0, peak_gb()))
        if j >= 2:
            W.drop(red, word[:j - 2])      # keep memory bounded: only the last two prefixes are needed
    return recs


# ------------------------------------------------------------------------------------------ (A) separation
def separation(raw, W):
    col = {q: c for q, c in raw["elements"]}
    proj = raw["projectives"]
    byid = {p["id"]: p for p in proj}
    out_entries = defaultdict(dict)
    for s, t, terms in raw["differential"]:
        if byid[s]["k"] != byid[t]["k"]:
            continue
        td = {}
        for w, mono, cf in terms:
            key = (tuple(int(a) for a in w), tuple(sorted((v, int(e)) for v, e in mono.items())))
            td[key] = td.get(key, 0) + Fraction(cf)
        out_entries[s][t] = {k: v for k, v in td.items() if v}
    pid = {(p["k"], frozenset(p["U"])): p["id"] for p in proj}
    kL, kR = raw["kL"], raw["kR"]
    nbad, nent, nsign = 0, 0, Counter()
    msgs = []
    for k, (wl, wr) in sorted(raw["chains"].items(), key=lambda kv: int(kv[0])):
        k = int(k)
        cl, cr = tuple(col[q] for q in wl), tuple(col[q] for q in wr)
        dl, dr = W.dterms(kL, cl), W.dterms(kR, cr)
        shift = len(wl) + 1
        dsh = Counter(cl)
        for p in proj:
            if p["k"] != k:
                continue
            U = frozenset(p["U"])
            IL = frozenset(i + 1 for i, q in enumerate(wl) if q in U)
            IR = frozenset(i + 1 for i, q in enumerate(wr) if q in U)
            st = state_names(kL, cl, IL) + state_names(kR, cr, IR)
            if st != list(p["state"]):
                nbad += 1
                msgs.append("state of S_%d %s: file %s, one-stack %s" % (k, sorted(U), p["state"], st))
                continue
            exp = {}
            sgn = -1 if len(IR) % 2 else 1
            for I2, td in dl[IL].items():
                U2 = frozenset(wl[i - 1] for i in I2) | (U & frozenset(wr))
                exp[pid[(k, U2)]] = embed(td, 0, {}, sgn)
            for I2, td in dr[IR].items():
                U2 = (U & frozenset(wl)) | frozenset(wr[i - 1] for i in I2)
                exp[pid[(k, U2)]] = embed(td, shift, dsh)
            got = out_entries.get(p["id"], {})
            nent += len(got)
            if {t: v for t, v in exp.items() if v} != got:
                nbad += 1
                # diagnose: entry equal up to a sign?
                for t in set(exp) | set(got):
                    a, b = exp.get(t, {}), got.get(t, {})
                    if a == b:
                        continue
                    nsign["equal up to sign" if a == neg(b) else "different"] += 1
                if len(msgs) < 5:
                    msgs.append("S_%d at %s differs" % (k, sorted(U)))
    return nbad, nent, dict(nsign), msgs


# ------------------------------------------------------------------------------------------ driver
def main():
    path = sys.argv[1]
    args = sys.argv[2:]
    spec = "one"
    seed = 1
    if "--spec" in args:
        spec = args[args.index("--spec") + 1]
    if "--seed" in args:
        seed = int(args[args.index("--seed") + 1])
    raw = json.load(gzip.open(path, "rt"))
    tag = raw["tag"]
    ct = raw["cartan"]
    E = set(frozenset(e) for e in dynkin_edges(list(ct)))
    col = {q: c for q, c in raw["elements"]}
    W = Words(ct)
    t0 = time.time()
    words = set()
    for k, (wl, wr) in raw["chains"].items():
        if wl:
            words.add((raw["kL"], tuple(col[q] for q in wl)))
        if wr:
            words.add((raw["kR"], tuple(col[q] for q in wr)))
    words = sorted(words, key=lambda rw: (len(rw[1]), rw))
    log("== %s (%s): %d envelopes, %d distinct stack words (red, colours): %s; spec %s seed %s" % (
        tag, path, len(raw["chains"]), len(words), ["%d:%s" % (r, "".join(map(str, w))) for r, w in words], spec, seed))
    out = dict(file=os.path.basename(path), tag=tag, spec=spec, seed=seed, words={}, started=time.strftime("%Y-%m-%d %H:%M:%S"))
    memo = {}
    allok = True
    for red, w in words:
        log("-- word %s, red %d" % ("".join(map(str, w)), red))
        recs = recursion(W, red, w, E, spec, seed, memo)
        ok = all(r["ok"] for r in recs)
        allok &= ok
        last = recs[-1]
        out["words"]["%d:%s" % (red, "".join(map(str, w)))] = dict(ok=ok, supp=last["supp"], h0=last["h0"],
                                                                   prefixes=[{a: v for a, v in r.items() if a != "supp"}
                                                                             for r in recs])
        log("   => word %s red %d: %s; Supp H_0 = %d states (%d classes), dims %s" % (
            "".join(map(str, w)), red, "C(w) EXACT in degrees >= 1 at every state" if ok else "NOT ESTABLISHED",
            len(last["supp"]), len(last["h0"]), sorted(set(last["h0"].values()))))
        json.dump(out, open(os.path.join(HERE, "F22_data", "h3_%s_%s.json" % (tag, spec)), "w"), indent=0, default=str)
    if "--skip-separation" not in args:
        t1 = time.time()
        nbad, nent, nsign, msgs = separation(raw, W)
        out["separation"] = dict(bad_sources=nbad, entries=nent, sign_diagnosis=nsign, messages=msgs)
        log("== (A) separation: every envelope block of the file = (-1)^|U_R| iota_L(d_wL) + iota_R(d_wR): %s "
            "(%d envelope entries compared; %d sources differ %s %s) [%.0fs]" % (
                "PASS" if not nbad else "FAIL", nent, nbad, nsign, msgs[:3], time.time() - t1))
        allok &= (nbad == 0)
    out["all_ok"] = allok
    out["seconds"] = round(time.time() - t0)
    json.dump(out, open(os.path.join(HERE, "F22_data", "h3_%s_%s.json" % (tag, spec)), "w"), indent=0, default=str)
    log("== %s: H3 %s [%.0fs, peak %.2f GB]" % (tag, "ESTABLISHED (every envelope exact in degrees >= 1 at every state)"
                                              if allok else "NOT ESTABLISHED", time.time() - t0, peak_gb()))


if __name__ == "__main__":
    main()
