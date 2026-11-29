"""
17 -- test of the normalisation rule (Conjecture N of 17 section 2) on minuscule-type words (pairing identity at every
slot, cycle-free; 17_words.scan(..., allpair=True)) and on the stack words of actual steps (14_words).

For the last slot m with twins a_1 < ... < a_N (a = a_N the consecutive twin) and the linkers z of the arc (a, m):
    predicted generators  nu_z = e_z / t_{c(z), c}        (e_z = leading coefficient of the bigon P_z)
    (free linker: nu_z = 1).
Tests (exact over QQ, closed subsystem |I| <= 1, all bijections, 17_h0scan.h0_exact):
    (P) solvable for every predicted nu_z;   (M) not solvable for nu_z / v, v any variable dividing nu_z,
        unless another predicted generator divides nu_z / v;   (1) not solvable for nu = 1 when no linker is free.
Optionally (full): the full local lift of R with the least nu_z (direct composition re-check) and of k.

    python3 17_campaign.py words TYPE RANK LEN N [full=<max number of words>] [start=<i>]
    python3 17_campaign.py steps TYPE RANK NODE [full=...]
"""
import os
import sys
import time
import importlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("17_lib")
H0 = importlib.import_module("17_h0scan")
LF = importlib.import_module("17_lift")
WS = importlib.import_module("17_words")
RD = importlib.import_module("17_rdiv")
log = L.log


def n_twins(S, z):
    return sum(1 for y in range(1, z) if S.col(y) == S.col(z))


def predicted(st, all_linkers=False):
    """the predicted generators nu_z of Conjecture N: linkers z of (a_N, m) with at most one twin of their own
    (N_z = 0: nu = 1; N_z = 1: e_z / t_{c(z), c}).  all_linkers=True: also the linkers with N_z >= 2 (formula e_z/t)."""
    S = st.S
    a = st.same[-1]
    lk = RD.linkers_of_arc(S, a, st.m)
    out = []
    for z in lk:
        if RD.is_free(S, z):
            out.append((z, "1"))
        elif n_twins(S, z) == 1 or all_linkers:
            out.append((z, RD.nu_nf(st, z)))
    return a, out


def minimal_gens(D, monos):
    ms = sorted(set(monos), key=lambda x: D(x).degree())
    gens = []
    for x in ms:
        if not any(D(x).quo_rem(D(g))[1].is_zero() for g in gens):
            gens.append(x)
    return gens


def test_word(ct, red, word, full=False, label=""):
    t0 = time.time()
    st = L.Stack(ct, red, word)
    D = st.S.D
    if st.N == 0:
        return None
    a, pred = predicted(st)
    gens = minimal_gens(D, [nu for _, nu in pred])
    res = dict(word=L.wstr(word), red=red, N=st.N, a=a, pred=pred, gens=gens, P=0, Pn=0, M=0, Mn=0, one=None)
    for g in gens:
        ok, n, md = H0.h0_exact(st, g)
        res["Pn"] += 1
        res["P"] += int(bool(ok))
        for v in D(g).variables():
            q = D(g) // v
            if any(q.quo_rem(D(h))[1].is_zero() for h in gens):
                continue
            ok2, _, _ = H0.h0_exact(st, str(q))
            res["Mn"] += 1
            res["M"] += int(not ok2)
    if "1" not in gens:
        ok1, _, _ = H0.h0_exact(st, "1")
        res["one"] = not ok1
    msg = "%s %s red %d N=%d a=%d linkers %s -> gens %s: (P) %d/%d solvable, (M) %d/%d proper divisors not solvable, nu=1 %s" % (
        label, L.wstr(word), red, st.N, a, pred, gens, res["P"], res["Pn"], res["M"], res["Mn"],
        "not solvable (as predicted)" if res["one"] else ("solvable" if res["one"] is False else "free linker (nu = 1 predicted)"))
    if full:
        nu = gens[0]
        st2, Lf, r2 = LF.run(ct, red, word, nu, joint=1, verbose=False)
        okk = None
        if r2.get("ok") and r2.get("bad") == 0:
            okk, k = LF.lift_k(st2, Lf.R, nu, verbose=False)
            if okk:
                Dv = RD.Division(st2, lambda I: k.get(I, {}), nu)
                nd, an = Dv.check()
                okk = (len(nd) == 0 and len(an) == 0)
        res.update(lift=bool(r2.get("ok")) and r2.get("bad") == 0, liftk=okk)
        msg += "; full lift R(nu=%s): %s, k: %s" % (nu, "anti-chain" if res["lift"] else "FAILED", "division exact" if okk else okk)
    log(msg + " [%.1fs]" % (time.time() - t0))
    return res


def run_words(ct, length, N, full=0, start=0):
    words = WS.scan(tuple(ct), length, N, allpair=True)
    out = []
    for i, (red, w, same, ar) in enumerate(words):
        if i < start:
            continue
        r = test_word(ct, red, [int(c) for c in w], full=(i - start) < full, label="[%d/%d]" % (i + 1, len(words)))
        if r:
            out.append(r)
    summ(out, "%s%d length %d N=%d" % (ct[0], ct[1], length, N))
    return out


def run_steps(ct, node, full=0):
    WD = importlib.import_module("14_words")
    P, steps = WD.step_words(ct[0], ct[1], node)
    seen = set()
    out = []
    nfull = 0
    for r in steps:
        for side, wd, red in (("R", r["rword"], r["kR"]), ("L", r["lword"], r["kL"])):
            word = [int(ch) for ch in wd]
            N = sum(1 for c in word[:-1] if c == word[-1])
            if N == 0 or (wd, red) in seen:
                continue
            seen.add((wd, red))
            st = L.Stack(ct, red, word)
            a, pred = predicted(st)
            if all(nu == "1" for _, nu in pred) and N == 1 and any(RD.is_free(st.S, z) for z, _ in pred):
                continue        # one twin with a free linker: 14 Def. 3.2 (nu = 1) covers it
            rr = test_word(ct, red, word, full=nfull < full, label="step %d %s" % (r["step"], side))
            nfull += 1
            if rr:
                out.append(rr)
    summ(out, "%s%d w%d steps" % (ct[0], ct[1], node))
    return out


def summ(out, label):
    n = len(out)
    P = sum(1 for r in out if r["P"] == r["Pn"])
    M = sum(1 for r in out if r["M"] == r["Mn"])
    one = sum(1 for r in out if r["one"] is True)
    one_n = sum(1 for r in out if r["one"] is not None)
    fl = [r for r in out if "lift" in r]
    log("SUMMARY %s: %d words; (P) all predicted generators solvable: %d/%d; (M) all proper divisors fail: %d/%d; "
        "nu = 1 fails: %d/%d; full lift R: %d/%d, k: %d/%d" % (
            label, n, P, n, M, n, one, one_n, sum(1 for r in fl if r["lift"]), len(fl), sum(1 for r in fl if r["liftk"]), len(fl)))


if __name__ == "__main__":
    kw = dict(a.split("=", 1) for a in sys.argv[2:] if "=" in a)
    pos = [a for a in sys.argv[2:] if "=" not in a]
    if sys.argv[1] == "words":
        run_words([pos[0], int(pos[1])], int(pos[2]), int(pos[3]), full=int(kw.get("full", 0)), start=int(kw.get("start", 0)))
    elif sys.argv[1] == "steps":
        run_steps([pos[0], int(pos[1])], int(pos[2]), full=int(kw.get("full", 0)))


# ------------------------------------------------------------------------------------------ actual stack words, long words
def h0_mono(st, nu, moving=None, joint=1):
    """levels <= joint, MONOTONE ansatz (optionally restricted moving strands), exact over QQ"""
    Lf = LF.Lifter(st, nu, 12, monotone=True, moving=moving)
    CL = sorted(st.CL(), key=lambda I: (len(I), sorted(I)))
    block = [I for I in CL if len(I) <= joint]
    var, cols, rhs, fixed = Lf.build(block, fix_bare=True)
    if fixed is None:
        return None
    n = len(var)
    cols2 = [dict() if j in fixed else cols[j] for j in range(n)]
    SP = importlib.import_module("17_sparse")
    x = SP.exact_on_support(None, cols2, rhs, [j for j in range(n) if j not in fixed])
    return x is not None


def test_stack(ct, red, word, label="", maxfull=12):
    """(P) with the role-restricted ansatz (moving = {m} u Same u {z, z0}); (M), (1) in the monotone ansatz;
    full role-ansatz lift (17_rule_e) when the word has at most maxfull letters"""
    t0 = time.time()
    st = L.Stack(ct, red, word)
    D = st.S.D
    a, pred = predicted(st)
    gens = minimal_gens(D, [nu for _, nu in pred])
    RE = importlib.import_module("17_rule_e")
    out = dict(word=L.wstr(word), red=red, N=st.N, gens=gens)
    P, Pstr = [], []
    for z, nu in pred:
        if nu not in gens:
            continue
        z0 = RD.twin_of(st.S, z) if nu != "1" else None
        mov = {st.m} | set(st.same) | ({z, z0} if z0 else {z})
        P.append(bool(h0_mono(st, nu)))
        Pstr.append(bool(h0_mono(st, nu, moving=mov)))
    # linkers with two or more twins: their e_z / t (expected NOT to be a normalisation)
    _, pall = predicted(st, all_linkers=True)
    extra = [(z, nu) for z, nu in pall if (z, nu) not in pred]
    Xtra = [(z, nu, bool(h0_mono(st, nu))) for z, nu in extra if not any(D(nu).quo_rem(D(g))[1].is_zero() for g in gens)]
    M, Mn = 0, 0
    for g in gens:
        for v in D(g).variables():
            q = D(g) // v
            if any(q.quo_rem(D(h))[1].is_zero() for h in gens):
                continue
            Mn += 1
            M += int(not h0_mono(st, str(q)))
    one = None if "1" in gens else (not h0_mono(st, "1"))
    full = None
    if len(word) <= maxfull and "1" not in gens:
        ok, ker, rl, path = RE.run(ct, red, word, store=True)
        full = (ok, ker)
    log("%s %s red %d N=%d gens %s: (P, monotone) %s, structured %s; (M, monotone) %d/%d fail; nu=1 (monotone) %s; "
        "linkers with N_z >= 2 (e_z/t, not a multiple of a generator): %s; full role-ansatz lift: %s [%.1fs]" % (
        label, L.wstr(word), red, st.N, gens, P, Pstr, M, Mn, "fails" if one else ("solvable" if one is False else "-"),
        [(z, nu, "solvable" if ok else "not solvable") for z, nu, ok in Xtra],
        ("exists, kernel %d" % full[1] if full[0] else "FAILS") if full else "not run", time.time() - t0))
    out.update(P=P, M=M, Mn=Mn, one=one, full=full, Pstr=Pstr, Xtra=Xtra)
    return out


def run_stack_steps(ct, node, maxfull=12):
    WD = importlib.import_module("14_words")
    P, steps = WD.step_words(ct[0], ct[1], node)
    seen = set()
    res = []
    for r in steps:
        for side, wd, red in (("R", r["rword"], r["kR"]), ("L", r["lword"], r["kL"])):
            word = [int(ch) for ch in wd]
            N = sum(1 for c in word[:-1] if c == word[-1])
            if N == 0 or (wd, red) in seen:
                continue
            seen.add((wd, red))
            st = L.Stack(ct, red, word)
            a, pred = predicted(st)
            if N == 1 and any(nu == "1" for _, nu in pred):
                continue
            res.append(test_stack(ct, red, word, "step %d %s" % (r["step"], side), maxfull))
    log("SUMMARY stack words %s%d w%d (N >= 2 or no free linker): %d; (P) %d/%d (structured %d); (M) all fail %d/%d; "
        "N_z >= 2 linker normalisations not solvable %d/%d; nu=1 fails %d/%d; full lift %d/%d" % (
        ct[0], ct[1], node, len(res), sum(1 for r in res if all(r["P"])), len(res), sum(1 for r in res if all(r["Pstr"])),
        sum(1 for r in res if r["M"] == r["Mn"]), len(res),
        sum(1 for r in res for x in r["Xtra"] if not x[2]), sum(len(r["Xtra"]) for r in res),
        sum(1 for r in res if r["one"]), sum(1 for r in res if r["one"] is not None),
        sum(1 for r in res if r["full"] and r["full"][0]), sum(1 for r in res if r["full"])))
    return res


if __name__ == "__main__" and sys.argv[1] == "stacks":
    run_stack_steps([sys.argv[2], int(sys.argv[3])], int(sys.argv[4]), maxfull=int(sys.argv[5]) if len(sys.argv) > 5 else 12)


# ------------------------------------------------------------------------------------------ recursive normalisation (Conjecture N')
def nu_recursive(ct, red, word, depth=0):
    """nu(w) for the last slot m of w (consecutive twin a): for the innermost linker z of (a, m) with one twin z0,
    nu = (e_z / t_{c(z),c}) * nu'(u), u = w_{<= z} with a deleted (last slot z, consecutive twin z0), nu'(u) = 1 if the
    arc (z0, z) has a free linker in u, else the same recursion; free linker of (a, m): nu = 1.  Returns a list of
    candidate generators (one per admissible linker) as strings."""
    st = L.Stack(ct, red, word)
    S = st.S
    if not st.same:
        return ["1"]
    a = st.same[-1]
    out = []
    for z in RD.linkers_of_arc(S, a, st.m):
        if RD.is_free(S, z):
            out.append("1")
            continue
        if n_twins(S, z) != 1:
            continue
        nu = S.D(RD.nu_nf(st, z))
        sub = [S.col(s) for s in range(1, z + 1) if s != a]
        subrec = nu_recursive(ct, red, sub, depth + 1)
        if not subrec:
            continue
        cands = [nu * S.D(str(x)) for x in subrec]
        out.append(str(min(cands, key=lambda f: f.degree())))
    return out
