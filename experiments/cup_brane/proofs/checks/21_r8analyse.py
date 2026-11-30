#!/usr/bin/env python3
"""
21, round 8 -- analysis of the type data of 21_r8cup.py (plain python3; no Sage, no klrw), and the per-type data file.

    python3 21_r8analyse.py BRANE DIR [--stack STACK_ROWS STACK_STATES] [--out OUT.json] [--drop-type N]

BRANE: the 22 brane file (states, h, envelopes, ideals); DIR: the 21_r8cup data directory (decomp.jsonl, types.jsonl).
Independent re-implementation (from the stored data only) of:
  (1) the certificates at every vertex: trace  sum_T m_T(v)^2 = rank tau(s(v))  and Lambda-rank  sum_T m_T(v) r_T = dim Vbar
      (rank tau and the class data from decomp.jsonl; multiplicities from the stored spans);
  (2) the minimal model: totals, terms by h, Ext polynomials, offsets, cover;
  (3) per envelope: minimal model of each envelope alone; P1' (sum over envelopes = cup, type by type); the duality
      J -> complement (equal totals, reversed h-sequences);
  (4) --stack: envelope 19 against the certified single stack 321432543 (21 section 11.5), type by type (footprints
      restricted to envelope 19, states identified by deleting the right red strand at the far right);
      envelope 0 against the stack by multisets (it is the mirror image of the diagram-automorphic stack);
  (5) the types supported only on steady vertex states (no black strand left of the first red: candidates for Irr T^+)
      and costeady ones (no black strand right of the last red: Irr T^-), and their Ext polynomials against
      t^codim IP(X_w) of the Schubert varieties of G/P (R24_types_test.schubert_ip, read-only import);
  (6) --out: the per-type data file (format in its "format" field) = also the ROWS input of F21c_positivity.py and
      F21c_char0stack.py.
"""
import os
import sys
import json
import gzip
import importlib
from collections import Counter, defaultdict, deque

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def log(*a):
    print(*a, flush=True)


def load_jsonl(path):
    out = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return out


def tok(x):
    return x if x.startswith("W") else int(x[1:])


def edges(ct):
    t, n = ct
    if t == "A":
        E = [(i, i + 1) for i in range(1, n)]
    elif t == "D":
        E = [(i, i + 1) for i in range(1, n - 1)] + [(n - 2, n)]
    else:
        raise ValueError(t)
    return set(frozenset(e) for e in E)


def canon_class(tk, adj):
    """as 21_probe.canon_class (lexicographically least state of the commutation class)"""
    def free(a, b):
        ra, rb = isinstance(a, str), isinstance(b, str)
        if ra and rb:
            return False
        if ra or rb:
            r, c = (a, b) if ra else (b, a)
            return int(r[1:]) != c
        return a != b and frozenset((a, b)) not in adj
    seen = {tk}
    dq = deque([tk])
    while dq:
        s = dq.popleft()
        for i in range(len(s) - 1):
            if free(s[i], s[i + 1]):
                t = list(s)
                t[i], t[i + 1] = t[i + 1], t[i]
                t = tuple(t)
                if t not in seen:
                    seen.add(t)
                    dq.append(t)
    return min(seen, key=lambda z: tuple(str(c) for c in z))


def surv_by_h(surv):
    c = Counter()
    for (h, a, m) in surv:
        c[h] += m
    return c


def seq_of(c):
    if not c:
        return None, []
    hs = sorted(c)
    return hs[0], [c[h] for h in range(hs[0], hs[-1] + 1)]


def ext_key(surv):
    """Ext polynomial of a type, as (lowest h, ((h - h0, mult), ...))"""
    if not surv:
        return None
    h0 = min(x[0] for x in surv)
    return (h0, tuple((h - h0, m) for (h, a, m) in sorted(surv)))


def main():
    a = sys.argv[1:]
    bpath, d = a[0], a[1]
    raw = json.load(gzip.open(bpath, "rt") if bpath.endswith(".gz") else open(bpath))
    ct = (raw["case"][0], int(raw["case"][1]))
    adj = edges(ct)
    proj = raw["projectives"]
    V = len(proj)
    st = [tuple(tok(x) for x in p["state"]) for p in proj]
    hh = [int(p["h"]) for p in proj]
    env = [int(p["k"]) for p in proj]
    levels = {int(k): v for k, v in raw["levels"].items()}
    dec = {}
    for r in load_jsonl(os.path.join(d, "decomp.jsonl")):
        if r.get("ok"):
            dec[canon_class(tuple(r["state"]), adj)] = r
    types = load_jsonl(os.path.join(d, "types.jsonl"))
    if "--drop-type" in a:
        dt = int(a[a.index("--drop-type") + 1])
        types = [r for r in types if r["tid"] != dt]
        log("NEGATIVE CONTROL: type %d dropped" % dt)
    canon = {}
    for s in set(st):
        canon[s] = canon_class(s, adj)
    log("%s: %d vertices, %d distinct states, %d commutation classes; %d decompositions stored (all complete: %s); "
        "%d types stored" % (os.path.basename(bpath), V, len(set(st)), len(set(canon.values())), len(dec),
                             all(r["ok"] for r in dec.values()), len(types)))
    assert all(canon[s] in dec for s in canon), "a vertex state class without a decomposition"
    dimV = None
    for r in dec.values():
        x = sum(c["k"] * c["size"] for c in r["classes"])
        assert dimV is None or x == dimV
        dimV = x
        assert sum(c["size"] ** 2 for c in r["classes"]) == r["rank_tau"]
    # ---------------------------------------------------------------- (1) certificates
    fps = Counter(r["footprint"] for r in types)
    sq, lr, tot = [0] * V, [0] * V, [0] * V
    for r in types:
        for (v, m, rk) in r["spans"]:
            sq[v] += rk * rk
            lr[v] += rk * r["lam_rank"]
            tot[v] += rk
    eqt = sum(1 for v in range(V) if sq[v] == dec[canon[st[v]]]["rank_tau"])
    eql = sum(1 for v in range(V) if lr[v] == dimV)
    dft = sum(dec[canon[st[v]]]["rank_tau"] - sq[v] for v in range(V))
    log("(1) distinct footprints %d of %d types" % (len(fps), len(types)))
    log("    TRACE CERTIFICATE sum_T m_T(v)^2 = rank tau(s(v)): %d of %d vertices (total deficit %d; vertices with a "
        "deficit %d)" % (eqt, V, dft, V - eqt))
    log("    LAMBDA-RANK CERTIFICATE sum_T m_T(v) r_T = dim Vbar = %d: %d of %d vertices" % (dimV, eql, V))
    log("    summands per vertex (all types): total %d, min %d, max %d; rank tau total %d" % (
        sum(tot), min(tot), max(tot), sum(dec[canon[s]]["rank_tau"] for s in st)))
    # ---------------------------------------------------------------- (2) minimal model
    nl = [r for r in types if not r["linear"]]
    nos = [r for r in types if not r["surviving"]]
    totm = sum(m for r in types for (_, _, m) in r["surviving"])
    totb = sum(r["summands_in_brane"] for r in types)
    byh = Counter()
    for r in types:
        byh.update(surv_by_h(r["surviving"]))
    h0, seq = seq_of(byh)
    log("(2) MINIMAL MODEL: %d types; with several offsets %d; without survivors %d; brane summands %d -> minimal %d" % (
        len(types), len(nl), len(nos), totb, totm))
    log("    terms by h from %s: %s; palindromic %s" % (h0, seq, seq == seq[::-1]))
    offs = Counter(int(next(iter(r["offsets"]))) for r in types if r["offsets"])
    log("    offsets c_T = a - h: %s" % dict(sorted(offs.items())))
    single = sum(1 for r in types if len({x[0] for x in r["surviving"]}) == 1)
    log("    types with all survivors in one homological degree (one-offset test empty): %d" % single)
    ext = Counter(ext_key(r["surviving"]) for r in types)
    log("    distinct Ext polynomials: %d" % len(ext))
    for k, c in sorted(ext.items(), key=lambda kv: (kv[0] is None, kv[0])):
        log("      t^%s %s : %d" % (k[0] if k else None, list(k[1]) if k else None, c))
    lam = Counter(r["lam_rank"] for r in types)
    log("    Lambda-ranks of the types: %s" % dict(sorted(lam.items())))
    cover = [r for r in types if r["surviving"] and min(x[0] for x in r["surviving"]) == 0]
    for r in cover:
        log("    cover (survivor in h = 0): type %d, probe %s, Ext %s" % (r["tid"], " ".join(map(str, r["probe"])),
                                                                         dict(sorted(surv_by_h(r["surviving"]).items()))))
    # ---------------------------------------------------------------- (3) envelopes
    envs = sorted(set(env))
    ideals = {int(k): v for k, v in raw["ideals"].items()}
    log("(3) PER ENVELOPE: k (|J|): types with survivors / brane summands / minimal / by h (from) / one offset / offsets = "
        "cup offsets")
    estat = {}
    for k in envs:
        nty = nb = nm = 0
        c = Counter()
        one = same = True
        for r in types:
            e = r["env"].get(str(k))
            if not e:
                continue
            nb += e["brane"]
            if e["surviving"]:
                nty += 1
                oo = {aa - h for (h, aa, m) in e["surviving"]}
                one &= len(oo) == 1
                same &= (oo == {int(x) for x in r["offsets"]})
                for (h, aa, m) in e["surviving"]:
                    c[h] += m
                    nm += m
        hs, sq_ = seq_of(c)
        estat[k] = dict(types=nty, brane=nb, minimal=nm, h0=hs, seq=sq_, one=one, same=same)
        log("    %2d (%d): %d / %d / %d / %s (from %s) / %s / %s" % (k, levels[k], nty, nb, nm, sq_, hs, one, same))
    s_env = sum(x["minimal"] for x in estat.values())
    p1 = 0
    for r in types:
        acc = Counter()
        for k, e in r["env"].items():
            for (h, aa, m) in e["surviving"]:
                acc[(h, aa)] += m
        if acc == Counter({(h, aa): m for (h, aa, m) in r["surviving"]}):
            p1 += 1
    log("    sum of the envelope minimal models %d, cup %d; P1' type by type (sum_k envelope survivors = cup survivors, "
        "position by position): %d of %d types" % (s_env, totm, p1, len(types)))
    # duality: envelopes k, k' with |J_k| + |J_k'| = N, equal totals and reversed h-sequences
    N = max(levels.values())
    pairs = []
    used = set()
    for k in envs:
        if k in used:
            continue
        for k2 in envs:
            if k2 in used or levels[k] + levels[k2] != N:
                continue
            if estat[k]["minimal"] == estat[k2]["minimal"] and estat[k]["seq"] == estat[k2]["seq"][::-1] and \
                    estat[k]["brane"] == estat[k2]["brane"] and estat[k]["types"] == estat[k2]["types"]:
                pairs.append((k, k2))
                used |= {k, k2}
                break
    log("    duality J -> J^c (|J| + |J'| = %d, same types / brane / minimal counts, reversed h-sequence): %d envelopes "
        "paired: %s; unpaired: %s" % (N, len(used), pairs, [k for k in envs if k not in used]))
    # ---------------------------------------------------------------- (4) the stack
    if "--stack" in a:
        i = a.index("--stack")
        srows_p, sstates_p = a[i + 1], a[i + 2]
        sd = json.load(open(srows_p))
        srows = list(sd["rows"]) + list(sd.get("new_rows", []))
        sst = json.load(gzip.open(sstates_p, "rt") if sstates_p.endswith(".gz") else open(sstates_p))
        sstates = [tuple(tok(x) for x in p["state"]) for p in sst["projectives"]]
        sh_ = [int(p["h"]) for p in sst["projectives"]]
        rep = {}
        for r in srows:
            rep.setdefault(r["footprint"], r)
        log("(4) STACK %s: %d types, minimal %d, by h %s" % (
            os.path.basename(srows_p), len(rep), sum(m for r in rep.values() for (_, _, m) in r["surviving"]),
            seq_of(Counter({k: v for r in rep.values() for k, v in surv_by_h(r["surviving"]).items()}))
            if False else seq_of(sum((surv_by_h(r["surviving"]) for r in rep.values()), Counter()))[1]))
        for kk, delete in ((19, "last"), (0, None)):
            vk = [v for v in range(V) if env[v] == kk]
            if delete == "last":
                assert all(st[v][-1] == "W3" or isinstance(st[v][-1], str) for v in vk)
                vof = {st[v][:-1]: v for v in vk}
                smap = {si: vof.get(s) for si, s in enumerate(sstates)}
                okmap = sum(1 for x in smap.values() if x is not None)
                log("    envelope %d: stack vertex states found as (envelope state minus the right red strand): %d of %d; "
                    "homological degree shift %s" % (kk, okmap, len(sstates),
                                                     Counter(hh[smap[si]] - sh_[si] for si in smap if smap[si] is not None)))

                def nfp(spans):
                    if not spans:
                        return None
                    m0 = min(m for (_, m, _) in spans)
                    return tuple(sorted((" ".join(map(str, s)), m - m0, rk) for (s, m, rk) in spans))
                cupfp = {}
                for r in types:
                    sp = [(st[v][:-1], m, rk) for (v, m, rk) in r["spans"] if env[v] == kk]
                    f = nfp(sp)
                    if f is not None:
                        cupfp.setdefault(f, []).append(r)
                match = agree = 0
                bad = []
                for fpk, r in rep.items():
                    sp = [(sstates[vi], m, rk) for (vi, m, rk, *_) in r["spans"]]
                    f = nfp(sp)
                    cand = cupfp.get(f, [])
                    if len(cand) != 1:
                        bad.append((r["probe"], len(cand)))
                        continue
                    match += 1
                    c = cand[0]
                    es = c["env"].get(str(kk), {"surviving": []})["surviving"]
                    # stack survivors (h, a) vs envelope survivors (h + 9, a + const)
                    A_ = sorted((h, aa, m) for (h, aa, m) in r["surviving"])
                    B_ = sorted((h, aa, m) for (h, aa, m) in es)
                    if len(A_) == len(B_) and all(x[2] == y[2] and y[0] - x[0] == levels[kk] for x, y in zip(A_, B_)) \
                            and len({(y[1] - y[0]) - (x[1] - x[0]) for x, y in zip(A_, B_)}) <= 1:
                        agree += 1
                    else:
                        bad.append((r["probe"], A_, B_))
                ntyk = sum(1 for r in types if r["env"].get(str(kk), {}).get("surviving"))
                log("    envelope %d vs the stack, type by type: %d of %d stack types matched to exactly one cup type by "
                    "the footprint on envelope %d; survivors equal (h shifted by |J| = %d, one offset shift per type): "
                    "%d; cup types with survivors in envelope %d: %d; problems %s" % (
                        kk, match, len(rep), kk, levels[kk], agree, kk, ntyk, bad[:4]))
            else:
                # multiset comparison of Ext polynomials (envelope survivors shifted to start at h - |J|)
                A_ = Counter(ext_key([(h, aa, m) for (h, aa, m) in r["surviving"]]) for r in rep.values())
                B_ = Counter(ext_key([(h - levels[kk], aa, m) for (h, aa, m) in r["env"][str(kk)]["surviving"]])
                             for r in types if r["env"].get(str(kk), {}).get("surviving"))
                log("    envelope %d vs the stack: multisets of Ext polynomials (with h) equal: %s (%d vs %d types)" % (
                    kk, A_ == B_, sum(B_.values()), sum(A_.values())))
    # ---------------------------------------------------------------- (5) steady types and Schubert varieties
    def black_left(s):
        r0 = min(i for i, x in enumerate(s) if isinstance(x, str))
        return r0 > 0

    def black_right(s):
        r1 = max(i for i, x in enumerate(s) if isinstance(x, str))
        return r1 < len(s) - 1
    plus = [r for r in types if not any(black_left(st[v]) for (v, m, rk) in r["spans"])]
    minus = [r for r in types if not any(black_right(st[v]) for (v, m, rk) in r["spans"])]
    both = [r for r in plus if r in minus]
    log("(5) types supported (at vertex states) only on steady states: %d; only on costeady states: %d; both: %d (%s)" % (
        len(plus), len(minus), len(both), [r["tid"] for r in both]))
    try:
        R24 = importlib.import_module("R24_types_test")
        kk_ = int(raw["case"][2])
        Nd, sch = R24.schubert_ip(ct, kk_)
        sch_ext = Counter((c, tuple((2 * i, x) for i, x in enumerate(ip) if x)) for (c, ip) in sch)
        for lab, L in (("steady (T^+ candidates)", plus), ("costeady (T^- candidates)", minus)):
            got = Counter(ext_key(r["surviving"]) for r in L)
            log("    %s: %d types; Ext multiset = Schubert multiset {t^codim IP(X_w; t^2)} of G/P (%d varieties): %s" % (
                lab, len(L), len(sch), got == sch_ext))
            if got != sch_ext:
                log("      only in the data: %s" % list((got - sch_ext).items())[:6])
                log("      only Schubert:   %s" % list((sch_ext - got).items())[:6])
            offs_ = Counter(int(next(iter(r["offsets"]))) for r in L if r["offsets"])
            log("      their offsets c_T: %s" % dict(offs_))
    except Exception as ex:          # the comparison is optional
        log("    Schubert comparison not run: %r" % ex)
    # ---------------------------------------------------------------- (5b) self-dual normalisation from vertex characters
    # at a vertex state s, the graded character of L_T is the multiset {m : P_T<m> in A e_s} (with multiplicity); L_T is
    # self-dual in the normalisation P'_T = P_T<k> iff every character is symmetric about k (21 section 13.5); vertex
    # states give a necessary condition and, if they agree, the value k_T; the offset in that normalisation is c_T - k_T
    ksd = {}
    nsym = Counter()
    for r in types:
        per = defaultdict(Counter)
        for (v, m, rk) in r["spans"]:
            per[st[v]][m] = rk          # equal for all vertices with this state (the spans are per vertex)
        cents = set()
        sym = True
        for s, c in per.items():
            lo, hi = min(c), max(c)
            if any(c[m] != c.get(lo + hi - m, 0) for m in c):
                sym = False
            cents.add(lo + hi)
        if sym and len(cents) == 1:
            k2 = cents.pop()
            ksd[r["tid"]] = k2 / 2 if k2 % 2 else k2 // 2
            nsym["one centre"] += 1
        else:
            nsym["not symmetric" if not sym else "several centres"] += 1
    log("(5b) vertex characters of the types: %s" % dict(nsym))
    dsd = Counter(int(next(iter(r["offsets"]))) - ksd[r["tid"]] for r in types if r["tid"] in ksd and r["offsets"])
    log("     offsets in the self-dual normalisation c_T - k_T (all types with one centre): %s" % dict(sorted(dsd.items())))
    for lab, L in (("steady", plus), ("costeady", minus)):
        dd = Counter(int(next(iter(r["offsets"]))) - ksd.get(r["tid"], 99) for r in L)
        log("     %s types: c_T - k_T %s" % (lab, dict(dd)))
    # ---------------------------------------------------------------- (6) data file
    if "--out" in a:
        out = a[a.index("--out") + 1]
        rows = []
        for r in types:
            fixed = sorted(int(k) for k, e in r["env"].items() if e["surviving"])
            rows.append(dict(
                tid=r["tid"], footprint=r["footprint"], probe=" ".join(map(str, r["probe"])),
                probe_class=dict(size=r["class_size"], lam_rank=r["lam_rank"], qsig=r["qsig"]),
                surviving=r["surviving"], linear=r["linear"], offset=(int(next(iter(r["offsets"]))) if r["offsets"] else None),
                ext=ext_key(r["surviving"]), summands_in_brane=r["summands_in_brane"],
                env={k: e for k, e in sorted(r["env"].items(), key=lambda kv: int(kv[0]))},
                fixed_points=fixed, fixed_point_ideals={str(k): ideals[k] for k in fixed},
                steady=(r in plus), costeady=(r in minus), selfdual_shift=ksd.get(r["tid"]),
                spans=r["spans"]))
        doc = dict(
            format="21-r8-types-v1",
            description=(
                "Minimal model of the cup brane %s by type (21_koszul_route.md section 13). One entry per type T "
                "(an indecomposable projective P_T of the block, up to shift). Conventions of 21 section 12.0: left modules "
                "P_s = A e_s; a summand P_T<a> sits at position a (degree of its generator); vertex v has homological degree "
                "h(v) and position shift Delta(v) = -eq['0'] (= h(v) here). Fields: tid = type number; probe = a state s_T "
                "(token form: integers = black colours, W3 = red) with P_T a summand of A e_{s_T} (the commutation-class "
                "representative where the type was found); probe_class = size (multiplicity of P_T in A e_{s_T} at that "
                "shift), lam_rank = rank of V g_T over the colour-symmetric polynomials, qsig = q-graded dimension of "
                "Vbar_{s_T} g_T [(q-degree, dim)]; surviving = [[h, a, mult]]: P_T<a> occurs mult times in homological "
                "degree h of the minimal model (= dim Ext^h(L, L_T<a>)); offset = a - h (one value per type); ext = "
                "[lowest h, [[h - lowest h, mult], ...]] (the Ext polynomial t^h0 * sum mult t^(h-h0)); summands_in_brane "
                "= number of brane summands of type T; env = {k: {brane: number of summands of type T in envelope k, "
                "surviving: [[h, a, mult]] = the minimal model of envelope k ALONE (its internal differential), h counted "
                "in the cup}}; fixed_points = the envelopes k with surviving summands (front 23's P1: p_J in K_T); "
                "fixed_point_ideals = their order ideals J_k (element names of the brane file, poset in 'elements'); "
                "selfdual_shift = k_T: every vertex character of L_T (multiset of m at a vertex state) is symmetric about k_T "
                "(None if not), so offset - k_T is the offset in the self-dual (Webster) normalisation; "
                "steady / costeady = all vertex states carrying T have no black strand left of the first / right of the "
                "last red strand (necessary for L_T in Irr T^+ / Irr T^-; not sufficient); spans = [[v, m, rank]]: P_T<m> "
                "occurs rank times in A e_{s(v)} at vertex v (relative to the probe's functional; positions a = Delta(v) "
                "+ m). Also the input ROWS of F21c_positivity.py / F21c_char0stack.py (key 'rows')." % os.path.basename(bpath)),
            brane=os.path.basename(bpath), prime=None, seed=None,
            elements=raw["elements"], ideals=raw["ideals"], levels=raw["levels"],
            certificates=dict(trace=[eqt, V], lambda_rank=[eql, V]),
            totals=dict(types=len(types), brane=totb, minimal=totm, by_h=seq),
            rows=rows)
        with open(out, "w") as fh:
            json.dump(doc, fh)
        log("(6) wrote %s (%d types)" % (out, len(rows)))


if __name__ == "__main__":
    main()
