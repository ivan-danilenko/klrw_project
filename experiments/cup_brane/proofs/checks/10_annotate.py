"""
10 -- annotate the stored normal-form gluing maps term by term in poset language, build the
coverage table (kind of term x instances) and test candidate rules.  Pure Python.

    python3 10_annotate.py                      (all stored normal-form data, see SOURCES)

Input: 10_data/batch_<case>_<nf>.json (full gluing, all steps) and 10_data/local*_<case>_<k>.json
(step-local).  Output: 10_data/annotated_terms.json (one record per term) and the tables on stdout.

Annotation of a term of a component S_k -> S_j:
  movers   = I_k - I_j (elements changing stack); for adjacent components one element p;
  label moves (state of every label at source and target), exchanges (2-cycles of the bijection
  between labels at the source and labels at the target), crossing strands (strand changes region),
  dots, coefficient, parameter monomial;
  roles relative to p:  'p', 'partner' (same colour as p, comparable, no element of that colour
  strictly between), 'linker' (linker of a pair containing p), 'slinker' (linker of an exchanged
  spectator pair), 'nbr' (colour adjacent to c(p)), 'same' (same colour, not a partner), 'far'.
  kind = (order of the component, label-level type of p, other moving labels by role,
          exchanged pairs by roles, crossing strands by role, dotted?)
"""
import os
import sys
import json
import glob
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))
from degree_model import edges as dyn_edges  # noqa: E402

REGION = {"A": 0, "BL": 1, "BR": 1, "C": 2}
NEXT = {"A": "BL", "BR": "C"}


def parse_moves(moves):
    """'p1:BL>C(p4) p4:BR>BR(p1)' -> {p: (state_s, state_t_of_end_label, end_label)}"""
    out = {}
    for m in moves.split():
        p, rest = m.split(":")
        a, b = rest.split(">")
        q = p
        if "(" in b:
            b, q = b[:-1].split("(")
        out[p] = (a, b, q)
    return out


class CaseData:
    def __init__(self, cartan, elements, ideals):
        self.colour = dict(elements)
        self.elems = [p for p, _ in elements]
        self.E = dyn_edges(cartan)
        self.ideals = ideals  # env -> set
        allI = list(ideals.values())
        self.less = {(p, q) for p in self.elems for q in self.elems
                     if p != q and all(p in I for I in allI if q in I)}

    def adj(self, a, b):
        return frozenset((self.colour[a], self.colour[b])) in self.E

    def linkers(self, a, b):
        if (b, a) in self.less:
            a, b = b, a
        return [z for z in self.elems if (a, z) in self.less and (z, b) in self.less and self.adj(z, a)]

    def partners(self, p):
        out = []
        for q in self.elems:
            if q == p or self.colour[q] != self.colour[p]:
                continue
            a, b = (p, q) if (p, q) in self.less else (q, p)
            if (a, b) not in self.less:
                continue
            if not any(self.colour[z] == self.colour[p] and (a, z) in self.less and (z, b) in self.less
                       for z in self.elems):
                out.append(q)
        return out


def annotate(cd, rec, case, nf):
    k = rec["step"]
    out = []
    Ik = set(rec.get("ideal_source") or cd.ideals[k])
    for t in rec["rep_terms"]:
        j = t["tgt_env"]
        movers = sorted(Ik - cd.ideals[j], key=lambda x: int(x[1:]))
        src = dict(kv.split("=") for kv in t["source"].split())
        mv = parse_moves(t["moves"])
        sig = {p: (mv[p][2] if p in mv else p) for p in src}
        st_t = {}
        for p in src:
            if p in mv:
                st_t[mv[p][2]] = mv[p][1]
        for p in src:
            st_t.setdefault(p, src[p])
        exch = sorted({tuple(sorted((p, sig[p]), key=lambda x: int(x[1:]))) for p in src
                       if sig[p] != p and sig[sig[p]] == p})
        longcyc = any(sig[p] != p and sig[sig[p]] != p for p in src)
        crossing = [p for p in src if REGION[st_t[sig[p]]] != REGION[src[p]]]
        lab_moved = [p for p in src if st_t[p] != src[p]]
        p0 = movers[0] if len(movers) == 1 else None
        roles = {}
        if p0:
            partners = cd.partners(p0)
            plink = set(z for b in partners for z in cd.linkers(p0, b))
            slink = set(z for (a, b) in exch if p0 not in (a, b) for z in cd.linkers(a, b))
            spair = set(x for (a, b) in exch if p0 not in (a, b) for x in (a, b))
            for q in src:
                if q == p0:
                    roles[q] = "p"
                elif q in partners:
                    roles[q] = "partner"
                elif q in spair:
                    roles[q] = "spair"
                elif q in plink:
                    roles[q] = "linker"
                elif q in slink:
                    roles[q] = "slinker"
                elif cd.colour[q] == cd.colour[p0]:
                    roles[q] = "same"
                elif cd.adj(q, p0):
                    roles[q] = "nbr"
                else:
                    roles[q] = "far"
        R = lambda q: roles.get(q, "mover" if q in movers else "?")
        if p0:
            ptype = "%s>%s" % (src[p0], st_t[p0])
        else:
            ptype = "order%d" % len(movers)
        others = tuple(sorted("%s:%s>%s" % (R(q), src[q], st_t[q]) for q in lab_moved if q != p0))
        kind = dict(order=len(movers), p=ptype, others=others,
                    exch=tuple(sorted("(%s,%s)" % (R(a), R(b)) for a, b in exch)),
                    crossing=tuple(sorted(R(q) for q in crossing)), dotted=bool(t["dots"]))
        out.append(dict(case=case, nf=nf, step=k, tgt_env=j, movers=movers, moves=t["moves"], source=src,
                        target_labels=st_t, exchanges=exch, long_cycles=longcyc, crossing=crossing,
                        roles=roles, dots=t["dots"], params=t["params"], coeff=t["coeff"], kind=kind))
    return out


def kind_str(kd):
    s = "ord%d p:%s" % (kd["order"], kd["p"])
    if kd["others"]:
        s += " + " + " ".join(kd["others"])
    if kd["exch"]:
        s += " | exch " + " ".join(kd["exch"])
    s += " | cross " + ",".join(kd["crossing"]) + (" | dots" if kd["dotted"] else "")
    return s


SOURCES = [
    ("A3_w2", "batch", "nfin5"),
    ("D4_w1", "batch", "nfin5"),
    ("A4_w2", "local", None),
]


def load_all():
    recs = []
    for case, kind, nf in SOURCES:
        if kind == "batch":
            path = os.path.join(HERE, "10_data", "batch_%s_%s.json" % (case, nf))
            if not os.path.exists(path):
                continue
            D = json.load(open(path))
            for r in D["steps"]:
                recs.append((case, nf, r))
        else:
            for path in sorted(glob.glob(os.path.join(HERE, "10_data", "local_%s_*.json" % case))):
                r = json.load(open(path))
                if r.get("chosen") == "(b1)+Xin5":
                    recs.append((case, "local-" + r.get("chosen", "?"), r))
    for path in sorted(glob.glob(os.path.join(HERE, "10_data", "local2_*.json"))):
        r = json.load(open(path))
        if r.get("chosen") != "(b1)+Xin5":
            continue
        recs.append((r["case"], "local2-" + r.get("chosen", "?"), r))
    # one record per (case, step): full gluing > step-local from a dump > dump-free (tree) > dump-free
    seen, out = set(), []
    rank = lambda x: (0 if x[1].startswith("nfin") else 1 if x[1].startswith("local-") else
                      2 if x[0].endswith("_tree") else 3)
    for case, nf, r in sorted(recs, key=rank):
        base = case.replace("_tree", "")
        if (base, r["step"]) in seen:
            continue
        seen.add((base, r["step"]))
        out.append((base, nf, r))
    return out


def case_data_from_record(r):
    """CaseData from a self-describing record (10_local2.py output)"""
    if "less" not in r:
        return None
    cd = CaseData(r["cartan"], [tuple(x) for x in r["elements"]], {int(j): set(v) for j, v in r["ideals"].items()})
    cd.less = set(tuple(x) for x in r["less"])
    cd.chain = {int(j): (v[0], v[1]) for j, v in r["chains"].items()}
    return cd


def case_data(case):
    # elements and ideals from the glue/data dump or from the record
    import importlib
    path = os.path.join(HERE, "..", "..", "glue", "data", case + ".json")
    if os.path.exists(path):
        D = json.load(open(path))
        envs = D["envelopes"]

        def names(word):
            cnt = Counter()
            out = []
            for c in word:
                cnt[c] += 1
                out.append((c, cnt[c]))
            return out
        canon = names(envs[-1]["left_word"] + envs[-1]["right_word"])
        name = {x: "p%d" % (i + 1) for i, x in enumerate(canon)}
        elements = [(name[x], x[0]) for x in canon]
        ideals = {e["index"]: set(name[x] for x in names(e["left_word"] + e["right_word"])[:len(e["left_word"])])
                  for e in envs}
        cd = CaseData([D["cartan_type"][0], D["cartan_type"][1]], elements, ideals)
        cd.chain = {e["index"]: ([name[x] for x in names(e["left_word"] + e["right_word"])], len(e["left_word"]))
                    for e in envs}
        return cd
    return None


def tests(allterms, cds, out=print):
    """candidate rules for the omega_1-type terms of adjacent components"""
    by = defaultdict(list)
    for t in allterms:
        if t["kind"]["order"] == 1:
            by[(t["case"], t["nf"], t["step"], t["tgt_env"])].append(t)
    res = Counter()
    fails = defaultdict(list)
    for key, terms in by.items():
        n = len(cds[terms[0]["cdkey"]].elems)
        p = terms[0]["movers"][0]
        # rule (i)/(ii): present at every source with p = A (resp. BL), constant monomial, |coeff| 1
        for typ, st in (("A>BR", "A"), ("BL>C", "BL")):
            T = [t for t in terms if t["kind"]["p"] == typ and not t["kind"]["others"] and not t["exchanges"]]
            srcs = set(tuple(sorted(t["source"].items())) for t in T)
            monos = set(tuple(sorted(t["params"].items())) for t in T)
            ok = len(srcs) == 2 ** (n - 1) and len(monos) == 1 and all(abs(int(t["coeff"])) == 1 for t in T)
            res[("(%s) at every source, one monomial, coeff +-1" % typ, ok)] += 1
            if not ok:
                fails[typ].append((key, len(srcs), len(monos)))
        # rule (iii q) for q of role nbr/far: present at every source with p = BL and q movable
        roles = terms[0]["roles"]
        for q, role in roles.items():
            if role == "p":
                continue
            T = [t for t in terms if t["kind"]["p"] == "BL>BR" and not t["exchanges"]
                 and [x for x in t["source"] if t["target_labels"][x] != t["source"][x] and x != p] == [q]]
            if not T:
                res[("(iii q) absent for role %s" % role, True)] += 1
                continue
            mov = NEXT.get(T[0]["source"][q])
            srcs = set(tuple(sorted(t["source"].items())) for t in T)
            monos = set(tuple(sorted(t["params"].items())) for t in T)
            coeffs = Counter(abs(int(t["coeff"])) for t in T)
            full = len(srcs) == 2 ** (n - 2)
            ok = full and len(monos) == 1 and set(coeffs) == {1}
            res[("(iii q), role %s: at every source with p=BL, q movable; one monomial; +-1" % role, ok)] += 1
            if not ok:
                fails["iii-" + role].append((key, q, len(srcs), 2 ** (n - 2), dict(coeffs)))
    out("\nrule tests (adjacent components):")
    for (name, ok), c in sorted(res.items()):
        out("  %-90s %-5s %d" % (name, ok, c))
    for k, v in fails.items():
        out("  failures %s: %s" % (k, v[:8]))
    return res, fails


def all_pairs(cd):
    out = []
    for a in cd.elems:
        for b in cd.partners(a):
            if (a, b) in cd.less:
                out.append((a, b))
    return out


def test_iii_rule(allterms, cds, out=print):
    """
    R-iii: in an adjacent component S_k -> S_j (mover p), the uncrossed term (iii q) [p: BL>BR, q one
    region to the right, no exchange] occurs at a source v (p = BL, q movable) iff NOT: q is the inner
    linker (depth in the stack of q in S_k, among the two linkers of a same-colour pair (a, b) lying in
    that stack and not equal to p) of a pair whose other linker is movable at v.
    """
    res = Counter()
    bad = []
    by = defaultdict(list)
    for t in allterms:
        if t["kind"]["order"] == 1:
            by[(t["case"], t["nf"], t["step"], t["tgt_env"])].append(t)
    for key, terms in by.items():
        cd = cds[terms[0]["cdkey"]]
        if not hasattr(cd, "chain"):
            continue
        k = key[2]
        chain, nl = cd.chain[k]
        depth = {x: (("L", s + 1) if s < nl else ("R", len(chain) - s)) for s, x in enumerate(chain)}
        p = terms[0]["movers"][0]
        present = defaultdict(set)
        for t in terms:
            if t["kind"]["p"] == "BL>BR" and not t["exchanges"]:
                qs = [x for x in t["source"] if t["target_labels"][x] != t["source"][x] and x != p]
                if len(qs) == 1:
                    present[qs[0]].add(tuple(sorted(t["source"].items())))
        others = [x for x in cd.elems if x != p]
        import itertools
        movable_state = lambda x: "A" if depth[x][0] == "L" else "BR"
        for q in others:
            for states in itertools.product(*[("A", "BL") if depth[x][0] == "L" else ("BR", "C") for x in others if x != q]):
                src = dict(zip([x for x in others if x != q], states))
                src[q] = movable_state(q)
                src[p] = "BL"
                excluded = False
                for (a, b) in all_pairs(cd):
                    Lk = [z for z in cd.linkers(a, b) if z != p and depth[z][0] == depth[q][0]]
                    if q in Lk and len(Lk) == 2:
                        inner = min(Lk, key=lambda z: depth[z][1])
                        other = [z for z in Lk if z != q][0]
                        if inner == q and src[other] == movable_state(other):
                            excluded = True
                comparable = (p, q) in cd.less or (q, p) in cd.less
                pred = (not excluded) and comparable
                obs = tuple(sorted(src.items())) in present[q]
                res[(pred, obs)] += 1
                if pred != obs:
                    bad.append((key, q, "predicted" if pred else "not predicted", src))
    out("\nR-iii test: (predicted, observed) -> count: %s" % dict(res))
    seen = Counter((b[0], b[1], b[2]) for b in bad)
    for kk, c in sorted(seen.items()):
        out("   mismatch %s q=%s %s: %d sources" % (kk[0], kk[1], kk[2], c))
    return res, bad


def test_order2(allterms, cds, out=print):
    """omega_1 pattern of the second-order components (two movers a < b), terms without exchange"""
    res = Counter()
    comps = Counter()
    for t in allterms:
        if t["kind"]["order"] != 2:
            continue
        cd = cds[t["cdkey"]]
        a, b = t["movers"]
        comparable = (a, b) in cd.less or (b, a) in cd.less
        if (b, a) in cd.less:
            a, b = b, a
        comps[(t["case"], t["nf"], t["step"], t["tgt_env"], comparable)] += 1
        if t["exchanges"]:
            res[("with exchange", comparable)] += 1
            continue
        src, tl = t["source"], t["target_labels"]
        extra = [x for x in src if x not in (a, b) and tl[x] != src[x]]
        sig = "lower %s>%s, upper %s>%s%s" % (src[a], tl[a], src[b], tl[b],
                                                ", extra %s>%s" % (src[extra[0]], tl[extra[0]]) if len(extra) == 1 else
                                                (", extras %d" % len(extra) if extra else ""))
        res[(sig, comparable)] += 1
    out("\nsecond-order components: %d (comparable movers: %d)" % (len(comps), sum(1 for k in comps if k[4])))
    for (sig, comp), c in sorted(res.items()):
        out("   %-60s comparable=%s  %d terms" % (sig, comp, c))


COMPS = set()


def test_xb(allterms, cds, out=print):
    """
    Rule 8.4 (presence of X(b)): adjacent component, mover p with partner b (same colour, consecutive)
    and the two linkers y, y' of (p, b), none a mover.  Side R (b, y, y' in the right stack) or L.
    X(b) = terms whose only exchange is (p, b) and whose only crossing strand is that of p (side R) or
    of b (side L).  Predicted: X(b) occurs at the source v iff p = BL, b is movable (BR / A), and at
    least one linker is on the outer side (C / A); dotted iff both are.
    """
    res = Counter()
    bad = []
    by = defaultdict(list)
    for t in allterms:
        if t["kind"]["order"] == 1:
            by[(t["case"], t["nf"], t["step"], t["tgt_env"])].append(t)
    import itertools
    for key, terms in by.items():
        cd = cds[terms[0]["cdkey"]]
        if not hasattr(cd, "chain"):
            continue
        k = key[2]
        chain, nl = cd.chain[k]
        side = {x: ("L" if i < nl else "R") for i, x in enumerate(chain)}
        p = terms[0]["movers"][0]
        for b in cd.partners(p):
            Lk = cd.linkers(p, b)
            if len(Lk) != 2:
                continue
            sd = side[b]
            if any(side[y] != sd for y in Lk):
                res["linkers on two sides (skipped)"] += 1
                continue
            mov, outer = ("BR", "C") if sd == "R" else ("A", "A")
            crosser = p if sd == "R" else b
            obs = defaultdict(set)
            for t in terms:
                if t["exchanges"] == [tuple(sorted((p, b), key=lambda x: int(x[1:])))] and t["crossing"] == [crosser]:
                    obs[tuple(sorted(t["source"].items()))].add(bool(t["dots"]))
            others = [x for x in cd.elems if x != p]
            for states in itertools.product(*[("A", "BL") if side[x] == "L" else ("BR", "C") for x in others]):
                src = dict(zip(others, states))
                src[p] = "BL"
                n_out = sum(1 for y in Lk if src[y] == outer)
                pred = src[b] == mov and n_out >= 1
                ks = tuple(sorted(src.items()))
                o = ks in obs
                res[("pred %s obs %s" % (pred, o))] += 1
                if pred:
                    res.setdefault("_comps", set()).add((key, p, b)) if False else None
                    COMPS.add((key[0], key[2], key[3], p, b))
                if pred and o:
                    res["dots as predicted" if (True in obs[ks]) == (n_out == 2) else "dots NOT as predicted"] += 1
                if pred != o:
                    bad.append((key, p, b, src))
    out("\nRule 8.4 (X(b)) test: %s" % dict(res))
    out("   components with a predicted X(b): %d: %s" % (len(COMPS), sorted(COMPS)))
    for kk, c in sorted(Counter((b[0], b[1], b[2]) for b in bad).items()):
        out("   mismatch %s p=%s b=%s: %d sources" % (kk[0], kk[1], kk[2], c))


def test_xy(allterms, cds, out=print):
    """
    Rule 8.5 (presence of X(y)): as in 8.4; y_in, y_out = inner / outer linker of (p, b) (depth in the
    stack of the source envelope).  X(y) = terms whose only exchange is (p, b) and whose only crossing
    strand is y.  Predicted: X(y_out) never; X(y_in) at v iff p = BL and y_in movable; dotted iff b is
    movable and y_out is on the outer side.
    """
    res = Counter()
    bad = []
    comps = set()
    by = defaultdict(list)
    for t in allterms:
        if t["kind"]["order"] == 1:
            by[(t["case"], t["nf"], t["step"], t["tgt_env"])].append(t)
    import itertools
    for key, terms in by.items():
        cd = cds[terms[0]["cdkey"]]
        if not hasattr(cd, "chain"):
            continue
        k = key[2]
        chain, nl = cd.chain[k]
        side = {x: ("L" if i < nl else "R") for i, x in enumerate(chain)}
        depth = {x: ((i + 1) if i < nl else (len(chain) - i)) for i, x in enumerate(chain)}
        p = terms[0]["movers"][0]
        for b in cd.partners(p):
            Lk = cd.linkers(p, b)
            if len(Lk) != 2 or any(side[y] != side[b] for y in Lk):
                continue
            sd = side[b]
            yin, yout = sorted(Lk, key=lambda z: depth[z])
            mov, outer = ("BR", "C") if sd == "R" else ("A", "A")
            obs = {yin: defaultdict(set), yout: defaultdict(set)}
            for t in terms:
                if t["exchanges"] == [tuple(sorted((p, b), key=lambda x: int(x[1:])))] and len(t["crossing"]) == 1 \
                        and t["crossing"][0] in (yin, yout):
                    obs[t["crossing"][0]][tuple(sorted(t["source"].items()))].add(bool(t["dots"]))
            res["X(y_out) terms observed"] += len(obs[yout])
            others = [x for x in cd.elems if x != p]
            for states in itertools.product(*[("A", "BL") if side[x] == "L" else ("BR", "C") for x in others]):
                src = dict(zip(others, states))
                src[p] = "BL"
                pred = src[yin] == mov
                ks = tuple(sorted(src.items()))
                o = ks in obs[yin]
                res["pred %s obs %s" % (pred, o)] += 1
                if pred:
                    comps.add((key[0], key[2], key[3], p, b, yin))
                if pred and o:
                    dp = src[b] == mov and src[yout] == outer
                    res["dots as predicted" if (True in obs[yin][ks]) == dp else "dots NOT as predicted"] += 1
                if pred != o:
                    bad.append((key, p, b, src))
    out("\nRule 8.5 (X(y)) test: %s" % dict(res))
    out("   components: %d: %s" % (len(comps), sorted(comps)))
    for kk, c in sorted(Counter((b[0], b[1], b[2]) for b in bad).items()):
        out("   mismatch %s p=%s b=%s: %d sources" % (kk[0], kk[1], kk[2], c))


def mono_div(a, b):
    out = dict(a)
    for x, e in b.items():
        out[x] = out.get(x, 0) - e
    return {x: e for x, e in out.items() if e}


def test_rule111(allterms, cds, out=print):
    """
    09 Rule 11.1 at every adjacent step whose moving colour occurs once in P: predicted terms (i), (ii)
    at every source, (iii y) exactly for the chain elements y (X-chain in J downwards, Y-chain in K'
    upwards, each next element adjacent in colour), with c_i / lambda (resp. c'_i / mu) given by the
    telescoping recursion; no exchange terms.  Compares with N; reports the differences.
    """
    by = defaultdict(list)
    for t in allterms:
        if t["kind"]["order"] == 1:
            by[(t["case"], t["step"], t["tgt_env"])].append(t)
    summary = Counter()
    for key, terms in sorted(by.items()):
        cd = cds[terms[0]["cdkey"]]
        p = terms[0]["movers"][0]
        c = cd.colour[p]
        if sum(1 for q in cd.elems if cd.colour[q] == c) != 1:
            continue
        Ik = set(terms[0]["source"])  # all elements
        J = set(cd.ideals[key[2]]) if key[2] in cd.ideals else None
        if J is None:
            continue
        Kp = set(cd.elems) - J - {p}
        red = getattr(cd, "red", None)

        def chain(S, down):
            ys, cur, ok = [], p, True
            while True:
                cand = [z for z in S if cd.adj(z, cur) and (((z, cur) in cd.less) if down else ((cur, z) in cd.less))
                        and z not in ys]
                if cur != p:
                    cand = [z for z in cand if ((z, cur) in cd.less if down else (cur, z) in cd.less)]
                if not cand:
                    return ys, ok
                if len(cand) > 1:
                    ok = False
                    # take the one closest to cur in the order
                cur = cand[0]
                ys.append(cur)
        xc, okx = chain(J, True)
        yc, oky = chain(Kp, False)
        # observed (iii q) set and exchange terms
        iii = defaultdict(set)
        exch = Counter()
        for t in terms:
            if t["exchanges"]:
                exch[" ".join("(%s,%s)" % e for e in t["exchanges"])] += 1
                continue
            if t["kind"]["p"] == "BL>BR":
                qs = [x for x in t["source"] if t["target_labels"][x] != t["source"][x] and x != p]
                if len(qs) == 1:
                    iii[qs[0]].add(tuple(sorted(t["params"].items())))
        lam = [t["params"] for t in terms if t["kind"]["p"] == "A>BR" and not t["kind"]["others"] and not t["exchanges"]]
        mu = [t["params"] for t in terms if t["kind"]["p"] == "BL>C" and not t["kind"]["others"] and not t["exchanges"]]
        pred = set(xc) | set(yc)
        obs = set(iii)
        # telescoping coefficients (ratios to lambda / mu), using t(y -> W) = u_k
        kL, kR = cd.red if hasattr(cd, "red") else (None, None)

        def tname(a, b):
            ca = cd.colour[a]
            if b == "WL":
                return "u_%d" % ca
            if b == "WR":
                return "u_%d" % ca
            return "t_%d_%d" % (ca, cd.colour[b])
        coeff_ok = True
        if lam and mu:
            for ch, base, endW in ((xc, lam[0], "WL"), (yc, mu[0], "WR")):
                prev, cur_ratio = p, {}
                for i, y in enumerate(ch):
                    nxt = ch[i + 1] if i + 1 < len(ch) else endW
                    r = dict(cur_ratio)
                    r[tname(y, prev)] = r.get(tname(y, prev), 0) + 1
                    r[tname(y, nxt)] = r.get(tname(y, nxt), 0) - 1
                    cur_ratio = {x: e for x, e in r.items() if e}
                    predicted = {x: e for x, e in Counter(dict(base)).items()}
                    for x, e in cur_ratio.items():
                        predicted[x] = predicted.get(x, 0) + e
                    predicted = tuple(sorted((x, e) for x, e in predicted.items() if e))
                    if y in iii and predicted not in iii[y]:
                        coeff_ok = False
                    prev = y
        status = "OK" if (pred == obs and not exch and coeff_ok) else "DIFFERS"
        summary[status] += 1
        out("  Rule 11.1 %-8s %s step %d -> S_%d (p=%s): chains X %s Y %s%s; (iii) observed %s; extra %s, missing %s;"
            " coefficients %s; exchange terms %s" % (status, key[0], key[1], key[2], p, xc, yc,
                                                    "" if okx and oky else " (chain not unique)", sorted(obs),
                                                    sorted(obs - pred), sorted(pred - obs), "ok" if coeff_ok else "DIFFER",
                                                    dict(exch) or "none"))
    out("Rule 11.1 summary: %s" % dict(summary))


if __name__ == "__main__":
    recs = load_all()
    allterms = []
    cds = {}
    for case, nf, r in recs:
        cd = case_data_from_record(r)
        if cd is not None:
            key = case + "#%d" % r["step"]
            cds[key] = cd
        else:
            if case not in cds:
                cds[case] = case_data(case)
            cd, key = cds[case], case
        if cd is None:
            continue
        for t in annotate(cd, r, case, nf):
            t["cdkey"] = key
            allterms.append(t)
    json.dump(allterms, open(os.path.join(HERE, "10_data", "annotated_terms.json"), "w"), indent=0)
    # coverage: kind -> instances
    cov = defaultdict(lambda: [set(), 0, Counter()])
    for t in allterms:
        ks = kind_str(t["kind"])
        cov[ks][0].add((t["case"], t["step"], t["tgt_env"]))
        cov[ks][1] += 1
        cov[ks][2][abs(int(t["coeff"])) if str(t["coeff"]).lstrip("-").isdigit() else t["coeff"]] += 1
    print("%d terms annotated from %d step records" % (len(allterms), len(recs)))
    print("%-110s %6s %6s %s" % ("kind", "comps", "terms", "|coeff|"))
    for ks, (inst, n, cc) in sorted(cov.items(), key=lambda kv: (-len(kv[1][0]), kv[0])):
        print("%-110s %6d %6d %s" % (ks[:110], len(inst), n, dict(cc)))
    tests(allterms, cds)
    test_iii_rule(allterms, cds)
    test_order2(allterms, cds)
    test_xb(allterms, cds)
    test_xy(allterms, cds)
    print("\nRule 11.1 (09) against N, unique-colour steps:")
    test_rule111(allterms, cds)
