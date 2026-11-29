"""
16 -- Task D: structure of the stored higher components (15's brane files) in one-stack terms.

For every component S_k -> S_m of order >= 2: the movers (J_k - J_m), and for every term: the region change of each
mover (A, B (= BL or BR), C at source / target) and the set of other elements that move or are exchanged, classified as
X (only elements of the left block J_m), Y (only of the right block P - J_k), mixed (both), none.
Pure python (reads the JSON term records).

    python3 16_higher.py 15_data/brane_A3_w2.json
"""
import sys
import json
import re
from collections import Counter, defaultdict

REG = {"A": "A", "BL": "B", "BR": "B", "C": "C"}


def parse_moves(s):
    out = {}
    for tok in s.split():
        m = re.match(r"(p\d+):(\w+)>(\w+)(?:\((p\d+)\))?", tok)
        if m:
            out[m.group(1)] = (m.group(2), m.group(3), m.group(4))
    return out


def analyse(path):
    raw = json.load(open(path))
    ideals = {int(k): set(v) for k, v in raw["ideals"].items()}
    elems = [q for q, _ in raw["elements"]]
    rows = []
    for key, rec in sorted(raw["components"].items(), key=lambda kv: [int(z) for z in kv[0].split("->")]):
        if not rec.get("terms_list") or rec.get("order", 1) < 2:
            continue
        k, m = [int(z) for z in key.split("->")]
        movers = sorted(ideals[k] - ideals[m], key=lambda q: int(q[1:]))
        left = ideals[m]
        right = set(elems) - ideals[k]
        pat = Counter()
        cls = Counter()
        for t in rec["terms_list"]:
            src, tgt = t["source"], t["target"]
            sig = t.get("sigma", {})
            mv = tuple("%s%s" % (REG[src[q]], REG[tgt[sig.get(q, q)]]) for q in movers)
            others = set()
            for q in elems:
                if q in movers:
                    continue
                e = sig.get(q, q)
                if e != q or src[q] != tgt[e]:
                    others.add(q)
            exch_mover = any(sig.get(q, q) != q for q in movers)
            if not others:
                c = "none"
            elif others <= left:
                c = "X"
            elif others <= right:
                c = "Y"
            else:
                c = "mixed"
            pat[mv] += 1
            cls[(c, exch_mover)] += 1
        rows.append((key, rec.get("order"), movers, rec.get("root"), len(rec["terms_list"]), dict(pat), dict(cls)))
    return rows


UPR = {"A": 0, "BL": 1, "BR": 2, "C": 3}


def motif(path):
    """non-root components: count the terms with exactly one exchanged twin pair whose two linkers both move up and no
    other non-mover element moving (the shape of the linker-gauge homotopy of 14 section 3.3)"""
    raw = json.load(open(path))
    from degree_model import edges as dynkin_edges
    E = dynkin_edges(list(raw["cartan"]))
    col = {q: c for q, c in raw["elements"]}
    less = {tuple(x) for x in raw["less"]}
    adj = lambda c1, c2: frozenset((c1, c2)) in E
    out = []
    for key, c in sorted(raw["components"].items()):
        if not (c.get("terms_list") and c.get("root") is False):
            continue
        ok = 0
        for t in c["terms_list"]:
            sig = t.get("sigma", {})
            pairs = {frozenset((x, y)) for x, y in sig.items() if sig.get(y) == x and x != y}
            if len(pairs) != 1:
                continue
            (pr,) = pairs
            y, b = sorted(pr, key=lambda q: int(q[1:]))
            lk = [z for z in col if (y, z) in less and (z, b) in less and adj(col[z], col[y])]
            src, tgt = t["source"], t["target"]
            raised = all(UPR[tgt[z]] > UPR[src[z]] for z in lk)
            passive = all(q in c["movers"] or q in lk or q in pr or src[q] == tgt[sig.get(q, q)] for q in col)
            if len(lk) == 2 and raised and passive:
                ok += 1
        # relaxed motif: some exchanged twin pair with both linkers moving up; other exchanged twin pairs allowed
        # (attached swaps); every other non-mover element passive or a member/linker of an exchanged pair
        ok2 = 0
        for t in c["terms_list"]:
            sig = t.get("sigma", {})
            pairs = {frozenset((x, y)) for x, y in sig.items() if sig.get(y) == x and x != y}
            if not pairs or any(sig.get(sig[x]) != x for x in sig if sig[x] != x):
                continue
            src, tgt = t["source"], t["target"]
            good, touched = False, set()
            for pr in pairs:
                y, b = sorted(pr, key=lambda q: int(q[1:]))
                lk = [z for z in col if (y, z) in less and (z, b) in less and adj(col[z], col[y])]
                touched |= set(lk) | set(pr)
                if len(lk) == 2 and all(UPR[tgt[z]] > UPR[src[z]] for z in lk):
                    good = True
            passive = all(q in c["movers"] or q in touched or src[q] == tgt[sig.get(q, q)] for q in col)
            if good and passive:
                ok2 += 1
        out.append((key, c["order"], len(c["terms_list"]), ok, ok2))
        print("  non-root %s order %d: %d terms, %d with the gauge motif, %d with the gauge motif up to attached swaps" % (
            key, c["order"], len(c["terms_list"]), ok, ok2))
    return out


if __name__ == "__main__":
    if sys.argv[1] == "--motif":
        sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", ".."))
        for path in sys.argv[2:]:
            print("==", path)
            motif(path)
        sys.exit(0)
    for path in sys.argv[1:]:
        print("==", path)
        tot = Counter()
        for key, order, movers, root, n, pat, cls in analyse(path):
            print("  %-6s order %d movers %s root %s terms %d" % (key, order, movers, root, n))
            print("        mover regions: %s" % sorted(pat.items(), key=lambda kv: -kv[1]))
            print("        other moves (class, mover exchanged): %s" % sorted(cls.items(), key=lambda kv: -kv[1]))
            for (c, e), v in cls.items():
                tot[(order, c)] += v
        print("  TOTAL by (order, class of the other moves):", dict(sorted(tot.items())))
