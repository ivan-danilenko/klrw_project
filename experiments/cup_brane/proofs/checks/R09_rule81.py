"""
R09 referee: independent recount of 10's Rule 8.1 ((i) at every source with p = A, (ii) at every source
with p = BL, one monomial, coefficient +-1) on the stored N-representatives, and of the Xin5 / Xout5
condition dimensions stored in the records.  Pure Python, read-only on 10_data/.

    python3 R09_rule81.py
"""
import os, json, glob, re
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "10_data")

LOWER = {"A": "L", "BL": "L", "BR": "R", "C": "R"}


def parse_moves(s):
    out = []
    for tok in s.split():
        m = re.match(r"(p\d+):(A|BL|BR|C)>(A|BL|BR|C)(?:\((p\d+)\))?$", tok)
        assert m, tok
        out.append((m.group(1), m.group(2), m.group(3), m.group(4) or m.group(1)))
    return out


def parse_source(s):
    return dict(tok.split("=") for tok in s.split())


def records():
    out = []
    D = json.load(open(os.path.join(DATA, "batch_A3_w2_nfin5.json")))
    out += [("A3_w2 full", r) for r in D["steps"]]
    D = json.load(open(os.path.join(DATA, "batch_D4_w1_nfin5.json")))
    out += [("D4_w1 full", r) for r in D["steps"]]
    for f in sorted(glob.glob(os.path.join(DATA, "local_A4_w2_*.json"))):
        r = json.load(open(f))
        out.append(("A4_w2 local", r))
    # D4_w3: tree record where it exists, else klrw-built record
    have = {}
    for f in sorted(glob.glob(os.path.join(DATA, "local2_D4_w3_*.json"))):
        r = json.load(open(f))
        tree = "_tree_" in f
        k = r["step"]
        if k not in have or tree:
            have[k] = ("D4_w3 local2" + (" tree" if tree else ""), r)
    out += [have[k] for k in sorted(have)]
    return out


def main():
    total = 0
    ok = 0
    per_case = defaultdict(lambda: [0, 0])
    for name, r in records():
        if r.get("chosen") != "(b1)+Xin5":
            print("  skip (not N):", name, r["step"], r.get("chosen"))
            continue
        comps = defaultdict(list)
        for t in r["rep_terms"]:
            comps[t["tgt_env"]].append(t)
        for tgt, terms in sorted(comps.items()):
            # movers: elements whose side changes (left stack -> right stack) in a term
            # movers = LABELS (elements) in the left stack at the source and in the right stack at the
            # target (label of a slot = the element whose slot it is; exchanges move strands, not labels)
            def label_movers(t):
                src = parse_source(t["source"])
                tgt = dict(src)
                for (q, a, b, e) in parse_moves(t["moves"]):
                    tgt[e] = b
                return set(q for q in src if LOWER[src[q]] == "L" and LOWER[tgt[q]] == "R")
            movers = set()
            nm = set()
            for t in terms:
                mv = label_movers(t)
                movers |= mv
                nm.add(len(mv))
            if nm != {1}:
                continue
            assert len(movers) == 1, (name, r["step"], tgt, movers)
            p = movers.pop()
            srcs = set(t["source"] for t in terms)
            # all sources of the step: from src_eps patterns of the record (all sources appearing anywhere)
            allsrc = set(t["source"] for t in r["rep_terms"])
            srcA = [s for s in allsrc if parse_source(s)[p] == "A"]
            srcB = [s for s in allsrc if parse_source(s)[p] == "BL"]
            def find(kind):
                mons, coeffs, hit = set(), set(), set()
                for t in terms:
                    mv = parse_moves(t["moves"])
                    if kind == "i" and mv == [(p, "A", "BR", p)] and not t["dots"]:
                        hit.add(t["source"]); mons.add(json.dumps(t["params"], sort_keys=True)); coeffs.add(abs(int(t["coeff"])))
                    if kind == "ii" and mv == [(p, "BL", "C", p)] and not t["dots"]:
                        hit.add(t["source"]); mons.add(json.dumps(t["params"], sort_keys=True)); coeffs.add(abs(int(t["coeff"])))
                return hit, mons, coeffs
            hi, mi, ci = find("i")
            hii, mii, cii = find("ii")
            good = (set(srcA) <= hi and set(srcB) <= hii and len(mi) == 1 and len(mii) == 1 and ci == {1} and cii == {1})
            total += 1
            ok += good
            per_case[name.split()[0]][0] += 1
            per_case[name.split()[0]][1] += good
            print("  %-18s step %d -> S_%d  p=%s  (i) %d/%d sources  (ii) %d/%d  monomials %d,%d  |coeff| %s,%s  %s" % (
                name, r["step"], tgt, p, len(hi & set(srcA)), len(srcA), len(hii & set(srcB)), len(srcB), len(mi), len(mii),
                sorted(ci), sorted(cii), "OK" if good else "FAIL"))
    print("Rule 8.1: %d / %d adjacent components; per case %s" % (ok, total, dict(per_case)))
    print("\nstored condition dimensions (None = no representative):")
    for f in sorted(glob.glob(os.path.join(DATA, "local*_*.json"))):
        r = json.load(open(f))
        c = r.get("conditions", {})
        if "(b1)+Xout5" in c or "(b1)+Xin5" in c:
            print("  %-28s step %s  Xin5 %s  Xout5 %s  chosen %s" % (os.path.basename(f), r["step"], c.get("(b1)+Xin5", "-"), c.get("(b1)+Xout5", "-"), r.get("chosen")))
    for f in sorted(glob.glob(os.path.join(DATA, "batch_*_nf*5.json"))):
        D = json.load(open(f))
        for r in D["steps"]:
            c = r.get("conditions", {})
            print("  %-28s step %s  Xin5 %s  Xout5 %s  chosen %s" % (os.path.basename(f), r["step"], c.get("(b1)+Xin5", "-"), c.get("(b1)+Xout5", "-"), r.get("chosen")))


if __name__ == "__main__":
    main()
