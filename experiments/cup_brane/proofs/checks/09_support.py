"""
09 §6: which components S_k -> S_m of the glued complex are non-zero, in terms of the skew set
J_k - J_m of the minuscule poset.  Pure Python (dumps).

    python3 proofs/checks/09_support.py A3_w2 A4_w2 D4_w1 A5_w1
"""
import sys, os, json
from collections import Counter, defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "glue")); sys.path.insert(0, ROOT)
os.chdir(ROOT)
import poset_table as PT
from degree_model import edges as dynkin_edges


def run(case):
    d, elems, colour, rows = PT.load(case, False)
    E = dynkin_edges(d["cartan_type"])
    envs = d["envelopes"]
    canon, cnt = [], Counter()
    for c in envs[-1]["left_word"] + envs[-1]["right_word"]:
        cnt[c] += 1; canon.append((c, cnt[c]))
    name = {x: "p%d" % (i + 1) for i, x in enumerate(canon)}
    ideal = {}
    for e in envs:
        cnt = Counter(); J = set()
        for c in e["left_word"]:
            cnt[c] += 1; J.add(name[(c, cnt[c])])
        ideal[e["index"]] = frozenset(J)
    # cover relations of the poset: p < q covering if adjacent colours and p below q
    below = {p: {q for q in elems if q != p and all(q in J for J in ideal.values() if p in J)} for p in elems}
    cover = {(q, p) for p in elems for q in below[p] if not any(q in below[r] for r in below[p])}
    terms = Counter((r["src_env"], r["tgt_env"]) for r in rows if r["src_env"] != r["tgt_env"])
    out = []
    for k in ideal:
        for m in ideal:
            if not ideal[m] < ideal[k]:
                continue
            S = ideal[k] - ideal[m]
            # connected (via covers inside S)?
            comp = {next(iter(S))}
            ch = True
            while ch:
                ch = False
                for (a, b) in cover:
                    if (a in comp) != (b in comp) and a in S and b in S:
                        comp |= {a, b}; ch = True
            connected = comp == S
            # 2x2 "square": a < b, a < c, b < d, c < d all covers inside S with b != c
            square = any((a, b) in cover and (a, c) in cover and (b, dd) in cover and (c, dd) in cover
                         for a in S for b in S for c in S for dd in S if b != c)
            colours = Counter(colour[p] for p in S)
            out.append((k, m, sorted(S, key=lambda x: int(x[1:])), terms.get((k, m), 0), connected, square,
                        max(colours.values())))
    return out


if __name__ == "__main__":
    for case in sys.argv[1:]:
        res = run(case)
        print("case", case)
        stat = Counter()
        for k, m, S, n, conn, sq, mult in res:
            ribbon = conn and not sq
            stat[(ribbon, n > 0)] += 1
            if ribbon != (n > 0) or len(S) >= 2:
                print("   S_%d -> S_%d  %-24s terms %4d  connected %-5s square %-5s max colour mult %d  %s" % (
                    k, m, " ".join(S), n, conn, sq, mult, "" if ribbon == (n > 0) else "<-- exception"))
        print("  (ribbon, nonzero): count", dict(stat))
