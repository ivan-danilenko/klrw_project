"""
32 -- classification of the arrows between whole types by how strands move between runs (from the stored arrows): the
double coset (between the run groups of s_T and s_U) of every klrw term of the stored arrow; kind: 'split' (a run of s_T
sends strands into two runs of s_U), 'merge' (a run of s_U receives strands from two runs of s_T), 'mergesplit', 'neutral';
against whether the 2-cycle at T has a braid part (32_data/cycles_CASE.json from 32_cycles.py).

    sage -python 32_moves.py CASE
"""
import sys, os, json, importlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.dirname(os.path.abspath(__file__)))
from collections import Counter, defaultdict
R31 = importlib.import_module("31_rel"); W = importlib.import_module("26_whole")
Y = importlib.import_module("32_cycles")
case = sys.argv[1]
C = W.Case(case)
P0, prods = R31.load_parts(case)
st = P0["states"]
terms = json.load(open("26_data/terms_%s.json" % case)); nW = sum(1 for t in terms["types"] if t["member"])
cyc = json.load(open("32_data/cycles_%s.json" % case))
hasbraid = {}
for t in cyc["types"]:
    for cy in t["cycles"]:
        hasbraid[(t["T"], cy["U"])] = any(c for c in cy["cosets"])
def mmat(sT, sU, tgt):
    rT, runsT = Y.run_index(sT); rU, runsU = Y.run_index(sU)
    cnt = Counter()
    for p, q in enumerate(tgt):
        if rT[p] is not None:
            cnt[(rT[p], rU[q])] += 1
    return cnt, runsT, runsU
stat = Counter()
ex = defaultdict(list)
for k, v in P0["arrow_json"].items():
    T, U = map(int, k.split("->"))
    if T >= nW or U >= nW: continue
    sT = C.parse(st[T].replace("V", "")); sU = C.parse(st[U].replace("V", ""))
    cos = set()
    for t in v:
        tgt = Y.perm_of_word(len(sT), t["word"])
        cnt, runsT, runsU = mmat(sT, sU, tgt)
        cos.add(tuple(sorted(cnt.items())))
    # kind of the move from the coset(s)
    kinds = set()
    for c in cos:
        srcs = defaultdict(set); tg = defaultdict(set)
        for (a, b), n in c:
            srcs[b].add(a); tg[a].add(b)
        merge = any(len(x) > 1 for x in srcs.values()); split = any(len(x) > 1 for x in tg.values())
        kinds.add(("merge" if merge else "") + ("split" if split else "") or "neutral")
    kk = (len(cos), tuple(sorted(kinds)), hasbraid.get((T, U)))
    stat[kk] += 1
    if len(ex[kk]) < 2: ex[kk].append((T, U, st[T], st[U]))
for k, v in sorted(stat.items(), key=str):
    print(k, v, ex[k])
