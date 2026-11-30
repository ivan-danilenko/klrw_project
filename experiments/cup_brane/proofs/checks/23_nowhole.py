"""23, round 6 -- geometry of the 117 sl_6 omega_3 types without a whole state (front 26): singularity kinds, smoothness at
p_min / p_max, smooth ones by (dim, number of fixed points), T-curves by root height.   python3 23_nowhole.py"""
import json
from collections import Counter
M = json.load(open('23_data/map26_A5_w3.json'))
G = json.load(open('23_data/gr36_components.json'))['comps']
mt = json.load(open('23_data/gr36_match.json'))
L = json.load(open('23_data/gr36_singfactors.json'))['pairs']
t2c = {int(t): c for t, c in mt['match'].items()}
loc = {(r['comp'], r['point']): r for r in L}
def kind(ci, p):
    if p in G[ci]['smooth_at']: return 'sm'
    f = loc[(ci, p)]['factors'][0]
    return '%d,%d,%s' % (len(f['vars']), f['dim'], ''.join(map(str, f['degrees'])))
def bru(S, T): return all(a <= b for a, b in zip(sorted(S), sorted(T)))
stats = Counter()
for u, tid in M['U_to_tid'].items():
    ci = t2c[tid]; c = G[ci]
    whole = M['members'][int(u)] is not None
    F = c['fixed']
    pmin = [p for p in F if all(bru(p, q) for q in F)][0]
    pmax = c['cell']
    sing = [kind(ci, p) for p in F if p not in c['smooth_at']]
    key = (whole, kind(ci, pmin) == 'sm', kind(ci, pmax) == 'sm')
    stats[key] += 1
for k, v in sorted(stats.items()): print(k, v)
st2 = Counter()
for u, tid in M['U_to_tid'].items():
    ci = t2c[tid]; c = G[ci]
    whole = M['members'][int(u)] is not None
    ks = sorted(set(kind(ci, p) for p in c['fixed']))
    st2[(whole, tuple(k for k in ks if k != 'sm'))] += 1
for k, v in sorted(st2.items(), key=lambda x: str(x)): print(k, v)
print('---- smooth components without whole state')
cnt = Counter()
for u, tid in M['U_to_tid'].items():
    ci = t2c[tid]; c = G[ci]
    whole = M['members'][int(u)] is not None
    if not whole and len(c['smooth_at']) == len(c['fixed']):
        cnt[(c['dimK'], len(c['fixed']))] += 1
        if cnt[(c['dimK'], len(c['fixed']))] <= 2:
            print(c['dimK'], c['fixed'], c['K'][:6], M['combinations'][int(u)][:3])
print(sorted(cnt.items()))
cnt2 = Counter()
for u, tid in M['U_to_tid'].items():
    ci = t2c[tid]; c = G[ci]
    whole = M['members'][int(u)] is not None
    if whole and len(c['smooth_at']) == len(c['fixed']):
        cnt2[(c['dimK'], len(c['fixed']))] += 1
print('smooth with whole', sorted(cnt2.items()))
print('---- curves by height')
ch = Counter()
for u, tid in M['U_to_tid'].items():
    ci = t2c[tid]; c = G[ci]
    if c['dimK'] != 1: continue
    whole = M['members'][int(u)] is not None
    p, q = c['fixed']
    a = (set(p) - set(q)).pop(); b = (set(q) - set(p)).pop()
    common = sorted(set(p) & set(q))
    between = [x for x in common if min(int(a), int(b)) < int(x) < max(int(a), int(b))]
    ch[(whole, abs(int(a) - int(b)), len(between))] += 1
for k, v in sorted(ch.items()): print(k, v)
