"""
R27 -- Observation 27.5' (supports of canonical basis elements in the pure tensors P_lambda) from the referee's own
canonical basis (R27_logs/cb_CASE.json): unique max / min weight of every support, and
#{b : max supp = lambda1, min supp = lambda2} = P(lambda1 - lambda2).
    sage -python R27_support.py CASE
"""
import sys, os, json, importlib.util
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("cb", os.path.join(HERE, "R27_cb.py"))
CB = importlib.util.module_from_spec(spec); spec.loader.exec_module(CB)
case = sys.argv[1]
S = CB.Setup(case)
d = json.load(open(os.path.join(HERE, "R27_logs", "cb_%s.json" % case)))
env = {int(a): ds for a, ds in d["env"].items()}
dep = S.V.d
geq = lambda a, b: all(x <= y for x, y in zip(dep[a], dep[b]))      # lambda_a >= lambda_b
bad = 0
cnt = Counter()
for k in range(d["dim"]):
    sup = [a for a in env if env[a][k]]
    mx = [a for a in sup if all(geq(a, b) for b in sup)]
    mn = [a for a in sup if all(geq(b, a) for b in sup)]
    if len(mx) != 1 or len(mn) != 1:
        bad += 1
        continue
    cnt[(mx[0], mn[0])] += 1
pairs = [(a, b) for a in env for b in env if geq(a, b)]
ok = sum(1 for (a, b) in pairs if cnt[(a, b)] == S.kostant(tuple(y - x for x, y in zip(dep[a], dep[b]))))
print("%s: canonical basis elements without unique max/min support: %d; pairs lambda1 >= lambda2 with "
      "#{b} = P(lambda1 - lambda2): %d / %d; elements counted %d / %d"
      % (case, bad, ok, len(pairs), sum(cnt.values()), d["dim"]))
