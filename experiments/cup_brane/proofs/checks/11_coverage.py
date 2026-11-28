"""
Coverage table for 11 §2.3 from the logs (pure Python).

    python3 11_coverage.py
"""
import re, os
from collections import defaultdict, Counter
HERE = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(HERE, "11_logs")


def mult(w):
    return max(w.count(c) for c in set(w))


def parse(path, pat):
    out = {}
    if not os.path.exists(path):
        return out
    for line in open(path):
        m = re.match(r"(\w\d) red (\d) word (\d+): (.*)", line.strip())
        if m:
            out[(m.group(1), int(m.group(2)), m.group(3))] = m.group(4)
    return out


solve = parse(os.path.join(LOG, "solve_len6.log"), None)
for extra in ("solve_len6_first.log", "solve_A2_rest.log"):
    for k, v in parse(os.path.join(LOG, extra), None).items():
        if k not in solve or "TIMEOUT" in solve[k]:
            solve[k] = v
hchk = parse(os.path.join(LOG, "Hcheck_len6.log"), None)
tchk = parse(os.path.join(LOG, "transport_check_len6.log"), None)
words = [l.split() for l in open(os.path.join(HERE, "11_data", "list_len6.txt")) if l.strip()]
rows = defaultdict(Counter)
special = []
for t, n, r, w in words:
    key = (t + n, int(r), w)
    grp = (t + n, mult(w))
    rows[grp]["classes"] += 1
    s = solve.get(key)
    if s is None:
        rows[grp]["solve pending"] += 1
    elif "TIMEOUT" in s:
        rows[grp]["solve timeout"] += 1
    elif "ERROR" in s:
        rows[grp]["solve error"] += 1
    else:
        m = re.search(r"chain maps dim (\d+), null-homotopic (\d+)", s)
        dim, nh = int(m.group(1)), int(m.group(2))
        rows[grp]["solved"] += 1
        if dim - nh == 1:
            rows[grp]["dim mod htpy = 1"] += 1
        if nh == 0 and dim == 1:
            rows[grp]["unique outright"] += 1
        if nh:
            special.append((key, dim, nh))
        if "composite H chain map True" in s:
            rows[grp]["composite H ok"] += 1
        if "G from: composite H+" in s:
            rows[grp]["composite H+ used"] += 1
        if "diag = +-zeta_I True" in s:
            rows[grp]["diag zeta"] += 1
    h = hchk.get(key)
    if h:
        hs = re.search(r"H (\w+), H\+ (\w+)", h)
        if hs and "N" not in hs.group(2):
            rows[grp]["H+ every step"] += 1
        if hs and "N" not in hs.group(1):
            rows[grp]["H every step"] += 1
    tr = tchk.get(key)
    if tr:
        ts = re.search(r"transport steps OK: (\w+)", tr)
        if ts and "N" not in ts.group(1):
            rows[grp]["transport every step"] += 1
cols = ["classes", "solved", "unique outright", "dim mod htpy = 1", "composite H ok", "composite H+ used", "diag zeta",
        "solve timeout", "solve pending", "H every step", "H+ every step", "transport every step"]
print("| type, max mult | " + " | ".join(cols) + " |")
print("|" + "---|" * (len(cols) + 1))
tot = Counter()
for grp in sorted(rows):
    print("| {} {} | ".format(*grp) + " | ".join(str(rows[grp][c]) for c in cols) + " |")
    tot.update(rows[grp])
print("| total | " + " | ".join(str(tot[c]) for c in cols) + " |")
print()
print("classes with null-homotopic chain maps (dim, null-homotopic):")
for key, dim, nh in sorted(special):
    print("  {} red {} {}: {} / {}".format(key[0], key[1], key[2], dim, nh))
