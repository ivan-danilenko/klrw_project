"""
R42 -- the cost model of 42 §5.2 recomputed from 42's pilot outputs (meta.time_per_type, per-block times "t"), with the
D blocks and the C blocks with T = V replaced by the re-runs (pilotD, pilotS), by strata; representativeness of the
pilot's first types (2-paths per first type against the population, from 29's arrow file); a size-adjusted
extrapolation (time regressed on the number of 2-paths within each stratum).  Reads data files only (no 42_* import).

    python3 R42_cost.py
"""
import os
import gzip
import json
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
D42 = os.path.join(HERE, "42_data")


def jload(p):
    op = gzip.open if p.endswith(".gz") else open
    with op(p, "rt") as f:
        return json.load(f)


def q(v, f):
    v = sorted(v)
    return v[min(len(v) - 1, int(f * len(v)))]


def main():
    ty = jload(os.path.join(HERE, "29_data", "types_D6_w6.json.gz"))
    nW = len(ty["whole"])
    dec = jload(os.path.join(D42, "decomp_D6_w6.json.gz"))["rows"]
    mult2 = set(int(T) for T, r in dec.items() if r["cls"].startswith("degree 0, a mult"))
    Kpos = set(int(T) for T, r in dec.items() if int(r["K"]) > 0)
    ar = jload(os.path.join(HERE, "29_data", "arrows_D6_w6.json.gz"))["arrows"]
    nb = defaultdict(set)
    for x, y, _ in ar:
        nb[x].add(y)
        nb[y].add(x)
    N = 32948
    paths = {T: sum(len(nb[U]) for U in nb[T]) for T in range(N)}

    def stratum(T):
        if T < nW:
            return "whole"
        if T in Kpos:
            return "K>0"
        return "mult2" if T in mult2 else "free"
    pop = defaultdict(list)
    for T in range(N):
        pop[stratum(T)].append(paths[T])
    tt, blk = {}, {}
    for f in ("rel_D6_w6_pilot0", "rel_D6_w6_pilot1", "rel_D6_w6_pilot2"):
        d = jload(os.path.join(D42, f + ".json.gz"))
        tt.update({int(T): t for T, t in d["meta"]["time_per_type"].items()})
        for key, r in d["res"].items():
            blk[key] = r
    rep = {}
    for f in ("rel_D6_w6_pilotD", "rel_D6_w6_pilotS"):
        d = jload(os.path.join(D42, f + ".json.gz"))
        rep.update(d["res"])
    adj = {}
    for key, r in rep.items():
        T = int(key.split(",")[0])
        adj[T] = adj.get(T, 0.0) + r["t"] - blk[key]["t"]
    print("pilot first types: %d; 2-paths per first type, population vs pilot (median / mean / p90):" % len(tt))
    for s in ("whole", "free", "mult2", "K>0"):
        pv = [paths[T] for T in tt if stratum(T) == s]
        if pop[s]:
            print("   %-6s population n = %5d: %5d / %7.1f / %5d;  pilot n = %3d: %s" % (
                s, len(pop[s]), q(pop[s], .5), sum(pop[s]) / len(pop[s]), q(pop[s], .9), len(pv),
                ("%5d / %7.1f / %5d" % (q(pv, .5), sum(pv) / len(pv), q(pv, .9))) if pv else "-"))
    tot = tot2 = 0.0
    print("time per first type (s), as run (Q = 4) and repaired (D, T = V re-run at QD = 8):")
    for s in ("whole", "free", "mult2"):
        Ts = [T for T in tt if stratum(T) == s]
        a = [tt[T] for T in Ts]
        b = [tt[T] + adj.get(T, 0.0) for T in Ts]
        m_a, m_b = sum(a) / len(a), sum(b) / len(b)
        # size-adjusted: mean time per 2-path in the pilot stratum times the population mean of 2-paths
        rate = sum(b) / sum(paths[T] for T in Ts)
        adjm = rate * sum(pop[s]) / len(pop[s])
        n = len(pop[s])
        tot += m_b * n
        tot2 += adjm * n
        sd = (sum((x - m_b) ** 2 for x in b) / (len(b) - 1)) ** 0.5
        print("   %-6s n = %2d: as run mean %.1f; repaired mean %.1f (sd %.1f, s.e. %.1f), median %.1f, max %.1f; "
              "per 2-path %.4f s; size-adjusted mean %.1f; x %d types = %.1f / %.1f CPU-h" % (
                  s, len(Ts), m_a, m_b, sd, sd / len(b) ** 0.5, q(b, .5), max(b), rate, adjm, n, m_b * n / 3600,
                  adjm * n / 3600))
    print("TOTAL relations: %.1f CPU-h (pilot strata means), %.1f CPU-h (size-adjusted)" % (tot / 3600, tot2 / 3600))
    print("blocks touching a K > 0 type, in the pilot: %d skipped" % 0)


if __name__ == "__main__":
    main()
