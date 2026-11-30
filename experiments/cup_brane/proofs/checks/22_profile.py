"""
22 -- Round 2 diagnostics: where do the time and the memory of a lift go?  (proofs/22_pipeline.md, Round 2)

    sage -python 22_profile.py TYPE RANK NODE --edges k->m [--bound M] [--max-vertices N] [--stop-gb G]
                               [--skip-env-check] [--jsonl FILE] [--clear-every N] [--lead] [--cache-entries N] [--dump DIR MIN]

Runs the pipeline (22_brane.Brane) up to the module maps, then the per-vertex lift of the selected pairs SERIALLY,
recording for every source vertex U:
  |U|, wall time split (right-hand side / degree pieces / columns / solve), number of right-hand-side coordinates,
  number of target vertices (all, "near"), unknowns and rows of every tier tried, which tier succeeded, the number of
  klrw products, the resident memory after the vertex, and the sizes of every cache that can grow:
    klrw  KLRW.product_on_basis (cached_method on the algebra; cleared by KLRW.clear_cache),
          KLRW.right_base_action._act_on_bases_ (cached_method on the dot action; NOT cleared by KLRW.clear_cache),
          KLRW.braid_degree,
    ours  20_modmaps.Space._piece (degree pieces), Brane._colcache (columns psi_b * d_m(U2)), Brane._bpiece,
          Env._d (envelope differentials), Env._tcache.
One JSON line per vertex goes to --jsonl (default 22_logs/profile_<tag>.jsonl).  --stop-gb stops the run cleanly
(writing a final record) when the resident memory exceeds G GB; --max-vertices after N solved vertices.
"""
import os
import sys
import json
import time
import importlib
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
BR = importlib.import_module("22_brane")


def rss_gb():
    try:
        return int(subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())], capture_output=True, text=True,
                                  timeout=10).stdout.strip() or 0) / 1048576.0
    except Exception:
        return -1.0


def cache_len(cm):
    try:
        return len(cm.cache)
    except Exception:
        return -1


def cache_sizes(B):
    K = B.K
    out = dict(
        product_on_basis=cache_len(K.product_on_basis),
        act_on_bases=cache_len(K.right_base_action._act_on_bases_),
        braid_degree=cache_len(K.braid_degree),
        pieces=len(B.sp._piece), piece_elems=sum(len(v) for v in B.sp._piece.values()),
        colcache=len(B._colcache), colcache_entries=sum(len(v) for v in B._colcache.values()),
        bpiece=len(B._bpiece), bpiece_elems=sum(len(v) for v in B._bpiece.values()), env_d=sum(len(e._d) for e in B.env.values()),
        env_tcache=sum(len(e._tcache) for e in B.env.values()),
    )
    # total number of terms stored in klrw's product cache and dot-action cache (a proxy for their memory)
    try:
        out["product_terms"] = sum(len(v) for v in K.product_on_basis.cache.values())
    except Exception:
        out["product_terms"] = -1
    try:
        out["act_terms"] = sum(len(v) for v in K.right_base_action._act_on_bases_.cache.values())
    except Exception:
        out["act_terms"] = -1
    return out


class Stop(Exception):
    pass


def main(argv):
    t, rank, node = argv[0], int(argv[1]), int(argv[2])
    a = argv[3:]
    edges, bound, maxv, stop_gb, skip_env, jl, clear_every = None, 4, None, 1.8, False, None, 0
    lead, centries, dump = False, 10 ** 12, None
    i = 0
    while i < len(a):
        o = a[i]
        if o == "--edges":
            edges = [tuple(int(z) for z in e.split("->")) for e in a[i + 1].split(",")]; i += 2
        elif o == "--bound":
            bound = int(a[i + 1]); i += 2
        elif o == "--max-vertices":
            maxv = int(a[i + 1]); i += 2
        elif o == "--stop-gb":
            stop_gb = float(a[i + 1]); i += 2
        elif o == "--skip-env-check":
            skip_env = True; i += 1
        elif o == "--jsonl":
            jl = a[i + 1]; i += 2
        elif o == "--lead":
            lead = True; i += 1
        elif o == "--dump":
            dump = (a[i + 1], int(a[i + 2])); i += 3
        elif o == "--cache-entries":
            centries = int(a[i + 1]); i += 2
        elif o == "--clear-every":
            clear_every = int(a[i + 1]); i += 2
        else:
            raise SystemExit("unknown option " + o)
    T0 = time.time()
    B = BR.Brane(t, rank, node)
    B.bound = bound
    B.only_edges = set(edges)
    B.max_order = 1
    B.mem_limit_gb = 1e9          # no cache clearing by the pipeline's guard: we want to see the growth
    B.lead = lead
    if dump:
        os.makedirs(dump[0], exist_ok=True)
        B.dump_dir, B.dump_min = dump
    B.cache_entries = centries    # default: unbounded (to see the growth); 22_brane's default is 300000
    tag = B.tag + "_edges_" + "_".join("%d-%d" % e for e in sorted(edges))
    jl = jl or os.path.join(HERE, "22_logs", "profile_%s.jsonl" % tag)
    fh = open(jl, "w")
    B.report_setup()
    if not skip_env:
        B.check_envelopes(None if 2 ** B.N <= 512 else 64)
    B.module_maps()
    BR.log("   setup done [%.0fs, rss %.2f GB]; caches %s" % (time.time() - T0, rss_gb(), cache_sizes(B)))

    # ---- instrumentation
    orig_solve = B._solve_at
    cur = {}

    def solve_wrap(k, m, n, U, rhs, U2s, low=None, allowed=None):
        s0 = dict(B.stats)
        t1 = time.time()
        res = orig_solve(k, m, n, U, rhs, U2s, low, allowed)
        cur.setdefault("tiers", []).append(dict(
            low=low, lead=allowed is not None, rhs=len(rhs), targets=len(U2s), unknowns=B.stats["_last_unknowns"],
            rows=None, ok=res is not None, secs=round(time.time() - t1, 2),
            col_products=B.stats["col_products"] - s0.get("col_products", 0),
            t_piece=round(B.stats["t_piece"] - s0.get("t_piece", 0), 2),
            t_cols=round(B.stats["t_cols"] - s0.get("t_cols", 0), 2),
            t_solve=round(B.stats["t_solve"] - s0.get("t_solve", 0), 2)))
        return res

    B._solve_at = solve_wrap
    orig_vertex = B._vertex
    count = dict(n=0, solved=0)

    def vertex_wrap(k, m, n, U, G, mids):
        cur.clear()
        s0 = dict(B.stats)
        t1 = time.time()
        row = orig_vertex(k, m, n, U, G, mids)
        dt = time.time() - t1
        count["n"] += 1
        rec = dict(i=count["n"], pair=[k, m], U=sorted(U), h=len(U), secs=round(dt, 2),
                   t_rhs=round(B.stats["t_rhs"] - s0.get("t_rhs", 0), 2),
                   zero_rhs=B.stats["zero_rhs"] - s0.get("zero_rhs", 0),
                   tiers=cur.get("tiers", []), row_terms=sum(len(list(x)) for x in (row or {}).values()),
                   row_targets=len(row or {}), rss=round(rss_gb(), 3), elapsed=round(time.time() - T0, 1))
        if count["n"] % 8 == 0 or dt > 5 or rec["rss"] > stop_gb:
            rec["caches"] = cache_sizes(B)
        fh.write(json.dumps(rec) + "\n")
        fh.flush()
        if rec["tiers"]:
            count["solved"] += 1
        if clear_every and count["n"] % clear_every == 0:
            B.K.clear_cache(verbose=False)
            B.K.right_base_action._act_on_bases_.clear_cache()
        if rec["rss"] > stop_gb:
            raise Stop("rss %.2f GB > %.2f GB" % (rec["rss"], stop_gb))
        if maxv is not None and count["solved"] >= maxv:
            raise Stop("%d solved vertices" % maxv)
        return row

    B._vertex = vertex_wrap
    try:
        B.lift(1)
        BR.log("   lift complete [%.0fs, rss %.2f GB]" % (time.time() - T0, rss_gb()))
        status = "complete"
    except Stop as e:
        BR.log("   STOPPED: %s after %d vertices [%.0fs]" % (e, count["n"], time.time() - T0))
        status = "stopped: %s" % e
    fin = dict(final=True, status=status, vertices=count["n"], solved=count["solved"], rss=rss_gb(),
               elapsed=round(time.time() - T0, 1), caches=cache_sizes(B), stats={a: v for a, v in B.stats.items()})
    fh.write(json.dumps(fin, default=str) + "\n")
    fh.close()
    BR.log("   final: %s" % json.dumps(fin, default=str))


if __name__ == "__main__":
    main(sys.argv[1:])
