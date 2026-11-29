"""
22 -- the scale table of 22_pipeline.md section 2 from the run summaries 22_data/summary_*.json.

    python3 22_table.py [TAG ...]
"""
import os
import sys
import json
import glob

HERE = os.path.dirname(os.path.abspath(__file__))


def fmt_time(s):
    if s is None:
        return "-"
    s = float(s)
    return "%.0f s" % s if s < 120 else ("%.1f min" % (s / 60) if s < 7200 else "%.1f h" % (s / 3600))


def row(S):
    st = S.get("stats", {})
    scope = []
    if S.get("max_order") is not None:
        scope.append("order <= %s" % S["max_order"])
    if S.get("edges"):
        scope.append("edges %s" % ",".join("%d->%d" % tuple(e) for e in S["edges"]))
    if S.get("piece") is not None:
        scope.append("total degree <= %s" % S["piece"])
    lv = [k for k in ("levels",) if S.get(k)]
    scope = "; ".join(scope) or "whole brane"
    v = S.get("verification", {}).get("dsq_polynomial", {})
    ver = "%s/%s sources" % (v.get("sources_checked"), v.get("sources_total")) if v else "-"
    h0 = S.get("verification", {}).get("h0")
    h0s = "-" if not h0 else ("pass (%d classes)" % len(h0))
    terms = S.get("gluing_terms_by_order", {})
    tt = ", ".join(str(terms[k]) for k in sorted(terms, key=lambda z: int(z[5:]))) if terms else "-"
    status = S.get("status")
    if status == "FAILED":
        f = S.get("failure", {})
        status = "FAILED at %s: %s" % (f.get("stage"), f.get("hypothesis"))
    tiers = "/".join(str(st.get(t, 0)) for t in ("tier0", "tier1", "tier2"))
    return "| %s | %s | %s | %s | %s (%s) | %s | %s | %s | %s | %s | %s |" % (
        S["tag"], scope, S.get("n_envelopes", "-"), 2 ** S["n_elements"] if "n_elements" in S else "-",
        st.get("systems", "-"), st.get("zero_rhs", "-"), st.get("max_unknowns", "-"), tiers, fmt_time(S.get("seconds")),
        "%.1f GB" % S["peak_gb"] if "peak_gb" in S else "-", tt, "%s; H_0: %s; %s" % (ver, h0s, status))


if __name__ == "__main__":
    tags = sys.argv[1:]
    files = sorted(glob.glob(os.path.join(HERE, "22_data", "summary_*.json")))
    print("| tag | scope | envelopes | vertices/envelope | systems solved (zero rhs) | max unknowns | tiers 0/1/2 | time | peak (parent) | gluing terms by order | D^2 check; H_0; status |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for f in files:
        S = json.load(open(f))
        if tags and S["tag"] not in tags:
            continue
        print(row(S))
