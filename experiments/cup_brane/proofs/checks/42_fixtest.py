"""
42 -- tests of the repairs after R42 (front-42 fixer, 2026-12-04).  Comparisons only; nothing is computed in KLRW.

    python3 42_fixtest.py relcmp A B [--exact]   two 42_rel.py outputs: the same blocks (kind, middles), row spaces
                                                 equal over Q (own RREF with Fractions), arrow cosets and idempotent
                                                 coefficients equal where both have them; --exact: also every stored
                                                 field equal (rows, X, b, rank, cert, pts, proj, ...) except the fields
                                                 added after R42 (rank_mod, fail, attempt, eng, fail_history) and 't'
    python3 42_fixtest.py pilotcmp A             A against the REPAIRED PILOT of 42 §4.3 (pilot0-2, with the D blocks of
                                                 pilotD and the T = V blocks of pilotS read after them), as relcmp
    python3 42_fixtest.py flagcheck F[,F2]       every block with a "fail" field has no rows (r is None) and no X when
                                                 a guard failed; every block without "fail" has rows; counts
    python3 42_fixtest.py idemcmp F [REF,...]    an idempotent file: rows complete, certified, (Y-i); against the pilot
                                                 sets (default) where both have a type: gamma, ds, gmod equal
Exit code 0 iff every comparison holds.
"""
import os
import sys
import importlib
from fractions import Fraction
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("42_lib")
NEW = {"rank_mod", "fail", "attempt", "eng", "fail_history", "t"}


def rref(rows, k):
    """reduced row echelon form over Q (own code, Fractions); rows of length k"""
    M = [[Fraction(x) for x in r] for r in rows]
    out, r = [], 0
    for c in range(k):
        pr = next((i for i in range(r, len(M)) if M[i][c] != 0), None)
        if pr is None:
            continue
        M[r], M[pr] = M[pr], M[r]
        iv = 1 / M[r][c]
        M[r] = [x * iv for x in M[r]]
        for i in range(len(M)):
            if i != r and M[i][c] != 0:
                f = M[i][c]
                M[i] = [x - f * y for x, y in zip(M[i], M[r])]
        r += 1
    return [tuple(row) for row in M[:r]]


def load_pilot():
    res, arr, idem, types = {}, {}, {}, []
    for f in ("rel_D6_w6_pilot0", "rel_D6_w6_pilot1", "rel_D6_w6_pilot2", "rel_D6_w6_pilotD", "rel_D6_w6_pilotS"):
        d = L.jload(os.path.join(L.DATA, f + ".json.gz"))
        res.update(d["res"])
        arr.update(d["meta"]["arrows"])
        idem.update(d["meta"]["idem"])
        types += d["meta"]["types"]
    return dict(res=res, meta=dict(arrows=arr, idem=idem, types=sorted(set(types))))


def relcmp(A, B, exact, st):
    firsts = set(int(t) for t in A["meta"]["types"]) & set(int(t) for t in B["meta"]["types"])
    ka = set(k for k in A["res"] if int(k.split(",")[0]) in firsts)
    kb = set(k for k in B["res"] if int(k.split(",")[0]) in firsts)
    st["first types in common"] = len(firsts)
    st["blocks of A"] = len(ka)
    st["blocks of B"] = len(kb)
    st["blocks MISSING in A"] = len(kb - ka)
    st["blocks MISSING in B"] = len(ka - kb)
    for key in sorted(ka & kb):
        a, b = A["res"][key], B["res"][key]
        T, V = key.split(",")
        kind = "S" if (a["k"] == "C" and T == V) else a["k"]
        if a["m"] != b["m"] or a["k"] != b["k"]:
            st["kind or middles DIFFER"] += 1
            continue
        if a.get("fail") or b.get("fail") or a.get("r") is None or b.get("r") is None:
            st["%s: a FLAGGED block (no rows) in A or B" % kind] += 1
            continue
        k = len(a["m"])
        eq = rref(a["r"], k) == rref(b["r"], k)
        st["%s: row spaces equal over Q: %s" % (kind, eq)] += 1
        if exact:
            fa = {x: y for x, y in a.items() if x not in NEW}
            fb = {x: y for x, y in b.items() if x not in NEW}
            same = fa == fb
            st["%s: every stored field equal (exact): %s" % (kind, same)] += 1
            if not same and st["printed differences"] < 5:
                st["printed differences"] += 1
                print("   DIFFERENCE at", key, sorted(x for x in set(fa) | set(fb) if fa.get(x) != fb.get(x)))
        if a.get("rank_mod") is not None:
            bx = a["b"] if kind == "W" else (a.get("bfull") if kind == "D" else None)
            if bx is not None:
                st["%s: rank of x-bar mod P = %s: %s" % (kind, "b" if kind == "W" else "b + #runs",
                                                         a["rank_mod"] == bx)] += 1
        if kind in ("C", "S") and a.get("cert") is not None:
            st["%s: certificate holds in A: %s" % (kind, a["cert"] is True)] += 1
        if kind == "D":
            st["D: idsame and #rows = k - bfull in A: %s" % (a.get("idsame") is True and
                                                             len(a["r"]) == k - a["bfull"])] += 1
    aa, ab = A["meta"]["arrows"], B["meta"]["arrows"]
    for kk in set(aa) & set(ab):
        st["arrow cosets equal where both chose one: %s" % (aa[kk] == ab[kk])] += 1
    ia, ib = A["meta"].get("idem", {}), B["meta"].get("idem", {})
    for T in set(ia) & set(ib):
        st["idempotent gamma and cosets equal: %s" % (ia[T]["gamma"] == ib[T]["gamma"] and
                                                      ia[T]["ds"] == ib[T]["ds"])] += 1
    for which, X in (("A", A), ("B", B)):
        fl = X["meta"].get("flagged")
        if fl is not None:
            st["flagged blocks recorded in %s's meta" % which] = len(fl)


def flagcheck(files, st):
    for p in files:
        d = L.jload(p)
        for key, rec in d["res"].items():
            if rec.get("fail"):
                st["flagged blocks"] += 1
                st["flagged blocks WITH rows (must be 0)"] += rec.get("r") is not None
                guard = "(guard)" in rec["fail"] or "not reconstructed" in rec["fail"]
                if guard and rec["k"] in ("W", "D"):
                    st["flagged W/D blocks with a failed guard and an X stored (must be 0)"] += rec.get("X") is not None
            else:
                st["blocks without a flag"] += 1
                st["blocks without a flag and WITHOUT rows (must be 0)"] += rec.get("r") is None
        st["meta 'flagged' = the flagged blocks: %s" % (sorted(d["meta"].get("flagged", [])) ==
                                                         sorted(k for k, r in d["res"].items() if r.get("fail")))] += 1


def idemcmp(path, refs, st):
    d = L.jload(path)
    rows = d["rows"]
    st["rows"] = len(rows)
    st["partial flag (must be False)"] = int(bool(d.get("partial")))
    st["n_requested = rows: %s" % (d.get("n_requested") == len(rows))] += 1
    ref = {}
    for f in refs:
        for r in L.jload(f)["rows"]:
            if r.get("gmod"):
                ref[int(r["T"])] = r
    for r in rows:
        T = int(r["T"])
        st["built (gmod present): %s" % bool(r.get("gmod"))] += 1
        st["rank certificate n0 - 1: %s" % (r.get("cert") is True)] += 1
        st["(Y-i) True: %s" % (r.get("Yi") is True)] += 1
        st["coefficients reconstructed (no None): %s" % (r.get("gamma") is not None and
                                                         all(g is not None for g in r["gamma"]))] += 1
        if T in ref:
            q = ref[T]
            st["in the reference sets: gamma, ds, gmod equal: %s" % (q["gamma"] == r["gamma"] and q["ds"] == r["ds"]
                                                                     and q["gmod"] == r["gmod"])] += 1
            st["in the reference sets: n0 and rank equal: %s" % (q["n0"] == r["n0"] and q["rank"] == r["rank"])] += 1
        else:
            st["not in the reference sets"] += 1
    for k, v in sorted(d.get("stat", {}).items()):
        if v:
            print("   file statistic %6d  %s" % (v, k))


def main():
    a = sys.argv[1:]
    st = Counter()
    if a[0] == "relcmp":
        relcmp(L.jload(a[1]), L.jload(a[2]), "--exact" in a, st)
    elif a[0] == "pilotcmp":
        relcmp(L.jload(a[1]), load_pilot(), "--exact" in a, st)
    elif a[0] == "flagcheck":
        flagcheck(a[1].split(","), st)
    elif a[0] == "idemcmp":
        refs = a[2].split(",") if len(a) > 2 else [os.path.join(L.DATA, "idem_D6_w6_pilotset_%s.json.gz" % x)
                                                   for x in ("a", "b")]
        idemcmp(a[1], refs, st)
    print("RESULT %s:" % " ".join(",".join(os.path.basename(y) for y in x.split(",")) for x in a))
    bad = 0
    for k, v in sorted(st.items()):
        mark = ""
        if (k.endswith(": False") and v) or (("MISSING" in k or "DIFFER" in k or "must be 0" in k) and v):
            mark, bad = "   <-- FAILS", bad + 1
        print("   %8d  %s%s" % (v, k, mark))
    print("ALL HOLD" if not bad else "%d COMPARISONS FAIL" % bad)
    sys.exit(0 if not bad else 1)


if __name__ == "__main__":
    main()
