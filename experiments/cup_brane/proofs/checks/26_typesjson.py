#!/usr/bin/env python3
"""
26 (round 2) -- per-type data of a cup for the geometric front (23): one documented JSON 26_data/types_CASE.json.
Pure python3; reads 26_data/terms_CASE.json (types, combinations, Ext polynomials) and, where present, the canon file
(complement sources) and the explicit complex 26_data/kosz26L_CASE.json.gz (summand counts per type as a cross-check).

    python3 26_typesjson.py CASE
"""
import os
import sys
import json
import gzip
import importlib
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
W = importlib.import_module("26_whole")
TM = importlib.import_module("26_terms")
TH = importlib.import_module("26_thresh")


def main():
    name = sys.argv[1]
    case = W.Case(name)
    N = len(TM.heap_word(case))
    terms = json.load(open(os.path.join(HERE, "26_data", "terms_%s.json" % name)))
    canon = None
    for p in ("canon_%s.json", "canondfs_%s.json"):
        if os.path.exists(os.path.join(HERE, "26_data", p % name)):
            canon = json.load(open(os.path.join(HERE, "26_data", p % name)))
            break
    nW = sum(1 for t in terms["types"] if t["member"])
    srcs = [x["source"] for x in canon["new"]] if canon else []
    # [after R26b] any stored complex of the case, plain or gzipped (the repository keeps files above 2 MB gzipped only)
    JIO = importlib.import_module("26_jsonio")
    kcount = None
    kz = None
    for p in ("kosz26L_%s.json.gz", "kosz26_%s.json", "kosz26p1_%s.json"):
        try:
            kz = JIO.resolve(os.path.join(HERE, "26_data", p % name))
        except FileNotFoundError:
            continue
        d = JIO.load(kz)
        kcount = Counter((s["type"], s["h"]) for s in d["summands"])
        break
    out = []
    bad = 0
    for T, t in enumerate(terms["types"]):
        e = t["ext"][:2 * N + 1]
        nz = [h for h, x in enumerate(e) if x]
        z = nz[0]
        P = [e[h] for h in range(z, 2 * N - z + 1, 2)]
        rec = dict(type=T, kind=("whole" if t["member"] else "complement"),
                   state=(t["member"] if t["member"] else srcs[T - nW]),
                   combination=t["combination"],
                   ext=e, ext_shape=dict(z=z, P_in_t2=P, palindromic=(P == P[::-1]), z_plus_degP=z + 2 * (len(P) - 1) // 2 * 1),
                   summands=sum(e))
        rec["ext_shape"]["z_plus_degP"] = z + (len(P) - 1)
        if kcount is not None:
            kc = [kcount.get((T, h), 0) for h in range(2 * N + 1)]
            rec["explicit_complex_summands_by_h"] = kc
            if kc != e:
                bad += 1
        out.append(rec)
    doc = dict(
        case=name, G_P={"D5_w5": "OGr(5,10) (spinor variety of Spin(10)), dim 10",
                        "A5_w3": "Gr(3,6), dim 9", "A6_w3": "Gr(3,7), dim 12"}.get(name, ""),
        N=N, ntypes=len(out), nwhole=nW, ncomplements=len(out) - nW, cover=terms["cover"], cover_type=terms["cover_type"],
        poincare_G_P_in_t2=TH.heap_poincare(case),
        terms_by_h=[sum(r["ext"][h] for r in out) for h in range(2 * N + 1)],
        total_summands=sum(r["summands"] for r in out),
        description=(
            "One record per type T = indecomposable graded projective P_T of the block (= simple L_T), from front 26 "
            "(26_whole_states.md), WITHOUT any brane. kind: 'whole' = P_T = A g_s for the whole state s ('state'; g_s = "
            "product of divided-power idempotents of the runs of s); 'complement' = P_T is the complement of the earlier "
            "types in A g_s for the source state s ('state'), i.e. [P_T] = sum over 'combination' of coeff * [A g_t] in K_0 "
            "(states written left to right, integers = black colours, Wk = red strand of label k). ext[h] = dim Ext^h(L, L_T) "
            "= multiplicity of P_T<h> in the minimal resolution of the cup L (formula (26.6), a theorem by Theorem 26.12; "
            "linear by Cor. 25.7). ext_shape: ext = t^z P(t^2), P palindromic, z + deg P = N (expected geometric shape "
            "t^codim IP(K_T)). explicit_complex_summands_by_h: the same multiplicities read off the explicit complex "
            "26_data/" + (os.path.basename(kz) if kcount is not None else "kosz26L_CASE.json.gz") + " (Koszul complex; "
            "kosz26L = over Q[params^{+-1}], kosz26p1 = at parameters 1; idempotents included there). No vertex "
            "footprint: there is no brane for this cup."),
        mismatches_complex_vs_ext=bad,
        types=out)
    path = os.path.join(HERE, "26_data", "types_%s.json" % name)
    json.dump(doc, open(path, "w"))
    print("%s: %d types (%d whole, %d complements), %d summands; terms by h %s; explicit complex present: %s, mismatches %d; "
          "written %s (%d bytes)" % (name, len(out), nW, len(out) - nW, doc["total_summands"], doc["terms_by_h"],
                                     kcount is not None, bad, path, os.path.getsize(path)))


if __name__ == "__main__":
    main()
