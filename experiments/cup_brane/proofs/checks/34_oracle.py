#!/usr/bin/env python3
"""
34 -- writes an ORACLE file for 34_prop.py --oracle: the STORED diagonal spaces D(T) (R31_data/rel_CASE.json.gz, from
klrw products; canonical normalisation) at the listed types.  Used only for the experiment "what minimal extra input
unsticks the propagation"; any run using it is labelled as not products-free.

    python3 34_oracle.py CASE T1,T2,... OUTNAME
"""
import os
import sys
import json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import importlib  # noqa: E402
L = importlib.import_module("34_lib")

case, lst, name = sys.argv[1], sys.argv[2], sys.argv[3]
tr = L.jload(os.path.join(HERE, "R31_data", "rel_%s.json.gz" % case))
D = {}
for T in (int(x) for x in lst.split(",")):
    D[str(T)] = tr["rel"].get("%d,%d" % (T, T), [])
fn = os.path.join(HERE, "34_data", "oracle_%s_%s.json" % (case, name))
json.dump(dict(case=case, source="R31_data/rel_%s.json.gz (stored truth)" % case, D=D), open(fn, "w"))
print("written", fn, "types", sorted(D))
