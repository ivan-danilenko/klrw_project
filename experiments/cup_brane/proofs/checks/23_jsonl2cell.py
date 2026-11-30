"""
23, round 7 -- assemble a cell file (as written by 23_cells7.py at the end of a run) from the incremental record (--jsonl)
of a run that is still going or was stopped: all finished strata, duplicates removed by the Groebner basis of K; the
strata not (yet) finished are listed by comparison with the full task list is NOT available here, so the output says
'partial' and carries the number of finished strata.

    python3 23_jsonl2cell.py JSONL ANAMES_FROM.json OUT.json
"""
import sys
import json


def main():
    jl, af, out = sys.argv[1:4]
    anames = json.load(open(af))["anames"]
    comps, seen, ntask = [], set(), 0
    for line in open(jl):
        r = json.loads(line)
        ntask += 1
        for c in r["comps"]:
            k = tuple(c["K"])
            if k in seen:
                continue
            seen.add(k)
            comps.append(c)
    json.dump(dict(anames=anames, comps=comps, partial=True, finished_strata=ntask, source=jl), open(out, "w"), indent=0)
    print("%s: %d finished strata, %d components -> %s" % (jl, ntask, len(comps), out))


if __name__ == "__main__":
    main()
