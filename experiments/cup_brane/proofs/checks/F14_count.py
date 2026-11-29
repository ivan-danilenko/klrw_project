"""
F14 (fixer of 14/15, after R14_15) -- count the first-order components stored in 15_data (JSON; 15_load's poset, so sage's python).

    python3 F14_count.py

Counts, separately: first_* records with an N (and how many of them are pieces), no-solution records, first-order
(order 1) non-zero components of the brane files (top level and exploratory/), and the number of DISTINCT
mathematical components (key = case, J, p, chains of source and target envelope) among all of them.
"""
import os
import json
import glob
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "15_data")


def case_of_first(raw):
    """(cartan, kL, kR, colouring) via the poset of 15_load (needs sage's python for 12_lib)"""
    import importlib, sys
    sys.path.insert(0, HERE)
    LD = importlib.import_module("15_load")
    P = LD.poset_of(raw)
    return (str(list(P.ct)), str(P.kL), str(P.kR), tuple(sorted((q, P.colour[q]) for q in P.elems)))


def case_of_brane(raw):
    return (str(list(raw["cartan"])), str(raw["kL"]), str(raw["kR"]), tuple(sorted((q, c) for q, c in raw["elements"])))


def norm_chains(src, tgt):
    return (tuple(src[0]), tuple(src[1]), tuple(tgt[0]), tuple(tgt[1]))


def main():
    keys = Counter()
    nfirst, npiece, nnone = 0, 0, 0
    per_case = Counter()
    for f in sorted(glob.glob(os.path.join(D, "first_*.json"))):
        raw = json.load(open(f))
        if "N_terms" not in raw:
            nnone += 1
            continue
        nfirst += 1
        npiece += "piece" in raw
        c = raw["chains"]
        key = (case_of_first(raw), tuple(sorted(raw["J"])), raw["p"], norm_chains(c["src"], c["tgt"]))
        keys[key] += 1
        per_case[key[0][:3]] += 1
    print("first_* records with N: %d (of them pieces: %d); no-solution records: %d" % (nfirst, npiece, nnone))
    print("   by case: %s" % dict(per_case))
    nb = {}
    for sub in ("", "exploratory"):
        tot = 0
        for f in sorted(glob.glob(os.path.join(D, sub, "brane_*.json"))):
            raw = json.load(open(f))
            ideal = {int(k): v for k, v in raw["ideals"].items()}
            ch = {int(k): v for k, v in raw["chains"].items()}
            n = 0
            for key, rec in raw["components"].items():
                k, m = [int(z) for z in key.split("->")]
                if rec.get("order") != 1 or not rec.get("terms_list"):
                    continue
                n += 1
                (p,) = tuple(set(ideal[k]) - set(ideal[m]))
                keys[(case_of_brane(raw), tuple(sorted(ideal[m])), p, norm_chains(ch[k], ch[m]))] += 1
            print("%-40s first-order non-zero components: %d" % (os.path.join(sub, os.path.basename(f)), n))
            tot += n
        nb[sub or "top"] = tot
    print("brane first-order components: top level %d, exploratory %d" % (nb["top"], nb["exploratory"]))
    print("TOTAL records: non-exploratory %d (= %d first_* + %d brane); with exploratory %d" % (
        nfirst + nb["top"], nfirst, nb["top"], nfirst + nb["top"] + nb["exploratory"]))
    print("distinct mathematical components (case, J, p, chains of both envelopes) over all records incl. exploratory: %d" % len(keys))
    print("   of them occurring in more than one record: %d" % sum(1 for v in keys.values() if v > 1))


if __name__ == "__main__":
    main()
