"""
13 -- save the differential produced by the recursion (13_lib, current OPT) on a whole cube in 08's json
format (terms [src, tgt, sigma, {name: power}, coeff], klrw basis braid of sigma, dots at the left end with
klrw names), so that 08_verify.py can re-check d^2 = 0 from the file alone.

    sage -python 13_save.py TYPE RANK RED WORD [out=13_data/rec_<T><n>_W<red>_<word>.json]
"""
import sys, os, json, time, importlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
R13 = importlib.import_module("13_lib")
L6 = importlib.import_module("06_lib")


def main(argv):
    opts = dict(a.split("=", 1) for a in argv if "=" in a)
    pos = [a for a in argv if "=" not in a]
    ct = [pos[0], int(pos[1])]; red = int(pos[2]); word = tuple(int(c) for c in pos[3])
    t0 = time.time()
    R = R13.Rec(ct, red, word)
    S, m = R.S, R.m
    names = list(S.D.variable_names())
    terms = []
    for I in sorted(L6.subsets(m), key=lambda I: (len(I), sorted(I))):
        row = R.D(m, I)
        for K, el in row.items():
            for sigma, w, coeff in L6.terms_of(S, I, K, el):
                for ex, cf in coeff.dict().items():
                    mono = {names[i]: int(p) for i, p in enumerate(ex) if p}
                    terms.append([sorted(I), sorted(K), list(sigma), mono, int(cf)])
    out = opts.get("out", os.path.join(HERE, "13_data", "rec_{}{}_W{}_{}.json".format(ct[0], ct[1], red, pos[3])))
    data = {"cartan_type": ct, "red": red, "word": list(word), "what": "13 recursion (v6 defaults), OPT = %s" % {k: (sorted(v) if isinstance(v, set) else v) for k, v in R13.OPT.items()},
            "basis": "klrw basis braid (fast.braid_for), dots at the left end, klrw names x_c_k",
            "nondiv": {k: len(v) for k, v in R.nondiv.items()}, "n_terms": len(terms), "terms": terms}
    json.dump(data, open(out, "w"))
    print("saved {} ({} terms, non-divisible {})  [{:.0f}s]".format(out, len(terms), data["nondiv"], time.time() - t0), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
