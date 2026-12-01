"""
27 round 2 -- section 9 claim "whole states = tight monomials", checked with the TRUE canonical basis (27_cb_run.py), class
by class: the commutation classes of states s with m_s in B (27_cb_mono.py, 27_data/cb_mono_CASE.json, with the element
b they hit) against front 26's whole-state classes (26_data/whole_CASE.json: per type, the commutation-class
representatives of its whole states), types matched to B by 27_data/cb_bij26_CASE.json.  Both sides are put in the same
normal form (lexicographically least representative, letters ordered 1 < ... < n < left red < right red).

    python3 27_cb_tightcmp.py CASE
"""
import json, os, sys, importlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("27_cb_lib")


def main():
    case = sys.argv[1]
    cs = L.Case(case)
    n = cs.n
    RL, RR = n, n + 1

    def comm(a, b):
        if a == b or (a >= n and b >= n):
            return False
        if a >= n:
            return (cs.V.lam[0][b] if a == RL else cs.W.lam[0][b]) == 0
        if b >= n:
            return comm(b, a)
        return cs.C[a][b] == 0

    def enc(s):
        out, r = [], 0
        for tk in s.split():
            if tk.startswith("W"):
                out.append(RL if r == 0 else RR)
                r += 1
            else:
                out.append(int(tk) - 1)
        return out

    def lexmin(w):
        """lexicographically least word of the commutation class: repeatedly take the smallest letter that can be
        moved to the front of the remaining word"""
        w = list(w)
        res = []
        while w:
            best = None
            for j, a in enumerate(w):
                if all(comm(w[k], a) for k in range(j)):
                    if best is None or a < w[best]:
                        best = j
            res.append(w.pop(best))
        return tuple(res)

    mono = json.load(open(os.path.join(HERE, "27_data", "cb_mono_%s.json" % case)))
    bij = json.load(open(os.path.join(HERE, "27_data", "cb_bij26_%s.json" % case)))
    t26 = json.load(open(os.path.join(HERE, "26_data", "terms_%s.json" % case)))
    wh = json.load(open(os.path.join(HERE, "26_data", "whole_%s.json" % case)))
    type_of_member = {T["member"]: i for i, T in enumerate(t26["types"]) if T["member"]}
    mine = {lexmin(enc(s)): b for s, b in mono["tight_classes"]}
    theirs = {}
    unmatched_types = 0
    for cl in wh["classes"]:
        ti = type_of_member.get(cl["member"])
        if ti is None:
            unmatched_types += 1
            continue
        b = bij["type_to_b"][str(ti)]
        for r in cl["reps"]:
            theirs[lexmin(enc(r))] = b
    same_set = set(mine) == set(theirs)
    same_b = sum(1 for k in mine if theirs.get(k) == mine[k])
    print("%s: commutation classes with m_s in B (mine) %d; 26's whole-state class representatives %d; 26 classes "
          "whose member is not a type member: %d; equal as sets: %s; same canonical basis element for %d / %d"
          % (case, len(mine), len(theirs), unmatched_types, same_set, same_b, len(mine)))


if __name__ == "__main__":
    main()
