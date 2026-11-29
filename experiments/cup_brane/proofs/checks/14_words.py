"""
14 -- the one-stack words of the Y part of every adjacent step of a minuscule case (12_lib default chains):
right stack of S_J (innermost first, p last) with red kR.

    python3 14_words.py TYPE RANK NODE
"""
import sys, os, importlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
L = importlib.import_module("12_lib")


def step_words(t, rank, node):
    P = L.Poset.minuscule(t, rank, node)
    out = []
    for i, (J, p) in enumerate(P.adjacent_steps()):
        Kp = frozenset(P.elems) - frozenset(J) - {p}
        rK = list(reversed(P.linext(Kp)))
        right = rK + [p]
        lJ = P.linext(J)
        out.append(dict(step=i, J=sorted(J, key=lambda q: int(q[1:])), p=p, right=right,
                        rword="".join(str(P.colour[q]) for q in right), kR=P.kR,
                        left=lJ + [p], lword="".join(str(P.colour[q]) for q in lJ + [p]), kL=P.kL))
    return P, out


if __name__ == "__main__":
    P, out = step_words(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
    print("elements", " ".join("%s:c%d" % (q, P.colour[q]) for q in P.elems), "kL", P.kL, "kR", P.kR)
    for r in out:
        print(r["step"], "J=", r["J"], "p=", r["p"], "right", r["right"], r["rword"], "| left", r["lword"])
