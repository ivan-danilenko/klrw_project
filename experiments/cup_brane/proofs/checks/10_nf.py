"""
10 -- candidate normal forms at one gluing step: existence / uniqueness of a representative of the
Ext class satisfying a coordinate condition (a set of coordinates forced to vanish).

    sage -python 10_nf.py CASE STEP

Coordinate predicates (a coordinate = (target env, target vertex, source vertex, klrw basis braid,
parameter monomial, dot monomial)):
  dotted      : has a dot
  nonmono_s   : some STRAND crosses a red strand from right to left (region A=0, B=1, C=2 decreases
                along the strand)
  nonmono_l   : some LABEL (poset element) goes down in A < BL < BR < C
  exch        : the bijection of the diagram is not the identity on labels (a label exchange)
  rdeg>=m     : r-degree at least m
"""
import sys
import os
import importlib
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("10_lib")
from sage.all import QQ, vector, matrix  # noqa: E402

REGION = {"A": 0, "BL": 1, "BR": 1, "C": 2}


NEXT = {"A": "BL", "BR": "C"}


def vertex_type(C, k, tgt_env, st_s, st_t):
    """
    Label-free type of the component (source vertex, target vertex) of a map S_k -> S_j:
    the list of elements whose state changes, and the omega_1 type if it has one:
      'i'  : p: A>BR, nothing else changes          (p = the element of I_k - I_j, |I_k - I_j| = 1)
      'ii' : p: BL>C
      'iii': p: BL>BR and exactly one other element q moves one region to the right (A>BL or BR>C)
      'int': j = k and one element moves one region to the left (internal)
    None otherwise (also for non-adjacent envelopes).
    """
    moved = [p for p in C.elems if st_s[p] != st_t[p]]
    diff = C.ideal[k] - C.ideal[tgt_env]
    if len(diff) != 1 or not C.ideal[tgt_env] <= C.ideal[k]:
        return moved, None
    (p,) = tuple(diff)
    others = [q for q in moved if q != p]
    a, b = st_s[p], st_t[p]
    if (a, b) == ("A", "BR") and not others:
        return moved, "i"
    if (a, b) == ("BL", "C") and not others:
        return moved, "ii"
    if (a, b) == ("BL", "BR") and len(others) == 1 and NEXT.get(st_s[others[0]]) == st_t[others[0]]:
        return moved, "iii"
    return moved, None


def props(C, k, key):
    tgt_env, tgt_eps, src_eps, word, params, dots = key
    ch, st, sig, st_s, st_t = C.describe(k, src_eps, tgt_env, tgt_eps, word)
    nonmono_s = any(REGION[st_t[sig[p]]] < REGION[st_s[p]] for p in sig)
    nonmono_l = any(L.STATE_ORDER[st_t[p]] < L.STATE_ORDER[st_s[p]] for p in sig)
    nonmono_v = any(L.STATE_ORDER[st_t[p]] < L.STATE_ORDER[st_s[p]] for p in sig)  # vertex level = label level
    exch = any(sig[p] != p for p in sig)
    rdeg = sum(e for n, e in params if n.startswith("r_"))
    udeg = sum(e for n, e in params if n.startswith("u_"))
    moved, vt = vertex_type(C, k, tgt_env, st_s, st_t)
    # crossing strands, exchanged pairs, linker convention
    crossing = [p for p in sig if REGION[st_t[sig[p]]] != REGION[st_s[p]]]
    pairs = {frozenset((p, sig[p])) for p in sig if sig[p] != p and sig[sig[p]] == p}
    x_notmin = x_notmax = x_notin = x_notout = False
    depth = C.depth(k)  # element -> (stack, depth from the red strand: 1 = innermost)
    x_notin2 = x_notin3 = x_notout3 = x_notin4 = x_notout4 = x_notin5 = x_notout5 = False
    movers = C.ideal[k] - C.ideal[tgt_env]
    for pr in pairs:
        a, b = tuple(pr)
        Lk = C.linkers(a, b)
        for stack in ("L", "R"):
            Ls = [z for z in Lk if depth[z][0] == stack]
            Lc = [z for z in Ls if z in crossing]
            if Lc and min(Ls, key=lambda z: depth[z][1]) not in Lc:
                x_notin2 = True
            Ls3 = [z for z in Ls if z not in movers]
            Lc3 = [z for z in Ls3 if z in crossing]
            if Lc3 and min(Ls3, key=lambda z: depth[z][1]) not in Lc3:
                x_notin3 = True
            if Lc3 and max(Ls3, key=lambda z: depth[z][1]) not in Lc3:
                x_notout3 = True
            exchanged = set(x for pr2 in pairs for x in pr2)
            Ls5 = [z for z in Ls3 if z not in exchanged]
            Lc5 = [z for z in Ls5 if z in crossing]
            if Lc5 and min(Ls5, key=lambda z: depth[z][1]) not in Lc5:
                x_notin5 = True
            if Lc5 and max(Ls5, key=lambda z: depth[z][1]) not in Lc5:
                x_notout5 = True
            avail = [z for z in Ls3 if z in Lc3 or st_s[z] == ("A" if stack == "L" else "BR")]
            if Lc3 and min(avail, key=lambda z: depth[z][1]) not in Lc3:
                x_notin4 = True
            if Lc3 and max(avail, key=lambda z: depth[z][1]) not in Lc3:
                x_notout4 = True
        for y in crossing:
            if y in pr or y not in Lk:
                continue
            if y != Lk[0]:
                x_notmin = True
            if y != Lk[-1]:
                x_notmax = True
            same = [z for z in Lk if depth[z][0] == depth[y][0]]
            if any(depth[z][1] < depth[y][1] for z in same):
                x_notin = True
            if any(depth[z][1] > depth[y][1] for z in same):
                x_notout = True
    return dict(dotted=bool(dots), nonmono_s=nonmono_s, nonmono_l=nonmono_l, exch=exch, rdeg=rdeg, udeg=udeg,
                ndots=sum(e for _, e in dots), vtype=vt, moved=tuple(moved), tgt=tgt_env,
                adjacent=len(C.ideal[k] - C.ideal[tgt_env]) == 1, crossing=tuple(crossing),
                pairs=tuple(tuple(sorted(pr)) for pr in pairs), x_notmin=x_notmin, x_notmax=x_notmax,
                x_notin=x_notin, x_notout=x_notout, x_notin2=x_notin2, x_notin3=x_notin3, x_notout3=x_notout3,
                x_notin4=x_notin4, x_notout4=x_notout4, x_notin5=x_notin5, x_notout5=x_notout5)


def analyse(st, v0, conditions, out=print):
    C, k = st.case, st.k
    B = st.Bmod.basis()
    P = [props(C, k, kk) for kk in st.keys]
    res = {}
    for name, pred in conditions:
        zc = [i for i in range(len(st.keys)) if pred(P[i])]
        sol, dim = L.affine_solve(v0, B, zc)
        res[name] = (sol, dim)
        if sol is None:
            out("  %-34s: NO representative" % name)
        else:
            out("  %-34s: exists, solution space of dimension %d; %d terms" % (name, dim, len(sol.dict())))
    return res, P


def standard_conditions():
    return [
        ("(a) dot-free", lambda p: p["dotted"]),
        ("(b1) strand-monotone", lambda p: p["nonmono_s"]),
        ("(b2) label-monotone", lambda p: p["nonmono_l"]),
        ("(a)+(b1)", lambda p: p["dotted"] or p["nonmono_s"]),
        ("(a)+(b2)", lambda p: p["dotted"] or p["nonmono_l"]),
        ("no exchange", lambda p: p["exch"]),
        ("exchange only with r^1, no dots", lambda p: p["dotted"] or (p["exch"] and p["rdeg"] != 1)),
        ("rdeg<=2", lambda p: p["rdeg"] > 2),
        ("rdeg<=1", lambda p: p["rdeg"] > 1),
        ("no u in exchange terms", lambda p: p["exch"] and p["udeg"] > 0),
        ("(V) omega1-shape components", lambda p: p["adjacent"] and p["vtype"] is None),
        ("(V)+(a)", lambda p: (p["adjacent"] and p["vtype"] is None) or p["dotted"]),
        ("(V)+(b1)", lambda p: (p["adjacent"] and p["vtype"] is None) or p["nonmono_s"]),
        ("(b1)+Xmin", lambda p: p["nonmono_s"] or p["x_notmin"]),
        ("(b1)+Xmax", lambda p: p["nonmono_s"] or p["x_notmax"]),
        ("(b1)+Xmin, adjacent only", lambda p: p["nonmono_s"] or (p["x_notmin"] and p["adjacent"])),
        ("(b1)+Xmax, adjacent only", lambda p: p["nonmono_s"] or (p["x_notmax"] and p["adjacent"])),
        ("(b1)+Xin, adjacent only", lambda p: p["nonmono_s"] or (p["x_notin"] and p["adjacent"])),
        ("(b1)+Xout, adjacent only", lambda p: p["nonmono_s"] or (p["x_notout"] and p["adjacent"])),
        ("(b1)+Xin", lambda p: p["nonmono_s"] or p["x_notin"]),
        ("(b1)+Xin2", lambda p: p["nonmono_s"] or p["x_notin2"]),
        ("(b1)+Xin3", lambda p: p["nonmono_s"] or p["x_notin3"]),
        ("(b1)+Xout3", lambda p: p["nonmono_s"] or p["x_notout3"]),
        ("(b1)+Xin4", lambda p: p["nonmono_s"] or p["x_notin4"]),
        ("(b1)+Xin5", lambda p: p["nonmono_s"] or p["x_notin5"]),
        ("(b1)+Xout5", lambda p: p["nonmono_s"] or p["x_notout5"]),
        ("(b1)+Xout4", lambda p: p["nonmono_s"] or p["x_notout4"]),
        ("(b1)+Xin2, adjacent only", lambda p: p["nonmono_s"] or (p["x_notin2"] and p["adjacent"])),
        ("(b1)+Xout", lambda p: p["nonmono_s"] or p["x_notout"]),
    ]


if __name__ == "__main__":
    case, k = sys.argv[1], int(sys.argv[2])
    C = L.Case(case)
    gl = L.Glued.start(C, 0)
    for j in range(1, k):
        s = L.Step(C, j, gl, verbose=False)
        gl = gl.cone(j, s.element(s.ext_rep()))
    st = L.Step(C, k, gl)
    v0 = st.ext_rep()
    res, P = analyse(st, v0, standard_conditions())
    for name, (sol, dim) in res.items():
        if sol is not None and dim == 0:
            print(st.table(sol, title="\n=== unique representative: %s" % name))
