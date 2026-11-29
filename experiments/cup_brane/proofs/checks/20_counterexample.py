"""
20 -- Task B, the counterexample over the polynomial ring, checked by finite linear algebra in ONE multidegree
(independent of Singular): sl_4 omega_2, envelope S_1 (left word 2, right word 213, both red strands of colour 2),
state s = e_empty = (p1 W_L p3 p2 p4 W_R).  The candidate cycle  z = x_{p4} m_{p1} - x_{p1} m_{p4}  (m_q = the basis
braid s -> state({q}), the move of q across its red strand) lies in homological degree 1; in its multidegree g we
compute dim C_i(g), the ranks of d and dim H_i(g), for the polynomial parameters (formal) and parameters 1.

    sage -python 20_counterexample.py
"""
import os
import sys
import json
import importlib
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("20_lib")
LD = importlib.import_module("15_load")
L12 = importlib.import_module("12_lib")
MM = importlib.import_module("20_modmaps")
F = importlib.import_module("15_lib")
log = L.log
from sage.all import matrix, QQ  # noqa: E402


def graded_complex(B, k, s, g):
    env = B.env[k]
    C = defaultdict(list)
    for U in env.vertices():
        R = F.vsub(g, B.D(k, U))
        for a in B.sp.piece(s, env.state(U), R):
            C[len(U)].append((U, a))
    return C


def ranks(B, k, C):
    env = B.env[k]
    out = {}
    for h in sorted(C):
        if h == 0:
            continue
        rows = []
        for (U, a) in C[h]:
            r = {}
            for U2, y in env.d(U).items():
                for kk, v in B.sp.coords(a * y).items():
                    r[(U2, kk)] = r.get((U2, kk), 0) + v
            rows.append(r)
        keys = {}
        M = MM.span_matrix(rows, keys)
        out[h] = M.rank() if rows else 0
    return out


if __name__ == "__main__":
    path = os.path.join(HERE, "15_data", "brane_A3_w2.json")
    res = {}
    for mode in ("formal", "one"):
        B = MM.BraneModules(path, mode)
        env = B.env[1]
        U0 = frozenset()
        s = env.state(U0)
        log("S_1: left %s right %s; base state %s = %s" % (env.left, env.right, s, env.labels(U0)))
        ctx = B.ctx
        D = ctx.D
        # the two one-element vertices of the red-strand moves
        m = {}
        for q in ("p1", "p4"):
            U = frozenset([q])
            bs = B.sp.braids(s, env.state(U))
            # the bare move: the braid of the identity labelling (no exchange), i.e. the one of smallest length
            b = min(bs, key=lambda x: len(x.word()))
            m[q] = (U, b)
        xp1 = L12.dot(env, U0, "p1")
        xp4 = L12.dot(env, U0, "p4")
        z1 = ctx.KLRW.term(m["p1"][1], xp4)
        z4 = ctx.KLRW.term(m["p4"][1], xp1)
        g = F.vadd(B.sp.vec(z1.degree(check_if_homogeneous=True)), B.D(1, m["p1"][0]))
        g4 = F.vadd(B.sp.vec(z4.degree(check_if_homogeneous=True)), B.D(1, m["p4"][0]))
        assert g == g4
        C = graded_complex(B, 1, s, g)
        rk = ranks(B, 1, C)
        dims = {h: len(C[h]) for h in sorted(C)}
        H = {h: dims[h] - rk.get(h, 0) - rk.get(h + 1, 0) for h in dims}
        # is z = x_p4 m_p1 - x_p1 m_p4 (with the signs that make it a cycle) a cycle?
        cyc = {}
        for sign in (1, -1):
            acc = {}
            for (U, a, f) in ((m["p1"][0], z1, 1), (m["p4"][0], z4, sign)):
                for U2, y in env.d(U).items():
                    for kk, v in B.sp.coords(a * y).items():
                        acc[(U2, kk)] = acc.get((U2, kk), 0) + f * v
            cyc[sign] = not any(acc.values())
        log("[%s] multidegree of z: %s; dim C_i(g) = %s; rank d_i = %s; dim H_i(g) = %s; z = x_p4 m_p1 %s x_p1 m_p4 is a cycle: %s" % (
            mode, g, dims, rk, H, "+" if cyc[1] else "-", cyc[1] or cyc[-1]))
        res[mode] = dict(g=list(g), dims=dims, ranks=rk, H=H)
    json.dump(res, open(os.path.join(HERE, "20_data", "counterexample_A3_w2_S1.json"), "w"), indent=1, default=str)
    log("DONE")
