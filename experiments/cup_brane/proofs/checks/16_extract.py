"""
16 -- Task B: extract the one-stack data (R, H) from 15's verified first-order gluing components.

For a component G : S_{J'} -> S_J (12's convention d_{J'}G + G d_J = 0), p = the moving element:
  * classify every basis term by the states of p (source A/BL, target BR/C) and by the elements q != p that move
    (state change or label exchange): G_AB (p: A>BR), G_BC (p: BL>C), G_AC (p: A>C), G_BB (p: BL>BR) split into
    X (only elements of J move), Y (only elements of K' move), 0 (nothing else moves), mix (both);
  * tensor structure: the Y pieces at a source with left block state U_J equal (after dropping the far block) the
    pieces at U_J = empty up to a sign depending on U_J only; the X pieces likewise in U_K;
  * one-stack data: Y on the right stack word K'.p (red kR), X on the left stack word J.p (red kL), see 16_lib;
    checks of the one-stack equations on the 06_lib cube; normalisation mu0 = coefficient of the bare move at empty.

    python3 16_extract.py FILE.json [--brane] [--only k->m,...] [--out 16_data/onestack_<tag>.json] [--noX] [--noY]
"""
import os
import sys
import json
import time
import importlib
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("12_lib")
LD = importlib.import_module("15_load")
T = importlib.import_module("16_lib")
log = T.log


def term_moves(env_s, U, env_t, U2, b):
    sig = L.term_sigma(env_s, U, env_t, U2, b)
    st_s, st_t = env_s.st(U), env_t.st(U2)
    moved = set()
    for q, e in sig.items():
        if e != q or st_s[q] != st_t[e]:
            moved.add(q)
    return sig, moved


def classify(step, G):
    S, Tt, p = step.S, step.T, step.p
    J, Kp = step.J, step.Kp
    pieces = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: step.ctx.zero)))
    counts = defaultdict(int)
    for U, row in G.items():
        for U2, x in row.items():
            for b, f in x:
                sig, moved = term_moves(S, U, Tt, U2, b)
                ps = "BL" if p in U else "A"
                pt = "C" if p in U2 else "BR"
                other = moved - {p}
                if ps == "A" and pt == "BR":
                    kind = "AB"
                elif ps == "BL" and pt == "C":
                    kind = "BC"
                elif ps == "A" and pt == "C":
                    kind = "AC"
                else:
                    if not other:
                        kind = "BB0"
                    elif other <= J:
                        kind = "BBX"
                    elif other <= Kp:
                        kind = "BBY"
                    else:
                        kind = "BBmix"
                # for AB / BC record whether other elements move in the far block
                if kind == "AB" and not other <= J:
                    kind = "AB_far"
                if kind == "BC" and not other <= Kp:
                    kind = "BC_far"
                if sig.get(p, p) != p:
                    counts["p_exchanged_" + kind] += 1
                counts[kind] += 1
                pieces[kind][U][U2] += step.ctx.KLRW.term(b, f)
    out = {k: {U: {w: y for w, y in r.items() if not y.is_zero()} for U, r in v.items()} for k, v in pieces.items()}
    return out, dict(counts)


class Side:
    """the one-stack view of one side of a step"""

    def __init__(self, step, side):
        self.step, self.side = step, side
        P = step.P
        S, Tt, p = step.S, step.T, step.p
        if side == "Y":
            self.slots = list(Tt.right)                  # K'.p, innermost first, p last
            self.red = P.kR
            self.far = list(S.left[:-1])                 # J (left block of S_{J'} minus p)
        else:
            self.slots = list(S.left)                    # J.p
            self.red = P.kL
            self.far = list(S.right)                     # K'
        assert self.slots[-1] == p
        self.word = [P.colour[q] for q in self.slots]
        self.slot = {q: i + 1 for i, q in enumerate(self.slots)}
        self.m = len(self.slots)
        self.O = T.onestack(P.ct, self.red, self.word)
        self.conv = T.Converter(self.O, side, [P.colour[q] for q in self.far])

    def I_src(self, U):
        """one-stack source vertex of an S_{J'} vertex U"""
        if self.side == "Y":
            return frozenset(self.slot[q] for q in U if q in self.slot and q != self.step.p)
        return frozenset(self.slot[q] for q in U if q in self.slot)

    def I_tgt(self, U2):
        """one-stack target vertex of an S_J vertex U2"""
        p = self.step.p
        if self.side == "Y":
            return frozenset(self.slot[q] for q in U2 if q in self.slot)
        out = {self.slot[q] for q in U2 if q in self.slot and q != p}
        if p not in U2:          # p in BR  <->  m up in the left stack J.p
            out.add(self.m)
        return frozenset(out)

    def far_state(self, U):
        return frozenset(q for q in U if q in self.far)

    def convert_map(self, M, sign_target=False):
        """two-stack map (restricted to sources with far block lowest) -> one-stack map"""
        out = defaultdict(dict)
        for U, row in M.items():
            if self.far_state(U):
                continue
            I = self.I_src(U)
            for U2, x in row.items():
                assert not self.far_state(U2), "far block moved"
                K = self.I_tgt(U2)
                y = self.conv.element(x, I, K)
                if sign_target:
                    y = (-1) ** len(K) * y
                out[I][K] = out[I][K] + y if K in out[I] else y
        return {I: {K: y for K, y in r.items() if not y.is_zero()} for I, r in out.items()}

    def tensor_check(self, M):
        """for every source U, compare the converted row with the row at the same local state and far block lowest:
        returns (#sources compared, dict far-state-size parity -> set of observed signs, #mismatches)"""
        base = {}
        for U, row in M.items():
            if not self.far_state(U):
                base[self.I_src(U)] = row
        signs = defaultdict(set)
        bad = 0
        n = 0
        for U, row in M.items():
            fU = self.far_state(U)
            if not fU:
                continue
            n += 1
            I = self.I_src(U)
            ref = base.get(I, {})
            # convert both
            conv_row = {}
            for U2, x in row.items():
                fU2 = self.far_state(U2)
                if fU2 != fU:
                    bad += 1
                    continue
                conv_row[self.I_tgt(U2)] = self.conv.element(x, I, self.I_tgt(U2))
            conv_ref = {}
            for U2, x in ref.items():
                conv_ref[self.I_tgt(U2)] = self.conv.element(x, I, self.I_tgt(U2))
            if set(conv_row) != set(conv_ref):
                bad += 1
                continue
            sgn = None
            for K in conv_row:
                if conv_row[K] == conv_ref[K]:
                    s = 1
                elif conv_row[K] == -conv_ref[K]:
                    s = -1
                else:
                    s = 0
                if sgn is None:
                    sgn = s
                elif sgn != s:
                    sgn = 0
            if sgn == 0:
                bad += 1
            elif sgn is not None:
                signs[len(fU) % 2].add(sgn)
        return n, {k: sorted(v) for k, v in signs.items()}, bad


def bare_coeff(O, R):
    """coefficient of the bare move (identity bijection) empty -> {m} in R"""
    I, K = frozenset(), frozenset({O.m})
    el = R.get(I, {}).get(K)
    if el is None:
        return None
    sig = tuple(range(1, O.m + 1))
    bare = O.S.term_element(I, K, sig)
    (bb, _), = list(bare)
    for b, f in el:
        if b == bb:
            return f
    return None


def analyse_side(step, pieces, side, do_check=True, maxup=None):
    sd = Side(step, side)
    O = sd.O
    if side == "Y":
        Rtw = pieces.get("BC", {})
        Htw = pieces.get("BBY", {})
        R = sd.convert_map(Rtw)
        H = sd.convert_map(Htw)
    else:
        Rtw = pieces.get("AB", {})
        Htw = pieces.get("BBX", {})
        R = sd.convert_map(Rtw, sign_target=True)
        H = sd.convert_map(Htw, sign_target=True)
    rec = dict(side=side, word="".join(map(str, sd.word)), red=sd.red, slots=sd.slots, m=sd.m,
               N=sum(1 for c in sd.word[:-1] if c == sd.word[-1]))
    rec["tensor_R"] = sd.tensor_check(Rtw)
    rec["tensor_H"] = sd.tensor_check(Htw)
    mu0 = bare_coeff(O, R)
    rec["mu0"] = str(mu0)
    rec["nR"] = sum(len(list(x)) for r in R.values() for x in r.values())
    rec["nH"] = sum(len(list(x)) for r in H.values() for x in r.values())
    if do_check and mu0 is not None:
        t0 = time.time()
        zero = O.zero
        Rf, Hf = T.as_fn(R), T.as_fn(H)
        # a piece (15 --maxup K): only the sources with at most K elements up in the two-stack envelope
        okL = (lambda I: True) if maxup is None else (lambda I: len(I) + (1 if side == "Y" else 0) <= maxup)
        badR = [I for I in O.CL() if okL(I) and T.addrows(T.compose(O.dL, Rf, I, zero), T.compose(Rf, O.dR, I, zero))]
        rhs_polys, badH = {}, []
        srcs = [I for I in (O.CL() if side == "Y" else O.CR()) if maxup is None or len(I) + (1 if side == "Y" else 0) <= maxup]
        rec["checked_sources"] = len(srcs)
        for I in srcs:
            if side == "Y":
                lhs = T.addrows(T.compose(Rf, O.F, I, zero), T.compose(O.dL, Hf, I, zero), T.compose(Hf, O.dL, I, zero))
            else:
                lhs = T.addrows(T.compose(O.F, Rf, I, zero), T.compose(O.dR, Hf, I, zero), T.compose(Hf, O.dR, I, zero))
            f = T.diag_poly(O, lhs, I)
            if f is None:
                badH.append(I)
                continue
            rhs_polys[I] = f
        # the RHS must be b * x_m with one constant b
        bs = set()
        for I, f in rhs_polys.items():
            x = O.xm(I)
            q, r = f.quo_rem(x)
            if not r.is_zero() or q.degree() > 0 and any(v.startswith("x") for v in map(str, q.variables())):
                bs.add("not b*x_m: %s" % f)
            else:
                bs.add(str(q))
        rec["checkR_bad"] = len(badR)
        rec["checkH_nondiag"] = len(badH)
        rec["b"] = sorted(bs)
        rec["seconds_check"] = round(time.time() - t0, 1)
    return rec, R, H


def step_from_brane(br, k, m):
    ctx, env, ideal = br["ctx"], br["env"], br["ideal"]
    diff = ideal[k] - ideal[m]
    if len(diff) != 1:
        return None
    (p,) = diff
    Sk, Sm = env[k], env[m]
    if not (Sk.left == Sm.left + [p] and Sm.right == Sk.right + [p]):
        return "chains"
    chains = dict(src=(Sk.left, Sk.right), tgt=(Sm.left, Sm.right))
    return L.StepData(ctx, ideal[m], p, chains=chains)


def run_component(tag, step, G, do_check=True, sides=("Y", "X"), maxup=None):
    t0 = time.time()
    pieces, counts = classify(step, G)
    rec = dict(tag=tag, p=step.p, J=sorted(step.J), chains=dict(src=step.chains["src"], tgt=step.chains["tgt"]), counts=counts)
    maps = {}
    for side in sides:
        try:
            r, R, H = analyse_side(step, pieces, side, do_check, maxup)
        except AssertionError as e:
            r, R, H = dict(side=side, error=str(e)[:300]), {}, {}
        rec[side] = r
        maps[side] = dict(R=T.map_to_json(R), H=T.map_to_json(H))
    rec["seconds"] = round(time.time() - t0, 1)
    log("%s p=%s J=%s counts=%s" % (tag, step.p, sorted(step.J), counts))
    for side in sides:
        r = rec[side]
        log("   %s: word %s red %s N=%s mu0=%s nR=%s nH=%s tensorR=%s tensorH=%s R-anti-bad=%s H-nondiag=%s b=%s [%ss]" % (
            side, r.get("word"), r.get("red"), r.get("N"), r.get("mu0"), r.get("nR"), r.get("nH"), r.get("tensor_R"),
            r.get("tensor_H"), r.get("checkR_bad"), r.get("checkH_nondiag"), r.get("b"), r.get("seconds_check")))
        if "error" in r:
            log("   %s: ERROR %s" % (side, r["error"]))
    return rec, maps


if __name__ == "__main__":
    path = sys.argv[1]
    args = sys.argv[2:]
    only = None
    out = None
    sides = [s for s in ("Y", "X") if "--no" + s not in args]
    for i, a in enumerate(args):
        if a == "--only":
            only = set(args[i + 1].split(","))
        if a == "--out":
            out = args[i + 1]
    raw = json.load(open(path))
    results = []
    base = os.path.splitext(os.path.basename(path))[0]
    if "components" in raw:
        br = LD.load_brane(path)
        for key, crec in sorted(raw["components"].items(), key=lambda kv: [int(z) for z in kv[0].split("->")]):
            if crec.get("order") != 1 or not crec.get("terms_list"):
                continue
            if only and key not in only:
                continue
            k, m = [int(z) for z in key.split("->")]
            st = step_from_brane(br, k, m)
            if st is None or st == "chains":
                log("%s %s: skipped (%s)" % (base, key, st))
                results.append(dict(tag="%s:%s" % (base, key), skipped=str(st)))
                continue
            rec, maps = run_component("%s:%s" % (base, key), st, br["g"][(k, m)], sides=sides)
            rec["case"] = raw.get("case")
            results.append(dict(record=rec, maps=maps))
    else:
        R0 = LD.load_first(path)
        maxup = None
        if "piece" in raw and "maxup" in str(raw["piece"]):
            maxup = int(str(raw["piece"]).split("maxup")[1].strip(" )"))
        rec, maps = run_component(base, R0["step"], R0["G"], sides=sides, maxup=maxup)
        rec["maxup"] = maxup
        rec["case"] = raw.get("case") or raw.get("tag")
        results.append(dict(record=rec, maps=maps))
    out = out or os.path.join(HERE, "16_data", "onestack_%s.json" % base)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(dict(source=os.path.basename(path), ct=LD.poset_of(raw).ct, results=results), open(out, "w"))
    log("wrote", out)
