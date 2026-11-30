"""
R27 -- compare the referee's canonical basis (R27_logs/cb_CASE.json, from R27_cb.py) with the KLRW-side data of fronts 21
and 23 (no input from fronts 26 / 27):
  (1) 21_data/types.json: Ext polynomials of the types (multiset), and for sl_4 omega_2 the labels type -> state
      ("s" = whole state, "summand of s"): type by type;
  (2) 23_data/chars_CASE.json: graded characters dim_q e_s L_K of all simples at all states (from 21's vertex
      multiplicities and Cartan matrices).  The coefficient of b_k in m_s times prod [a]! (runs of s) must be the character
      of the simple L_k at s (Webster: [A e_s] = sum_T dim_q(e_s L_T) [P_T], up to q <-> 1/q).  Characters match b_k <-> K;
      then E_k is compared with the Ext polynomial of K (t^codim IP(t^2), the label 23 attached to 21's type, which equals
      21's KLRW Ext polynomial of that type).

    python3 R27_compare.py CASE
"""
import sys, os, json
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
case = sys.argv[1]
cb = json.load(open(os.path.join(HERE, "R27_logs", "cb_%s.json" % case)))
N = cb["N"]
E = [tuple(e) for e in cb["E"]]
dim = cb["dim"]


def norm_poly(lst):
    lst = list(lst)
    while lst and lst[-1] == 0:
        lst.pop()
    return tuple(lst)


def ext21(T):
    """21's convention: E(t) = t^shift_t * sum_i ext[i] t^(2i)"""
    out = [0] * (T["shift_t"] + 2 * len(T["ext"]))
    for i, c in enumerate(T["ext"]):
        out[T["shift_t"] + 2 * i] += c
    return norm_poly(out)


t21 = json.load(open(os.path.join(HERE, "21_data", "types.json")))[case]["types"]
mine = Counter(norm_poly(e) for e in E)
theirs = Counter(ext21(T) for T in t21)
print("%s: %d canonical basis elements; multiset of E_k = multiset of 21's Ext polynomials (%d types): %s"
      % (case, dim, len(t21), mine == theirs))

states = cb["states"]


def canon_state(s):
    toks = []
    for tk in s.split():
        if "^(" in tk:
            x, r = tk.split("^(")
            toks += [x] * int(r.rstrip(")"))
        else:
            toks.append(tk)
    return " ".join(toks)


labels = json.load(open(os.path.join(HERE, "21_data", "types.json")))[case].get("labels")
if labels:
    assigned = {}
    summ = {}
    fails = []
    for T, lab in labels.items():
        T = int(T)
        if lab.startswith("summand of "):
            summ[T] = canon_state(lab[len("summand of "):])
            continue
        s = canon_state(lab)
        ex = states[s]
        if len(ex) == 1 and list(ex.values())[0] == {"0": 1}:
            assigned[T] = int(list(ex)[0])
        else:
            fails.append((T, s, ex))
    used = set(assigned.values())
    for T, s in summ.items():
        cand = [int(k) for k in states[s] if int(k) not in used]
        # the summand label: the remaining canonical basis element(s) of m_s
        assigned[T] = cand[0] if len(cand) == 1 else None
        if len(cand) != 1:
            fails.append((T, s, states[s]))
    inj = len(set(x for x in assigned.values() if x is not None)) == len([x for x in assigned.values() if x is not None])
    agree = sum(1 for T, k in assigned.items() if k is not None and norm_poly(E[k]) == ext21(t21[T]))
    print("  21's labels: whole-state labels with m_s a single canonical basis element: %d / %d; summand labels resolved "
          "uniquely: %d / %d; assignment injective: %s; E_k = 21's Ext type by type: %d / %d; failures %s"
          % (len(labels) - len(summ) - sum(1 for f in fails if f[0] not in summ), len(labels) - len(summ),
             sum(1 for T in summ if assigned[T] is not None), len(summ), inj, agree, len(t21), fails[:3]))

# characters
cf = os.path.join(HERE, "23_data", "chars_%s.json" % case)
if os.path.exists(cf):
    ch = json.load(open(cf))

    def runs_fact(s):
        """prod over maximal black runs of [a]! as dict exponent -> coeff"""
        toks = s.split()
        rl = []
        prev, r = None, 0
        for tk in toks:
            if tk == prev and not tk.startswith("W"):
                r += 1
            else:
                if r > 1:
                    rl.append(r)
                prev, r = tk, 1
        if r > 1:
            rl.append(r)
        pol = {0: 1}
        for a in rl:
            for m in range(1, a + 1):
                q = {m - 1 - 2 * j: 1 for j in range(m)}
                new = defaultdict(int)
                for e1, c1 in pol.items():
                    for e2, c2 in q.items():
                        new[e1 + e2] += c1 * c2
                pol = dict(new)
        return pol

    def mul(p, q):
        new = defaultdict(int)
        for e1, c1 in p.items():
            for e2, c2 in q.items():
                new[e1 + e2] += c1 * c2
        return {e: c for e, c in new.items() if c}

    mychar = [dict() for _ in range(dim)]
    for s, ex in states.items():
        rf = runs_fact(s)
        for k, d in ex.items():
            mychar[int(k)][s] = mul({int(e): c for e, c in d.items()}, rf)
    res = {}
    for sign in (1, -1):
        keyed = {}
        for k in range(dim):
            key = tuple(sorted((s, tuple(sorted((sign * e, c) for e, c in d.items()))) for s, d in mychar[k].items()))
            keyed.setdefault(key, []).append(k)
        match = {}
        for K, chK in ch["chars"].items():
            off = ch.get("offsets", {}).get(K, 0)      # 23 stored these simples with a grading offset
            key = tuple(sorted((s, tuple(sorted((sign * sign * (int(e) - off), c) for e, c in d.items() if c)))
                               for s, d in chK.items()))
            if key in keyed and len(keyed[key]) == 1:
                match[K] = keyed[key][0]
        res[sign] = match
    sign = max(res, key=lambda x: len(res[x]))
    match = res[sign]
    nstates_char = len({s for K in ch["chars"] for s in ch["chars"][K]})
    print("  (23's characters compared after removing the grading offsets 23 recorded for %d simples)"
          % sum(1 for o in ch.get("offsets", {}).values() if o))
    print("  23's characters (%d simples, %d states with non-zero character; my expansion covers %d states): matched "
          "by the full character with v = q^%d: %d / %d (other orientation: %d); injective: %s"
          % (len(ch["chars"]), nstates_char, len(states), sign, len(match), len(ch["chars"]),
             len(res[-sign]), len(set(match.values())) == len(match)))

    def ext_model(K):
        comp = ch["components"][K]
        ip = comp["ip"]
        out = [0] * (2 * N + 1)
        for j, c in enumerate(ip):
            out[comp["codim"] + 2 * j] += c
        return norm_poly(out)
    agree = sum(1 for K, k in match.items() if norm_poly(E[k]) == ext_model(K))
    print("  E_k = Ext polynomial attached to the matched simple (t^codim IP(t^2), = 21's KLRW Ext): %d / %d"
          % (agree, len(match)))
    # 21's rep_state for each type: the matched canonical basis element must occur in m_{rep_state}
    probe = ch["type_probe"]
    okp = sum(1 for K, k in match.items() if str(k) in states.get(canon_state(probe[K]), {}))
    print("  the matched b_k occurs in m_s for s = 21's representative state of the type: %d / %d" % (okp, len(match)))
    # 23's labels vs 21's types: (representative state, Ext) pairs as multisets
    c23 = Counter((canon_state(probe[K]), ext_model(K)) for K in ch["chars"])
    c21 = Counter((canon_state(T["rep_state"]), ext21(T)) for T in t21)
    print("  (representative state, Ext) pairs: 23's labelled simples = 21's types as multisets: %s" % (c23 == c21))
