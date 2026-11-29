# 13 — The recursion after a cyclic step, as a formula that runs

## RESUME NOTES (keep at the top; updated after every result)

* **State (v6 = current default of `checks/13_lib.py`):** generator `h_k` = `ζ_k` + 11's transport `T` of
  the prefix differential (tree terms, and non-involution "hand-over" terms outside cyclic components; `T` with
  the sign `δ` of Def. 2.5′, which makes `T(tree terms)` = 11's transport row in every case) + cyclic
  elements `E_Q` of pure pair configurations (kiss dots at sources/sinks, `j`-place dots at in-between nodes,
  rule-H copies with Koszul signs). Precise statement: §2 (Defs. 2.1–2.5′) and §6.
* **Passes (v6):** regression of all first-step results of 11 (68 cubes + 15 pieces); Conjecture T through
  the driver (8 cycle-free words); all 33 second-step cubes (5 words of 11 §4.8, 28 words `p·c`); 69/72 third-step
  cubes of length 9; 2/8 length-10 cubes; 74/89 stored 08 pieces beyond the thresholds; the whole `sl_8 ω_4`
  poset (closed piece); capped pieces of the whole `E_6 ω_1` poset and of `E_7` up to slot 18. Table: §7.
* **Open failures (v6, §4.4):** several pair choices (`112211221`, `221122112`, `221322132`); a cycle through a
  block — blocked pure pair configurations, excluded by Def. 2.1, missing term solved exactly for
  `E6w1_15__7-11-12-14-15` (one bijection `(2 7)(3 11)(4 12)(6 14)(10 15)`); presumably also
  `D6w6_14__4-7-10-12-13-14`, the `E_7` analogues, the `D_6` whole poset; tadpole at `E_7` slot 20; length 10
  `1221122112`, `2112211221`, `1122112211`, `2213221312` (6 of 8 length-10 words).
* **All runs finished except** the last stored piece `E6w1_16__7-8-11-13-14-15` (still running at hand-over,
  appends to `13_logs/pieces_v6_E6w1_16.log`; not counted). Final table: §7, `python3 checks/13_summary.py v6`
  (→ `checks/13_data/summary_v6.txt`).
* **Next (for a successor):** cyclic elements of *blocked* pure pair configurations (the solved
  `E6w1_15__7-11-12-14-15` term is the first datum; solve the `D_6`/`E_7` analogues with `13_solve.py … near=1`);
  several pair choices (`112211221`: needs a sparser ansatz); tadpoles (`E_7` slot 20).
* **History of the rule** (versions v1–v6 and the failure that forced each change): §3.5. Old logs:
  `13_logs/old_rule/` (v1), `13_logs/v2/` … `13_logs/v5/`; v6 logs `13_logs/*_v6*.log`, data `13_data/*_v6.jsonl`.

---

Notation: `../PROOFS.md` §1, `README_FOR_PROVERS.md`, 06 §§1–5, 08 §§1, 6, 11 §§1, 4. Product `ab` = first
`a`. "[proved]", "[computed]", "[conjectured]" as in 06/08/11. All scripts in `proofs/checks/`, run with
`sage -python` from there.

## 0. What has to be made to run

At the step `w = w′·c` (last slot `m`, `Same = {a < m : c(a) = c}`), 06 Prop. 5.2:

    ζ_m F = Φ_m − h(1 ⊗ d′) − (d′ ⊗ 1)h                                           (★)

with `d′ = d_{m−1}` the differential of the prefix (itself obtained by the same division). If `w′` is
cycle-free, `h` = the transport formula (11 Def. 4.5) works in every tested case. After a cyclic
step the tree transport fails exactly when the prefix has a cyclic configuration whose mover has
the colour `c` (11 §4.8, 14 cases).

## 1. The cyclic element of a pure pair configuration: what the texts say (extraction)

### 1.1 Objects (11 Lemma 4.11 [proved])

For `I ∋ m` and `j ∈ Same ∖ I`, `F ↦ P = {(j,m)} ∪ F` is a bijection from the configurations (no blocks,
any link graph) of `w′` at `V = (I∖m) ∪ j` with mover `j` onto the sets `P` of pairwise disjoint pairs
`(a<b)`, `a ∉ I`, `b ∈ I`, equal colours, containing `(j,m)` (all other `b < m`); link graphs agree with
the mover becoming the node `(j,m)` (the *arc*). `σ_P = ∏_{(a,b)∈P}(a b)`, target `J = σ_P(I)`.
Tree `P` → transport term (11 Def. 4.5). Cyclic `P` → *cyclic element* `E_P` (to be defined).

### 1.2 Leading dotted part (from 08 Prop. 6.2 transferred by 11 §4.8)

Order the nodes of `P` by `b` (the arc has `b = m`, the largest: **the arc is always a sink**).
For a link `e = (v,w)` on the cycle let `T_e = P − e` (spanning tree rooted at the arc),
`sign(T_e)`, `mono(T_e)` its transport sign and monomial (Def. 4.5 step 4: `ε (−r_c) ∏_q r_q t_{q,par(q)} (−1)^{[x_q∈I]}`),
`c_e(v) = sign(T_e) mono(T_e) t_{c(v),c(w)}`. Then (claimed by 11 §4.8, checked by hand on 8 cases):

* source/sink pair `v = (a,b)`: `D_v = c_e(v)(x_a + x_b)`;
* in-between: `D_v = 0`;
* the arc (sink): `D_arc = c_e(arc)·(x_j + x_m)` ("`±(x_j + x_m)`");

times `Z_j = ∏_{a ∈ Same∖j} (x_a − x_m)` (in the cases seen `Λ_j = ∅`, so `W_j = 1`).

**Ambiguity A1.** Where the dots are read (source / after `LS_j` / klrw basis braid of `σ_P` with dots
at the source). The solved `dh` (11 logs) are in the klrw basis with source dots. Dot positions differ
by hand-over terms (Lemma 1.1 of 06), so A1 is coupled to the hand-over rules.

**Ambiguity A2.** The arc term is determined only modulo the pure pair-4-cycle gauge `ζ_m·h_C` (08
Prop. 1.4): `12211221` gave `(x_1 + x_4 − 2x_5)`, `11221122` `…+2x_8`, i.e. `x_j + x_m` mod `x_j − x_m`.

### 1.3 Hand-over terms (11 §4.8 items 2, 3 and the D_6 / sl_8 / E_6 analyses)

Extracted, in the language of bijections (all observed in the l1-minimal solved corrections `dh`):

* (a) *rule-H-type terms for two pairs of colour `c`* (D_6 14: `q = (2,7)`, arc `(11,14)`; sl_8 16:
  `q = (1,6)`, arc `(11,16)`): with `b_q < a_arc = j`, terms at `I → J∖{j}∪{b_q}` with bijection
  `(b_q j)∘σ_P` and at `I∖{b_q}∪{j} → J` with bijection `σ_P∘(b_q j)`; coefficient `+Z·(monomial)·r_c`
  (with `Z = Z_j` resp. `Z_{b_q}` at the respective source). 11 calls the first "transport of the b-slot
  hand-over with `+r_c Z_j`" and the second "mirrored hand-over through the other chain slot".
* (b) *in-between hand-overs*: for an in-between node `(a,b)` and an unaffected slot `u` of its colour
  crossed by one of its strands (D_6: `u = 8` inside `(3,12)`; sl_8: `7` in `(2,12)`, `10` in `(5,15)`):
  bijection `σ_P` with `(a b)` replaced by `(a u b)`, coefficient `+Z·(mono with one t changed)·r`.
  This is 08's "mix" rule (dots right before/after the node's own move).
* (c) *hand-overs between nested pairs of one colour* (E_6 15: `(3 11 6 14)`, `(3 14 6 11)`), signs `∓`.
* (d) *chain hand-overs through an unaffected colour-`c` slot `u < j`, `u ∉ I`* (E_6 15: `u = 5`):
  `(u j)∘σ_P` at `I → J∖{j}∪{u}` and, at `I ∪ {j}`, the hand-over of the arc `(u, m)` with the right strand `j`.
  These are transport terms of other arcs `(u,m)` whose (chain, forest) hanging graph is cyclic.

**Ambiguity A3.** Signs of (b)–(d) are given in the logs only for one gauge representative (l1-minimal,
local solves are not unique). To be fixed by running the recursion with a generator and testing
exactness, not by matching `dh`.

## 2. The definition as implemented (`checks/13_lib.py`, class `Gen`)

Fix the step `k` (colour `c = c(k)`, `Same = {a < k : c(a) = c}`; slots `> k` are spectators) and a vertex
`I ∋ k`.

**Definition 2.1 (pure pair configurations).** A *pure pair configuration rooted at the arc `(j,k)`* is a
set `Q = {(j,k)} ∪ F`, `j ∈ Same ∖ I`, `F` pairwise disjoint pairs `(a<b)`, `c(a) = c(b)`, `a ∉ I`, `b ∈ I`,
`b < k`, `a ≠ j`, such that no two members of `Q` are *blocked* (interlaced with equal colours) and the
*link graph* (vertices `Q`, an edge for every interlaced couple of adjacent colours) is connected.
`σ_Q = ∏_{(a,b)∈Q} (a b)`, `J = σ_Q(I)`. (By 11 Lemma 4.11 these are exactly the prefix configurations at
`(I∖k) ∪ j` with mover `j`, the mover becoming the arc.) Implemented: `Gen.configs` (first Betti number
`≤ 1` by default).

**Definition 2.2 (signs).** For a spanning tree `T` of the link graph, rooted at the arc:
`κ(T) = ε · (−r_c) · ∏_{q ≠ arc} r_{c(q)} t_{c(q), c(x_q)} (−1)^{[x_q ∈ I]}`, `ε` = sign of the permutation
sorting `(σ_Q(x))_{x∈I increasing}`, `x_q` the *connector* (the parent's slot inside `q`: `b_p` if `a_p < a_q`,
else `a_p`; for the arc as parent it is `j`). For a tree `Q` this is the coefficient of 11 Def. 4.5.
For a cycle link `e = (v,w)`: `c_e(v) = κ(Q − e) · t_{c(v), c(w)}`.
*Status* of a cycle node `v` (nodes ordered by `b`; the arc has `b = k`, so it is always a **sink**):
source / sink / in-between as in 08 Prop. 6.2.

**Definition 2.3 (time-ordered drawings).** From `std I`: first the *left events* (the strand of `a`
moves outwards from place `a` to place `b`, passing the left strands whose current place is `< b`), in a
given order, then the *right events* (the strand of `b` moves inwards from place `b` to place `a`, passing
the right strands whose place is `> a`). *Canonical order*: left events by decreasing `b` (so the arc's left
event — the slide `LS_j` of 11 Def. 4.5 — comes first), right events by increasing `b`. Every drawing
carries the factor `Z_j = ∏_{a∈Same, a≠j, a∉Λ_j}(x_a − x_k)` at the source and
`W_j = ∏_{y∈Λ_j}(x_y − x_k)` right after the arc's left event (`Λ_j` = colour-`c` slots in `(j,k)` not in `I`),
exactly as in 11 Def. 4.5. For a tree `Q` the canonical drawing is the transport term (a reduced word of
the same permutation as 11's `LS_j · β_F`).

**Definition 2.4 (kiss elements; 08 §6.3 / `../../cycle3.py`, transferred).** For a cycle link `e = (x,y)`,
`b_x < b_y`, and a side `R`/`L`: change the canonical order minimally so that on that side the events of `x`
and `y` are drawn in the wrong order (R: `y` right before `x`; L: `x` right before `y`), all other links keeping
their order; then the strands of `x`, `y` on that side cross twice; delete both crossings; the strand that
moves second gets its dot at the first touching point, the one that moves first at the second. This gives
two drawings `K_e^side(x)`, `K_e^side(y)` with one extra dot.

**Definition 2.5 (the cyclic element).** For `Q` with one cycle, passing through the arc:

    E_Q = Σ_{e=(v,w) on the cycle} Σ_{u ∈ {v,w}} c_e(u) · E_e(u)
          + Σ_{rule-H couples} (copies, below),

* `u` a source or sink: `E_e(u) = K_e^{side}(u)`, side `R` if the other end of `e` has the smaller `b` of
  the two cycle neighbours of `u`, else `L` (08's "mix" rule);
* `u` in-between, `n = (a,b)`: `E_e(u) =` the canonical drawing with dots on both strands of `u`: if `u` is the
  larger end of `e`, `x_a` right before `a`'s own (left) move and `x_b` right after `b`'s own (right) move;
  if the smaller, `x_a` right after, `x_b` right before. (Leading parts cancel between the two links at `u`;
  what is left are hand-overs with the same-coloured strands crossed by `a` or `b` during their own moves.)
  **Version v3 ("j-place", `OPT["inb_mode"] = "jplace"`, now the default):** for the link to the larger
  neighbour the dots are not read after / before the whole own move but at the moment the strand passes
  the place `j` of the arc's left end (L strand: before the first passed place `> j`; R strand: before the
  first passed place `< j`). Equivalently: the in-between hand-overs are those with same-coloured strands at
  places `s < j`. (Forced by `213221332`, where the hand-over `(3 7 8)` with the unaffected `u = 7 ∈ (j,k) =
  (5,9)` must be absent, while `D_6` 14 (`u = 8 < 11`), `sl_8` 16 (`u = 7, 10 < 11`) and the nested pair of
  `E_6` 15 (place `6 < 10`) need theirs.)
* *rule-H copies* (3): for cycle nodes `q` (source or sink) and `p` (any) of one colour with `b_q < a_p`, put
  `τ = (b_q a_p)` and add `−c(q) r_{c(q)}` times the transport-type drawing (Z, LS, W, leftmost bubble sort) of
  `τ∘σ_Q` at `I → τ(J)` and of `σ_Q∘τ` at `τ(I) → J` (08 rule H with the lower node `q` in the role of the
  mover). In all cases met so far `p` = the arc. (The Z-factor of a drawing is always `Z_{j′}` with `j′` the
  slot whose strand ends at `−k`, i.e. `j′ = σ^{−1}(k)`.)
* *rule-H copies with an unaffected slot* (4): for the arc `p = (j,k)` and every slot `u < j` of colour `c`
  with `u ∉ I` and `u` in no pair of `Q`, put `τ = (u j)` and add `−c(arc) r_c` times the transport-type
  drawing of `τ∘σ_Q` at `I → τ(J)` and of `σ_Q∘τ` at `I ∪ {j} → σ_Q τ(I ∪ {j}) = J ∪ {u}` (the unaffected
  slot playing a degenerate lower node `a = b = u`; source `I ∖ {b_q} ∪ {a_p}` read with `b_q = u ∉ I`).
  **Sign caveat:** with `c(q)` replaced by `c(arc)` the sign is opposite to that of (3) in terms of `c(p)`;
  supported by the three N-type E thresholds only (one family, fewer than 5 independent instances).
  **Superseded by (3u)** — the length-9 word `122132231` needs the opposite sign (with it: exact, `= N_T^mon`).

**(3u) Unified rule H (the version now implemented, `OPT["ruleH_mode"] = "uniform"`).** Let `p` = the arc
`(j,k)`. The *lower objects* are the pairs `q ∈ Q` of colour `c` with `b_q < j` and the unaffected slots
`u < j` of colour `c` with `u ∉ I`, `u` in no pair of `Q` (put `b_q := u`). For each, `τ = (b_q j)`, and add

    c(arc) · r_c · (−1)^{#{y ∈ J : b_q < y < j}} × [ drawing of τ∘σ_Q at I → τ(J)  +  drawing of σ_Q∘τ at I∖{b_q}∪{j} → σ_Qτ(I∖{b_q}∪{j}) ],

"drawing" = the transport-type diagram `Z_{j′} LS_{j′} W_{j′} β` of the bijection (`j′` = its preimage of `k`).
`c(arc)` is the common value `c_e(arc) = c_{e′}(arc)` of the two cycle links at the arc (a sink).
For a pair `q` this is rule (3) whenever `c(q) = −c(arc)` and no slot of `J` lies in `(b_q, j)` (all cases
of (3) met: D_6 14, sl_8 16, `12211221`, `21122112`, `21322132`); for `u` it is rule (4) with the sign
`(−1)^{#J ∩ (u,j)}`: `E_6` 15 (`u = 5`, `J ∩ (5,10) = {6}`: sign −), `122132231` (`u = 1`, `J ∩ (1,4) = {2,3}`: +).
The sign `(−1)^{#J ∩ (b_q, j)}` is exactly the change of the Koszul sign `ε` when the value `j` of `σ` is
replaced by `b_q` (the transport sign of `τ∘σ_Q` relative to that of `σ_Q`).
**v4–v6 (current):** each of the two copies gets `c(arc) · r_c · ε(copy)/ε(σ_Q)`, where `ε(copy)` is the sign of
the permutation sorting the values of the copy's bijection on its own source (`τ∘σ_Q` on `I`, `σ_Q∘τ` on
`I ∖ {b_q} ∪ {j}`). For the target copy this is `(−1)^{#J∩(b_q,j)}`; for the source copy of a pair it is the
same; for the source copy of an unaffected slot it can differ — `132213221` (`u = 1`, arc `(5,9)`, source
`{5,6,7,8,9}`) needs it (with `(−1)^{#J∩(b_q,j)}` the copy has the wrong sign; 7 non-divisible components).

`h_k(I) = (transport row of 11 Def. 4.5) + Σ_Q E_Q` (all `Q` at all sources whose copies land at `I`).

**Definition 2.5′ (the term-by-term transport `T`, and ingredient (5)).** For a klrw basis term
`a · β_τ : V → K` of the prefix differential `d_{k−1}` whose only strand crossing `W` is `s`, `c(s) = c(k)`:
`T(a β_τ) = δ · (−r_c) · a(dots by label, at std I) · Z_s LS_s W_s β` from `I = V ∖ s ∪ k` with the bijection
`τ∘(s k)` (11 §4.7(b), variant A: the mover's dots stay on its label), where (v6)
`δ = ε(I, τ∘(s k)) · κ_V(τ) · (−1)^{n_root}`: `ε` the sign sorting the values of `τ∘(s k)` on `I`, `κ_V(τ)` the
Koszul sign of the prefix term (`formula.Stack.koszul`), `n_root` the number of right exchanges `(τ(b), b)` of
`τ` with `τ(b) < s < b` and `c(b) ∼ c(s)`. [computed, `13_Tcheck.py` with `T_SIGN=delta`: `T(tree terms) =` the
transport row in every component for `12211221`, `221322123`, `122132213`, `21322134`; without `δ` (as in 11's
`11_transport_cyc.py`) it fails in 40 components of `221322123` and 32 of `122132213` (`δ = −1` exactly there; for `122122`, `12211221`, `1221222` `δ = 1` throughout).] Ingredient (5)
(`OPT["T_other"]`; v5/v6 value `"handover"`): add `T(t)` for every term `t` of `d_{k−1}(V → K)` that is **not a
tree term**, whose bijection is **not an involution** (a hand-over shape), and whose component `V → K` is **not**
the component of a cyclic configuration with mover `s` (those are replaced by `E_Q`). So, uniformly:

    h_k = ζ_k + T( d_{k−1} restricted to the components that are not cyclic components of a mover of colour c(k) )
              + Σ_{cyclic Q} E_Q .

**Definition 2.6 (the recursion).** `D(0) = 0`. `D(k, I) = D(k−1, I)` for `k ∉ I`; for `k ∈ I` its components
fixing `k` are `D(k−1, I)` (the spectator `k` on the right, with its Koszul sign) and

    D(k, I → K) = ζ_k(I)^{−1} [ s_0(I,k) Φ_k(I) δ_{K, I∖k} + Σ_{J∋k} D(k−1, I→J) h_k(J→K) − Σ_{J∌k} h_k(I→J) D(k−1, J→K) ]

(exact division coefficient by coefficient in the klrw basis, dots at the source; a component that is not
divisible is reported). For a cycle-free prefix `w_{≤k}` the driver may use the tree formula instead
(Conjecture T says the quotient is the tree formula; checked separately, §3.0).

*Ambiguities resolved.* A1: dots of sources/sinks at the kiss points (not at the source, not after `LS_j`);
the version "all dots at the source" fails (§3.2). A2: the arc's dots `x_j + x_k` (kiss rule); the stored
`N_T^mon` differ by the pair-4-cycle gauge, accepted by the comparison modulo 08's kernel. A3: signs of the
hand-overs are those of the kiss / mix drawings — nothing is fitted.

## 3. Results

### 3.1 Second step, the five length-8 words of 11 §4.8 [computed]

`sage -python 13_run.py cube A 3 RED WORD ref=08_data/A3_W<red>_<word>_mon_dotted_R3.json` (whole cube,
256 vertices, ~10 s each; log `checks/13_logs/second8_five.log`; all re-confirmed with v6,
`checks/13_logs/beyond8_v6.log`):

| word (red) | cyclic elements | non-divisible (tree transport only) | non-divisible (13) | `d² ≠ 0` vertices | vs `N_T^mon` |
|---|---|---|---|---|---|
| `22132213` (2) | 1 | 8 | 0 | 0 | 1542 equal, 6 differ, difference in span(kernel) |
| `12211221` (1) | 1 (+2 rule-H copies) | 18 | 0 | 0 | 1820 / 6, in span(kernel) |
| `11221122` (1) | 1 | 8 | 0 | 0 | 1710 / 4, in span(kernel) |
| `21122112` (2) | 1 (+2 copies) | 18 | 0 | 0 | 1820 / 6, in span(kernel) |
| `13221322` (1) | 1 | 8 | 0 | 0 | 1548 / 6, in span(kernel) |

For `22132213` the generated cyclic element is, term by term, the solved correction of 11 (`second8_A3_W2_22132213.log`:
the two hand-overs `(1 5 2 6)`, `(1 6 2 5)` with `∓r_1r_2³r_3t_12t_21t_23²`, coming out of the kiss
drawings of the nested colour-2 sources `(1,6) ⊃ (2,5)`), the dotted part differing by `(x_4 − x_8)·`(gauge).
For `E_6 ω_1` slot 15 the generated element in `{7,11,14,15} → {2,3,6,10}` equals the solved correction of
11 (`second_E6w1_15_N_solve.log`) term by term, including the nested-pair hand-overs `(3 11 6 14)`,
`(3 14 6 11)` produced by the in-between rule.

### 3.0 Regression of the first cyclic step and of Conjecture T [computed]

* First cyclic step (prefix cycle-free; no cyclic pure pair configuration can occur, so `h` = tree
  transport): `13_batch.py 13_data/list_regress_first.txt` — the 8 cyclic classes of length 7, the 44
  length-8 cases of 11 §4.3, the 16 random cyclic words of 11 (`list_newcyclic.txt`): **68/68** exact, `d² = 0`
  on the whole cube, `= N_T^mon` where stored (`13_logs/regress_first.log`). The 8 threshold pieces of 11
  §4.4 (`sl_8 ω_4` 15, `D_6` 13, `E_6 ω_1/ω_6` 14 B and N, `E_7` 15 B and N): exact, `= N_T^mon`
  (`13_logs/regress_thresholds.log`); further stored threshold pieces with more slots in the top
  (`D6w6_13__5-7-…`, `__7-8-…`, `A7w4_15__4-6-…`, `E6w1_14__5-6-…`, `E6w6_14__5-7-…`, `E7w7_15__2-8-…`,
  `D7w7_16__…`): exact, `= N_T^mon` (logs `13_logs/old_rule/pieces_*.log`; no cyclic element involved).
* Conjecture T through this driver, every step by division (`13_run.py treecheck`): quotient = tree formula
  in every component (8 cycle-free words incl. `A_5 ω_3`, `D_5 ω_5`; `13_logs/treecheck.log`).

### 3.2 Negative controls [computed] (`13_logs/negctrl8.log`)

| change | `12211221` | `22132213` |
|---|---|---|
| none | exact | exact |
| dots of sources/sinks at the source of `I` (no kiss) | exact | 8 non-div. |
| dots at `s_1` (after `LS_j W_j`) | exact | 8 non-div. |
| dotted part with the opposite sign | 6 non-div. | 8 non-div. |
| rule-H copies with the opposite sign | 12 non-div. | exact (no copy) |
| rule-H copies omitted | 12 non-div. | exact |
| no cyclic elements at all | 18 non-div. | 8 non-div. |

On `E6w1_15__7-11-14-15`: unaffected-slot copies omitted or with the opposite sign: 4 non-divisible each.

### 3.3 All 28 words `p·c` (08 §11) [computed]

`13_batch.py 08_data/list_beyond8.txt` (`13_logs/beyond8_u.log`, with (5): `13_logs/beyond8_T.log`): **28/28**
exact in every component of the cube, `d² = 0`, quotient `= N_T^mon` modulo 08's kernel (22 words with
kernel 0: equal in every component; 6 with a pure pair-4-cycle: difference in the kernel). Cyclic elements
occur in 9 of them (`11221122, 12211221, 12213223, 13221322, 21122112, 21322132, 22112211, 22132213`, and
the D_4 cases have none); in the other 19 the tree transport suffices (the prefix has no cyclic
configuration with a mover of colour `c(8)` — 11's criterion), including the five words of 08's Observation
11.1 (their extra term of `F` comes out of the division by itself).

### 3.4 One slot beyond the minuscule thresholds [computed] (minimal pieces of 08)

| piece | slots | cyclic elements | result |
|---|---|---|---|
| `D6w6_14__7-12-13-14` | 14 | 1 (+2 rule-H copies) | exact, `d² = 0`, `= N_T^mon` (277 components) |
| `A7w4_16__6-12-15-16` | 16 | 1 (+2) | exact, `= N_T^mon` (330) |
| `E6w1_15__7-11-14-15` | 15 | 1 (+2 unaffected-slot copies) | exact, `= N_T^mon` (342) |
| `E7w7_16__10-11-15-16` | 16 | 1 (+2) | exact, `= N_T^mon` (342) |

### 3.5 Failures met on the way and how each was resolved [computed]

Each failure was located by a local joint solve of (★) for a correction `dh` of the *generated* `h`
(`checks/13_solve.py`: 11_repair's linear system — complete monotone ansatz on the cone components out of the
failing sources, `ε` of `r`-degree `≥ 3` — with the prefix differential = our own recursion `D(m−1)`), and the
ℓ¹-minimal `dh` compared with the generated terms.

| smallest failing case | non-div. | ℓ¹-minimal `dh` | diagnosis | refinement | other words it fixes |
|---|---|---|---|---|---|
| `E6w1_15__7-11-14-15` (v1 without (4)) | 4 | 2 chain terms `(5 10 15)`, `(5 15 10)` (11 §4.8) | hand-overs of the arc with the unaffected `u = 5 < j` | rule (4) → (3u) | `E7w7_16__10-11-15-16` |
| `122132231` (v1) | 13 | — | sign of (4) | (3u), sign `(−1)^{#J∩(u,j)}` | — |
| `112211212` (v2) | 5 | 2 terms = `T` of the prefix's Conj.-11.2 term `(1 6 8)(2 5)(4 7)` | non-configuration term of `d_8` with mover of colour `c(9)` | (5) `T_other` | `132213212`, `221122121`, `132213232` |
| `213221332` (v2+(5)) | 17 | `−`(generated in-between hand-over `(3 7 8)`) and its R-mirror | in-between hand-over with `u ∈ (j,k)` must vanish | j-place rule | `122112221` (+ others, see v4 runs) |
| `132213221` (v3) | 7 | `−2×` (generated free-slot source copy `(1 9 5)…`) | copy sign | Koszul sign of each copy (v4) | — |
| `221322123` (v5; also `122132213`) | 7, 13 | one term = `−2×` the generated `T`-term `(1 6 8)(2 5)(3 7)(4 9)` | the plain `T` has the wrong sign; plain `T` ≠ transport row even on tree terms when `δ = −1` | sign `δ` in `T` (v6) | `E7w7_16__10-11-14-15-16` |
| `122132233` (v4; also `213221322`, `112211222`, `132213222`, `221122111`) | 5–9 | — (found by switching `T_other` off: then exact) | the one `T`-term is a pure pair-4-cycle with a strand crossing `W` (08 family 2), e.g. `(1 4)(2 7)(3 6)(5 8)` at `{4,6,7,8} → {1,2,3}` | `T_other` only for non-involution terms (v5) | all five |

The five refinements are supported by: rule (3u) — 9 instances of copies (D_6 14, sl_8 16, E_6 15, E_7 16,
`12211221`, `21122112`, `21322132`, `122132231`, `132213221` and their colour swaps); (5) — 4 words
(`112211212`, `221122121`, `132213212`, `132213232`: two colour-swap pairs, so 2 independent); j-place — 2
words directly (`213221332`, `122112221`), consistent with 6 earlier ones; Koszul copy sign — 1 word directly
(`132213221`), consistent with all others; involution exclusion in (5) — 5 words. So (5), j-place and the
Koszul sign are each supported by fewer than 5 independent forcing instances; they are kept because they are
the natural choices (no parameter is fitted: each is the unique of two/three candidate conventions that
passes) and because the later runs (§4) test them on data they were not derived from.

### 3.6 Independent verification of stored differentials [computed]

`checks/13_save.py` writes the differential produced by the recursion (v6) on a whole cube in 08's json format
(`13_data/rec_<T><n>_W<red>_<word>.json`); `08_verify.py` (reads only the file; 08 §2.4) re-checks it
(`13_logs/verify_saved.log`):

| file | terms | `d² = 0` | homogeneous (klrw grading) | monotone | no `u` | all tree terms present |
|---|---|---|---|---|---|---|
| `rec_A3_W1_12211221.json` (second step) | 1855 | yes | yes | yes | yes | yes (1816) |
| `rec_A3_W2_22132213.json` (second step) | 1595 | yes | yes | yes | yes | yes (1536) |
| `rec_A3_W1_112211212.json` (third step; uses (5)) | 4960 | yes | yes | yes | yes | yes (4732) |

## 4. Third and further steps, pieces, full minuscule posets (v6) [computed]

### 4.1 Length 9 (`p·c·c′`, 08 §11; steps 7, 8, 9 all division steps; cyclic elements at two steps in 8 words)

`13_batch.py 13_data/list_beyond9_part_*` (`13_logs/beyond9_v6_a?.log`, `13_data/beyond9_v6.jsonl`; whole
cubes, 512 vertices, ~1 min each): **69 of 72 pass** (exact in every component, `d² = 0`, in the `N_T^mon`
family, equal to 08's stored `N_T^mon` modulo its kernel — kernels of dimension up to 142 at length 9). The three
failures are `112211221`, its colour swap `221122112`, and `221322132` (§4.4 (1)). (v2: 57/72, v5: 67/72.)

### 4.2 Length 10 (cyclic elements at steps 8, 9, 10)

`13_data/list_len10.txt` (8 words from `13_search.py`: `1221122111`, `1221122112`, `1122112211`,
`2112211221`, `1322132213`, `2213221312` in A_3, `1221122112`, `2112211221` in A_2), whole cubes (1024
vertices, 3–6 min each), no stored reference (exactness, `d² = 0`, `N_T^mon` family; `13_logs/len10_v6*.log`):
**2 of 8 pass** — `1221122111` (24 cyclic elements over three steps) and `1322132213` (16 cyclic elements,
4 `T`-terms); fail: `1221122112` (A_3 and A_2) and its colour swap `2112211221` (A_3 and A_2), all at step 10
with 42 components, `1122112211` (steps 9 and 10), `2213221312` (step 10, 70). Colour 1 (resp. 2) occurs five
or six times in all failing words — the several-pair-choice regime of §4.4 (1).

### 4.3 Pieces of 08 one and two slots beyond the thresholds, and the full posets

* Stored 08 pieces (`13_logs/pieces_v6_<prefix>.log`, summary `checks/13_data/summary_v6.txt`): **74 of 89
  pass** (one incomplete): `A7w4_16` 10/10, `D6w6_14` 12/14, `D6w6_15` 10/12, `E6w1_15` 12/15, `E6w1_16` 11/15,
  `E7w7_16` 12/15, `E7w7_17` 7/8. **Every failing piece has an extra slot next to the transported cyclic
  configuration in its top vertex: slot 12 (colour 2) in all 10 `E_6`/`E_7` failures, slot 10 (colour 6) in all 4
  `D_6` failures** — the "cycle through a block" family of §4.4 (2); every minimal piece passes.
* Full posets, `13_run.py autoplus` (tops = all minimal cyclic tops — `h`-tops and `F`-tops with ≤ 3 further
  pairs — of the steps `thr..m`, with and without the last slot; closure under `d`, capped; logs
  `13_logs/autoplus_v6_*.log`):

| poset | slots | vertices (cap) | result |
|---|---|---|---|
| `sl_8 ω_4` (whole poset) | 16 | 138 (closure complete) | **exact, `d² = 0`, in the `N_T^mon` family** |
| `E_6 ω_1` (whole poset) | 16 | 300 (capped) | exact, `d² = 0`, family |
| `D_6` half-spin (whole poset) | 15 | 300 (capped) | **fails**: step 14 at `{7,10,12,13,14}` (5 components; the extra-slot family), step 15 at `{7,12,13,14,15}` (6) |
| `E_7` prefix | 17 | 150 (capped) | exact, `d² = 0`, family |
| `E_7` prefix | 20 | 150 (capped) | **fails** at step 20, `{10,11,15,16,20}` (6 components): a *tadpole* — the arc `(14,20)` hangs off the pure pair-4-cycle `(3,10),(4,15),(8,11),(9,16)` (the gauge cycle of `E_7` slot 16), the arc is not on the cycle: not supported by Def. 2.5 (generator stat "unsupported: arc off the cycle") |

So the complete minuscule posets are reached for `sl_8 ω_4` (all 16 slots, closed piece) and, on a capped piece,
for `E_6 ω_1`; `D_6` fails inside the extra-slot family; `E_7` passes up to slot 18 on capped pieces (17, 18:
150 vertices each, v5/v6) and fails at slot 20 on the first configuration of a new type.

### 4.4 Open failures (v6)

1. **`112211221`** (A_3, red 1; and `221122112`): step 9 (`c = 1`, `Same = {1,2,5,6}`, colour 1 five times),
   13 non-divisible components at the sources `{5,7,8,9}`, `{x,5,7,8,9}`, `{5,6,7,8,9}`, `{x,5,6,7,8,9}`. At
   `I = {5,7,8,9}` there are two cyclic pure pair configurations with the same arc `(6,9)`, differing only in
   the colour-1 pair: `{(6,9),(1,5),(3,8),(4,7)}` and `{(6,9),(2,5),(3,8),(4,7)}` (08's family 3, "several pair
   choices among ≥ 4 slots of one colour", in degree 0). The joint solve with the full local ansatz has 2·10⁵
   unknowns (colour 1 occurs four times before slot 9, so `h` carries four extra dots) and did not finish
   in the time available; with the *structured* ansatz (`13_solve.py … ansatz=transport`: dh = monomial ×
   at most one dot × transport-type drawing of any bijection, on the cone components of the failing sources and
   their `d`-neighbours; 5 764 unknowns) the system is **not solvable** (rank 6640 vs 6641,
   `13_logs/solve_112211221_T.log`): the missing terms are either not of transport shape or sit at other
   sources. Not resolved. Also `221322132` (colour 2 five times, 17 components) is presumably of this kind (not
   analysed).
2. **Extra slot next to the transported configuration — a cycle through a block** (smallest:
   `E6w1_15__7-11-12-14-15`, step 15, 6 components from `I_0 = {7,11,12,14,15}`; also `D6w6_14__4-7-10-12-13-14`,
   step 14, 11 components; the `E_6`/`E_7` analogues and the `D_6` whole poset). The only cyclic configuration of
   Def. 2.1 at `I_0` is the one of the minimal piece `Q = {(10,15),(2,7),(3,14),(6,11)}` (which passes). Joint
   solves: with `dh` only on `I_0 → J`, `K_0 ∈ d(J)`: not solvable (rank 329/330); with all cone components out
   of `I_0` and its `d`-neighbours: not solvable (652/653); **with all cone components out of all sources at
   distance ≤ 1 from `I_0` (`near=1`, 2563 unknowns): solvable, and the ℓ¹-minimal correction is one bijection**
   (`13_logs/solve_E6w1_15__7-11-12-14-15_near1.log`):

       dh : I_0 → {2,3,4,6,10},  σ = (2 7)(3 11)(4 12)(6 14)(10 15),
            coefficient −(x_5 − x_15) · r_2 r_3 r_4⁴ r_5 · t_24 t_34 t_42 t_43 t_45²       (dot-free apart from Z_10),

   and the same term at the five sources `I_0 ∪ {x}`, `x ∈ {1,5,8,9,13}` (unaffected extra slots; signs
   `−,+,+,+,−`). The pairs of `σ` are the arc `(10,15)`, `(2,7)`, `(4,12)` and the **interlaced equal-coloured
   pairs** `(3,11)`, `(6,14)` (colour 4) — a *block* — with `(4,12)` (colour 2) and `(2,7)` (colour 3) each linked
   to **both** pairs of the block and the arc linked to both: a pure pair configuration that is "cyclic through a
   block" (11 §3.1's non-product terms, 08 §7 family 1 in degree 0). Its monomial is that of the spanning tree
   arc–`(3,11)`, arc–`(6,14)`, `(2,7)`–`(3,11)`, `(4,12)`–`(6,14)` times `r_4² t_43 t_42` (the block's `r_4²` and one
   `t` for each of the two remaining links). Def. 2.1 excludes blocked configurations, so the generator has no such
   term. One family of instances (`E_6`, and by analogy the `E_7` pieces with slot 12): **not enough to propose a
   rule**; recorded. For `D6w6_14__4-7-10-12-13-14` the analogous solve was not run.
3. **Tadpoles** (arc not on the cycle): first met at `E_7` slot 20 (above); the arc `(14,20)` is a tail of a pure
   pair-4-cycle of the prefix. Def. 2.5 has no rule for it (no instance anywhere else; 08 has 123 tadpole
   records in degree −1 but no rule either).
4. **Length 10**: `1221122112` (step 10), `1122112211` (steps 9 and 10) — not analysed (each solve has > 10⁵
   unknowns with the complete ansatz).

## 5. A uniform formulation [conjectured; it is what v6 implements]

Write `𝒞_k(I)` for the connected unblocked pure pair configurations `Q` at `I` rooted at an arc `(j,k)`
(Def. 2.1), `Γ(Q)` for the link graph, and for a spanning tree `T` of `Γ(Q)` let `κ(T)` be the sign/monomial of
Def. 2.2. For a link `e = (v,w) ∉ T` let `Q_e = t_{c(v)c(w)} x_v + t_{c(w)c(v)} x_w` be the bigon polynomial,
*drawn* (`x_v` = a dot on one strand of the node `v` at a definite time of the time-ordered drawing of `Q`, by
the kiss rule at sources and sinks, at the `j`-place at in-between nodes). Then

    h_k(I) = ζ_k(I) + Σ_{Q ∈ 𝒞_k(I), b_1(Γ(Q)) ≤ 1}  Σ_{T ⊆ Γ(Q) spanning}  κ(T) · [∏_{e ∉ T} Q_e]_drawn · D_Q
             + (rule-H copies of the cyclic Q, Def. 2.5 (3u))
             + T( terms of d_{k−1} at (I∖k)∪s, s ∈ Same∖I, that belong to no configuration ),

`D_Q` the transport-type drawing (`Z_j` at the source, the arc's left move `LS_j`, `W_j`, the remaining moves).
For a tree `Q` the inner sum has one term, `κ(Q) D_Q`, which is 11's transport term; and `T` applied to the
tree terms of `d_{k−1}` gives exactly the same (`13_Tcheck.py`), so the first and the last line can be merged:
*`h_k` is `T` applied to the prefix differential, except that on the components of cyclic configurations of a
mover of colour `c(k)` the transported terms are replaced by the spanning-tree sum of the transported
configuration.* The three ingredients that are not "spanning trees × bigons" are: the dot placement (kiss /
`j`-place), the rule-H copies (neighbouring components), and the `T`-transport of non-configuration terms
(Conjecture-11.2 terms and the like, which earlier divisions produced).

## 6. The differential of an arbitrary word, by recursion on its length (self-contained statement, v6)

*Objects.* `PROOFS.md` §1: the algebra `A` of the word `w = (i_1, …, i_m)` and the red colour; vertices
`I ⊆ {1..m}`, `std(I)`, the shifts `D(I)`; klrw basis braids `β_σ` (01 Def. B.10) with dots at the source,
klrw dot names. For `k ≤ m` the slots `> k` are spectators (left of everything if `∉ I`, right of
everything if `∈ I`); the elements below are computed at the vertices of the cube of `w` in this context.

*Data at step `k`.* `c = c(k)`, `Same_k = {a < k : c(a) = c}`, `ζ_k(I) = ∏_{a∈Same_k}(x_a − x_k)` (dots by label
at `std I`), `Φ_k(I)` = the move of the strand `k` from `+k` to `−k` with `φ = (x_i − x_{i+1})ψ_i − r` at every
crossing with a strand of colour `c` (06 Def. 4.1), `s_0(I,k) = (−1)^{#{i∈I : i>k}}`.

*Recursion.* `d_0 = 0`. Given `d_{k−1}` (components `V → K` moving only slots `< k`, Koszul signs of the
spectators included), define for `I ∋ k`

    h_k(I) = ζ_k(I) e_I
             + Σ_{s ∈ Same_k ∖ I}  T( d_{k−1}((I∖k)∪s → ·) restricted to: tree terms, and terms whose bijection
                                       is not an involution, outside the components of cyclic configurations
                                       of the mover s )                                      [11 Def. 4.5 + (5)]
             + Σ_{Q} E_Q        (Q = connected unblocked pure pair configurations with one cycle through the
                                 arc (j,k), at I or at the sources whose rule-H copies land at I; Def. 2.5 v4–v6)

and `d_k(I) = d_{k−1}(I)` if `k ∉ I`; if `k ∈ I`, `d_k(I)` = `d_{k−1}(I)` on the components fixing `k`, and on the
components `I → K`, `k ∉ K`:

    d_k(I → K) = ζ_k(I)^{−1} [ s_0(I,k) Φ_k(I) δ_{K, I∖k} + Σ_{J∋k} d_{k−1}(I→J) h_k(J→K) − Σ_{J∌k, J≠I} h_k(I→J) d_{k−1}(J→K) ].

The differential of `w` is `d_m`. `T` is 11's transport of one klrw term with the sign `δ` (Def. 2.5′); on
tree terms it is exactly 11's transport formula (Def. 4.5), so for a cycle-free prefix `h_k` is Conjecture T. `E_Q` is the
spanning-tree sum with drawn bigons plus rule-H copies (Defs. 2.2–2.5). The division is coefficientwise in
the klrw basis; the claim (tested, §§3–4) is that it is always exact, that `d_m² = 0`, and that `d_m` is 08's
`N_T^mon` up to its gauge freedom. By 06 Prop. 5.2, exactness at every step alone already implies `d_m² = 0`
(given `d_{k−1}² = 0`), so the `d² = 0` checks below are a consistency check of the implementation.

*Implementation.* `checks/13_lib.py` (`Rec.D(k, I)`, `Gen.row(I, k)`), options `OPT` (defaults = v6:
`dots_at=kiss, inbetween=1, inb_mode=jplace, ruleH_mode=uniform, ruleH_sign=koszul, T_other=handover, T_sign=delta`).

## 7. Coverage table (v6; `python3 checks/13_summary.py v6`, `checks/13_data/summary_v6.txt`)

"pass" = every component met divisible, `d² = 0` on all sources, in the `N_T^mon` family (no non-tree term of
`r`-degree ≤ 2, monotone), and equal to 08's stored `N_T^mon` modulo its kernel where the kernel is stored.

| test | step(s) after the first cyclic step | cases | pass | fail |
|---|---|---|---|---|
| first cyclic step (regression of 11: 8 length-7 classes, 44 length-8, 16 random) | 0 | 68 cubes | 68 | 0 |
| first cyclic step, threshold pieces (`sl_8` 15, `D_6` 13, `E_6` 14 B/N ×2, `E_7` 15 B/N) + bigger stored pieces | 0 | 8 + 7 | 15 | 0 |
| Conjecture T through the driver (cycle-free, every step by division vs tree formula) | — | 8 words | 8 | 0 |
| 5 words of 11 §4.8 | 1 | 5 cubes | 5 | 0 |
| 28 words `p·c` (08 §11) | 1 | 28 cubes | 28 | 0 |
| 72 words `p·c·c′` (08 §11) | 2 | 72 cubes | 69 | 3 (`112211221`, `221122112`, `221322132`) |
| length 10, cyclic elements at 3 steps | 3 | 8 cubes | 2 | 6 (`1221122112`, `2112211221` in A_2 and A_3, `1122112211`, `2213221312`) |
| minimal pieces one slot beyond thresholds (`D_6` 14, `sl_8` 16, `E_6` 15, `E_7` 16) | 1 | 4 | 4 | 0 |
| all stored 08 pieces `D6w6_14/15`, `A7w4_16`, `E6w1_15/16`, `E7w7_16/17` | 1–2 | 89 (1 incomplete) | 74 | 14 (all with slot 12 (`E`) resp. 10 (`D_6`) in the top) |
| `sl_8 ω_4`, whole poset, closed piece | 1 (slot 16) | 138 vertices | pass | — |
| `E_6 ω_1`, whole poset (16 slots), capped piece | 2 | 300 vertices | pass | — |
| `D_6`, whole poset (15 slots), capped piece | 2 | 300 vertices | — | steps 14, 15 |
| `E_7` prefixes 17 / 18 / 20, capped pieces | 2 / 3 / 5 | 150 each | 17, 18 | 20 (tadpole) |
| independent re-check of saved differentials by `08_verify.py` | 1–2 | 3 files | 3 | 0 |

## Status

**Proved.** Nothing new of substance. The objects (pure pair configurations rooted at an arc) are 11's
Lemma 4.11; that exactness of the division at every step implies `d² = 0` is 06 Prop. 5.2 with induction on `k`.

**Computed (exact, in klrw; statements relative to the implementation, `PROOFS.md` §3).**
* The recursion of §6 (generator v6) runs as a formula — no solver, no fitted coefficient — on whole cubes up to
  length 10 and on local pieces up to 20 slots.
* It reproduces every first-step result of 11 (68 cubes, 15 pieces) and Conjecture T's tree formula on 8
  cycle-free words; at the second step it is exact with quotient `N_T^mon` (mod 08's gauge kernel) on all 33
  cubes tested and on the four minimal threshold+1 pieces; at the third step on 69 of 72 cubes of length 9; at
  the fourth step on 2 of 8 cubes of length 10; on 74 of 89 stored 08 pieces one or two slots beyond the
  thresholds; on the whole `sl_8 ω_4` poset (closed piece) and on capped pieces of the whole `E_6 ω_1` poset and
  of `E_7` up to 18 slots.
* `T(tree terms of d_{k−1})` with the sign `δ` equals 11's transport row (4 words); without `δ` it does not
  (2 words) — a correction to 11's `11_transport_cyc.py`, which used the plain sign.
* Negative controls: every ingredient (kiss dots, dotted sign, rule-H copies and their signs, unaffected-slot
  copies, `T`-terms, their restriction and sign, the `j`-place rule) is necessary in at least one case (§3.2,
  §3.5).
* Saved differentials re-checked from the files alone by `08_verify.py` (3 cubes).

**Conjectured.** The recursion of §6 is exact for every word with quotient `N_T^mon` — **false as stated** for
the cases in §4.4; what remains plausible is that it is correct whenever every relevant pure pair configuration is of a type it
covers (unblocked, one cycle through the arc) and no colour offers two pair choices for one cycle — this is what
the passing cases have in common, but it has not been made precise. The three missing types are: blocked
configurations ("cycles through a block"), several pair choices, tadpoles.

**Failed / open (smallest cases).**
1. *Several pair choices* (08 family 3 in degree 0): `112211221` (A_3, red 1), step 9, 13 components; also
   `221122112`, `221322132`; local solves too large with the full ansatz; not solvable with the structured
   ansatz (§4.4 (1)).
2. *Cycle through a block* (an extra slot next to the transported configuration creates a pure pair
   configuration with two interlaced equal-coloured pairs and pairs linked to both): `E6w1_15__7-11-12-14-15`
   (step 15, 6 components) — the missing term solved exactly, one bijection (§4.4 (2)); `D6w6_14__4-7-10-12-13-14`
   (step 14, 11), the `E_7` analogues and the `D_6` whole poset presumably the same (not solved).
3. *Tadpole* (arc off the cycle; the cycle a pure pair-4-cycle of the prefix): `E_7` slot 20, source
   `{10,11,15,16,20}`, 6 components; no rule (§4.4 (3)).
4. *Length 10*: `1221122112`, `2112211221` (A_2 and A_3), `1122112211`, `2213221312` (not analysed; colour
   1 resp. 2 five or six times, so presumably family 1).
5. The refinements (5), `j`-place, Koszul copy sign and `δ` are each forced by fewer than five independent
   instances (§3.5); they are the natural conventions and they survive the later, independent tests, but they
   are not established.
6. The dotted part of `E_Q` is fixed only modulo the pure pair-4-cycle gauge `ζ_m h_C` (08 Prop. 1.4); the kiss
   rule picks `x_j + x_k` for the arc; comparison with 08 is modulo 08's kernel.
