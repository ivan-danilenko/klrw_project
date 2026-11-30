# 13 — The recursion after a cyclic step, as a formula that runs

## RESUME NOTES (keep at the top; updated after every result)

* **F13 (fixer after R13), 2026-11-29 — finished; no process left.** Repairs of R13 §F applied to this file (block
  "REVISION NOTES (after R13)" below). Own files: `checks/F13_rec.py` (the recursion from the revised text alone, no
  `13_lib`), `F13_batch.sh`, `F13_pieces_distinct.py`, extension `F13_blocked.py`, `F13_blocked_e6.py`,
  `F13_blocked_family.py`, `F13_d6_counts.py`, `F13_ext.sh`, `F13_ext2.sh`; logs `checks/F13_logs/` (summaries
  `batch_summary.log`, `ext_summary.log`, `vs13_summary.log`), cross-check `F13_vs13.py`/`.sh`. Results: from the
  text alone all 20 forcing / R13-B1 cases pass, identical to 13's saved output (3 words) and to 13's code (7 more
  words, `F13_vs13.py`), controls fail as expected (§3.7). Extension: conjectural rule (B) (transport
  the blocked configuration terms with a fixed mover) reproduces 13's solved `E_6` term exactly and repairs all 7
  distinct type-(2) failing `E_6`/`E_7` pieces; inactive elsewhere; `D_6` untestable (step 14 fails first) — §4.4 (2).
  `13_lib.py`: comments only (filter, kiss order), behaviour unchanged. `PROOFS.md` not edited (Status, item 8).
* **State (v6 = current default of `checks/13_lib.py`; authoritative statement: Def. 2.5″):** generator
  `h_k` = `ζ_k` + 11's transport row (tree part) + the transport `T` (Def. 2.5′, sign `δ`) of the non-involution
  "hand-over" terms of the prefix differential in the components `V → K` with `s ∉ K` that are not cyclic
  components + cyclic elements `E_Q` of pure pair configurations (kiss dots at sources/sinks, `j`-place dots at
  in-between nodes, rule-H copies with Koszul signs).
* **Passes (v6):** regression of all first-step results of 11 (68 cubes + 15 pieces); Conjecture T through
  the driver (8 cycle-free words); all 33 second-step cubes (5 words of 11 §4.8, 28 words `p·c`); 69/72 third-step
  cubes of length 9 (67 of them compared with a stored `N_T^mon`); 2/8 length-10 cubes; 74/89 stored 08 piece
  files (= 53 of 63 distinct pieces) beyond the thresholds; a closed piece of 138 of the 2¹⁶ vertices of `sl_8 ω_4`;
  capped (not closed) pieces of `E_6 ω_1` (16 slots) and of `E_7` up to slot 18. Table: §7.
* **Open failures (v6, §4.4):** several pair choices (`112211221`, `221122112`, `221322132`); a cycle through a
  block — blocked pure pair configurations, excluded by Def. 2.1, missing term solved exactly for
  `E6w1_15__7-11-12-14-15` (one bijection `(2 7)(3 11)(4 12)(6 14)(10 15)`), and the `E_7` analogues — all 7
  distinct such pieces repaired by the conjectural rule (B) of §4.4 (2) (F13); **not** the `D_6` failures
  (`D6w6_14__4-7-10-12-13-14` etc.: no pair-blocked configuration at the failing sources, R13 §C.3; an arc-blocked
  one at the further failing source `{10,11,12,13,14}`, F13 — unexplained); tadpole at `E_7` slot 20; length 10 `1221122112`, `2112211221`, `1122112211`,
  `2213221312` (6 of 8 length-10 words). Minuscule scope of each type: §4.5.
* **All runs of 13 finished except** the last stored piece `E6w1_16__7-8-11-13-14-15` (still running at hand-over,
  not counted; it is the same piece as the passing `E6w1_15__7-8-11-13-14-15`). Final table: §7,
  `python3 checks/13_summary.py v6` (→ `checks/13_data/summary_v6.txt`).
* **Next (for a successor):** blocked configurations — test rule (B) of §4.4 (2) on instances outside the
  `E_6`/`E_7` "slot 12" family (it is inactive on everything else run) and decide whether to make it part of
  Def. 2.5″; the `D_6` step-14 failures (arc-blocked configurations; R13's term `(1 10)(2 11)(3 12)(6 13)` helps at
  `{10,11,12,13,14}` but not at `{7,10,12,13,14}`, where its crossing strand lies in `I`); several pair choices (`112211221`: needs a sparser ansatz;
  R13's structured `near=1` solve is also not solvable); tadpoles (`E_7` slot 20).
* **History of the rule** (versions v1–v6 and the failure that forced each change): §3.5. Old logs:
  `13_logs/old_rule/` (v1), `13_logs/v2/` … `13_logs/v5/`; v6 logs `13_logs/*_v6*.log`, data `13_data/*_v6.jsonl`.

## REVISION NOTES (after R13)

The referee report `R13_referee.md` found no fatal error, but that the recursion as written was not the one the
code runs. Repairs (numbered as R13 §F; the code `checks/13_lib.py` is unchanged in behaviour):

1. **The filter `s ∉ K` (R13 B1, F.1).** The code transports a hand-over term of `d_{k−1}(V → K)` only when
   `s ∉ K` (`13_lib.Gen.T_other_row`, line 633). It is now part of the definition of `h_k` (Def. 2.5″ (ii)(a)),
   with what is known about its reason (Remark 2.5″.2: not forced by degree or by idempotents — the removed terms
   are homogeneous elements of `e_I A e_J` of exactly the degree of `h_k(I → J)`, `F13_rec.py degcheck=1`; it is a
   condition on the idempotents of the *component* `(V, K)`, "the component removes `s`", which every tree term
   satisfies; an empirical rule). Without it the recursion fails on `11221122`, `13221322`, `22112211`,
   `112211212`, `132213221` (R13 §C.1; reproduced, §3.7). §3.3 and §3.5 now say so.
2. **The Koszul sign `κ_V(τ)` (R13 B2, F.2)** is defined in Def. 2.5′ for every term (not only for configurations),
   on the vertex `V` of the cube of `w` with the spectators.
3. **Kiss order (R13 B3, F.3).** Def. 2.4 now states the algorithm of the code (`_reordered`: greedy linear
   extension, canonical order as tie-break), the example `22132213`, and what happens when no order exists or
   the two strands do not cross exactly twice (`E_Q` dropped).
4. **One statement of `h_k` (R13 B4, B5, F.4).** Def. 2.5″ is the only definition of the generator; the end of
   Def. 2.5′, §5 and §6 refer to it (§5 keeps only a heuristic reading, no display). Clarified: the tree part runs
   over *all* forests (cyclic components included); only the hand-over terms are restricted; "cyclic" means
   `b_1 = 1` (the code's `max_b1 = 1`; tadpoles included); "dots on both strands" = sum of the two one-dot drawings;
   the lower objects of (3u) are all pairs of `Q` of colour `c` with `b < j` (on the cycle or not); `c(arc)` is the
   value of one of the two arc links (equal in every case met).
5. **Def. 2.3 (R13 C.5, F.5):** for a tree `Q` the canonical drawing is a word of the same permutation as 11's
   transport term, not the same element (`112211212`, one configuration).
6. **`T(tree terms) = ` 11's transport row (R13 F.6)** is now Remark 2.5″.1 with its two-line proof (from 11's
   Remark after Lemma 4.5′); `F13_rec.py checkT=1` confirms it in every component of every run (§3.7).
7. **Counts (R13 §A, F.7, F.8):** §4.1 — 67 of the 69 passing length-9 words compared with a stored `N_T^mon`, 2
   (`122112221`, `211221112`) family test only; §4.3 — the 89 piece files are **63 distinct pieces** (26 pieces
   stored under two word lengths; `F13_pieces_distinct.py`, log `F13_logs/pieces_distinct.log`): 74 files = 53
   distinct pieces pass, 14 files = 10 distinct pieces fail, 1 incomplete (a duplicate of a passing piece);
   "the whole `sl_8 ω_4` poset" → a closed piece of **138 of the 2¹⁶ vertices**, generated by the tops of the
   cyclic configurations with ≤ 3 further pairs; "whole poset" for `E_6`, `D_6`, `E_7` → capped piece, not closed.
8. **`D_6` (R13 §C.3):** the `D_6` failures are removed from the "cycle through a block" family (§4.3, §4.4,
   Status); at their failing sources there is no blocked configuration; "slot 10 in all 4 `D_6` failures" corrected.
9. **What the checks establish (R13 §E, F.9):** §6 and the Status now say that exactness of the division is
   observed case by case (never proved), that a passing run gives a differential in 08's `N_T^mon` family with a
   triangular comparison map from `C_Φ` (an isomorphism after localisation), not the homotopy type over `R`, and
   what would be needed for "it is the envelope".
10. **Minuscule scope (R13 §D, F.10):** new §4.5 with R13's table of first occurrences of each configuration type in
    minuscule stacks (`R13_scope.py`, ≤ 6 further pairs), the fourth uncovered type `b_1 ≥ 2`; the false Status
    sentence ("no colour offers two pair choices for one cycle — this is what the passing cases have in common":
    10 passing words have such choices) is replaced by R13's sharper criterion, labelled as an observation on the
    108 test words. Added (F13): R13's "pair-blocked" class also occurs in 62 of the 99 passing test words, so it is
    not by itself a failure criterion either.
11. **Test from the text (§3.7).** `checks/F13_rec.py` implements the recursion from the revised text alone (no
    `13_lib`, no `11_transport`): the forcing words of §3.5, `112211212`, `132213221` and R13's three length-8 words
    all pass, identical to 13's saved output where one exists and, in a separate cross-check (`F13_vs13.py`), to 13's
    code in every component on 7 more words; the failure `112211221` and the filter-off controls fail exactly as in
    13 / R13.
12. **Extension (conjectural, F13):** rule (B) for type (2), with exactly what was tested, in §4.4 (2); the `D_6`
    observations in §4.4 (5) and §4.5. Not part of Def. 2.5″.
13. Smaller corrections: Def. 2.1 defines `b_1`; Def. 2.4 (6) notes that the "not realisable" clause never occurs
    in any log (untested); the `D_6` capped-piece failure at step 15 is not independent of its step-14 failure (§4.3);
    in §4.4 (2) only one of the six solved sources is a vertex of the piece.

---

Notation: `../PROOFS.md` §1, `README_FOR_PROVERS.md`, 06 §§1–5, 08 §§1, 6, 11 §§1, 4. Product `ab` = first
`a`. "[proved]", "[computed]", "[conjectured]" as in 06/08/11. All scripts in `proofs/checks/`, run with
`sage -python` from there. `sgn(x_1, …, x_n)` = the sign of the permutation that sorts the list of distinct
integers `(x_1, …, x_n)` increasingly, i.e. `(−1)^{#{p<q : x_p > x_q}}` (`formula.perm_sign`).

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
`(a<b)`, `a ∉ I`, `b ∈ I`, equal colours, containing `(j,m)` (all other `b < m`), no two members blocked; link
graphs agree with the mover becoming the node `(j,m)` (the *arc*). `σ_P = ∏_{(a,b)∈P}(a b)`, target `J = σ_P(I)`.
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
`I ∋ k` of the cube of the whole word `w`. States: `std(I)` = (slots not in `I` decreasing, `W`, slots of `I`
increasing); a slot `x ∉ I` is "on the left" (place `−x`), `x ∈ I` "on the right".

**Definition 2.1 (pure pair configurations).** A *pure pair configuration rooted at the arc `(j,k)`* is a
set `Q = {(j,k)} ∪ F`, `j ∈ Same ∖ I`, `F` pairwise disjoint pairs `(a<b)`, `c(a) = c(b)`, `a ∉ I`, `b ∈ I`,
`b < k`, `a ≠ j`, such that no two members of `Q` (the arc included) are *blocked* (interlaced with equal
colours) and the *link graph* `Γ(Q)` (vertices `Q`, an edge for every interlaced couple of adjacent colours) is
connected. `σ_Q = ∏_{(a,b)∈Q} (a b)`, `J = σ_Q(I)`. Its first Betti number is
`b_1(Q) = #links − #Q + 1`; `Q` is a *tree* if `b_1 = 0`, *cyclic* if `b_1 ≥ 1`. (By 11 Lemma 4.11 these are
exactly the prefix configurations at `(I∖k) ∪ j` with mover `j`, the mover becoming the arc.) Implemented:
`Gen.configs` (it enumerates only `b_1 ≤ 1`, `OPT["max_b1"] = 1`).

**Definition 2.2 (signs).** For a spanning tree `T` of the link graph, rooted at the arc:
`κ(T) = ε · (−r_c) · ∏_{q ≠ arc} r_{c(q)} t_{c(q), c(x_q)} (−1)^{[x_q ∈ I]}`, `ε = sgn(σ_Q(x))_{x∈I increasing}`,
`x_q` the *connector* (the parent's slot inside `q`: `b_p` if `a_p < a_q`, else `a_p`; for the arc as parent it is
`j`). For a tree `Q` this is the coefficient of 11 Def. 4.5. For a cycle link `e = (v,w)`:
`c_e(v) = κ(Q − e) · t_{c(v), c(w)}`. *Status* of a cycle node `v` (nodes ordered by `b`; the arc has `b = k`,
so it is always a **sink**): *source* if its two cycle neighbours both have larger `b`, *sink* if both smaller,
*in-between* otherwise (08 Prop. 6.2).

**Definition 2.3 (time-ordered drawings).** From `std I`: first the *left events* (the strand of `a`
moves outwards from place `a` to place `b`, passing the left strands whose current place is `< b`), in a
given order, then the *right events* (the strand of `b` moves inwards from place `b` to place `a`, passing
the right strands whose place is `> a`), in a given order; every passing is one crossing `ψ`. *Canonical
order*: left events by decreasing `b` (so the arc's left event — the slide `LS_j` of 11 Def. 4.5 — comes
first), right events by increasing `b`. Every drawing carries the factor `Z_j = ∏_{a∈Same, a≠j, a∉Λ_j}(x_a − x_k)`
at the source and `W_j = ∏_{y∈Λ_j}(x_y − x_k)` right after the arc's left event (`Λ_j` = colour-`c` slots in
`(j,k)` not in `I`), exactly as in 11 Def. 4.5. For a tree `Q` the canonical drawing is a word of the same
permutation as 11's transport term `LS_j · β_F`; **as elements they can differ** (R13 §C.5, `R13_canon.py`:
equal for all 152 resp. 84 tree configurations at the last step of `12211221`, `22132213`, different for one of
the 600 of `112211212`, `I = {5,7,8,9}`, `Q = {(3,9),(1,8),(2,5),(4,7)}` — a bad triple). This does not affect
`h_k`: tree configurations enter `h_k` through 11's basis braid (Def. 2.5″ (i)), only cyclic ones through drawings.

**Definition 2.4 (kiss elements; 08 §6.3 / `../../cycle3.py`, transferred; the algorithm of `13_lib._reordered`).**
Let `e = (x,y)` be a cycle link with `b_x < b_y`, and a side `R` or `L`.

1. *Canonical orders* of the events of one side: `R_can` = the nodes of `Q` by increasing `b` (the arc last),
   `L_can` = by decreasing `b` (the arc first).
2. *Constraints* on the chosen side: every link `f = (u,v) ≠ e` of `Γ(Q)` (on the cycle or not), `b_u < b_v`,
   keeps its canonical relative order (side R: `u` before `v`; side L: `v` before `u`); and `e` is drawn in the
   wrong order (side R: `y` before `x`; side L: `x` before `y`). Nodes not joined by a link are not constrained.
3. *Order*: the greedy linear extension — repeatedly take, among the nodes not yet placed all of whose
   constraint-predecessors are placed, the one that comes first in the canonical order of that side. If at some
   point no node is free, there is no such order. The other side keeps its canonical order.
4. *Drawing*: Def. 2.3 with these two orders, from `std I` (all left events, the arc's included, then all right
   events); `Z_j` at the source, `W_j` right after the arc's left event (wherever it is in the left order).
5. On the chosen side the strands of `x` and `y` (side R: the strands labelled `b_x`, `b_y`; side L: `a_x`, `a_y`)
   must cross exactly twice. Delete both crossings. The strand that moves first on that side (R: that of `y`; L:
   that of `x`) gets its dot at the time of the second deleted crossing, the other strand at the time of the first.
   `K_e^side(x)`, `K_e^side(y)` = the resulting element with the one dot on the strand of `x`, resp. of `y`.
6. *Not realisable*: if there is no order (3) or the strands do not cross exactly twice (5), the kiss is not
   realisable, and then the **whole** `E_Q` of Def. 2.5 (dotted part and copies) is dropped (code: stat
   "unsupported: kiss not realisable"; it occurs in none of 13's v6 logs `13_logs/*v6*.log` and in no run of F13,
   §3.7 — so this clause is untested).

*Example* (`22132213`, A_3, red 2, step 8, `I = {5,6,7,8}`, `Q = {(4,8),(2,5),(1,6),(3,7)}`, links `(2,5)`–arc, `(1,6)`–arc,
`(1,6)`–`(3,7)`, `(2,5)`–`(3,7)`): for `e = ((2,5), arc)` on side R the constraints are `(1,6)` before arc,
`(1,6)` before `(3,7)`, `(2,5)` before `(3,7)`, arc before `(2,5)`; the greedy extension of
`R_can = ((2,5),(1,6),(3,7),arc)` is `((1,6), arc, (2,5), (3,7))`. The naive reading "move `y` to right before
`x`" gives `(arc,(2,5),(1,6),(3,7))`, which violates `(1,6)` before arc; with it the recursion fails (8 resp. 6
non-divisible components on `22132213`, `12211221`; R13 §B3). R13's reading "`y` *immediately* before `x`, every
other link in canonical relative order, fewest changed pairs" gave the same differential on every word run with
both (R13 §B, §3.7).

**Definition 2.5 (the cyclic element).** For `Q` with `b_1(Q) = 1` and the arc on the cycle:

    E_Q = Σ_{e=(v,w) on the cycle} Σ_{u ∈ {v,w}} c_e(u) · E_e(u)
          + Σ_{lower objects} (rule-H copies, (3u) below),

* `u` a source or sink: `E_e(u) = K_e^{side}(u)` (Def. 2.4), side `R` if the other end of `e` has the smaller `b`
  of the two cycle neighbours of `u`, else `L` (08's "mix" rule);
* `u` in-between, `n = (a,b)`: `E_e(u) =` the sum of two one-dot canonical drawings (Def. 2.3, after `Z_j LS_j W_j`),
  one with a dot `x_a` on the strand of `a` and one with a dot `x_b` on the strand of `b`, at these times: if `u` is
  the larger end of `e`, `x_a` right before `a`'s own (left) move and `x_b` right after `b`'s own (right) move;
  if `u` is the smaller end (the link to the larger neighbour), at the **`j`-place**: `x_a` right before the first
  crossing of `a`'s left move with a strand whose current place is `> j` (end of the move if there is none), `x_b`
  right before the first crossing of `b`'s right move with a strand whose current place is `< j` (end of the move if
  there is none). In every case met `c_{e_−}(n) = −c_{e_+}(n)` for the two links `e_±` at `n` (the code warns
  otherwise; no warning in any v6 log), so the leading parts cancel and what is left are hand-overs with the same-coloured strands crossed
  by `a` or `b` at places `< j`. (The `j`-place, `OPT["inb_mode"] = "jplace"`, is version v3; the plain rule —
  `x_a` right after, `x_b` right before the whole move for the smaller end — is v1/v2. Forced by `213221332`,
  where the hand-over `(3 7 8)` with the unaffected `u = 7 ∈ (j,k) = (5,9)` must be absent, while `D_6` 14
  (`u = 8 < 11`), `sl_8` 16 (`u = 7, 10 < 11`) and the nested pair of `E_6` 15 (place `6 < 10`) need theirs.)
* *rule-H copies* (3) and (4): history, superseded by (3u).
  (3): for cycle nodes `q` (source or sink) and `p` (any) of one colour with `b_q < a_p`, `τ = (b_q a_p)`,
  `−c(q) r_{c(q)}` times the transport-type drawing of `τ∘σ_Q` at `I → τ(J)` and of `σ_Q∘τ` at `τ(I) → J`
  (08 rule H with the lower node `q` in the role of the mover; in all cases met `p` = the arc).
  (4): for the arc `p = (j,k)` and every slot `u < j` of colour `c`, `u ∉ I`, `u` in no pair of `Q`, `τ = (u j)`,
  `−c(arc) r_c` times the drawings of `τ∘σ_Q` at `I` and of `σ_Q∘τ` at `I ∪ {j}`; the length-9 word `122132231`
  needs the opposite sign.

**(3u) Unified rule H (the version implemented, `OPT["ruleH_mode"] = "uniform"`, signs v4–v6).** Let `p` = the arc
`(j,k)`. The *lower objects* are (i) the pairs `q ∈ Q` of colour `c` with `b_q < j` — any such pair of `Q`, on the
cycle or not — and (ii) the *unaffected slots* `u < j` of colour `c` with `u ∉ I`, `u` in no pair of `Q` (put
`b_q := u`). For each lower object put `τ = (b_q j)` and add the two copies

    target copy:  c(arc) · r_c · ε(τ∘σ_Q; I) ε(σ_Q; I) · D(τ∘σ_Q)  at  I → τ(J),
    source copy:  c(arc) · r_c · ε(σ_Q∘τ; I′) ε(σ_Q; I) · D(σ_Q∘τ)  at  I′ = (I∖{b_q})∪{j} → σ_Qτ(I′),

where `ε(π; S) = sgn(π(x))_{x∈S increasing}`, `D(π)` = the transport-type diagram `Z_{j′} LS_{j′} W_{j′} β_π` of the
bijection `π` at its source (11 Def. 4.5 items 1, 2, 5 with `j′ = π^{−1}(k)`: `j′ = j` for the target copy,
`j′ = b_q` for the source copy; `β_π` the leftmost bubble sort from the state after `LS_{j′}` to `π^{−1}·std`
of the target), and `c(arc) = c_e(arc)` for one of the two cycle links `e` at the arc (the two values agreed in
every case met; the code takes the first and warns otherwise). For an unaffected slot `u ∉ I` the source copy
sits at `I′ = I ∪ {j}` with target `J ∪ {u}`. The copies of `Q` are part of `h_k` at their own sources: `h_k(I)`
receives the target copies of the configurations at `I` and the source copies of the configurations at
`I_0 = (I∖{j})∪{b_q}` (pairs) and `I_0 = I∖{j}` (unaffected slots).
*Derivation of the signs.* For a pair `q` this is rule (3) whenever `c(q) = −c(arc)` and no slot of `J` lies in
`(b_q, j)` (all cases of (3) met: D_6 14, sl_8 16, `12211221`, `21122112`, `21322132`); for `u` it is rule (4)
with the sign `(−1)^{#J ∩ (u,j)}`: `E_6` 15 (`u = 5`, `J ∩ (5,10) = {6}`: sign −), `122132231` (`u = 1`,
`J ∩ (1,4) = {2,3}`: +). For the target copy `ε(τ∘σ_Q; I)ε(σ_Q; I) = (−1)^{#J∩(b_q,j)}` (the change of the Koszul
sign when the value `j` of `σ` is replaced by `b_q`), and so is the source copy's for a pair; for the source copy
of an unaffected slot it can differ — `132213221` (`u = 1`, arc `(5,9)`, source `{5,6,7,8,9}`) needs the Koszul
version (with `(−1)^{#J∩(b_q,j)}` the copy has the wrong sign; 7 non-divisible components).

`E_Q` for a `Q` with `b_1 = 1` whose arc is off the cycle (*tadpole*), or with `b_1 ≥ 2`, is **not defined**:
such `Q` contribute nothing to `h_k` (code: stat "unsupported: arc off the cycle"; `b_1 ≥ 2` is not enumerated).
The generator `h_k` is assembled in Def. 2.5″.

**Definition 2.5′ (the term-by-term transport `T`).** Let `t = a · β_τ : V → K` be a klrw basis term of the prefix
differential `d_{k−1}` (decomposition in the klrw basis with dots at the source, `06_lib.terms_of`; `τ` the slot
bijection, `τ(x)` = the slot of `K` (or of the left side) where the strand starting at slot `x` of `V` arrives;
`a` a polynomial in the dots at `std V` and the parameters), with **crossing strand `s`**: `s` is the only slot of `V`
with `τ(s) ∉ K` (the only strand from the right side ending on the left), and `c(s) = c(k)`, `s < k`. Put
`I = (V∖s) ∪ k`, `π = τ∘(s k)` (so `π(k) = τ(s)`, `π(s) = k`, `π(x) = τ(x)` otherwise; `τ(k) = k` since `k` is a
spectator of `d_{k−1}`), `J = π(I) = K ∪ {τ(s)}`, and

    T(t) = δ · (−r_c) · ã · Z_s LS_s W_s β_π     : I → J,

* `ã` = `a` with its dots by label: the dot of the strand labelled `y` at `std V` becomes the dot of the label `y`
  at `std I` (the mover's dots stay on the label `s`; 11 §4.7(b), variant A), a polynomial at `std I`;
* `Z_s`, `LS_s`, `W_s` and the state `s_1` after `LS_s` as in 11 Def. 4.5 items 1–2 with `j = s`; `β_π` the leftmost
  bubble sort from `s_1` to `π^{−1}·std J` (11 Def. 4.5 item 5);
* `δ = ε(π; I) · κ_V(τ) · (−1)^{n_root}` with
  * `ε(π; I) = sgn(π(x))_{x ∈ I increasing}`;
  * the **Koszul sign of the term** `κ_V(τ) = (−1)^{#{x∈V : x>s}} · sgn(τ(x))_{x ∈ V∖{s} increasing}` — i.e. the list
    `(τ(x))_{x∈V increasing}` with the entry of `s` deleted, times `(−1)^{(number of entries to the right of it)}`
    (`13_lib.Gen.T_delta`). `V` is the vertex of the cube of `w`, **spectators `> k` in `V` included**: the
    spectator factor of `κ_V` cancels the spectator Koszul sign that `d_{k−1}` carries, so `T(t)` carries none
    (`ε(π; I)` has no spectator dependence: spectators are fixed and larger than everything moved). For a tree
    term, `τ = σ_F` fixes `s` and `κ_V(σ_F)` is `formula.Stack.koszul(V, s, F)`;
  * `n_root = #{b ∈ V∖s : τ(b) < s < b, c(b) ∼ c(s)}` (right exchanges of `τ` that straddle `s` with a colour
    adjacent to `c(s)`; for a tree term: the number of root children).

The sign matters: with `κ_V` replaced by `−κ_V` on the hand-over terms (and the filter of Def. 2.5″) `112211212`
fails in 5 components (R13 `neg_kzneg_112211212.log`); without `δ` (11's `11_transport_cyc.py`) the transport of
the tree terms fails in 40 components of `221322123` and 32 of `122132213` (`13_Tcheck.py`, `δ = −1` exactly there).

**Definition 2.5″ (the generator `h_k`; the one authoritative statement).** For `I ∋ k`,

    h_k(I) = ζ_k(I) e_I + H^tree_k(I) + H^ho_k(I) + H^cyc_k(I),

with `ζ_k(I) = ∏_{a∈Same}(x_a − x_k)` (dots by label at `std I`) and, writing `V_s = (I∖k) ∪ s` for `s ∈ Same∖I`:

* **(i) tree part** `H^tree_k(I)` = 11's transport row (11 Def. 4.5): the sum over **all** `s ∈ Same∖I` and **all**
  tree configurations `(s; F)` of the prefix `w_{<k}` at `V_s` (`Stack(w_{<k}).admissible`, pairs among slots
  `< k`; equivalently the forests of 11 Def. 4.5, Lemma 4.5′) — including those whose component `V_s → K` also
  carries a cyclic configuration — of `κ · Z_s LS_s W_s β_F` (11 Def. 4.5 items 1–5). By Remark 2.5″.1 this is
  `T` (Def. 2.5′) of the tree terms of the tree formula. (Code: `11_transport.transport_row`.)
* **(ii) hand-over part** `H^ho_k(I)` = `Σ_s Σ_K Σ_t T(t)` (Def. 2.5′) over the `s ∈ Same∖I`, the components
  `d_{k−1}(V_s → K)` and their klrw basis terms `t = a β_τ` such that
  * (a) **`s ∉ K`** (the component removes the slot `s`; Remark 2.5″.2);
  * (b) `K` is **not a cyclic component of the mover `s`**: `K ≠ σ_Q(I)∖{s}` for every pure pair configuration `Q`
    of Def. 2.1 at `I` rooted at `(s,k)` with `b_1(Q) = 1` (supported or tadpole) — equivalently (11 Lemma 4.11)
    `K ≠ σ_F(V_s∖s)` for every prefix configuration `(s; F)` at `V_s` with one cycle (those components get `E_Q`
    instead). Components of configurations with `b_1 ≥ 2` are not excluded (the code does not enumerate them; in
    the runs of §3.7 none occurs, `F13_rec.py` stat);
  * (c) the crossing strand of `t` is `s` (Def. 2.5′), and `τ` is **not an involution** (`τ² ≠ 1`: a hand-over
    shape). Involution-shaped terms are not transported here: tree terms are in (i), and the involution-shaped
    non-tree terms (pure pair-4-cycles with a strand crossing `W`, 08 family 2) break five words if transported
    (§3.5, last row).
* **(iii) cyclic part** `H^cyc_k(I)` = the dotted part of `E_Q` (Def. 2.5) for every pure pair configuration `Q` at
  `I` with `b_1(Q) = 1` and the arc on the cycle, plus the rule-H copies (3u) of all such `Q` at all sources whose
  copies land at `I`. If a kiss of `Q` is not realisable (Def. 2.4 (6)), `Q` contributes nothing.

Only the off-diagonal part `h_k(I → J)`, `J ∌ k`, enters the division (Def. 2.6). Code: `13_lib.Gen.row`
(`TR.transport_row` + `Gen.T_other_row` + `Gen._collect`), options `OPT` = v6 defaults. Implemented from this
definition alone: `checks/F13_rec.py` (§3.7).

*Remark 2.5″.1 (T on tree terms) [proved; previously "computed, 4 words"].* Let `t` be the tree term of `(s; F)` at
`V_s` with the tree-formula coefficient `κ_V(σ_F) ∏_{q∈F} r_{c(q)} t_{c(q),c(x_q)} (−1)^{[x_q ∈ V_s]}` (dot-free). Then
`T(t)` is the 11 Def. 4.5 term of `(s, F)`. *Proof.* `π = σ_F ∘ (s k)` is the bijection `σ` of Def. 4.5, so `J` and
the diagram `Z_s LS_s W_s β_π` agree, and `ã = a`. The connectors of the pairs of `F` are slots of pairs (in `I` iff
in `V_s`) except for the root children, whose connector `s` lies in `V_s` but not in `I`; so
`∏(−1)^{[x_q∈V_s]} = (−1)^{n_root}∏(−1)^{[x_q∈I]}` with `n_root` the number of root children, which is the `n_root` of
Def. 2.5′ (a pair of `F` straddles `s` with adjacent colour iff it is linked to the mover). Hence
`δ·(−r_c)·a = ε(π; I)κ_V(σ_F)(−1)^{n_root}·(−r_c)·κ_V(σ_F)(−1)^{n_root}∏ r t (−1)^{[x_q∈I]} = ε(−r_c)∏ r t (−1)^{[x_q∈I]}`,
the coefficient `κ` of Def. 4.5. ∎ (This is 11's Remark after Lemma 4.5′. Check: `F13_rec.py checkT=1` compares,
component by component, `T` of the tree-shaped terms of the actual `d_{k−1}` with (i); equal in every component of
every run of §3.7 — so in these runs the tree terms of `d_{k−1}` carry exactly the tree-formula coefficients, and
"`T` of the tree terms of `d_{k−1}`" is an equivalent reading of (i). R13's implementation uses that reading.)

*Remark 2.5″.2 (the filter (ii)(a)).* (1) *What it removes.* A term `t : V_s → K` with crossing strand `s` and
`s ∈ K` has `τ^{−1}(s) = y ∈ V_s∖{s}`: the slot `s` is refilled on the right by the strand of `y`, so `V_s∖K ∌ s` —
the component does not remove `s`; its slot-level "mover" is another slot (e.g. at `112211212`, step 9, the removed
terms `(1 6)(2 5)(3 4 7)`, `V = {3,5,6,7} → K = {1,2,3}`, `s = 3`, and `(1 6)(2 5)(3 7 4)`,
`V = {4,5,6,7} → K = {1,2,4}`, `s = 4`, and the same two terms with the unaffected slot 8 added: in both components the removed
slots are `{5,6,7}` — the component of a colour-2 mover 7 with two colour-1 pairs). Every tree term of mover `s`
has `τ(s) = s ∉ K`, so the filter never touches (i); and the transported `T(t)` with `s ∈ K` would have `s ∈ J∖I`
both as the arc's left end (`π(s) = k`) and as the end of the right strand `y` (`π(y) = s`). (2) *It is not forced
by degree or by idempotents:* the removed terms give well-defined homogeneous elements of `e_I A e_J` of exactly
the degree `deg_{k−1}(I) − deg_k(J)` required of a component of `h_k(I → J)` (`F13_rec.py degcheck=1`:
4 of 4 removed terms at `112211212`, §3.7), so nothing in the grading or in the idempotents excludes them.
(3) *So it is an empirical rule*, a condition on the idempotents `(V_s, K)` of the component that is natural
(T transports what "has mover `s`" on the slot level) but chosen because the recursion without it fails on
`11221122`, `13221322`, `22112211` (step 8) and `112211212`, `132213221` (R13 §C.1; §3.7). When it entered the code is not
recorded (it is in v6's `T_other_row`); R13 found it. (4) *Alternative.* R13 notes that "transport only
hand-overs with `τ(s) = s`" also passes on `112211212`. The two rules differ only on transported terms with
`s ∉ K` and `τ(s) ≠ s`; in the 23 runs of §3.7 no such term occurs, so the data do not distinguish the two rules;
13's code and this text use `s ∉ K`.

**Definition 2.6 (the recursion).** `D(0) = 0`. `D(k, I) = D(k−1, I)` for `k ∉ I`; for `k ∈ I` its components
fixing `k` are `D(k−1, I)` (the spectator `k` on the right, with its Koszul sign) and

    D(k, I → K) = ζ_k(I)^{−1} [ s_0(I,k) Φ_k(I) δ_{K, I∖k} + Σ_{J∋k} D(k−1, I→J) h_k(J→K) − Σ_{J∌k} h_k(I→J) D(k−1, J→K) ]

(`h_k` of Def. 2.5″, off-diagonal part; `s_0(I,k) = (−1)^{#{i∈I : i>k}}`; exact division coefficient by
coefficient in the klrw basis, dots at the source; a component that is not divisible is reported and left out).
For a cycle-free prefix `w_{≤k}` the driver may use the tree formula instead (Conjecture T says the quotient is the
tree formula; checked separately, §3.0).

*Ambiguities resolved.* A1: dots of sources/sinks at the kiss points (not at the source, not after `LS_j`);
the version "all dots at the source" fails (§3.2). A2: the arc's dots `x_j + x_k` (kiss rule); the stored
`N_T^mon` differ by the pair-4-cycle gauge, accepted by the comparison modulo 08's kernel. A3: signs of the
hand-overs are those of the kiss / mix drawings. "Nothing is fitted" means: no continuous parameter. But six
discrete conventions — (5) itself, the filter `s ∉ K`, the `j`-place, the Koszul copy sign, `δ`, the involution
exclusion in (5) — were each chosen as the one of two or three candidates that passes on one to five forcing words
(§3.5, Remark 2.5″.2).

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

* First cyclic step (prefix cycle-free; no cyclic pure pair configuration can occur, and (ii) is empty because
  `d_{k−1}` is the tree formula, so `h` = tree transport): `13_batch.py 13_data/list_regress_first.txt` — the 8
  cyclic classes of length 7, the 44 length-8 cases of 11 §4.3, the 16 random cyclic words of 11
  (`list_newcyclic.txt`): **68/68** exact, `d² = 0` on the whole cube, `= N_T^mon` where stored
  (`13_logs/regress_first.log`). The 8 threshold pieces of 11 §4.4 (`sl_8 ω_4` 15, `D_6` 13, `E_6 ω_1/ω_6` 14 B
  and N, `E_7` 15 B and N): exact, `= N_T^mon` (`13_logs/regress_thresholds.log`); further stored threshold pieces
  with more slots in the top (`D6w6_13__5-7-…`, `__7-8-…`, `A7w4_15__4-6-…`, `E6w1_14__5-6-…`, `E6w6_14__5-7-…`,
  `E7w7_15__2-8-…`, `D7w7_16__…`): exact, `= N_T^mon` (logs `13_logs/old_rule/pieces_*.log`; no cyclic element
  involved).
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
Further controls by R13 (own implementation): naive kiss order (Def. 2.4) at `12211221`: 6 non-divisible, at
`22132213`: 8; opposite `κ_V` on the transported hand-over at `112211212`: 5; no filter `s ∉ K`: §3.3, §3.7.

### 3.3 All 28 words `p·c` (08 §11) [computed]

`13_batch.py 08_data/list_beyond8.txt` (`13_logs/beyond8_u.log`, with (5): `13_logs/beyond8_T.log`): **28/28**
exact in every component of the cube, `d² = 0`, quotient `= N_T^mon` modulo 08's kernel (22 words with
kernel 0: equal in every component; 6 with a pure pair-4-cycle: difference in the kernel). Cyclic elements
occur in 9 of them (`11221122, 12211221, 12213223, 13221322, 21122112, 21322132, 22112211, 22132213`, and
the D_4 cases have none); in the other 19 the tree transport suffices (the prefix has no cyclic
configuration with a mover of colour `c(8)` — 11's criterion), including the five words of 08's Observation
11.1 (their extra term of `F` comes out of the division by itself). **This needs the filter (ii)(a) of Def. 2.5″:**
without it only 25 of the 28 pass — `11221122` (6 non-divisible components at step 8), `13221322` (8) and
`22112211` (6) fail (R13 §C.1, `R13_logs/lit8_summary.log`; reproduced from the revised text, §3.7).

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
| (not recorded; found in the code by R13) | — | — | (5) must not transport from components `V → K` with `s ∈ K` | filter (ii)(a) of Def. 2.5″ | needed for `11221122`, `13221322`, `22112211`, `112211212`, `132213221` (R13 B1) |
| `213221332` (v2+(5)) | 17 | `−`(generated in-between hand-over `(3 7 8)`) and its R-mirror | in-between hand-over with `u ∈ (j,k)` must vanish | j-place rule | `122112221` (+ others, see v4 runs) |
| `132213221` (v3) | 7 | `−2×` (generated free-slot source copy `(1 9 5)…`) | copy sign | Koszul sign of each copy (v4) | — |
| `221322123` (v5; also `122132213`) | 7, 13 | one term = `−2×` the generated `T`-term `(1 6 8)(2 5)(3 7)(4 9)` | the plain `T` has the wrong sign; plain `T` ≠ transport row even on tree terms when `δ = −1` | sign `δ` in `T` (v6) | `E7w7_16__10-11-14-15-16` |
| `122132233` (v4; also `213221322`, `112211222`, `132213222`, `221122111`) | 5–9 | — (found by switching `T_other` off: then exact) | the one `T`-term is a pure pair-4-cycle with a strand crossing `W` (08 family 2), e.g. `(1 4)(2 7)(3 6)(5 8)` at `{4,6,7,8} → {1,2,3}` | `T_other` only for non-involution terms (v5) | all five |

The refinements are supported by: rule (3u) — 9 instances of copies (D_6 14, sl_8 16, E_6 15, E_7 16,
`12211221`, `21122112`, `21322132`, `122132231`, `132213221` and their colour swaps); (5) — 4 words
(`112211212`, `221122121`, `132213212`, `132213232`: two colour-swap pairs, so 2 independent); the filter
`s ∉ K` — 5 words (`11221122`/`22112211` and `13221322`/`132213221` are related by colour swap resp. extension, so
about 3 independent); j-place — 2 words directly (`213221332`, `122112221`), consistent with 6 earlier ones;
Koszul copy sign — 1 word directly (`132213221`), consistent with all others; involution exclusion in (5) — 5 words.
So (5), the filter, the j-place and the Koszul sign are each supported by fewer than 5 independent forcing
instances; they are kept because they are the natural choices (no continuous parameter: each is the one of
two/three candidate conventions that passes) and because the later runs (§4) test them on data they were not
derived from.

### 3.6 Independent verification of stored differentials [computed]

`checks/13_save.py` writes the differential produced by the recursion (v6) on a whole cube in 08's json format
(`13_data/rec_<T><n>_W<red>_<word>.json`); `08_verify.py` (reads only the file; 08 §2.4) re-checks it
(`13_logs/verify_saved.log`):

| file | terms | `d² = 0` | homogeneous (klrw grading) | monotone | no `u` | all tree terms present |
|---|---|---|---|---|---|---|
| `rec_A3_W1_12211221.json` (second step) | 1855 | yes | yes | yes | yes | yes (1816) |
| `rec_A3_W2_22132213.json` (second step) | 1595 | yes | yes | yes | yes | yes (1536) |
| `rec_A3_W1_112211212.json` (third step; uses (5)) | 4960 | yes | yes | yes | yes | yes (4732) |

### 3.7 The recursion implemented from this text alone (F13) [computed]

`checks/F13_rec.py` implements Defs. 2.1–2.6 as revised here — Def. 2.4's greedy kiss order, Def. 2.5′'s `T`
with `δ` and `κ_V` as written, Def. 2.5″'s three parts with the filter `s ∉ K` — on the infrastructure of
`06_lib.Setup` and `formula.py` only (no `13_lib`, `11_transport`, `11_local`; the tree part is computed from
11 Def. 4.5 directly). Whole cubes, **every step by division** (no tree-formula shortcut); the `E_6` piece with
the shortcut of Def. 2.6. Each result is compared with the stored data: 08's `N_T^mon` modulo its kernel
(`ref08`), and, where 13 saved its output, with that file component by component (`cmp13`). Batch:
`checks/F13_batch.sh`, logs `checks/F13_logs/cube_<word>.log`, summary `checks/F13_logs/batch_summary.log`.

| word / piece (type, red) | why it is here | F13 (from the text) | vs stored data |
|---|---|---|---|
| `11221122` (A_3, 1) | fails as the text was written (R13 §C.1) | exact at every step, `d² = 0` at 256/256; 2 terms removed by the filter | `N_T^mon`: 1710 equal, 4 differ, in span(kernel) |
| `13221322` (A_3, 1) | idem | exact, `d² = 0`; 2 removed | 1548 / 6, in kernel |
| `22112211` (A_3, 2) | idem | exact, `d² = 0`; 2 removed | 1710 / 4, in kernel |
| `12211221` (A_3, 1) | second step, saved by 13 | exact, `d² = 0` | **= 13's file in all 1826 components**; `N_T^mon` 1820 / 6, in kernel |
| `22132213` (A_3, 2) | second step, saved by 13; the example of Def. 2.4 | exact, `d² = 0` | **= 13's file in all 1548 components**; 1542 / 6, in kernel |
| `112211212` (A_3, 1) | forced (5); fails without the filter | exact, `d² = 0` at 512/512; 1 term transported, 4 removed | **= 13's file in all 4793 components**; 4784 / 9, in kernel |
| `132213221` (A_3, 1) | forced the Koszul copy sign; fails without the filter | exact, `d² = 0`; 4 removed | 3888 / 26, in kernel |
| `221322123` (A_3, 2), `122132213` (A_3, 1) | forced `δ` | exact, `d² = 0`; 1 resp. 2 transported | 4180 / 13, 3874 / 26, in kernel |
| `213221332` (A_3, 2) | forced the `j`-place | exact, `d² = 0` | 4114 / 33, in kernel |
| `122132231` (A_3, 1) | forced (3u)'s sign | exact, `d² = 0` | 3874 / 26, in kernel |
| `122132233`, `112211222`, `132213222` (A_3, 1), `213221322`, `221122111` (A_3, 2) | forced the involution exclusion | exact, `d² = 0`; 0, 12, 12, 4, 12 removed | 3548/24, 4144/24, 3780/36, 4304/48, 4144/24, all in kernel |
| `132213212`, `132213232` (A_3, 1), `221122121` (A_3, 2) | fixed by (5) | exact, `d² = 0`; 1 transported each | 4060/13, 4060/13, 4784/9, in kernel |
| `E6w1_15__7-11-14-15` (piece) | forced rule (4) → (3u) | exact, `d² = 0` at all piece vertices | = stored `N_T^mon` in all 73 components out of the sources that move slot 15 |
| *controls:* `112211221` (A_3, 1) | type-(1) failure | step 9: 13 non-divisible, `d² ≠ 0` at 15 vertices — as 13 and R13 | differs (not in kernel) |
| `112211212`, filter off | R13 B1 | step 9: 13 non-divisible, `d² ≠ 0` at 16 — as R13 | differs from 13's file in 9 components |
| `13221322`, filter off | R13 B1 | step 8: 8 non-divisible, `d² ≠ 0` at 10 — as R13 | differs |

So the recursion as now written passes, from the text alone, on every forcing word of §3.5, on `112211212` and
`132213221`, and on the three length-8 words that failed as the first version was written; it reproduces 13's
saved output exactly where one exists, and the failures and controls exactly. Diagnostics over all 23 runs
(`F13_rec.py` stats in the logs): `checkT` — `T` of the tree-shaped terms of the actual `d_{k−1}` equals the tree part
(i) in all 41 918 components checked (Remark 2.5″.1); `degcheck` (on `22132213`, `112211212`) — all 3 082 components of `h_k`
and the 4 terms removed by the filter have the required degree (Remark 2.5″.2); **no transported hand-over term has
`s ∉ K` and `τ(s) ≠ s`**, so on all these words the alternative rule "`τ(s) = s`" gives the same `h_k` as the filter
`s ∉ K` (the data do not distinguish them); the filter removed 70 terms in all (filter-off controls excluded), each with a 3-cycle `(a a′ b)` or
`(a b a′)` on three colour-`c` slots `a < a′ < b` (`s = a` resp. `s = a′`, `b ∈ V_s`), in pairs — e.g.
`(1 6)(2 5)(3 4 7)` and `(1 6)(2 5)(3 7 4)` at `112211212`; no component of a `b_1 ≥ 2`
configuration was met by (ii)(b), no tadpole, no unrealisable kiss. Peak memory ≤ 0.81 GB.

*Cross-check with 13's code, after the test* (`F13_vs13.py`, the only F13 script that imports `13_lib`; logs
`F13_logs/vs13_<word>.log`, `vs13_summary.log`): `F13_rec.Rec` and `13_lib.Rec` (v6 defaults) are **identical in
every component** of the whole cube on `132213221` (3914 components), `213221332` (4147), `122132231` (3900),
`221322123` (4193), `122132233` (3572), `11221122` (1714), `213221322` (4352) — so, with the three saved files above,
on 10 of the words the from-the-text implementation equals 13's code exactly, not only modulo 08's kernel. Since R13's
implementation (with the "minimal" kiss reading) also equals 13's code on its 8 forcing words, the greedy kiss order of
Def. 2.4 and R13's reading gave the same differential on every word run with both.

## 4. Third and further steps, pieces, minuscule posets (v6) [computed]

### 4.1 Length 9 (`p·c·c′`, 08 §11; steps 7, 8, 9 all division steps; cyclic elements at two steps in 8 words)

`13_batch.py 13_data/list_beyond9_part_*` (`13_logs/beyond9_v6_a?.log`, `13_data/beyond9_v6.jsonl`; whole
cubes, 512 vertices, ~1 min each): **69 of 72 pass** (exact in every component, `d² = 0`, in the `N_T^mon`
family). **67** of the 69 are also equal to 08's stored `N_T^mon` modulo its kernel (kernels of dimension up to
142 at length 9); for the other **2**, `122112221` and `211221112`, 08 has no stored `N_T^mon`, so they pass the
family test only (R13 §A). The three failures are `112211221`, its colour swap `221122112`, and `221322132`
(§4.4 (1)). (v2: 57/72, v5: 67/72.)

### 4.2 Length 10 (cyclic elements at steps 8, 9, 10)

`13_data/list_len10.txt` (8 words from `13_search.py`: `1221122111`, `1221122112`, `1122112211`,
`2112211221`, `1322132213`, `2213221312` in A_3, `1221122112`, `2112211221` in A_2), whole cubes (1024
vertices, 3–6 min each), no stored reference (exactness, `d² = 0`, `N_T^mon` family; `13_logs/len10_v6*.log`):
**2 of 8 pass** — `1221122111` (24 cyclic elements over three steps) and `1322132213` (16 cyclic elements,
4 `T`-terms); fail: `1221122112` (A_3 and A_2) and its colour swap `2112211221` (A_3 and A_2), all at step 10
with 42 components, `1122112211` (steps 9 and 10), `2213221312` (step 10, 70). Colour 1 (resp. 2) occurs five
or six times in all failing words — the several-pair-choice regime of §4.4 (1).

### 4.3 Pieces of 08 one and two slots beyond the thresholds, and larger pieces of the minuscule posets

* Stored 08 pieces (`13_logs/pieces_v6_<prefix>.log`, summary `checks/13_data/summary_v6.txt`): **74 of the 89
  piece files pass** (one incomplete): `A7w4_16` 10/10, `D6w6_14` 12/14, `D6w6_15` 10/12, `E6w1_15` 12/15, `E6w1_16`
  11/15, `E7w7_16` 12/15, `E7w7_17` 7/8. **The files are not independent:** 26 pieces are stored twice, under two
  word lengths with the same vertex set (e.g. `E6w1_15__7-11-12-14-15` = `E6w1_16__7-11-12-14-15`, the extra slot
  a spectator outside every vertex), so the 89 files are **63 distinct pieces**: 53 distinct pieces pass, 10 fail
  (14 files), and the incomplete file is the same piece as the passing `E6w1_15__7-8-11-13-14-15`
  (`F13_pieces_distinct.py`, `F13_logs/pieces_distinct.log`). Every failing `E_6`/`E_7` file (10 files, 7 distinct
  pieces) has the extra slot 12 (colour 2) in its top next to the transported cyclic configuration — the "cycle
  through a block" family of §4.4 (2), shown for `E6w1_15__7-11-12-14-15` by the solved term; for the others
  (several have identical numbers, e.g. `E7w7_16__10-11-12-15-16`: 6 components, 1650/4) by the fact that the
  conjectural rule (B) of §4.4 (2), which adds exactly terms of this shape, makes all of them exact (F13). The 4 failing `D_6` files (3 distinct pieces) are **not** of this kind (§4.4 (5)); 3
  of them have slot 10 in the top, the fourth, `D6w6_15__4-7-12-13-14-15`, does not, and none of its 667 vertices
  contains both 10 and 14 (checked); its 11 step-14 failures are presumably at the vertices `{4,7,10,12,13,14}`,
  `{7,10,12,13,14}` that `h_15` reaches from its sources through the tree term of the arc `(10,15)` (same count; not
  checked). Every minimal piece passes.
* Larger pieces, `13_run.py autoplus` (tops = all minimal cyclic tops — `h`-tops and `F`-tops with **≤ 3 further
  pairs** (`13_lib.cyclic_tops`, `maxpairs = 3`) — of the steps `thr..m`, with and without the last slot; closure
  under `d`, capped; logs `13_logs/autoplus_v6_*.log`). These are **pieces, not the whole posets**: only the
  `sl_8 ω_4` closure was complete.

| piece | slots | vertices | result |
|---|---|---|---|
| `sl_8 ω_4`, closed piece (138 of the 2¹⁶ vertices) | 16 | 138 (closure complete) | **exact, `d² = 0`, in the `N_T^mon` family** |
| `E_6 ω_1`, capped piece (not closed) | 16 | 300 (cap) | exact, `d² = 0`, family |
| `D_6` half-spin, capped piece | 15 | 300 (cap) | **fails**: step 14 at `{7,10,12,13,14}` (5 components; §4.4 (5)), step 15 at `{7,12,13,14,15}` (6; not independent of the step-14 failure: `h_15({7,12,13,14,15})` has the tree term of the arc `(10,15)` into the failing source `{7,10,12,13,14}`, whose `d_14` misses 5 components; whether it is only a consequence is not checked) |
| `E_7` prefix, capped piece | 17 | 150 (cap) | exact, `d² = 0`, family |
| `E_7` prefix, capped piece | 20 | 150 (cap) | **fails** at step 20, `{10,11,15,16,20}` (6 components): a *tadpole* — the arc `(14,20)` hangs off the pure pair-4-cycle `(3,10),(4,15),(8,11),(9,16)` (the gauge cycle of `E_7` slot 16), the arc is not on the cycle: not covered by Def. 2.5 (generator stat "unsupported: arc off the cycle") |

So all 16 slots of `sl_8 ω_4` are reached on a closed piece (the vertices generated by its cyclic tops with ≤ 3
further pairs — not the whole cube of 2¹⁶ vertices) and, on a capped piece, those of `E_6 ω_1`; `D_6` fails at
step 14 (§4.4 (5)); `E_7` passes up to slot 18 on capped pieces (17, 18: 150 vertices each, v5/v6) and fails at slot
20 on the first configuration of a new type. "Pass" on a capped piece is a statement about the sources computed,
not about a subcomplex (§6).

### 4.4 Open failures (v6)

1. **`112211221`** (A_3, red 1; and `221122112`): step 9 (`c = 1`, `Same = {1,2,5,6}`, colour 1 five times),
   13 non-divisible components at the sources `{5,7,8,9}`, `{x,5,7,8,9}`, `{5,6,7,8,9}`, `{x,5,6,7,8,9}`. At
   `I = {5,7,8,9}` there are two cyclic pure pair configurations with the same arc `(6,9)`, differing only in
   the colour-1 pair: `{(6,9),(1,5),(3,8),(4,7)}` and `{(6,9),(2,5),(3,8),(4,7)}` (08's family 3, "several pair
   choices among ≥ 4 slots of one colour", in degree 0). Both receive their cyclic elements; the failure is
   reproduced component by component by R13's independent implementation (and by F13's, §3.7), so it is a failure
   of the formula, not of the code. The joint solve with the full local ansatz has 2·10⁵ unknowns (colour 1 occurs
   four times before slot 9, so `h` carries four extra dots) and did not finish in the time available; with the
   *structured* ansatz (`13_solve.py … ansatz=transport`: dh = monomial × at most one dot × transport-type drawing of
   any bijection, on the cone components of the failing sources and their `d`-neighbours; 5 764 unknowns) the
   system is **not solvable** (rank 6640 vs 6641, `13_logs/solve_112211221_T.log`), and also not with all neighbours
   `I ⊕ {x}` (`near=1`, 16 635 unknowns, rank 17 509 vs 17 510; R13 `R13_logs/solve_112211221_T_near1.log`): the
   missing terms are not of transport shape with at most one extra dot. Whether *some* `h_9` exists is open. Also
   `221322132` (colour 2 five times, 17 components) is presumably of this kind (not analysed).
2. **Extra slot next to the transported configuration — a cycle through a block** (smallest:
   `E6w1_15__7-11-12-14-15`, step 15, 6 components from `I_0 = {7,11,12,14,15}`; presumably also the `E_7`
   analogues with slot 12). The only cyclic configuration of Def. 2.1 at `I_0` is the one of the minimal piece
   `Q = {(10,15),(2,7),(3,14),(6,11)}` (which passes). Joint solves: with `dh` only on `I_0 → J`, `K_0 ∈ d(J)`: not
   solvable (rank 329/330); with all cone components out of `I_0` and its `d`-neighbours: not solvable (652/653);
   **with all cone components out of all sources at distance ≤ 1 from `I_0` (`near=1`, 2563 unknowns): solvable,
   and the ℓ¹-minimal correction is one bijection** (`13_logs/solve_E6w1_15__7-11-12-14-15_near1.log`):

       dh : I_0 → {2,3,4,6,10},  σ = (2 7)(3 11)(4 12)(6 14)(10 15),
            coefficient −(x_5 − x_15) · r_2 r_3 r_4⁴ r_5 · t_24 t_34 t_42 t_43 t_45²       (dot-free apart from Z_10),

   and the same term at the five sources `I_0 ∪ {x}`, `x ∈ {1,5,8,9,13}` (unaffected extra slots; signs
   `−,+,+,+,−`). The pairs of `σ` are the arc `(10,15)`, `(2,7)`, `(4,12)` and the **interlaced equal-coloured
   pairs** `(3,11)`, `(6,14)` (colour 4) — a *block* — with `(4,12)` (colour 2) and `(2,7)` (colour 3) each linked
   to **both** pairs of the block and the arc linked to both: a pure pair configuration that is "cyclic through a
   block" (11 §3.1's non-product terms, 08 §7 family 1 in degree 0). Its monomial is that of the spanning tree
   arc–`(3,11)`, arc–`(6,14)`, `(2,7)`–`(3,11)`, `(4,12)`–`(6,14)` times `r_4² t_43 t_42` (the block's `r_4²` and one
   `t` for each of the two remaining links). Def. 2.1 excludes blocked configurations, so the generator has no such
   term. Added to the generated `h_15` (of the six sources only `I_0` is a vertex of the piece), these terms make the
   division exact on the whole piece, `d² = 0` at all 289 vertices, quotient = the stored `N_T^mon` in all 304
   components (R13 §C.3, `R13_logs/piece_E6_15_blocked_extra.log`). 13 recorded this as "not enough to propose a
   rule".

   **[F13 extension, conjectural] Rule (B): transport the blocked configuration terms of the prefix.** Where does the
   solved term come from? The prefix differential `d_14` (the first cyclic division, = 08's `N_T` at `E_6` 14) has, at
   `V = (I_0∖15)∪10 = {7,10,11,12,14} → K = {2,3,4,6}`, the term with bijection `τ = (2 7)(3 11)(4 12)(6 14)` and
   coefficient `−r_2r_3r_4⁴ t_24t_34t_42t_43t_45²` — configuration-shaped (mover `10` fixed, `τ = σ_F`), but `F` is
   **blocked** (`(3,11)`, `(6,14)` interlaced, colour 4), so it is not a tree term, and being an involution it is
   excluded from (ii) by (ii)(c). Its transport `T` (Def. 2.5′, with `δ`) **is exactly 13's solved term** —
   at `I_0` and, from the corresponding terms of `d_14` at `V ∪ {x}`, at all five sources `I_0 ∪ {x}`, signs
   `−,+,+,+,−` included (`F13_blocked.py`, `F13_blocked_e6.py`; logs `F13_logs/ext_E6_15_7-11-12-14-15_B.log`,
   `ext_e6sources_B.log`). This suggests:

   > **Conjectural rule (B).** In Def. 2.5″ (ii)(c) transport also the involution-shaped terms `t = a β_τ` with
   > **`τ(s) = s`** — `τ = σ_F` for a set `F` of exchange pairs that is not a tree configuration of the mover `s`
   > (blocked: two pairs of `F` interlaced with equal colour, or a pair of colour `c(s)` straddling `s`) — subject to
   > (a) (automatic) and (b). The involution-shaped terms that (ii)(c) must keep excluding (the pure pair-4-cycles of
   > §3.5's last row) have a crossing strand that does **not** keep its slot (`τ(s) ≠ s`).

   Since on every word run the transported hand-over terms all have `τ(s) = s` and the terms removed by the filter
   all have `τ(s) ≠ s` (§3.7), (ii)(a)+(ii)(c)+(B) is, on all data run, the same as the single rule **"transport every
   non-tree term of `d_{k−1}(V_s → K)` outside cyclic components whose crossing strand keeps its slot, `τ(s) = s`"**
   (conjectural formulation; not run separately).

   *What was tested* (`F13_ext.sh`, `F13_ext2.sh`, summary `F13_logs/ext_summary.log`; every run exact means: every
   component divisible at every step, `d² = 0` at every piece vertex):
   * the 7 distinct type-(2) failing `E_6`/`E_7` pieces (10 files: `E6w1_15__7-11-12-14-15`, `__1-7-11-12-14-15`,
     `__4-7-11-12-14-15`, `E6w1_16__7-11-12-14-15-16`, `E7w7_16__10-11-12-15-16`, `__5-10-11-12-15-16`,
     `__10-11-12-14-15-16`): **all exact with (B)**; 5 of them equal to the stored `N_T^mon` in every component
     (304 components for `E6w1_15__7-11-12-14-15`), the other 2 (`E6w1_15__4-7-11-12-14-15`,
     `E7w7_16__5-10-11-12-15-16`) differ from it in 9 components, where the stored kernel (dim 4) has no stored
     vectors, but they pass 08's family test (no non-tree term of `r`-degree ≤ 2, monotone; the differences have
     `r`-degree ≥ 4; `F13_blocked_family.py`) — the criterion 13 used for such pieces. (B) adds 1–3 terms per piece (11 in all), each with a pair-pair block and one of two bijections up
     to unaffected extra slots: `E_6` `τ = (2 7)(3 11)(4 12)(6 14)`, `s = 10`, block `(3,11)`–`(6,14)`; `E_7`
     `τ = (3 10)(4 11)(5 12)(8 15)`, `s = 9`, block `(4,11)`–`(8,15)` — so the 7 pieces are 2 configurations;
   * the six sources `I_0`, `I_0 ∪ {x}` (only `I_0` is a piece vertex): exact with (B); without (B) every one of them
     fails at step 15 (6 or 7 components each, 39 in all; `ext_e6sources_none.log`);
   * regression: the 5 words of §3.5's last row, `112211212`, `11221122` (cubes) and 8 passing pieces
     (`E6w1_15__7-11-14-15`, `__7-11-13-14-15`, `__5-7-11-14-15`, `__6-12-13-14-15`, `E7w7_16__10-11-15-16`,
     `__10-11-14-15-16`, `D6w6_14__7-12-13-14`, `A7w4_16__6-12-15-16`): all still pass — but **(B) adds no term in any of
     them**, so these runs only show that (B) is inactive there, not that it is right;
   * `D_6`: the step-14 failure `D6w6_14__4-7-10-12-13-14` is unchanged ((B) adds nothing; 11 components, as before) —
     consistent with §4.4 (5): it is not of type (2). At the first pair-blocked `D_6` configuration, step 15, source
     `{11,12,13,14,15}`, `Q = {(10,15),(2,11),(3,12),(6,13),(7,14)}` (block `(2,11)`–`(7,14)`; `F13_blocked.py tops`):
     (B) does add the analogue of the `E_6` term, `T` of the `d_14` term `(2 11)(3 12)(6 13)(7 14)` at
     `{10,11,12,13,14}` (`s = 10`, coefficient `−r_3r_4⁴r_5 t_34t_43t_45t_54t_46²`), but the test is **inconclusive**: the division already fails at step 14 at
     the vertices this source needs — at `{10,11,12,13,14}` (= `V` itself; a step-14 failure outside 13's pieces) and at
     `{7,10,12,13,14}` — and step 15 fails with and without (B) (9 resp. 7 non-divisible components at
     `{11,12,13,14,15}`). Step 14, per source (`F13_d6_counts.py`, `F13_logs/d6_counts.log`): without (B) 9 components at
     `{10,11,12,13,14}` and 5 at `{7,10,12,13,14}`; with (B) 5 and 5 — at `{10,11,12,13,14}` (B) transports R13's
     suspected `D_6` term `(1 10)(2 11)(3 12)(6 13)` of `d_13` (mover `7`, blocked by `(2,11)`: an *arc-blocked*
     configuration), which removes 4 of the 9 failures there. So the `D_6` slot-15 occurrence cannot test (B) until the `D_6` step-14 failure is
     understood.

   Conclusion: rule (B) is a **conjecture supported by one family** (the `E_6`/`E_7` "slot 12" pieces: 7 distinct
   pieces but only 2 configurations, all repaired, the solved term reproduced exactly at all six sources), not by an
   independent instance; it is not part of
   Def. 2.5″ and not of 13's code.
3. **Tadpoles** (arc not on the cycle): first met at `E_7` slot 20 (§4.3); the arc `(14,20)` is a tail of a pure
   pair-4-cycle of the prefix. Def. 2.5 has no rule for it (no instance anywhere else in 13's runs; 08 has 123
   tadpole records in degree −1 but no rule either). Reproduced by R13's implementation (same 6 components). Not
   solved.
4. **Length 10**: `1221122112` (step 10), `1122112211` (steps 9 and 10) — not analysed (each solve has > 10⁵
   unknowns with the complete ansatz).
5. **`D_6`** (`D6w6_14__4-7-10-12-13-14` = `D6w6_15__4-7-10-12-13-14`, `D6w6_14__7-9-10-12-13-14`,
   `D6w6_15__4-7-12-13-14-15`, the capped `D_6` piece): step 14, 11 components out of `{7,10,12,13,14}` (5) and
   `{4,7,10,12,13,14}` (6). The first version of 13 put these under (2); **that is wrong** (R13 §C.3): at these
   sources there is no blocked pure pair configuration at all (`R13_d6check.py`): the available pairs are `(2,7)`,
   `(1,10)`, `(3,12)`, `(8,12)`, `(6,13)` and the arcs `(2,14)`, `(11,14)`; the extra slot 10 only adds the pair
   `(1,10)` (colour 6), linked to the arc `(2,14)` and nothing else, so the only configuration containing it is the
   tree `{(2,14),(1,10)}`; the only cyclic configuration is the supported `{(11,14),(2,7),(3,12),(6,13)}`. In `D_6` the
   first pair-blocked configuration occurs at step 15 (§4.5). Unexplained; R13 suggests (not checked) the prefix's own
   blocked term — 08 §7 family 1, the involution-shaped term `(1 10)(2 11)(3 12)(6 13)` of `N_T(D_6, 13)`, whose
   crossing strand 7 lies in `I` (so `T` of Def. 2.5′, which needs a crossing strand in `Same∖I`, does not apply) —
   reaching the division through `[d_13, h_14]`. No solve was run. *Added by F13:* the `D_6` step-14 failure also
   occurs at a vertex outside 13's pieces, `{10,11,12,13,14}` (9 non-divisible components; found in the `F13_blocked.py
   tops` run from `{11,12,13,14,15}`); there `7 ∉ I`, the configuration `{(7,14),(1,10),(2,11),(3,12),(6,13)}` has its
   arc blocked by `(2,11)` (excluded by Def. 2.1), and transporting R13's term with `T` (rule (B) of (2) above) removes
   4 of the 9 failures, not all; at `{7,10,12,13,14}` nothing changes. So R13's suspicion is partly confirmed: the
   arc-blocked configurations of `D_6` are involved, but no rule for them is known.
6. **Configurations with `b_1 ≥ 2`** (two independent cycles): not covered by Def. 2.5 either; not met in any run of
   13, but they occur in minuscule stacks from `E_7` slot 21 on (§4.5).

### 4.5 Scope in the minuscule setting (from R13 §D)

13's type-(1) examples are all non-minuscule `A_2`/`A_3` words (with equal neighbouring letters). Which types occur
in minuscule stacks was determined by R13: `checks/R13_scope.py` enumerates, at every step `k` of the minuscule
word (one linear extension; the notions are invariant under commuting letters), every pure pair configuration
rooted at an arc `(j,k)` with connected link graph and **at most 6 further pairs** (every such set of pairs is
realised at some vertex), and classifies it: *supported* = unblocked, `b_1 = 1`, arc on the cycle (Def. 2.5);
*choices* = two supported configurations with the same arc differing in one pair (same colour, sharing an end) —
type (1); *pair-blocked* = two non-arc members interlaced with equal colours, the block edge on a cycle of the
graph of links and blocks — type (2), the shape of the solved `E_6` term; *tadpole* — type (3); *`b_1 ≥ 2`*.
(Configurations in which only the arc is blocked by a pair of its colour occur from the first cyclic step on and are
not counted — R13: "e.g. `E_6` step 14, where the recursion is exact". *F13:* they are not always harmless: at the
`D_6` step-14 failure at `{10,11,12,13,14}` the configuration `{(7,14),(1,10),(2,11),(3,12),(6,13)}` is of this kind,
§4.4 (5).) First step at which each class occurs (`R13_logs/scope_minuscule_v2.log`, `…_v3.log`):

| stack (slots) | supported | choices (1) | pair-blocked (2) | tadpole (3) | `b_1 ≥ 2` |
|---|---|---|---|---|---|
| `sl_6 ω_3` (9), `sl_7 ω_3` (12), `D_5` spin (10) | — | — | — | — | — |
| `sl_8 ω_4` (16) | 16 (1 config.) | — | — | — | — |
| `D_6` half-spin (15) | 14 (1) | — | **15** | — | — |
| `E_6 ω_1` (16) | 15 (1) | — | **15** | — | — |
| `sl_9 ω_4` (20) | 16 | 20 | 18 | 19 | — |
| `D_7` half-spin (21) | 17 | 17 | 18 | 19 | 21 |
| `sl_10 ω_5` (25) | 19 | 19 | 20 | 22 | 24 |
| `E_7 ω_7` (27) | 16 | 20 | **16** | **20** | 21 |
| `D_8` half-spin (28) | 20 | 20 | 21 | 22 | 22 |

These are occurrences of configurations (with ≤ 6 further pairs), not of failures. So:

* `sl_8 ω_4` has exactly one cyclic pure pair configuration (step 16) and none of the uncovered types — which is why
  its closed piece is a meaningful test. The threshold cases `D_6` and `E_6` meet, among the uncovered types, only
  pair-blocked configurations (first at `D_6` slot 15 — not 14 — and `E_6` slot 15). No stack beyond `sl_8 ω_4`,
  `D_6`, `E_6` is free of the uncovered types.
* Type (3), tadpoles, occurs from `E_7` slot 20 (as found by the recursion) and also in `sl_9 ω_4` (19), `D_7` (19),
  `sl_10 ω_5` (22), `D_8` (22).
* Type (1), pair choices, does **not** occur in `sl_8 ω_4`, `D_6`, `E_6`, but does in `E_7` (slot 20), `D_7` (17),
  `sl_9 ω_4` (20), `sl_10 ω_5` (19), `D_8` (20).
* The fourth uncovered type, `b_1 ≥ 2`, occurs from `E_7` slot 21, `D_7` 21, `D_8` 22, `sl_10 ω_5` 24.

*Which configurations fail — an observation on the 108 test words, not a theorem.* The same scan on all 108
records of the test set (28 + 72 + 8; `R13_logs/scope_testwords_v2.log`, `…_v3.log`): **10 passing words have two
pair choices for one cycle** (`213221332`, `112211222`, `221122111`, `132213222`, `122112221`, `211221112`,
`221322113`, `213221312`, `122132223`, `1221122111`), so "several pair choices" is not by itself a failure. What
separates the 9 failing records from the 99 passing ones in this data is sharper (R13): every failing word has, at
its failing step, two cyclic configurations with the same arc `(j,k)` whose differing pairs have **colour `c(k)`,
the same `b < j` and different `a`** (e.g. `(1,5)`/`(2,5)` below the arc `(6,9)` in `112211221`) — two pairs that
are lower objects of rule (3u), each `a` being an unaffected lower slot for the other configuration, so that the
rule-H copies of the two configurations overlap; every passing word with choices has only choices with the same `a`
and different `b`, or of another colour. All 9 failing records have such a choice at the failing step and none of
the 99 passing records has one (`scope_testwords_v3.log`). In minuscule stacks (≤ 6 further pairs) choices of
exactly this kind first occur at `D_7` slot 20, `E_7` slot 21, `D_8` slot 24, `sl_10 ω_5` slot 25, and not at all in
`sl_8 ω_4`, `sl_9 ω_4`, `D_6`, `E_6` (all choices in `sl_9 ω_4` have another colour) (`scope_minuscule_v3.log`).
*Pair-blocked configurations are not a failure criterion either:* in R13's scan of the test words (same log,
column "blocked") 62 of the 99 passing records contain pair-blocked configurations at some step (e.g. `11221122`,
step 8: arc `(4,8)` with the blocked colour-1 pairs `(1,5)`, `(2,6)`, both linked to the arc), and the recursion is
exact there; what fails at `E_6` slot 15 is a blocked configuration in which two further pairs are each linked to
both members of the block (§4.4 (2)).

## 5. Heuristic reading of the generator (not a definition)

The generator is Def. 2.5″; nothing in this section adds to it or changes it. The reading behind it: for a
configuration `Q` at `I` rooted at an arc, with link graph `Γ(Q)`, the transport of the prefix differential gives
`Σ_{T ⊆ Γ(Q) spanning} κ(T)·D_Q` "with one bigon polynomial `Q_e = t_{c(v)c(w)}x_v + t_{c(w)c(v)}x_w` drawn for every link
`e ∉ T`"; for a tree `Q` this is the single term `κ(Q)D_Q` of 11 Def. 4.5 (Def. 2.5″ (i)), for `b_1 = 1` the
dotted part of `E_Q` (Def. 2.5: the bigon of the link `e ∉ T_e` drawn by the kiss rule at sources and sinks, at the
`j`-place at in-between nodes). So: *`h_k` is `T` applied to the prefix differential, except that on the components of
cyclic configurations of a mover of colour `c(k)` the transported terms are replaced by the spanning-tree sum of the
transported configuration.* The ingredients that are not "spanning trees × bigons" are: the dot placement (kiss /
`j`-place), the rule-H copies (neighbouring components), and the `T`-transport of the hand-over terms (Conjecture-11.2
terms and the like, which earlier divisions produced), restricted by (ii)(a)–(c). Where this reading and Def. 2.5″
differ (e.g. the involution-shaped non-tree terms, which the reading would transport and (ii)(c) does not), Def. 2.5″
is what was run.

## 6. The differential of an arbitrary word, by recursion on its length (self-contained statement, v6)

*Objects.* `PROOFS.md` §1: the algebra `A` of the word `w = (i_1, …, i_m)` and the red colour; vertices
`I ⊆ {1..m}`, `std(I)`, the shifts `D(I)`; klrw basis braids `β_σ` (01 Def. B.10) with dots at the source,
klrw dot names. For `k ≤ m` the slots `> k` are spectators (left of everything if `∉ I`, right of
everything if `∈ I`); the elements below are computed at the vertices of the cube of `w` in this context.

*Data at step `k`.* `c = c(k)`, `Same_k = {a < k : c(a) = c}`, `ζ_k(I) = ∏_{a∈Same_k}(x_a − x_k)` (dots by label
at `std I`), `Φ_k(I)` = the move of the strand `k` from `+k` to `−k` with `φ = (x_i − x_{i+1})ψ_i − r` at every
crossing with a strand of colour `c` (06 Def. 4.1), `s_0(I,k) = (−1)^{#{i∈I : i>k}}`.

*Recursion.* `d_0 = 0`. Given `d_{k−1}` (components `V → K` moving only slots `< k`, Koszul signs of the
spectators included), let `h_k(I)` for `I ∋ k` be the generator of **Def. 2.5″** (tree part, hand-over part with
the filter `s ∉ K`, cyclic part; `T` of Def. 2.5′), and put `d_k(I) = d_{k−1}(I)` if `k ∉ I`; if `k ∈ I`,
`d_k(I)` = `d_{k−1}(I)` on the components fixing `k`, and on the components `I → K`, `k ∉ K`:

    d_k(I → K) = ζ_k(I)^{−1} [ s_0(I,k) Φ_k(I) δ_{K, I∖k} + Σ_{J∋k} d_{k−1}(I→J) h_k(J→K) − Σ_{J∌k, J≠I} h_k(I→J) d_{k−1}(J→K) ].

The differential of `w` is `d_m`. For a cycle-free prefix `h_k` is the transport formula (Def. 2.5″ (ii), (iii) are
empty), i.e. Conjecture T. The division is coefficientwise in the klrw basis.

*What is claimed and what the checks establish.* The claim (tested, §§3–4; **false as stated**, §4.4) is that the
division is always exact. Nothing about exactness is proved — not even at the first cyclic step, where it is
Conjecture T; it is **observed case by case**, on the vertices computed. Formal consequences of exactness (proved):
(a) if the division is exact at every vertex at every step, then `d_m² = 0` (06 Prop. 5.2 = Theorem 13(c), with
induction on `k`, using Theorem 13(a): `ζ_k` commutes with the prefix components and is a non-zero-divisor); so the
`d² = 0` checks are a consistency check of the implementation. On a piece this says something only if the piece is
closed under `d` and under the `h_k` used; the capped pieces of §4.3 are not. (b) The one-step maps
`Γ^{(k)} = (ζ_k, 1, h_k)` compose to a map `G : C_Φ → (C, d_m)` that is triangular with diagonal
`ζ_I = ∏_{k∈I}∏_{a∈Same_k}(x_a − x_k)`, a product of distinct same-colour differences; by Theorem 23 (06 §9, R06) `G`
is an isomorphism after localising at `Δ`, so `(C, d_m)` has the homology of Theorem 23 over `R′[Δ^{−1}]`.
What a passing run establishes, by kind of run: *whole cubes with a stored reference* (28 + 67 words): exact,
`d² = 0`, and equal to 08's stored `N_T^mon` modulo 08's kernel — `d_m` is a member of 08's normal-form family;
*whole cubes without reference* (2 length-9 words, 2 length-10 words): exact, `d² = 0`, and in the family by its
defining test (no non-tree term of `r`-degree ≤ 2, monotone; `nt_family_check`), no comparison; *pieces*: exactness
and `d² = 0` at the sources of the piece only. So the checks establish **"a differential in 08's `N_T^mon` family,
with a triangular comparison map from `C_Φ` that is an isomorphism after localisation"** — not the homotopy type
over `R`. *What would be needed for "`d_m` is the envelope"* (the right complex over `R`): (1) a proof of exactness
of the division at every step (Conjecture T and its successors), not observation; (2) that 08's family is the
envelope up to isomorphism over `R` — the uniqueness question C2 for cyclic words (`PROOFS.md`; computed for 7
cycle-free minuscule words, open for cyclic ones): 08's family is unique up to its kernel, and that the kernel
directions integrate to gauge transformations over `R` is proved only where the kernel is 0 or the single
pair-4-cycle gauge of 08 Prop. 1.4 (length ≤ 8); (3) for statements about homology over `R` (not only after
inverting `Δ`): C9 — the localisation of (b) does not see `Δ`-torsion, and over the polynomial ring the envelopes
are known to have torsion homology (20).

*Implementation.* `checks/13_lib.py` (`Rec.D(k, I)`, `Gen.row(I, k)`), options `OPT` (defaults = v6:
`dots_at=kiss, inbetween=1, inb_mode=jplace, ruleH_mode=uniform, ruleH_sign=koszul, T_other=handover, T_sign=delta`;
the filter `s ∉ K` is hard-coded in `Gen.T_other_row`). From the text alone: `checks/F13_rec.py` (§3.7).

## 7. Coverage table (v6; `python3 checks/13_summary.py v6`, `checks/13_data/summary_v6.txt`)

"pass" = every component met divisible, `d² = 0` on all sources, in the `N_T^mon` family (no non-tree term of
`r`-degree ≤ 2, monotone), and equal to 08's stored `N_T^mon` modulo its kernel where the kernel is stored.

| test | step(s) after the first cyclic step | cases | pass | fail |
|---|---|---|---|---|
| first cyclic step (regression of 11: 8 length-7 classes, 44 length-8, 16 random) | 0 | 68 cubes | 68 | 0 |
| first cyclic step, threshold pieces (`sl_8` 15, `D_6` 13, `E_6` 14 B/N ×2, `E_7` 15 B/N) + bigger stored pieces | 0 | 8 + 7 | 15 | 0 |
| Conjecture T through the driver (cycle-free, every step by division vs tree formula) | — | 8 words | 8 | 0 |
| 5 words of 11 §4.8 | 1 | 5 cubes | 5 | 0 |
| 28 words `p·c` (08 §11) | 1 | 28 cubes | 28 (25 without the filter `s ∉ K`) | 0 |
| 72 words `p·c·c′` (08 §11) | 2 | 72 cubes | 69 (67 compared with a stored `N_T^mon`, 2 family test only) | 3 (`112211221`, `221122112`, `221322132`) |
| length 10, cyclic elements at 3 steps | 3 | 8 cubes | 2 | 6 (`1221122112`, `2112211221` in A_2 and A_3, `1122112211`, `2213221312`) |
| minimal pieces one slot beyond thresholds (`D_6` 14, `sl_8` 16, `E_6` 15, `E_7` 16) | 1 | 4 | 4 | 0 |
| all stored 08 pieces `D6w6_14/15`, `A7w4_16`, `E6w1_15/16`, `E7w7_16/17` | 1–2 | 89 files = 63 distinct pieces (1 file incomplete) | 74 files = 53 pieces | 14 files = 10 pieces (`E`: slot 12 in the top, type (2); `D_6`: not type (2), §4.4 (5)) |
| `sl_8 ω_4`, closed piece (138 of the 2¹⁶ vertices) | 1 (slot 16) | 138 vertices | pass | — |
| `E_6 ω_1` (16 slots), capped piece (not closed) | 2 | 300 vertices | pass | — |
| `D_6` (15 slots), capped piece | 2 | 300 vertices | — | steps 14, 15 |
| `E_7` prefixes 17 / 18 / 20, capped pieces | 2 / 3 / 5 | 150 each | 17, 18 | 20 (tadpole) |
| independent re-check of saved differentials by `08_verify.py` | 1–2 | 3 files | 3 | 0 |
| reimplementation from the revised text alone (F13, §3.7): forcing words of §3.5, R13's five words, `E_6` piece | 1–2 | 19 cubes + 1 piece (+ 3 controls) | 20 (= 13's saved file where one exists, = `N_T^mon` mod kernel otherwise) | controls fail as expected |

## Status

**Proved.** Nothing new of substance. The objects (pure pair configurations rooted at an arc) are 11's
Lemma 4.11; that exactness of the division at every step implies `d² = 0` is 06 Prop. 5.2 (Theorem 13(c)) with
induction on `k`; then the composed one-step maps are a triangular comparison map `C_Φ → (C, d_m)` with diagonal
`ζ_I`, an isomorphism after localising at `Δ` (Theorem 23). Remark 2.5″.1 (`T` of a tree term with the tree-formula
coefficient is its 11 Def. 4.5 term; from 11's Remark after Lemma 4.5′) — formerly listed as computed.

**Computed (exact, in klrw; statements relative to the implementation, `PROOFS.md` §3).**
* The recursion of Def. 2.5″/§6 (generator v6) runs as a formula — no solver, no fitted continuous coefficient — on
  whole cubes up to length 10 and on local pieces up to 20 slots.
* Exactness of the division is **observed case by case** (never proved): it reproduces every first-step result of
  11 (68 cubes, 15 pieces) and Conjecture T's tree formula on 8 cycle-free words; at the second step it is exact with
  quotient `N_T^mon` (mod 08's gauge kernel) on all 33 cubes tested and on the four minimal threshold+1 pieces; at the
  third step on 69 of 72 cubes of length 9 (67 compared with a stored `N_T^mon`); at the fourth step on 2 of 8 cubes
  of length 10; on 74 of 89 stored 08 piece files (53 of 63 distinct pieces) one or two slots beyond the thresholds;
  on a closed piece of 138 of the 2¹⁶ vertices of `sl_8 ω_4` and on capped (not closed) pieces of `E_6 ω_1` and of
  `E_7` up to 18 slots. A passing run gives a differential in 08's `N_T^mon` family with a triangular comparison map
  from `C_Φ` (iso after localisation) — not the homotopy type over `R`, and not a proof that it is the envelope
  (needed: §6, "What would be needed").
* The filter `s ∉ K` of Def. 2.5″ (ii)(a) is necessary for 5 words (R13 §C.1; §3.7); the terms it removes have the
  degree of `h_k` (Remark 2.5″.2): an empirical rule.
* Negative controls: every ingredient (kiss dots and the kiss order, dotted sign, rule-H copies and their signs,
  unaffected-slot copies, `T`-terms, their restriction, the filter and their sign, the `j`-place rule) is necessary
  in at least one case (§3.2, §3.5, §3.7).
* Saved differentials re-checked from the files alone by `08_verify.py` (3 cubes); the recursion reimplemented from
  this text alone by R13 (with the filter taken from the code) and by F13 (§3.7), identical to 13's output
  component by component wherever compared.

**Conjectured / observed.** The recursion of §6 is exact for every word with quotient `N_T^mon` — **false as stated**
for the cases in §4.4. What remains plausible is that it is exact whenever every relevant pure pair configuration
is of a type it covers (unblocked, `b_1 = 1`, arc on the cycle). Not made precise; in particular the first version's
supporting sentence — "no colour offers two pair choices for one cycle — this is what the passing cases have in
common" — is **false** (10 passing words have such choices, §4.5). *Observation on the 108 test words* (R13, not a
theorem): the 9 failing records are exactly those that have, at their failing step, two cyclic configurations with the
same arc `(j,k)` whose differing pairs have colour `c(k)`, the same `b < j` and different `a` (§4.5); in minuscule
stacks this first happens at `D_7` slot 20, `E_7` slot 21. The uncovered configuration types are: blocked
configurations ("cycles through a block", type (2)), several pair choices of the above kind (type (1)), tadpoles
(type (3)), `b_1 ≥ 2`; their first occurrences in minuscule stacks are in §4.5 (in `sl_8 ω_4` none; in `D_6`, `E_6`
only type (2), from slot 15). Occurrence is not failure: pair-blocked configurations also occur in 62 of the 99
passing test words, and the `D_6` failure at step 14 involves an arc-blocked configuration, a class R13's table does
not count (§4.5). *Conjectural rule (B)* (F13, §4.4 (2)): transport also the blocked configuration terms of the
prefix whose mover keeps its slot (`τ(s) = s`); it reproduces 13's solved `E_6` term exactly (all six sources, signs
included) and makes all 7 distinct type-(2) failing `E_6`/`E_7` pieces exact (5 equal to the stored `N_T^mon`, 2 in the
family by 08's test); it adds nothing anywhere else that was run, so it has no independent support yet.

**Failed / open (smallest cases).**
1. *Several pair choices* (08 family 3 in degree 0): `112211221` (A_3, red 1), step 9, 13 components; also
   `221122112`, `221322132`; local solves too large with the full ansatz; not solvable with the structured
   ansatz, also with all neighbours (§4.4 (1)).
2. *Cycle through a block* (an extra slot next to the transported configuration creates a pure pair
   configuration with two interlaced equal-coloured pairs and pairs linked to both): `E6w1_15__7-11-12-14-15`
   (step 15, 6 components) — the missing term solved exactly, one bijection, and with it the piece is exact and
   `= N_T^mon` (§4.4 (2)); the missing term is `T` of a blocked configuration term of the prefix, and the conjectural
   rule (B) repairs this piece and the 6 other distinct `E_6`/`E_7` pieces of this family (F13; not part of Def. 2.5″).
3. *Tadpole* (arc off the cycle; the cycle a pure pair-4-cycle of the prefix): `E_7` slot 20, source
   `{10,11,15,16,20}`, 6 components; no rule (§4.4 (3)).
4. *Length 10*: `1221122112`, `2112211221` (A_2 and A_3), `1122112211`, `2213221312` (not analysed; colour
   1 resp. 2 five or six times, so presumably type (1)).
5. *`D_6`*, step 14 (`D6w6_14__4-7-10-12-13-14` and the pieces containing it, and the further source
   `{10,11,12,13,14}`): **not** a cycle through a block (no pair-blocked configuration at the failing sources; at
   `{10,11,12,13,14}` an arc-blocked one); unexplained (§4.4 (5)). Because of it the first pair-blocked `D_6`
   configuration (slot 15) cannot be used to test rule (B).
6. The refinements (5), the filter `s ∉ K`, `j`-place, Koszul copy sign and `δ` are each forced by fewer than five
   independent instances (§3.5); they are the natural conventions and they survive the later, independent tests, but
   they are not established.
7. The dotted part of `E_Q` is fixed only modulo the pure pair-4-cycle gauge `ζ_m h_C` (08 Prop. 1.4); the kiss
   rule picks `x_j + x_k` for the arc; comparison with 08 is modulo 08's kernel.
8. `PROOFS.md`'s entry for 13 (§3 table row and the "recursion after a cyclic step" paragraph) still has the
   pre-R13 wording (no filter `s ∉ K`, "whole `sl_8 ω_4` poset", 74 of 89 without the duplicates, `D_6` as a cycle
   through a block); to be updated by the coordinator (this fixer edits only 13).
