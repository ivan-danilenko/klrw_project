# 13 — The recursion after a cyclic step, as a formula that runs

## RESUME NOTES (keep at the top; updated after every result)

* **Finished (reading):** PROOFS.md §§1, 4; README_FOR_PROVERS; 11 (all, incl. §4.5 Def. 4.5, §4.7, §4.8,
  Lemma 4.11, §6); 08 (all, incl. Prop. 6.2, §6.3 generator + rule H, §7 families, §11 Conj. 11.2);
  06 §§1–5; scripts `06_lib.py`, `11_transport.py`, `11_local.py`, `11_second.py`, `11_repair.py`,
  `../../cycle3.py`, `08_gen.py`, `../../events.py`; logs `11_logs/second_*.log`, `second8_*.log`,
  `joint_A3_W1_11221122.log`.
* **Nothing implemented yet** (no `checks/13_*.py`, no `checks/13_data/`).
* **Doing now:** writing the extracted definition (§1 below) and the plan; then `checks/13_lib.py`
  (generator of cyclic elements of pure pair configurations + recursion driver).
* **Next:** (1) regression of the first-step results of 11 through the new driver; (2) second steps
  (5 length-8 words, 28 words `p·c`, 9 length-9 words, threshold+1 pieces); (3) third steps.
* **Where intermediate results are:** this file; later `checks/13_logs/`, `checks/13_data/`.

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

## 2. Plan of the implementation

(see RESUME NOTES; filled in as results come)

## Status

Nothing computed yet.
