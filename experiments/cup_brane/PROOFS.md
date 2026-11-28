# What is proved, what is computed, what is conjectured

Master list of results of the cup-brane project, updated 2026-11-27 from the write-ups
`proofs/01`–`07` ("01" = `proofs/01_foundations.md`, …) and the referee reports `proofs/R01`–`R06`.

* **Tier 1 — proved and refereed inside the project.** A complete written proof exists (here or
  in the write-up named) and has passed one independent referee pass by a separate agent inside
  this project (the report named), with the repairs listed there applied. Nobody outside the
  project has checked any of it.
* **Proved, not yet refereed** (section 2½): a written proof that no referee has read.
* **Tier 2 — finite exact computation.** True in the listed cases only. Statements about the
  algebra are relative to the `klrw` implementation, itself only verified by computation (first
  row of section 3); combinatorial ones are relative to the pure-Python scripts named.
* **Tier 3 — conjecture.** Tier 2 evidence and partial arguments only.

*Short version.* Proved: the presentation and its basis theorem; the grading statements; the tree
formula is a differential when every colour occurs at most twice (so for `sl_n` with `ω_1, ω_2`,
`so_{2n}` with `ω_1`, all of `D_4`) and when one colour occurs three times and the others once; it
is a differential modulo `(r)²` for every word; the cyclic condition (pattern theorem, types A, D);
the `ω_1` I-brane of `sl_{n+1}` for all `n`. Not proved: the tree formula for general cycle-free
words (C1′; e.g. `Λ³ℂ^n`), uniqueness (false in general), cyclic words, gluing beyond `ω_1`.
*Numbering:* Lemma 1 – Proposition 8 keep their old numbers (other files cite them); new ones from 9.

---

## 1. Setting and standing facts

### 1.1 The algebra

Fix a simply-laced Dynkin diagram with node set `Γ` (only "`Γ` is a finite forest" is used);
`c ∼ c'` means joined by an edge. Fix `k ∈ Γ`, the colour of the red strand `W`, and a *word*
`(i_1, …, i_m)` in `Γ` (arbitrary: repeated and equal neighbouring letters allowed). `A` is
generated over

    R = ℤ[ r_c (c ∈ Γ),  t_{cc'} (c ∼ c', ordered),  u_c (c ∈ Γ) ]          (polynomial ring)

by idempotents `e(s)` for the orderings (*states*) `s` of `W` and of black strands of colours
`i_1, …, i_m`, dots `x_p` on black strands, and crossings `ψ_i` of the strands at positions
`i, i+1` (no red–red crossing). `ab` = first `a`, then `b`; a dot is indexed by its position in
the state on the side where it is written. Relations (01 Definition A.1, labels (A0)–(A6); signs
of `proofs/README_FOR_PROVERS.md`):

* **(R1)** far-apart generators commute; dots commute.
* **(R2)** A dot slides through a crossing of different colours and through a red–black
  crossing. On a state `(c, c)` of two black strands of one colour:
  `x_1ψ − ψx_2 = r_c` and `ψx_1 − x_2ψ = r_c`; hence `ψ(x_1 − x_2) + (x_1 − x_2)ψ = 2r_c`.
* **(R3)** `ψ² = 0` on `(c, c)`; `ψ² = t_{cc'}x_c + t_{c'c}x_{c'}` for `c ∼ c'`, either order (`x_c`
  the dot on the strand of colour `c`); `ψ² = 1` for different non-adjacent colours; a black
  strand of colour `c` and `W`: `ψ² = u_kx` if `c = k`, `1` otherwise.
* **(R4)** `ψ_1ψ_2ψ_1 = ψ_2ψ_1ψ_2` on every three-strand state (colours at the source), except
  `ψ_1ψ_2ψ_1 − ψ_2ψ_1ψ_2 = +r_c t_{cc'} e` on `(c, c', c)`, `c ∼ c'` black, and `= +r_k u_k e` on
  `(k, W, k)`. It is exact on `(c,c,c)`, `(c,c,c')`, `(c',c,c)`, `(W,k,k)`, `(k,k,W)`.

For invertible `r` this is the weighted KLR algebra with `Q_{cc'}(x,y) = t_{cc'}x + t_{c'c}y`.
*Several red strands:* 01 Def. A.1′ (non-crossing red strands, own colours, same local relations).

### 1.2 Standing facts

* **(F1) Basis theorem** — 01 Theorem A.5; referee R01 ("correct and complete", after the
  referee's hand computation of (A6) in the polynomial representation, now 01 Prop. A.3). For
  states `s, s'` and each colour-preserving bijection `w` of the strands fix **any** reduced word
  `ψ_w`. Over `R`: (i) the `x^αψ_w` span `e(s)Ae(s')`; (ii) they are an `R`-basis (a free left
  module over the dots of `s`, basis `{ψ_w}`); (iii) so are the `ψ_wx^β` (free right module over the
  dots of `s'`); (iv) (i)–(iii) hold after every base change (`r = 0`, `t = 0`, `u = 0`, `ℤ/N`
  included); (v) the polynomial representation is faithful over `R` (not after specialisation).
  Second proof of (ii): Rouquier's Thm. 3.7 after inverting `r` (01 Remark A.5″). *The old
  reference* ("Webster, Prop. 2.23") *was wrong:* that proposition concerns another deformation,
  and Webster's basis theorem (Thm. 2.8) assumes unit leading coefficients, false for polynomial
  `t, u`. Refereed for one red strand; for several see section 2½.
* **(F1′) Torsion-freeness** — 01 Theorem E.1; R01. For every commutative `R`-algebra `S`, left
  multiplication by a non-zero-divisor of the dot ring of the source, and right multiplication by
  one of the target, are injective on `e(s)A_Se(s')`. Over `R` every non-zero polynomial in the dots
  qualifies; over every `S`, products of differences `x_p − x_q` do.
* **(F2) Grading.** `G` is free abelian on `q`; `σ_c`, `δ_c` (`c ∈ Γ`); `ε_{cc'}` (edges); `ε_{cW}`
  (`c ∈ Γ`). The relations are homogeneous for (this is `klrw/gradings.py`, all scalings on):

  | generator | degree | generator | degree |
  |---|---|---|---|
  | crossing, black strands of one colour `c` | `−2q + σ_c` | dot on colour `c` | `2q + δ_c` |
  | crossing, black colours `c ∼ c'` | `q + ε_{cc'}` | `r_c` | `σ_c + δ_c` |
  | crossing of colour `k` with `W` | `q + ε_{kW}` | `t_{cc'}` | `2ε_{cc'} − δ_c` |
  | any other crossing | `0` | `u_c` | `2ε_{cW} − δ_c` |

* **(F3) Matsumoto:** reduced words of a permutation are connected by commutation and braid moves.
  **(F3′) Tits** (Björner–Brenti Thm. 3.3.1(i); used in 04): a non-reduced word can be moved to
  one containing a repeated letter `pp`.
* **(F4) Intertwiners** — 01 §D, 06 §§2–4; R01, R06; **from the relations alone, over every base
  ring.** For neighbouring black strands of one colour `c`, `φ = (x_i − x_{i+1})ψ_i − r_c`
  `= −ψ_i(x_i − x_{i+1}) + r_c`; otherwise `φ = ψ_i`. Then `φ² = r_c²`, dots follow their strands
  through `φ`, and the `φ` satisfy the braid relations **exactly** on every state with at most one
  red strand (01 Thm. D.3, 06 Lemma 2.3), so `φ_w` depends only on `w` (01 Cor. D.4); mixed
  relation `ψ_iφ_{i+1}φ_i = φ_{i+1}φ_iψ_{i+1}` (01 Prop. D.5). *Naturality* (01 Thm. D.6, 06
  Prop. 4.2): if `Φ` moves one extra strand from the far right to the far left of a block (at most
  one red strand in all), with `φ` at its same-colour crossings, then `(a ⊗ 1)Φ = Φ(1 ⊗ a)` for every
  `a` in the algebra of the block.

### 1.3 The cube

*Slots* `1, …, m`, slot `s` of colour `c(s) = i_s`. For `I ⊆ {1,…,m}`: `pos_I(s) = +s` if `s ∈ I`,
`−s` otherwise, `pos(W) = 0`; `e_I` orders the strands by position. Let `[c, c'] ∈ G` be the degree
of a crossing of black strands of colours `c, c'`, and `w_c` that of colour `c` with `W`
(`w_k = q + ε_{kW}`, else `0`). Put `d(x) = w_{c(x)} + Σ_{i<x} [c(i), c(x)]`, `D(I) = Σ_{x∈I} d(x)`.
The term at `I` is `P_I = Ae_I` shifted by `−D(I)`, in homological degree `|I|`; a component
`P_I → P_J` of a degree-preserving map is right multiplication by an element of `e_IAe_J` of degree
`D(I) − D(J)`. For a colour-preserving bijection `σ` the strand of slot `s` runs from `pos_I(s)` to
`pos_J(σ(s))`; in a reduced diagram two strands cross iff their order is reversed.

### 1.4 The tree formula, the diagram `β`, cyclic words

A *configuration* at `I` is a mover `j ∈ I` and a set `F` of disjoint *pairs* `p = (a_p < b_p)`,
`c(a_p) = c(b_p) =: c(p)`, `a_p ∉ I`, `b_p ∈ I`, `b_p ≠ j`; target `J = (I ∖ ({j} ∪ {b_p})) ∪ {a_p}`,
bijection `σ = ∏(a_p b_p)`. A pair is *linked to* / *blocked by* the mover if `a_p < j < b_p` and
`c(p) ∼ c(j)` / `c(p) = c(j)`; two pairs are *linked* / *blocked* if interlaced
(`a_p < a_q < b_p < b_q` or vice versa) with adjacent / equal colours. *Admissible:* no blocks, and
the link graph on `{mover} ∪ F` is a tree. The **tree formula** (`NOTES.md` §2; signs `formula.py`):

    d e_I = Σ_{(j,F) admissible} κ(I;j,F) (−1)^{#{p : x_p ∈ I}} ∏_{p∈F} r_{c(p)} t_{c(p),c(x_p)} · β(I;j,F),

with `x_p` the *connector* (the slot of the parent of `p`, in the tree rooted at the mover, lying in
`(a_p, b_p)`) and `κ` the Koszul sign of `NOTES.md` §2 (`κ = ⟨ξ_J, ι_jθ_Fξ_I⟩`, 06 §6.1). `F = ∅` gives
`δ₀`; `δ_n` = the terms with `n` pairs.

**The diagram.** `β(I;j,F) := ψ_{w(π)}`, the **`klrw` basis braid** of `σ` (01 Def. B.10): for the
bijection `π` of positions, `w(π) = ∏_{p=1}^{n}(p−1, p−2, …, p−ℓ_p)`, `ℓ_p = #{p' < p : π(p') > π(p)}`,
factors in the order `p = 1, …, n`. All stored data and `d² = 0` checks use it. Whether other reduced
words give the same element: Theorem 16.

**Cyclic.** A configuration is *cyclic* if it has no block, its link graph is connected, and it
has more links than pairs; a word is *cyclic* if it has one (03 §1.3). *Patterns* (03 §1.5): `w`
contains **T** if there are a colour `c`, distinct neighbours `c' ≠ c''` of `c`, slots
`x_1 < x_2 < x_3` of colour `c`, and for each `γ ∈ {c', c''}` a pair `(y_γ, z_γ)` of colour `γ` with
`x_1 < y_γ < x_2` and `x_3 < z_γ`; **B** if the same holds with `y_γ < x_1` and `x_2 < z_γ < x_3`;
**N** if there are colours `d ∼ c`, `e ∼ d` (possibly `e = c`), slots `y_1 < y_2 < j < z_2 < z_1`
(`y`'s and `z`'s of colour `d`, `j` of colour `c`) and a pair `(a, b)` of colour `e`, `j ∉ {a, b}`,
with one slot in `(y_2, z_2)`, the other outside `[y_1, z_1]`, and `j ∉ (a, b)` if `e = c`.
A *minuscule word* (*stack*) is the colour word of a chain `ω_k → μ` of weights of a minuscule
representation; its slots form an order ideal of the minuscule poset.

---

## 2. Tier 1: proved and refereed

### 2.1 Degrees and the shape of the terms (this file; reviewed in 01 §F and R01 §5)

**Lemma 1.** For `j ∈ I`, in the diagram `m_j(I) : e_I → e_{I∖j}` of the identity bijection the
strand of `j` crosses `W` and every strand of a slot `i < j` once, and nothing else crosses; its
degree is `d(j)`; its reduced word is unique (01 Lemma C.1). *Proof.* Only `j` moves (`+j → −j`);
`(j ∓ i)(−j ∓ i) < 0` iff `i < j`. Every letter of a reduced word must move `j`. ∎

**Proposition 2.** `δ₀e_I = Σ_{j∈I}(−1)^{#{i∈I : i>j}} m_j(I)` is a well-defined degree-preserving
map. *Proof.* `deg m_j(I) = d(j) = D(I) − D(I∖j)`. ∎

**Proposition 3 (degree count).** For a configuration `(I; j, F)` with target `J` and any reduced
diagram `β` of `σ`:

    D(I) − D(J) − deg β = Σ_{p∈F} [c(p),c(p)] + Σ_{p : a_p<j<b_p} 2[c(j),c(p)] + Σ_{{p,q} interlaced} 2[c(p),c(q)].

*Proof.* `deg β` is the sum of the crossing degrees of the crossing pairs, which are (01 Lemma
B.2): mover–`W`; mover–unaffected `y` iff `y < j`; mover–`L_p`, mover–`R_p` iff `b_p < j`;
`L_p`–unaffected `y ∉ I`, `R_p`–unaffected `y ∈ I`, iff `a_p < y < b_p`; `L_p`–`L_q`, `R_p`–`R_q` iff
`p, q` nested; nothing else. And `D(I) − D(J) = d(j) + Σ_p (d(b_p) − d(a_p))` with
`d(b_p) − d(a_p) = [c(p),c(p)] + Σ_{a_p<i<b_p}[c(i),c(p)]`. Unaffected slots and nested or disjoint
pairs match; the surpluses are `[c(p),c(p)]` (`L_p, R_p` do not cross), twice `[c(j),c(p)]` for
`a_p < j < b_p`, twice `[c(p),c(q)]` for interlaced pairs. ∎ (40 000 random checks, 01 §F.)

**Corollary 3.1.** With `L_{ab}` the number of links between nodes of colours `a ∼ b` and
`S_v = #{p : c(p) = v} + 2#{p of colour v blocked by the mover} + 2#{blocked pairs of colour v}`,
`μ = ∏ r_v^{n_v}t_{ab}^{m_{ab}}u_v^{l_v}` makes `μβ` of degree `D(I) − D(J)` iff `l_v = 0`, `n_v = S_v`,
`m_{ab} + m_{ba} = L_{ab}`, `Σ_{b∼v} m_{vb} = S_v`. Such `μ` is unique (the Dynkin diagram is a forest),
exists only if `#links = |F| + 2#blocks`, and is `∏_p r_{c(p)}t_{c(p),c(x_p)}` for an admissible
configuration. *Proof.* Compare coefficients in (F2); a difference of two solutions vanishes on a
forest by peeling leaves; for a tree put `m_{ab} = #{p : c(p) = a, c(x_p) = b}`. ∎ So every tree term
is homogeneous with forced monomial, and a connected unblocked cycle admits no such term.

**Proposition 4 (no `u`; no strand of colour `k` moves left to right).** If `z ∈ e_IAe_J` is
homogeneous of degree `D(I) − D(J)`, no basis element (F1) of `z` contains a `u_c`, and in none of
them does a strand of colour `k` cross `W` from left to right. *Proof.* `z` is a combination of
basis elements of its degree. The `ε_{kW}`-coefficient gives `N + 2l_k = ρ − λ` with `N = ρ + λ`
colour-`k` strands crossing `W` (right-to-left, left-to-right), so `l_k = λ = 0`; for `c ≠ k` only
`u_c` has an `ε_{cW}`-part. ∎ (Needs polynomial `u`. Several red strands: section 2½.)

### 2.2 The tree formula is a differential

**Theorem 5 (distinct colours).** If the colours are pairwise distinct, `δ₀² = 0`. *Proof.* The
component `I → I∖{i,j}` is `±(m_i(I)m_j(I∖i) − m_j(I)m_i(I∖j))`; both are reduced diagrams of one
bijection, connected by (F3) through (R1) and braid moves, none bad (a bad triple needs two black
strands of one colour). ∎

**Proposition 6 (two punctures).** If `(C_i, d_i)` are cube complexes of the two stacks of an
envelope, `d_i² = 0`, degree-preserving, each `d_i` moving only strands of its stack and its red
strand, then `d(x ⊗ y) = (−1)^{|y|}d_1x ⊗ y + x ⊗ d_2y` is a degree-preserving differential on the
cube of pairs. *Proof.* Juxtaposition is multiplicative (local relations), far-apart diagrams commute,
`D` is additive. ∎ That this is the "global numbering" formula of `NOTES.md` §2 and that envelopes
have no cross terms is Tier 2 (15 envelopes, `data2/`).

**Theorem 9 (every colour at most twice).** For any simply-laced `Γ`, any red colour, and any word
in which every colour occurs at most twice, the tree formula satisfies `d² = 0`. Two independent
proofs: 05 Theorem B (cone induction; referee R05) and 06 Theorem 6.2 with Corollary 6.3
(intertwiner cube; referee R06). Inputs: relations, (F1), (F1′), (F3). *Minuscule cases:* every
stack of `sl_n` with `ω_1, ω_2, ω_{n−2}, ω_{n−1}` (and every prefix and reordering of these words, 05
Cor. 9.2), of `so_{2n}` with `ω_1`, of the three minuscule representations of `D_4`.

**Theorem 10 (new colour; 05 Theorem A; R05).** If `c` does not occur in the word `w'`, the move `X`
of a new strand of colour `c` satisfies `ψ_{β^R}X_{s'} = X_sψ_{β^L}` for every word `β` (reduced or
not) in the crossings of `w'`. Hence if the tree formula of `w'` is a differential, so is that of `w'·c`.

**Theorem 11 (05 Theorem C; R05).** If one colour occurs three times and every other colour at most
once, the tree formula satisfies `d² = 0`.

### 2.3 General tools (arbitrary words, cyclic ones included)

**Theorem 12 (05 §§1–4, §10.2; R05).** Let `w = w'·c`, `m` the last slot, `X_s` the move of the strand
`m` from the far right to the far left of a state `s` of `w'`.
(a) *Sliding Lemma* (05 Lemma 2.2): for every word `β` from `s` to `s'`,
`ψ_{β^R}X_{s'} − X_sψ_{β^L} = Σ_{t bad} γ_tψ_{E_t}`; a letter is bad iff its left strand is black of
colour `c` and its right strand black of a colour `∼ c` (`γ_t = r_ct_{c,·}`), or `c = k` and its right
strand is `W` (`γ_t = r_ku_k`); `E_t` is explicit. (Also 05 Lemmas 1.2–1.4: straightening, bigons.)
(b) *Cone decomposition* (05 Prop. 3.3): the tree differential of `w` is `(−d' ⊗ 1, F; 1 ⊗ d')` on
`C_R` (vertices `∋ m`) and `C_L`, `F` = the move of `m` plus the trees with a mover `j < m` containing a
pair `(a, m)`; `d² = 0` iff `d'² = 0` and `F` is a chain map (with the basis braids, for every word).
(c) *Reduction Lemma* (05 Prop. 4.5; uses (F1)): if `d'² = 0` and `a` is the first occurrence of its
colour in `w'`, the chain-map equation need only be checked on components whose target does not
contain `a`. Deduction rule: 05 Prop. 4.6.
(d) *Four-term identity* (05 Prop. 10.2): if `a < j < j' < b`, `c(a) = c(b) = c`, `c(j) = e ∼ c`,
`c(j') = e' ∼ c`, `j, j', b ∈ I ∌ a`, (H1) no slot strictly between `a, b` has colour `c`, and (H2) no
slot `< j` has colour `e` and none `< j'` colour `e'`, then exactly four products of two tree terms go
from `I` to `(I ∖ {j,j',b}) ∪ {a}`, each a bigon polynomial times one diagram, and they cancel.

**Theorem 13 (06 §§4–7; R06).** For any word let `C_Φ` be the cube with
`d_Φe_I = Σ_{j∈I}(−1)^{#{i∈I:i>j}}Φ_j(I)`, `Φ_j(I)` = `m_j(I)` with `φ` at its same-colour crossings.
(a) `d_Φ² = 0` (06 Prop. 4.3); `ζ_m = ∏_{a<m, c(a)=c(m)}(x_a − x_m)` commutes with `a ⊗ 1`, `1 ⊗ a`
and multiplication by it is injective (06 Prop. 4.4; (F1′)).
(b) *Comparison* (06 Prop. 5.1): if `G : C_Φ → C` is triangular for some strict partial order on the
vertices, `G_{II} = ζ_Ie_I` with `ζ_I ≠ 0` a polynomial in the dots, and `d_ΦG = Gd` for a family `d` of
cube components, then `d² = 0`.
(c) *"(★) ⇒ chain map"* (06 Prop. 5.2): for `w = w'·c`, a complex `(C', d')` on the cube of `w'`, and
families `F, h` with `Φ = ζ_mF + h(1 ⊗ d') + (d' ⊗ 1)h` (★), `F` is a chain map, so
`(−d' ⊗ 1, F; 1 ⊗ d')` is a complex, and `(ζ_m, 1, h)` maps the cone of `Φ` to it.
(d) (06 Thm. 6.2) For multiplicities ≤ 2 the explicit `G` of 06 Def. 6.2 (all sets of exchange pairs,
a mixed bigon polynomial per linked couple; triangular for the order by the sum of the slots)
satisfies `d_ΦG = Gd_tree`; with (b) this gives Theorem 9. (e) By (c) and induction on the length,
any family of homotopies `h` satisfying (★) at every step with the tree formula for `d'` and `F`
implies Conjecture C1′; this applies to Conjecture T (section 4). (It was stated for Conjecture H,
which has since been found to be false, section 4.)

### 2.4 First order and forcedness (04; referee R04)

**Theorem 14 (every word, every red colour; no (F1) unless said).** (a) `δ₀² ≡ 0 mod (r)`.
(b) Exactly (04 Thm. B, Lemma 4.7): for `i < j` in `I`,
`(δ₀²)_{I,I∖{i,j}} = (−1)^{n_I(i)+n_I(j)} r_{c(j)}t_{c(j)c(i)} Σ_y β_{τ_y}` (`n_I(x) = #{z ∈ I : z > x}`),
summed over the slots `y < i` with `c(y) = c(j) ∼ c(i)`, `β_{τ_y}` any reduced word of the exchange
`τ_y`; all other components vanish. So `δ₀² = 0` iff there is no such `y < i < j`; otherwise
`δ₀² ∉ (r)²` and every differential `δ₀ + ε`, `ε ≡ 0 mod (r)`, has a non-zero first-order part (04
Cor. B.3; uses (F1)). (c) (04 Thm. C) `δ₀² + δ₀δ₁ + δ₁δ₀ ≡ 0 mod (r)²`: **the tree formula is a
homogeneous differential modulo `(r)²` for every word.** (d) Degree defect of an arbitrary
bijection (04 Prop. 7.1).

**Theorem 15 (forcedness; 04 §§7–8; uses (F1)).** Let `d = δ₀ + ε` be homogeneous of homological
degree −1, `d² = 0`, and (H1) `ε ≡ 0 mod (r)`. (a) (04 Thm. 8.1) The first-order part of `ε` is `δ₁`
plus a first-order cycle of `[δ₀, ·]`; for `h` a combination of homogeneous elements of homological
degree 0 and `r`-degree 1, `(1+h)d(1+h)^{−1}` is again such a differential, with first-order part
changed by `hδ₀ − δ₀h`. (b) (04 Thm. 8.4) If every colour occurs at most twice and (M₁) the
first-order part of `ε` is a combination of monotone basis elements (no strand crosses `W` from left
to right), then `ε ≡ δ₁ mod (r)²`. (c) (04 Prop. 7.4, Lemma 8.5) For multiplicities ≤ 2 the monotone
homogeneous basis elements of `r`-degree 1 are exactly the one-pair tree terms in homological degree
−1, and there are none in degree 0; for every word no non-zero `ℤ`-combination of one-pair terms is
a first-order cycle. The hypotheses are needed (Tier 2): without (M₁), `1212` red 2 (04 Ex. 8.3);
without the multiplicity bound, `12112` red 2; (H1) cannot be weakened to "`ε` vanishes at
parameters 0" (`1121` red 2).

### 2.5 The diagram of a term (01 §§B–C; referee R01)

**Theorem 16.** (a) (01 Prop. B.5) A triple of pairwise crossing strands is *bad* if its outer
strands (in source order) are black of one colour `c` and its middle strand is black of a colour
`∼ c`, or its outer strands have colour `k` and its middle strand is `W`. If no diagram of `σ` has a
bad triple, all reduced words of `σ` give the same element. (b) (01 Thm. B.6) For an admissible
configuration there is no bad triple if every colour occurs at most twice; with multiplicities ≤ 3 a
bad triple forces a cyclic configuration, so **cycle-free words with multiplicities ≤ 3 have none**;
there is none for the minuscule words of `Λ^kℂ^n`, `k ∈ {1,2,3,n−3,n−2,n−1}`, of `so_{2n}` with `ω_1`,
and of `D_4`. There `β(I;j,F)` does not depend on the reduced word. (c) In general it does: in the
cyclic word `11221121` (`A_2`, red 1) two reduced words of one tree term differ by `r_1t_{12}` times a
hand-over diagram (01 §B.7, computed). Cycle-free words with a colour four times: Conjecture C7.
(d) (01 Cor. C.3; "only if": 04 Thm. B with (F1)) `m_i(I)m_j(I∖i) = m_j(I)m_i(I∖j)` iff no slot
`x < i` has `c(x) = c(j) ∼ c(i)`.

### 2.6 Cyclic combinatorics (purely combinatorial; `Γ` any finite forest)

**Proposition 7.** Cyclicity depends only on the heap of the word, and a word with a cyclic
subword (any subsequence) is cyclic. *Proof.* Pairs, links, blocks compare only slots of equal or
adjacent colours, which are comparable in the heap and listed in heap order by every linear
extension; a configuration of a subword is one of the word, with the same links and blocks. ∎

**Proposition 8 (type A).** For `Λ^kℂ^n` a Young diagram containing `(4,4,4,3)` is cyclic (this needs
`4 ≤ k ≤ n−4`). *Proof.* Box `(r,s)` has colour `k+s−r`; boxes of equal or adjacent colour are ordered
componentwise. Mover `(3,3)`, pairs `{(1,1),(2,2)}`, `{(2,1),(4,3)}`, `{(1,2),(3,4)}`: the last two are
linked to the mover and to the first; no blocks; 4 links, 3 pairs. ∎

**Theorem 17 (pattern theorem; 03 §2; R03).** (a) (03 Prop. 2.2) If every colour occurs at most
twice, there are no blocks and every link graph is a forest. (b) (03 Thm. 2.8) `w` is cyclic ⇔ it has
a cyclic configuration with exactly three pairs (link graph a 4-cycle through the mover) ⇔ it
contains T, B or N. (c) (03 Cor. 2.10) With multiplicities ≤ 3: cyclic ⇔ T or B, and every minimal
cyclic configuration is a 4-cycle through the mover of type T or B. (d) (03 Lemma 2.3) In general the
minimal cyclic configurations are the unblocked tadpoles (a chordless cycle with a pendant path to
the mover); the mover need not lie on the cycle. Hence `find_cycle(max_pairs ≥ 3)` is exhaustive.

**Theorem 18 (type A; 03 §3; R03).** For a Young diagram `λ ⊆ k × (n−k)`, any linear extension:
(a) cyclic iff `λ ⊇ (4,4,4,3)`, i.e. iff `λ_3 ≥ 4` and `λ_4 ≥ 3`; for `e_S`, `S = {s_1 < … < s_k}`: iff
`k ≥ 4`, `s_{k−2} ≥ k+2`, `s_{k−3} ≥ k`. (b) `ω_1, ω_2, ω_3` and duals have no cyclic stack, for all `n`;
the full poset is cyclic iff `4 ≤ k ≤ n−4`. (c) If `λ ⊉ (4,4,4,3)`, every colour occurs at most three
times. (d) If `λ ⊇ (4,4,4,3)` and every diagonal has ≤ 3 boxes, the configuration of Prop. 8
(pattern T) is the unique minimal cyclic configuration.

**Theorem 19 (type D; 03 §4; R03).** (a) Vector representation: every colour at most twice; never
cyclic. (b) Half-spin, ideal `I_ℓ` of a strict partition `ℓ`: cyclic iff `ℓ_3 ≥ 3` and `ℓ_4 ≥ 1`, i.e.
iff `ℓ ⊇ (5,4,3,1)` (13 slots); this needs `n ≥ 6` (none for `D_4`, `D_5`); the threshold configuration
is of pattern T. (c) Non-cyclic half-spin stacks have multiplicities ≤ 3.

**Theorem 20 (types A, D; 03 Thm. U, Cor. 6.1; R03).** Either no stack is cyclic (`sl_n` with
`min(k, n−k) ≤ 3`; `D_n` with `ω_1`; half-spin `D_4`, `D_5`), or there is a unique minimal cyclic ideal
`I_c` and the stack of `μ` is cyclic iff `I_μ ⊇ I_c`, i.e. `μ ≤ μ_c`: `Λ^kℂ^n` (`4 ≤ k ≤ n−4`):
`I_c = (4,4,4,3)`, 15 slots, `μ_c = e_S`, `S = {1,…,k−4} ∪ {k,k+2,k+3,k+4}`; half-spin `D_n` (`n ≥ 6`):
`I_c = (5,4,3,1)`, 13 slots, `μ_c = ½(+,…,+,−,−,−,+,−,+)`. In non-cyclic minuscule stacks of types A, D
every colour occurs at most three times (so no two pairs of one colour and no `r_c²`). The weight
form was refereed relative to standard facts on minuscule posets; self-contained proof: section 2½.

**Theorem 21 (Deodhar; 03 §7; R03).** (a) Type A (03 Prop. 7.1; assumes Billey–Warrington Thm. 1,
quoted): the Grassmannian permutation of `e_S` is Deodhar ⇔ 321-hexagon-avoiding ⇔
`λ ⊉ (4,4,4,3)` ⇔ the stack is not cyclic. (b) Type D (03 Prop. 7.3; assumes Kazhdan–Lusztig
positivity and one exact Hecke computation in `D_6`, Tier 2): for half-spin `D_n`, `n ≥ 6`, every
cyclic ideal gives a non-Deodhar element. Converse: C8. Type E: the notions differ (section 3).

### 2.7 The `ω_1` I-brane of `sl_{n+1}` (02; referee R02)

**Theorem 22.** Let `E` be the complex of `GLUING.md` §2 (vertices `(k; A, C)`; internal terms and
terms (i)–(iii); coefficients products of `τ_x`; exterior-algebra signs), for the algebra with two
red strands `W_1`, `W_n` of colours 1, `n` (02 Def. 1.1), over the Laurent ring `R_L` of `R`, any
`n ≥ 1`. Only the relations are used (02 Lemma 2.6 replaces (F1) for distinct labels).
(A) `d² = 0` (02 Thm. A). Rescaling `S_k` by `f(k) = ∏_{y≤k}π_y`,
`π_y = ∏_{x=y}^{n} t_{x,x+1}∏_{x=1}^{y−1} t_{x,x−1}` (`t_{1,0} = u_1`, `t_{n,n+1} = u_n`), makes all
coefficients polynomial, with `d² = 0` over `R`; minimal for `n ≥ 2` (02 Cor. 6.5).
(B) Every term is homogeneous for the full multigrading (with `ε_{cW}` for every `c`), with explicit
vertex degrees; each coefficient is the unique Laurent monomial of its degree (02 Cor. 6.4).
(C) Between envelopes there are no homogeneous elements of the degree of a homotopy, and in the
degree of the differential only `ℤ`-multiples of the formula's terms (02 Cor. 7.2). So the gluing data
`S_k → C_{k−1}` form `ℤ·`(formula's map), `Hom` is free of rank one over `ℤ`, and `E` is the iterated
cone over the unique Ext classes, also in the polynomial model (02 Thm. 7.3); no first-order
component `S_k → S_{k−1}` is null-homotopic, by any homotopy (02 Prop. 7.4).
(D) Over `R_L`, `H_i(E) = 0` for `i ≠ 0` and `H_0(E) = L`: `R_L` at the idempotent `W_1 1 2 ⋯ n W_n`
(dots acting by 0), 0 elsewhere; simple after base change to a field with non-zero parameters
(02 Thm. 8.1).
That `E` **is** the output of `standard_ebranes` needs five declared inputs about the code (02
Status: `klrw` implements the two-red-strand presentation; `stable_envelope` for `ω_1` is the
uncorrected product of two cubes; shift and cone conventions; Ext over `ℚ` in the full multigrading);
all are confirmed by the actual gluing for `n ≤ 6` (Tier 2).

### 2.8 Homology after localisation (06 §9; referee R06)

**Theorem 23.** Let `Δ = ∏_c∏_{i<j}(x_{c,i} − x_{c,j})²` (central). Let `G` be as in Theorem 13(b) with
every `ζ_I` a product of distinct same-colour differences `±(x_a − x_b)`, e.g. the `G` of 13(d) (every
word with multiplicities ≤ 2). Then `G` becomes an isomorphism after localising at `Δ`, and
`d = G^{−1}d_ΦG` over `A[Δ^{−1}]` (06 Prop. 9.1). With `R' = R[r^{−1}, t^{−1}, u^{−1}]`:
`(H_i(C) ⊗ R')[Δ^{−1}] = 0` for `i > 0`, and `e·(H_0(C) ⊗ R')[Δ^{−1}] ≅ ⊕_t Pol'[Δ^{−1}]/(f_1(t),…,f_m(t))`,
a sum of complete intersections (06 Cor. 9.4, Prop. 9.2). Nothing is proved over `R` (C9).

---

## 2½. Proved, not yet refereed

* **07 (no referee yet).** Theorem H1a: (★) of Theorem 13(c), with `h` the formula of Conjecture H,
  holds for `w = c^{N+1}` (any `N`, type, red colour). Theorem H1: (★) holds if `c` occurs `N` times in
  `w'`, every other colour at most once in `w`, and (NN) no slot `j < m` of a colour adjacent to `c` has
  `s_2 < j < s_N` (`s_1 < ⋯ < s_N` the slots of colour `c` in `w'`). Corollary 6.1: if one colour `c`
  occurs `n` times, at `s_1 < ⋯ < s_n`, every other colour once, and no slot of a colour adjacent to `c`
  lies strictly between `s_2` and `s_{n−1}`, the tree formula satisfies `d² = 0` (reproves Theorem 11;
  new for `n ≥ 4`). Tools for every word: 07 Lemmas 2.3, 2.4, Prop. 2.6, Props. 3.1–3.2, Lemmas 4.1,
  9.1; Prop. 9.2 only assuming a diagram identity (D), verified on 8 words.
* **02 Theorem 7.3′.** With the `q`-grading alone the gluing data form `R_L·`(formula's map), no
  homotopies (over `R` in the polynomial model). Proposed and checked in R02 §3; proof written after.
* **01 Remark A.5′.** (F1), (F1′) for any number of non-crossing red strands (Def. A.1′), hence Prop. 4
  for several red strands. R01 remarked the proof goes through verbatim; the remark came after R01.
  Caveat (01): for two or more red strands nothing was checked numerically or against `klrw`, and
  whether A.1′ is the algebra wanted for two punctures must be confirmed.
* **03 Lemmas 3.1(c),(d), 4.2(c),(d)** (types A, D: stacks of `μ` = linear extensions of one ideal,
  ideals ↔ weights, weight order = reverse inclusion; after R03, along its Issue 2): the weight forms
  of Theorems 18–20 without Proctor/Stembridge. Also the addendum to 03 Prop. 3.3 (hand argument).
* **06 Lemma 5.0, Remark 5.3(i)–(iii):** a factorised `G` of one-step maps of cone form is triangular
  for the colex order, diagonal `∏_{x∈I}ζ_x` (for the sum order only if every `h_k` lowers every slot):
  the repair proposed in R06 D1; Theorem 23 for such `G` depends on it. **06 Remark 8.0(c):**
  changing `h` in (★) by `ζ_mk` changes the quotient `F` by the gauge `1 + k`.
* **05 Prop. 10.2:** the new proof of "only these products" (statement refereed; R05 has its own proof).
* **04 Theorem 9.1(e), uniqueness of `d_F`** (Tier 2): stated after R04, from R04's computations (§4.6).

---

## 3. Tier 2: finite exact computation

"klrw" = relative to the implementation; "Python" = pure combinatorics, independent of `klrw`.

| statement | cases | where |
|---|---|---|
| Definition A.1 is the algebra of `klrw` (relations on every 2-/3-strand state; basis braids = products of letters; associativity; homomorphism to an independent polynomial representation) | 4–6 strands; 40 200 braids, 8 064 relation instances | 01 §A.2, R01 |
| Tree formula, `d² = 0`, full complex (minuscule, a colour three times) | every reduced word of `A_5 ω_3` (42), `D_5 ω_5` (12); some words of `A_6 ω_3`, `D_5 ω_4`; the 13-slot `E_6` stack | klrw, `NOTES.md` §5 |
| Tree formula, `d²e_I = 0` at random vertices | `A_7 ω_3`, `A_8 ω_3`, `A_9 ω_3`; 13-slot `E_6 ω_6`; 14-slot `E_7` | klrw |
| Tree formula on random **non-minuscule** words | 200 (word, red) in `A_2`, `A_3`, `D_4`, ≤ 9 strands: the 197 non-cyclic pass, the 3 cyclic fail (e.g. `A_2`, red 2, `1221122`) | klrw, `checks/general_words.py` |
| Tree formula fails | vertices of `A_7 ω_4`, `D_6` spinor, 16-slot `E_6` (cyclic) | klrw |
| Tree formula = solver output term by term; two punctures = product of the stacks | `data/`, `data_fast/`, `data2/` (≤ 10 strands; 15 envelopes) | klrw |
| No other correction at obstructed orders (complete ansatz); no gauge of positive `r`-degree at all | the seven minuscule words of `data/` (`A_3` `2132`, `2312`; `A_4` `213243`, `234123`; `D_4` `123421`, `321423`, `421324`) | klrw; R04 G1 |
| A gauge changes the first-order part (C2 false for arbitrary words); `r`-free gauges under the weak hypothesis; monotone gauges | `1212` red 2; `1121` red 2; `12112` red 2 | klrw, 04 §8, R04 |
| `Z₁ = B₁` (first-order cycles = gauge directions), also monotone | all words of length ≤ 6 (`A_2`), ≤ 5 (`A_3`), ≤ 4 (`D_4`), all reds | klrw, 04 Comp. 8.6 |
| `1221122`, red 2: no dot-free completion keeps the tree formula's `r²`-part; the completion `d_X` keeping it (10 dotted terms, one component) is forced at its orders and is the single-cycle rule of `NOTES.md` §6; a dot-free `d_F` (8 hand-over terms at `r²`, 4 at `r⁴`) exists, unique of the form `δ₀ + δ₁ +` dot-free `(r)²`; `d_F = (1+h)d_X(1−h)`, `h` dot-free, monotone; the same `h` removes the dots for red 1 | klrw basis braids | 04 Thm. 9.1, R04 G0, 06 Rem. 8.0(d) |
| Conjecture H: one-step maps are exact chain maps | 168 cycle-free words ≤ 10 strands, incl. `A_5 ω_3`, `D_5 ω_5`; fails at the cyclic step of 3 cyclic words. **But false in general**: fails for the cycle-free word `122122` (11 §2) | klrw, 06 §7.2; 07 §8; 11 |
| Conjecture T (transport formula): division is exact and gives the tree formula / `N_T` | 491 cycle-free classes ≤ 6 strands, `A_5 ω_3`, `D_5 ω_5`; first cyclic step of 8 + 44 + 16 cyclic words and of pieces at all minuscule thresholds | klrw, 11 §4 |
| `G` exists and is unique (complete ansatz) | 17 non-degenerate words with a colour three times | klrw, 06 §7.1 |
| Division with `H⁺` at the first cyclic step is exact | 5 cyclic 7-strand cases; not one step later (`12211221`) | klrw, 06 §8 |
| Bad triples in cycle-free words need a colour four times, are shielded, and the element is word-independent | cycle-free words of length ≤ 9 (`A_3`), ≤ 8 (`D_4`): 552 terms; none in any cycle-free minuscule ideal of `A_7…A_9 ω_4`, `A_10 ω_3`, `D_5…D_8` spinors, `E_6 ω_1`, `E_7 ω_7` | klrw/Python, 01 §B.5–6 |
| `E_6`, `E_7` (Theorem E): 3 of 27, resp. 22 of 56 ideals cyclic; unique minimal cyclic ideal of 14, resp. 15 slots; `μ_c = −ω_4 + ω_5` (`E_6 ω_1`), `ω_3 − ω_4` (`E_6 ω_6`), `ω_3 − ω_4 + ω_7` (`E_7`); non-cyclic ⇒ multiplicities ≤ 3; at `I_c` one minimal configuration of pattern B, one of N, none of T; the 13-slot `E_6` ideal is not cyclic | all ideals, no bound on pairs, three methods + referee | Python, 03 §5, R03 |
| Deodhar ⇔ non-cyclic; type E mismatch | half-spin `D_6…D_9`; `E_6`: 4 non-Deodhar vs 3 cyclic, `E_7`: 25 vs 22 | Python, 03 §7, R03 |
| `ω_1` I-brane = actual gluing (terms, signs up to gauge, coefficients; Ext one-dimensional per step) | `sl_2 … sl_7`; `sl_7` (`glue/data/A6_w1.json`: 448 projectives, 2688 terms) computed for R02 | klrw, 02 §11, R02 G1 |
| Gluing `ω_2`, `D_4`: Ext one-dimensional per step, integral, polynomial after rescaling; chain-map and homotopy dimensions | `sl_4 ω_2`, `sl_5 ω_2`, `D_4 ω_1` | klrw, `GLUING.md` §1, §3 |
| Cyclic local pieces: all tree terms present (solver's normal form); single-cycle rule fits 95 of 101 components | 32 pieces of `D_6`, `E_6`, `A_7 ω_4` | klrw, `NOTES.md` §6 |
| Identity N (07 §5.5) | 7 words in `A_2`, `A_3`, `D_4` | own engine, 07 |

The solver rows are weaker than they sound: it looks for corrections only where `d²` fails.

---

## 4. Tier 3: conjectures

**C1′ (tree formula; replaces C1).** For every word (any simply-laced `Γ`, any red colour) without
cyclic configuration — equivalently (Theorem 17) avoiding T, B, N — the tree formula satisfies
`d² = 0`. *Proved:* Theorems 9, 10, 11, 14(c); 07 Cor. 6.1 (not refereed). *Open minuscule cases:*
the non-cyclic minuscule stacks with a colour occurring three times (none occurs more often:
Theorems 18–20, Theorem E; none is covered by Theorem 11 or 07, because a minuscule word has two
neighbour letters between consecutive equal letters, 03 Lemma 2.12): `Λ³ℂ^n`, `Λ^{n−3}ℂ^n` (`n ≥ 6`);
`Λ^kℂ^n`, `4 ≤ k ≤ n−4`, with `λ ⊉ (4,4,4,3)` and a diagonal of three boxes; such half-spin stacks
of `D_n`, `n ≥ 5`; such stacks of `E_6`, `E_7`. Verified only by computation (section 3):
`A_5…A_9 ω_3`, `D_5` spinors, 13-slot `E_6`, 14-slot `E_7`. *Routes:* 05 §10.5, or Conjecture T.

**Conjecture T (transport formula; 11 §4.5; computed, not proved, not refereed).** Let `w = w'·c`
with last slot `m`, `Same` the earlier slots of colour `c`, `I ∋ m`. Put

    h(I) = Σ_{j ∈ Same∖I} Σ_F  ε(I;j,F) (−r_c) κ_F · Z_j · LS_j · W_j · β_F,

where `F` runs over the forests hanging from the single arc `(j, m)` — these are exactly the tree
terms of the prefix `w'` with mover `j` (11 Lemma 4.5) — `LS_j` is the slide of strand `j` to the far
left, `W_j = ∏ (x_y − x_m)` over the left slots `y` of colour `c` in `(j, m)` read *after* the slide,
`Z_j` the remaining factors of `ζ_m` read at the source, `β_F` a reduced word of the remaining
permutation (precise definitions: 11 §4). No chains and no exclusions enter the definition. *Claim:*
`Φ_m − (d' ⊗ 1)h − h(1 ⊗ d')` is divisible by `ζ_m`, with `d'` the tree formula of `w'`; the quotient
is the tree formula of `w` if `w` is cycle-free, and the normal form `N_T` of 08 if `w` is cyclic and
`w'` is not. By Theorem 13(c),(e) the first half implies C1′. *Evidence (exact):* all 491 classes of
cycle-free words of length ≤ 6 in `A_2`, `A_3`, `D_4`; `A_5 ω_3`, `D_5 ω_5`; first cyclic step: all 8
cyclic classes of length 7, 44 words of length 8, 16 further random cyclic words, and local pieces at
every minuscule threshold (`sl_8 ω_4` 15 slots, `D_6` 13, `E_6 ω_1`, `E_6 ω_6` 14, `E_7` 15).
*Open:* a proof; the rule after a cyclic step (for `12211221` a correction exists, no rule).

**Conjecture H (06 §7.2) — FALSE** (11 §2): smallest counterexample the cycle-free word `122122`
(`A_2`, red 1), 5 failing components at the last step; it fails on 8 of the 91 cycle-free `A_2`
classes of length ≤ 7 with a colour at least four times. It agrees with Conjecture T whenever no
forest exists, so the theorems of 07 (one colour; one colour repeated, others once, under (NN)) are
unaffected. Conjecture H⁺ (06 §8.5) is false as well (`1221222`, `1222122`; three `E`-type threshold
pieces). The statement is kept for reference: Let `w = w'·c` be without cyclic configuration, `Same = {a < m : c(a) = c}`.
For `I ∋ m`,

    h e_I = Σ_{𝔠,F} ε(I;𝔠,F) (−r_c)^s ∏_{a∈Same∖𝔠}(x_a − x_m) ∏_{p∈F} r_p t_{c_p,c(x_p)} ε_p · β(I; σ_{𝔠,F}),

over the chains `𝔠 = (a_1 < ⋯ < a_s) ⊆ Same ∖ I`, `s ≥ 1`, and the hanging forests `F` of 06 §7.2
(connectors `x_p`, signs `ε_p`, `ε(I;𝔠,F)`; `σ_{𝔠,F}`: `m ↦ a_1`, `a_i ↦ a_{i+1}`, `a_s ↦ m`, pairs
exchanged). Then (★) of Theorem 13(c) holds with `d'` the tree formula of `w'` and `F` the components
`C_R → C_L` of the tree formula of `w`. *Status:* implies C1′ (Theorem 13(e)); proved for one colour
and for one colour repeated with the others once under (NN) (07, not refereed); without (NN) it
reduces to Identity N (computed); hanging forests (stages H2–H4) open; 168 words (section 3).

**C2 (uniqueness; corrected).** *Original:* for cycle-free words the tree formula is the only
degree-preserving differential `δ₀ + (terms divisible by a parameter)`. **False for arbitrary
cycle-free words** (`1212` red 2, Tier 2). *Corrected:* (a) for every cycle-free word every
degree-preserving differential `δ₀ + ε`, `ε ≡ 0 mod (r)`, is conjugate to the tree formula by a gauge
`1 + h`, `h` homogeneous of homological degree 0, `h ≡ 0 mod (r)`. First order: `Z₁ = B₁` computed on
short words; exact forcedness under (M₁) for multiplicities ≤ 2 is Theorem 15(b). (b) For minuscule
words uniqueness may hold outright: computed for the seven words of `data/`; open in general.

**C3 (threshold) — resolved:** Theorems 18–20 (types A, D); exhaustive computation (`E`). A case-free
proof of the uniqueness of the minimal cyclic ideal is not known.

**C4′ (cyclic words; replaces C4).** In `1221122` (red 1 and 2) the dotted cyclic terms of
`NOTES.md` §6 are an artefact of the normal form: a dot-free gauge-equivalent completion exists.
**This is not general** (08, computed): a dot-free completion of `δ₀ + δ₁` exists for only 3 of the 8
cyclic classes of length 7, and for none of the local pieces at the minuscule thresholds
(`sl_8 ω_4`, `D_6`, `E_6`, `E_7`). The normal form `N_T` (all tree terms kept, dotted terms allowed
from order `r³`) exists and is unique in all 28 cases of length 7 (08). At the first cyclic step it is
produced by the division of Conjecture T. *Open:* a term-by-term rule for `N_T`; the differential
after a cyclic step. In progress: `proofs/08_cyclic_normal_form.md`, `proofs/11_comparison_map.md`.

**C5 (`ω_1` I-brane) — proved:** Theorem 22.

**C6 (cyclic ⇒ failure).** For every cyclic word the tree formula fails `d² = 0`. Observed in every
cyclic case computed; no proof.

**C7 (01 Conjecture B.9).** In a cycle-free word every bad triple of every tree term is shielded,
and shielded bad triples do not change the element; so `β` is word-independent for all cycle-free
words. Verified (section 3); the local identity 01 Lemma B.8 is proved, the global argument missing.

**C8 (Deodhar, type D converse).** Non-cyclic half-spin ideals give Deodhar elements. Computed for
`D_6…D_9`; would follow from Billey–Jones's type-D list (not checked).

**C9 (exactness over the base ring).** The tree complex is a resolution over `R`: no `Δ`-torsion in
higher homology (06 §9). Likewise the homology of the I-brane over `R` (02). Open.

**C10 (gluing beyond `ω_1`).** A closed formula for the gluing maps for `ω_2`, `D_4`. Open; the chain
maps are far from unique even over the polynomial algebra (`GLUING.md` §3). In progress: 09, 10.

---

## 5. Remarks towards a formalisation

* **Purely combinatorial** (finite sets, graphs, a free abelian group): Props. 7, 8, the linear
  algebra of Cor. 3.1, 03 except Theorem E (a finite enumeration) and §7 (Hecke algebras,
  literature), 01 Lemmas B.2–B.4 and the combinatorial part of Theorem 16(b).
* **Degrees only** (crossing sets of reduced diagrams, the group `G`): Lemma 1, Props. 2, 3, 04 Prop. 7.1.
* **Only the presentation** (relations, (F3), (F3′)): Theorems 5, 10, Prop. 6, Theorem 12(a),(b)
  (injectivity in 05 Lemma 3.1 aside), Theorem 14 except Cor. B.3, Theorem 16(a), (F4) and 06 §3,
  Theorem 13(a) except injectivity, Theorem 22 entirely.
* **Need (F1)/(F1′):** Prop. 4; Theorem 12(c) and so 05's proofs of Theorems 9, 11; Theorem 13(b)–(d)
  and so 06's proof of Theorem 9; Theorems 15, 23; 07. (F1) itself: polynomial representation and
  Artin's lemma (01). Other external inputs: Billey–Warrington, Kazhdan–Lusztig positivity (Thm. 21).
* **Tier 2** would have to be redone by verified code; every `klrw`-based row rests on the unproved
  identification of Definition A.1 with `klrw`.
* **Fixed definitions:** §1.1 with its signs; `β` = 01 Def. B.10 (other reduced words only where
  Theorem 16 allows); `κ` in the exterior-algebra form of 06 §6.1.
