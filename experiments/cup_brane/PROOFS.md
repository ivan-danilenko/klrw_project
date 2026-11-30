# What is proved, what is computed, what is conjectured

Master list of results of the cup-brane project, updated 2026-11-27 from the write-ups
`proofs/01`–`07` ("01" = `proofs/01_foundations.md`, …) and the referee reports `proofs/R01`–`R06`,
and on 2026-11-29 from the write-ups `proofs/08`–`13` (their proved statements are in section 2½, their
computations in section 3, their conjectures in section 4). Of these, the proved statements of 09, 10, 12
were refereed in `proofs/R09_12_referee.md`, those of 08 and 11 in `proofs/R08_11_referee.md`, and all five
were repaired (2026-11-29); 13 is not refereed. Also on 2026-11-29: the write-ups `proofs/14` (gluing by division)
and `proofs/15` (gluing data beyond 12's rule), refereed together in `proofs/R14_15_referee.md` and repaired
(proved statements in section 2½, computations in section 3, conjectures and refutations in section 4, under C10).
Also on 2026-11-29: `proofs/16` (the one-stack ingredients of a gluing map), refereed in `proofs/R16_referee.md` and
repaired, and `proofs/18` (the adjacent gluing maps when every colour occurs at most twice in each stack), refereed
in `proofs/R18_referee.md` (no fatal error) and revised after it, and `proofs/19` ((Div\*) in the family F1, and with it the
gluing maps of the steps in classes A/B/C). 19 and the parts of 18 written after R18 were refereed in `proofs/R19_referee.md`
(no fatal and no repairable error; 8 cosmetic points, applied). The statements of 14, 18, 19 that the gluing theorem 19.3 rests
on are entered in **Tier 1, section 2.9**; the rest of 14–19 stays in section 2½. Fronts `proofs/17` (two or more twins, or no
free linker; done, not refereed) and `proofs/20` (a module-level description of the cup brane; refereed in `proofs/R20_referee.md`:
no fatal error, four repairable and eight cosmetic points, all repaired; revised) are entered in sections 2½, 3 and 4 (C10);
`proofs/21` (a direct Koszul-type resolution; six rounds done, rounds 1 and 2 refereed in `proofs/R21_referee.md`,
`proofs/R21b_referee.md` and repaired, rounds 4-6 under referee: over `ℚ` the minimal model is linear, hence the Koszul complex
of the simple module, in the four computed cases with every colour at most twice in a stack; modulo a prime, with certified
coverage of all summand types, every type sits at a single offset for the cups of `D_5 ω_1` and `sl_6 ω_2` and for the two
smallest stacks with a colour three times; undecided at the cyclic threshold), `proofs/22` (a pipeline producing a verified
resolution from the module maps: whole branes up to `sl_6 ω_2` and `D_5 ω_1`; step 0 of `sl_6 ω_3` and of `D_5 ω_5` verified;
the whole `sl_6 ω_3` brane, the first with a colour three times in a stack, is built and verified; referee pass in progress) and `proofs/23` (a conjectural
geometric model for the terms of the minimal resolution: components of a Gelfand-Tsetlin zero fibre in `T*(G/P_ω)`,
hyperbolic stalks of their intersection cohomology sheaves; refereed twice, `proofs/R23_referee.md`, `proofs/R23b_referee.md`,
no fatal error; nothing proved beyond `ω_1`), `proofs/24` (what the literature gives: positivity of the basic algebra and Koszulity of
the cyclotomic quotients are theorems of Webster; refereed) and `proofs/25` (**self-duality of the cup, `RHom_A(L, A) ≅ D(L)[−2N]`
up to a grading shift, and hence: the minimal resolution of the cup has length `2N` and is linear at every type, for every
minuscule pair of a simply-laced Lie algebra in characteristic 0, the threshold cases included** — a theorem modulo the cited
literature; refereed in `proofs/R25_referee.md`, no mathematical error found, repairs of citations in progress) are not entered;
their state is in `proofs/STATUS.md`.

* **Tier 1 — proved and refereed inside the project.** A complete written proof exists (here or
  in the write-up named) and has passed one independent referee pass by a separate agent inside
  this project (the report named), with the repairs listed there applied. Nobody outside the
  project has checked any of it.
* **Proved, not yet refereed** (section 2½): a written proof that no referee has read. (Since 2026-11-29
  section 2½ also keeps the statements of 09, 10, 12, refereed in R09_12, and of 08, 11, refereed in R08_11, and the
  refereed statements of 14, 16, 18 that are not entered in section 2.9, and those of 20, refereed in R20; their entries say
  which passed that pass and which proofs were written or rewritten after it.)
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
*Added 2026-11-29 (08–13).* Proved (section 2½): a cyclic configuration has no dot-free term of its own
shape (08; passed one referee pass, R08_11); for multiplicities ≤ 3 the transport formula of Conjecture T is
the formula of Conjecture H, modulo 07's diagram identity (D) (11 Cor. 5.5; post-referee); the monomial part of the gluing coefficient rule (09 Prop. 2.2); an explicit
gluing component, with closed signs, at the adjacent steps where the moving colour occurs once and both
blocks are multiplicity-free (12 Thm. 2.3 = 09 Cor. 11.2) — these two passed one referee pass (R09_12), the
gaps it found in 09 Prop. 2.2 closed after it (post-referee); 09 Thm. 7.1(b),(d) had a sign error (corrected,
post-referee). Computed only: the normal form `N_T^mon` of cyclic
words (08); Conjecture T, the transport formula that replaces the refuted Conjecture H (11); the
recursion after a cyclic step as a formula, which fails for three configuration types (13); a
generator for the adjacent gluing maps and the normal form N (09, 10, 12).
*Added 2026-11-29 (14, 15; refereed in R14_15, repaired).*
* *Proved (section 2½):*
  * an adjacent gluing component in square form is assembled from an X-datum and a Y-datum, i.e. one one-stack
    problem per side (14 Prop. 1.1; the Koszul reformulation corrected post-referee);
  * an exact rightward division gives an anti-chain edge (14 Prop. 3.1).
* *Computed:*
  * the rightward edges by explicit division for one twin with a free linker (68 of 70 stack words);
  * a closed formula for 12's normalisations (110 of 114 steps);
  * the normal form N at first order at 109 components;
  * a rule for its corrections (Rule A, 15).
* *Refuted, in a stated scope:*
  * the existence of N (10 Conjecture 9.1) at `D_5 ω_5` step 0;
  * uniqueness and existence of N for higher components (`sl_5 ω_2`, `sl_6 ω_2`);
  * root support of the higher components in N at order 2 (`sl_5 ω_2`, `sl_6 ω_2`).
*Added 2026-11-29 (16, refereed in R16 and repaired; 18, refereed in R18 and revised; 19 and 18's post-R18 parts, refereed in
R19; 17 not refereed; 20 refereed in R20 and revised).*
* *Proved:*
  * (16, refereed) the splitting of a one-stack homotopy into a division part and a dot lemma; the recursion of the dot lemma
    through slots without twin; the identity behind the 2-cell at a twin slot;
  * (18, refereed in R18) when every colour occurs at most twice in each stack: the rightward edge is an exact division for
    every one-twin stack word with a free linker (a free linker always exists there); the assembly of a gluing map from any
    one-stack homotopies, with `G(∅ → ∅) ≠ 0`; the recursion of 16 through a twin slot, given (★) and one local statement
    ((Div\*) at that slot); (★) in F1;
  * (18, written after R18, refereed in R19) (★) for every (M2) one-twin word, hence 06's Conjecture H for multiplicity ≤ 2; the
    dot lemma for prefixes with one twin pair when the top slot has no twin, without (Div\*) (class C);
  * (19, refereed in R19) (Div\*) in the family F1 (one twin pair in all): 16's Rule D and Rule X are correct there; hence the
    gluing map of 18 is anti-chain with `G(∅ → ∅) ≠ 0` at every step whose two stack words are in the classes A/B/C (e.g. 6 of 6,
    10 of 12, 12 of 20, 12 of 30 steps of `sl_4…sl_7 ω_2`) — these and the statements of 14, 18 they rest on are **Tier 1**
    (section 2.9), over the polynomial ring, in Prop. 6's sign convention, with non-triviality proved only as `G(∅→∅) ≠ 0`;
  * (17, not refereed) for two or more twins the consecutive arc never has a free linker (17 Lemma 1.1).
* *Computed:* explicit one-stack homotopies (16's Rule D and its σ-mirror Rule X′) on 25 + 13 + 46 one-twin words; the whole
  gluing component built without solver at 64 adjacent steps of six cases. (17) For two or more twins or no free linker: no edge
  with bare coefficient 1, the admissible normalisations a monomial ideal (Conjecture N; 90 of 90 minuscule-type words), edges by
  local lifting for any multiplicity, a closed Rule E for `N ≤ 2` (90 + 28 words). (20, refereed in R20) With invertible
  parameters the envelopes are resolutions of standard-type modules: completely for 3 of the 5 branes, sampled for one, not
  computed for one. The module complex is a BGG-type resolution of a module `L` that is simple over a field and free of rank
  one per state over the Laurent ring (`sl_4 ω_2`, `D_4 ω_1`, `sl_5 ω_2`). `Hom` has rank ≤ 1, and the brane is unique up to gauge within the twisted
  complexes indexed by the order ideals (5 branes). The brane is rebuilt from its module maps by a per-vertex lift over the
  Laurent ring, and directly over `ℚ[r,t,u]` with 12's normalisation (5 branes, no argument for the descent). Over the
  polynomial ring the envelopes and the `sl_4 ω_2` brane have torsion homology.
* *Open:* **(Div\*)** at twin slots whose prefix contains a twin pair (computed with 16's Rule D and Rule X′ in every case tried,
  section 3; not proved); proofs for two or more twins and no free linker (17: Conjecture N, Rule E); non-triviality of the class
  of `G` (the `H_0` span); (H-mod) over the Laurent ring for multiplicity ≤ 2 (20 Conjecture 7.2, restated after R20; the
  general minuscule case is only an expectation, 20 Expectation 7.3) and the descent to `ℚ[r,t,u]`.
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

### 2.9 Adjacent gluing maps when every colour occurs at most twice (14, 18, 19; referees R14_15, R18, R19)

*Entered 2026-11-29.* Each statement below passed one referee pass by a separate agent inside the project, in the form
given here, with the repairs listed in that report applied: R14_15 for 14, R18 and/or R19 for 18 (R19 refereed 18's additions
written after R18), R19 for 19. The report is named per item. Nobody outside the project has checked any of it. The parts of
14, 18, 19 written after their referee pass and not re-checked stay in section 2½ (listed there), as do the refereed statements
of 08–16 (convention of section 2½).

*Notation* (14, 16, 18): one stack word `w = w'·m`, red colour `k`, `C_L` (`m ∉ I`), `C_R` (`m ∈ I`), `d_L = 1⊗d'`,
`d_R = −d'⊗1`, `F : C_R → C_L` (Theorem 12(b)), `Ψ` the rightward natural move, `ζ = x_a − x_m`, `ζ' = −ζ` for one twin `a`,
`P = ∏_{y≠m}q_{my}`, `Q = ⌊P/ζζ'⌋_{x_m}`, `e` its `x_m`-coefficient, `c_0 = Q − e·x_m`; **(M2)** = every colour at most twice in
the word; a **linker** of `(a, m)` is a slot `a < z < m` with `c(z) ∼ c(m)`, **free** if `c(z) ≠ k` and no slot `y < z`, `y ≠ a`, has
colour equal or adjacent to `c(z)`; the **pairing identity** at `j` is `δ_{c(j),k} + A_j − 2N_j = 1` (`A_j`, `N_j` = slots `< j` of
adjacent, resp. equal colour), true at every slot of every stack word of a minuscule poset (09 Prop. 2.2; checked for every word
used below). (★) is `Φ = ζF + hd_L − d_Rh` (Theorem 13(c)).

*Ring.* Everything is over the polynomial parameter ring (`r, t, u` not inverted; section 1.1). Identities are proved in a
central localisation into which `A` injects and then hold in `A`: `A[ζ^{−2}]` for 19 Theorem 19.1 (19 Lemma 2.2), `A[Δ^{−1}]` of
06 §9 for 18 Lemma 4.2 and Theorem 4.4. The dot-lemma coefficients `γ_j` lie in `ℚ(r,t,u)` and are made polynomial by a monomial
`μ`. Nothing here uses the Laurent ring or the module-level picture of 20.

**Theorem 24 (edges; 18 Lemma 2.1, Theorem 2.8 with Lemmas 2.2–2.6; R18: correct as written — one sentence of the proof of
Lemma 2.6 corrected as R18 C5 prescribes).** Let `w = w'·m` satisfy (M2). If `m` has no twin, `R := Ψ` is an anti-chain map
`C_L → C_R`. If `m` has one twin `a` and `z` is any free linker, then with 14's `k = −r_cκ_z`,
`κ_z(I) = (−1)^{#{i∈I:i>z}}[(a m)]_{I→I∪{z,m}}` (`z ∉ I`), `Ψ − d_Lk + kd_R ∈ ζ'·Hom(C_L, C_R)` (componentwise, dots at the source),
the quotient `R` is an anti-chain map, and `(1⊗G')R = R_Φ(G'⊗1)`. No pairing identity is needed. If the pairing identity holds at
`a`, `m` and the linkers, `(a, m)` has exactly two linkers and at least one is free; so this applies to every one-twin (M2) stack
word of a minuscule poset (R18 checked the existence of a free linker on 978 stack words of 31 cases and 1398 brute-force words; the
edge on 12 further words, incl. linked prefix pairs and three linkers; previously computed only, 14 §3.3, 68 of 70).

**Theorem 25 ((★) and Conjecture H for multiplicity ≤ 2; 18 Prop. 3.0, Cor. 3.0′; R19: correct).** *(Status: (a) is R18's
argument (R18 R1), written out after R18; (b), (c) and the corollary were written after R18; all were re-derived by hand in R19,
(b) also computed by the referee on 8 new (M2) words; R19 C8 applied.)* Let `w = w'·m` satisfy (M2), `m` with one twin `a`; `G`,
`G'` = 06 Def. 6.2 for `w`, `w'`.
(a) If `w'` is multiplicity-free, `G = [[ζ, −r_cÊ],[0, 1]]`, `Ê(I) = ε_a(I∖m)[(a m)]_{I→(I∖m)∪a}` (`a ∉ I`, else `0`), and (★) holds
    with `h = −r_cÊ`.
(b) In general `G = diag(G'⊗1, 1⊗G')·Γ_H`, `Γ_H = [[ζ, h_H],[0, 1]]`, `h_H` the one-step map of 06 Conjecture H (a sum over the
    hanging trees on the arc `(a, m)`), and (★) holds with `h = h_H`.
(c) `h_H` has **exchange shape (E)**: every term is a polynomial times a bracket that exchanges the strands of `a` and `m`, permutes
    the strands of each other colour among themselves, and has no crossing of two strands of one colour; `h_H = −r_cÊ` if `w'` is
    multiplicity-free.
**Corollary 25.1 (18 Cor. 3.0′; R19: correct).** 06 Conjecture H holds for every word in which every colour occurs at most twice
(any simply-laced type, any red colour): at every slot the one-step map of 06 §7.2 satisfies (★), and the product of the one-step
maps is 06 Def. 6.2. (Conjecture H is false in general, section 4; every known counterexample has a colour at least four times.)

**Theorem 26 (one null-homotopy per twin slot; the dot lemma through a twin slot).** Let `u = u'·n` satisfy (M2), `n` with one
twin `a` and a free linker, `R` the edge of Theorem 24, `h` satisfying (★) and (E) (e.g. `h_H`, Theorem 25), `Γ = [[ζ, h],[0,1]]`,
`δf := ζ^{−1}(f − f^τ)` (`τ`: `x_a ↔ x_n`).
(a) (18 Lemma 4.2, Prop. 3.6(a); R18 with (E) added (R2) and `Q + (δQ)·h` in place of `Q + e·h` (R3); the revised forms and part (c)
    of Lemma 4.2: R19.) For `f` a polynomial in `x_a, x_n` and symmetric functions of the dots of the other colours,
    `Γ^{−1}fΓ = f + δf·h`; so **`Q̃ := Q + (δQ)·h`** is a polynomial chain endomorphism of `C(u)`. Under the pairing identity at `n`,
    `δQ = e` and `Q̃ = Q + e·h`; without it `Q + e·h` need not be a chain map (`21342`, `D_4` red 2; computed).
(b) (18 Prop. 3.6(b), Prop. 4.3; R18, revised forms R19.) `𝔨 = [[H^X, c],[R, H^Y]]` satisfies `[D, 𝔨] = Q̃` iff (Div)_Y
    `RF + [d_L, H^Y] = Q` on `C_L`, (Div)_X `FR + [d_R, H^X] = Q` on `C_R`, and `FH^Y + H^XF + d_Rc + cd_L = (δQ)·h`. This is **(Div\*)**.
(c) (18 Prop. 4.1; R18.) If a word `u'` has no repeated colour and satisfies the pairing identity at every slot, every linear form
    `f` in its dots is `Σ_jγ_jP_j` uniquely (`γ_j ∈ ℚ(r,t,u)`), and `K = Σ_jμγ_jY_j` (Koszul homotopies) satisfies `[d', K] = μf` for
    every monomial `μ` making all `μγ_j` polynomial.
(d) (18 Thm. 4.4; R18, statement revised for R3 and C3, re-checked in R19.) Let `f` be as in (a) and symmetric in `x_a, x_n`, `γ_n`
    a scalar with `g := f − γ_nQ_n` free of `x_n`, `[d', K_g] = g` on `C(u')`, `A = 1⊗K_g`, `B = K_g⊗1`. If (i) some `𝔨_n` has
    `[D, 𝔨_n] = Q̃` and (ii) `ω := hA + Bh` is divisible by `ζ`, then `K_f := γ_n𝔨_n + [[−B, −ζ^{−1}ω],[0, A]]` satisfies
    `[D, K_f] = f`; it is polynomial when `𝔨_n`, `K_g` and `γ_n` are (R18 reimplemented the recursion from the statement: exact on 7
    words, one with `ω ≠ 0`; it is what 16's computations compute). (18 Prop. 4.5; R18 — one sentence of the proof corrected after
    R18 as C6 prescribes, the corrected sentence not re-read by a referee:) (ii) holds with `ω = 0` when `u'` is multiplicity-free,
    `h = −r_cÊ` and `K_g` is a Koszul sum with scalar coefficients.
(e) (18 Cor. 4.6; R18 — the (★)-argument R18 found missing (R1) inserted after R18; it is (a) of Theorem 25.) If `w'` satisfies (M2)
    and the pairing identity and has at most one twin pair `(y, b)`, the dot lemma `[d', K] = μc_0` holds on `C(w')` (least `μ`)
    provided (i) of (d) holds at `b` for the word `w_{≤b}`. (18 Cor. 4.6′; written after R18, R19: correct.) If `w = w'·p` satisfies
    the pairing identity at every slot, `p` has no twin and `w'` has exactly one twin pair `(y, b)` and is otherwise
    multiplicity-free (**class C**), then `γ_b = 0` and `K = Σ_{j≠b}μγ_jY_j` on the tree cube of `w'` satisfies `[d', K] = μc_0`:
    no hypothesis (i), no (Div\*).

**Theorem 27 (assembly; 14 Prop. 1.1, main statement, R14_15, hypotheses made explicit after it; in the form of 18 Prop. 5.2,
Prop. 6.1, Thm. 18.2(a)–(c), R18 — re-derived and composed directly at 6 steps by R18; X-side sign of 18.2(c) corrected, C2).**
Let `S_{J'} → S_J` (`J' = J ⊔ {p}`) be an adjacent step of a cup brane with tree-formula envelopes in the sign convention of
Prop. 6, **`p` outermost in the left stack `J·p` and in the right stack `K'·p`** (12's default chains). Let `(R^X, H^X)` be an
X-datum of `J·p` (`R^X` anti-chain, `F^XR^X + [d_R, H^X] = αx_p` on `C_R`) and `(R^Y, H^Y)` a Y-datum of `K'·p`
(`R^YF^Y + [d_L, H^Y] = βx_p` on `C_L`), `α, β ≠ 0` monomials up to sign, `g = gcd(α, β)`, `λ = β/g`, `μ = −α/g`. Then
`G = λG_AB + μG_BC + G_BB` with `G_AB = (−1)^{|U_Y|}(R^X⊗1)ι`, `G_BC = ι(1⊗R^Y)`, `G_BB = λ(−1)^{|U_Y|}(H^X⊗1)ι + μι(1⊗H^Y)`,
`ι = (−1)^{|U∩J|}`, is an anti-chain map `S_{J'} → S_J` without `A → C` part. If `R^X` is `ν_X` times an edge of Theorem 24,
`G(∅ → ∅) = ±λ·R^X(∅ → {p})⊗1 ≠ 0` (the bare move of `p`, coefficient `ν_X`, plus at most terms of the bijection `(a p)`). If `p` has no
twin in a stack word whose prefix is multiplicity-free, the datum of that side is `(νΨ, −1⊗K)` (Y side) resp. `(νΨ, K⊗1)` (X side),
`K` of Theorem 26(c) for `c_0`.

**Theorem 28 ((Div\*) in F1, and the gluing maps of classes A, B, C; 19 Theorems 19.1–19.3; R19: correct).** *Family F1*: the
colour `c` of the last slot `n` of `u = u'·n` occurs exactly twice, at `a < n`, every other colour once. **(H)**: (i) exactly two
linkers `z < z'` in `(a, n)`; (ii) the inner linker `z` is free; (iii) exactly one strand `ℓ₀` among the slots `< a` and `W` has
`q_{aℓ₀} ≠ 1`. (H) follows from the pairing identity at `a`, `n` and the linkers (19 Lemma 1.1), so it holds for every F1 stack word
of a minuscule poset. *(R19 refereed the version of (H) in which (ii) also required `z'` free; it found that this clause is never
used and proposed dropping it (C1, S3), and found Theorem 19.1 exact on four words violating it — for `42312`, where only the outer
linker is free, only with the roles `z > z'`, which the written proof does not cover; computed only.)*
(a) (19 Thm. 19.1.) For every F1 word satisfying (H): the edge of Theorem 24 is `R = R^ψ + R₁`, `R^ψ` the bare move,
    `R₁(I) = −r_cλσ_{az}[x]_{I→I−a+z+n}` for `a ∈ I ∌ z` (`λ` the leading coefficient of the bigon of `a`), `0` otherwise; and with
    `H^Y` = 16's Rule D (four terms D1–D4, no completion terms in F1) and `H^X` = 16's Rule X (X1–X4), (Div)_Y, (Div)_X and
    `FH^Y + H^XF = e·h` (`h = −r_cÊ`) hold, i.e. `𝔨 = [[H^X, 0],[R, H^Y]]` satisfies `[D, 𝔨] = Q + e·h` (with `c = 0`).
(b) (19 Thm. 19.2.) If moreover the pairing identity holds at every slot of `u'`, then `(μR, μH^Y − 1⊗K)` is a Y-datum and
    `(μR, μH^X + K⊗1)` an X-datum, of normalisation `μe` (`K` of Theorem 26(c) for `c_0`, `μ` its least monomial).
(c) (19 Thm. 19.3.) Let `S_{J'} → S_J` be an adjacent step of a **minuscule** cup brane, with 12's default chains (so **`p`
    outermost in both stacks**) and envelopes in the sign convention of Prop. 6, and let each of the two stack words `w = w'·p` be
    in one of the classes **A** (`p` has no twin, `w'` multiplicity-free), **B** (= F1 at `p`) or **C** (`p` has no twin, `w'` has
    exactly one twin pair and is otherwise multiplicity-free) — so every colour occurs at most twice in both stack words. Then the
    map `G` of Theorem 27, built from the X-datum of `J·p` and the Y-datum of `K'·p` (class A: Theorem 27, last sentence; class B:
    (b) — the left stack uses only (Div)_X, the right only (Div)_Y; class C: `R = Ψ_p`, `K` from Theorem 26(e), Cor. 4.6′), is an
    anti-chain map with `G(∅ → ∅) ≠ 0`. The steps with both stack words in {A, C} do not use (a), (b).

*Steps covered by Theorem 28(c)* (19 §7; computed by `19_coverage.py`, recomputed by `F18_coverage.py`, and reproduced by R19's
own classifier on all 17 cases, which also checked every hypothesis at 26 sample steps):

| case | steps | 28(c) applies | steps | of which both words in {A, C} (no use of 19) |
|---|---|---|---|---|
| `sl_4 ω_2` | 6 | **6** | all | 4 (1–4) |
| `sl_5 ω_2` | 12 | **10** | 1–10 | 6 (1, 4, 5, 7, 8, 9) |
| `sl_6 ω_2` | 20 | **12** | 4–13, 15, 16 | 6 (4, 8, 9, 12, 13, 15) |
| `sl_7 ω_2` | 30 | **12** | 8, 9, 11–14, 16–19, 22, 23 | 6 (8, 13, 14, 18, 19, 22) |
| `sl_8 ω_2` | 42 | **12** | 13, 14, 17–20, 23–26, 30, 31 | 6 (13, 19, 20, 25, 26, 30) |
| `D_4 ω_1`, `D_4 ω_3` | 8 each | **6** each | 1–6 | 4 each (2–5) |
| `D_5 ω_1`, `D_6 ω_1`, `D_7 ω_1` | 10, 12, 14 | **6** each | 2–7; 3–8; 4–9 | 4 each (3–6; 4–7; 5–8) |
| `D_5 ω_5` | 20 | 4 | 8–11 | 2 (8, 11) |
| `sl_6 ω_3` | 30 | 12 | 8–10, 12–17, 19–21 | 8 (8, 10, 13–16, 19, 21) |
| `sl_7 ω_3` | 60 | 4 | 25, 27, 33, 37 | 4 (all four) |
| `E_6 ω_1`, `E_6 ω_6`, `D_6 ω_6`, `sl_8 ω_3` | 36, 36, 48, 105 | 0 | — | 0 |

*Caveats.* (1) **Non-triviality** is proved only as `G(∅ → ∅) ≠ 0` (a statement in the basis (F1)). That `G` is not
null-homotopic needs the emptiness of the `H_0` span in the degree of `G` (12's criterion, section 2½), computed at every step
examined, not proved. (2) **Sign convention:** the assembly is proved for envelopes in the convention of Prop. 6
(`d(x⊗y) = (−1)^{|y|}d_1x⊗y + x⊗d_2y`). The stored envelopes of 12 use the exterior signs of the global numbering; the passage is a
vertex coboundary, computed only (18 §7 item 5). (3) **Ring:** the polynomial ring, as stated at the head of this section. (4) That
this `G` represents the gluing class of the stored cup brane (i.e. that the gluing `Hom` has rank one in its degree) is computed
only (16 §2; 20 §3, section 3). (5) The other (M2) steps need (Div\*) at a twin slot whose prefix contains a twin pair (classes B2,
X), which is open (C10). Two or more twins of `p`, or one twin without a free linker, lie outside these theorems (front 17, section
2½).

*Also refereed, not used above* (R18, unchanged since): 18 Props. 3.1, 3.3, 3.4, Cor. 3.2 (the reformulations of (Div) and the two
divisions in the intertwiner world; given (★) where stated); they are listed with 18 in section 2½.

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

*From the write-ups 08–13 (2026-11-28/29). No referee report exists for 13. The proved statements
of 09, 10, 12 were refereed in `proofs/R09_12_referee.md` (2026-11-29; no fatal error, one sign error), those
of 08 and 11 in `proofs/R08_11_referee.md` (2026-11-29; no fatal error, four repairable points: two gaps,
two imprecise statements), and all were repaired the same day; each entry says which statements passed that
referee pass (one pass by a separate agent inside the project) and which proofs were written or rewritten
after it ("post-referee", not refereed). They stay in this section.*

* **08 Propositions 1.3, 1.4** (refereed: `R08_11` — 1.3 correct, 1.4 correct with one gap; repaired. From Prop. 3 and 04 Cor. 7.2, hence
  using (F1); re-checked numerically by `08_prop13.py`, by the referee's own degree calculus `R08_prop13.py`
  and by `F08_prop14.py`). Let `(j, F)` be an unblocked configuration at `I` (section 1.4) whose link graph has `L`
  links, target `J`, bijection `σ = σ(j,F)`. Every homogeneous basis element of `e_IAe_J` with bijection
  `σ` has `r`-degree `|F|` and exactly `L − |F|` dots (1.3; passed the referee pass). So a configuration whose
  link graph is connected and has a cycle — e.g. a cyclic configuration — has no dot-free
  homogeneous element of its own shape, and one whose link graph is connected with one cycle forces exactly
  one dot ("connected" added after R08_11). Let
  `F` be an unblocked family of pairs without mover (`a_p ∉ I`, `b_p ∈ I`, `J = I ∖ {b_p} ∪ {a_p}`,
  `σ = ∏(a_p b_p)`); the same count holds in homological degree 0, and if the link graph of `F` is
  connected with exactly one cycle (first version: "a single cycle"), there is exactly one dot-free
  homogeneous element `μβ_σ`; it is monotone (no strand crosses
  `W` from left to right), of homological degree 0 and `r`-degree `|F|`, i.e. a
  gauge direction (1.4). The count passed the referee pass; the **existence** of the dot-free monomial was not
  argued in the first version (R08_11 point 3) and is now proved by orienting the cycle cyclically and every
  other link towards it (**post-referee**). For four pairs this is a *pure pair-4-cycle* (e.g. `(1,6),(2,5),(3,8),(4,7)` in
  `11221122`), a gauge at `r⁴`; it is the source of every non-uniqueness of `N_T^mon` found at length
  ≤ 8 (section 3).
* **09, gluing** (refereed: `R09_12`; repaired). *Notation (09 §§0–1, `GLUING.md` §2):* an *adjacent step*
  `S_{J'} → S_J`, `J' = J ⊔ {p}`, `c = c(p)`; the block `X` = the strands of `J` and `W_L`, the block `Y` = those of
  `K' = P ∖ J'` and `W_R`; the cubes `a`, `b'` (`S_{J'}`, `p` in `A`, resp. `B_L`) and `b''`, `c` (`S_J`, `p` in `B_R`,
  resp. `C`); for a vertex `U` (elements in the upper state) `U_X = U ∩ J`, `U_Y = U ∩ K'`; the terms (i)
  `p: A → B_R` and (ii) `p: B_L → C` (identity bijection, no dots) with coefficients `λ`, `μ`; `ρ^X`, `ρ^Y` = the
  dot-free reduced diagrams in which only `p` moves, rightwards through `X`, resp. `Y`;
  `e_X = r_c^{2N_X} ∏_{y∈J, c(y)∼c} t_{c,c(y)} · u_k^{[c=k]}` with `N_X = #{y ∈ J : c(y) = c}`, and `e_Y` likewise
  with `K'` and the red colour `k*` of `W_R`.
  *Proposition 2.2* (passed the referee pass; the two gaps found there are closed by 09 Lemmas 2.3, 2.4,
  **post-referee**): assume the vertex degrees of the envelopes are those of the cube of pairs (true for
  tree-formula envelopes and for cone-form ones whose elementary moves have scalar coefficients). For every minuscule representation and every adjacent
  step, a homogeneous gluing component containing `λρ^X` and `μρ^Y` (`λ, μ` non-zero scalar multiples of
  Laurent monomials) has `λe_X = κ·μe_Y` with `κ ∈ ℚ^×` (`κ = 1` if `λ, μ` are monomials), from homogeneity,
  the minuscule identity `δ_{c,k} + #{y < p : c(y) ∼ c} − 2#{y < p : c(y) = c} = 1`, the linear independence of
  the parameter degrees (*09 Lemma 2.3*, leaf peeling on the Dynkin forest as in Cor. 3.1) and the
  constancy of `Δ_J − Δ_{J'}` on `a` and on `b'` (*09 Lemma 2.4*).
  *Theorem 7.1(a)–(d)*, if `c` occurs once in `P`, tree-formula envelopes with the sign of Prop. 6 — (a), (b)
  first half and (c) passed the referee pass; **(b) second half and (d) were false as first stated** (the
  vertex sign `(−1)^{|U|}` on the `ρ^Y` piece) and are restated and re-proved **post-referee**: (a) the
  leftward edges of the square (section 3, 09 row) are the bare elementary moves, `F^X = (−1)^{|U_Y|}m^X_p`,
  `F^Y = m^Y_p` as cube maps; (b) `ρ^X`, `ρ^Y` are natural, and with `σ(U) = (−1)^{|U|}`,
  `σ'(U) = (−1)^{|U|+|U_Y|} = −(−1)^{|U_X|}` the maps `σρ^X : a → b''` and `σ'ρ^Y : b' → c` are anti-chain maps
  (a twist `s` makes `ρ^Y` anti-chain iff `s = ±(−1)^{|U_X|}`); (c) the composite of a leftward and a rightward
  edge is one linear bigon, `P_X = Q_{c,c(y)}(x_p,x_y)` for the unique `y ∈ J` of adjacent colour, or `u_kx_p`
  if `p` is the minimum of `P`; dually `P_Y`; (d) `λσρ^X + μσ'ρ^Y + G_BB` is a gluing component iff
  `dG_BB + G_BBd = −τ·(λP_X − μP_Y)` on `b' → b''`, where `τ·f` has the components `U → U ∖ p` equal to
  `(−1)^{|U_X|}f e` (the twisted identity is a chain map `b' → b''`, the untwisted one is not); if
  `λe_X = μe_Y` the `x_p`-terms cancel and null-homotopies `H_∓` of the twisted dots `τ·x_{y_∓}`, *if they
  exist*, give `G_BB`.
  *Proposition 8.2* (passed the referee pass: correct and complete): in the intertwiner cube of any stack
  the reverse moves `Ψ_j` satisfy `Φ_iΨ_j = Ψ_jΦ_i` (`i ≠ j`) and `Φ_jΨ_j = Ψ_jΦ_j = P_j e`,
  `P_j = q_{jW}∏_{z<j}q_{jz}`, so every labelled polynomial in the ideal `(P_1, …, P_m)` acts null-homotopically.
  *Corollary 11.2* (as first stated its signs were fixed "by trying" and its proof used the false 7.1(d);
  restated with explicit vertex twists — `σ` on (i), `σ'` on (ii), `(−1)^{|U|}(−1)^{#{z∈U_X outer to y}}` on (iii
  `y ∈ J`), `(−1)^{|U|}(−1)^{#{z∈U_Y inner to y}}` on (iii `y ∈ K'`), which are 12's `ext_sign` — **post-referee**;
  its proof is 12 Theorem 2.3, which passed the referee pass): if `c` occurs once in `P` and the colours of `J`
  are pairwise distinct, and so are those of `K'`, 09's Rule 11.1 with these signs (= the map of 12 Rule 2.1
  below) is a gluing component; this covers all of `ω_1`, `sl_4 ω_2` steps 2–4, `D_4 ω_1` steps 3–5, and four
  of the six unique-colour steps of `sl_5 ω_2`, `S_3 → S_2`, `S_5 → S_2`, `S_6 → S_3`, `S_6 → S_5` (the first
  version listed only `S_3 → S_2`); further cases with such steps: `GLUING.md` §5.
* **10 Proposition 5.3** (degree principle for gluing maps; passed the referee pass `R09_12`: correct; relative
  to the exact rank computation `10_paramdeg.py`, which the referee repeated and extended to `D_6 ω_1`,
  `E_6 ω_1`, `E_7 ω_7`): the degrees of the parameters `r_c, t_{cc'}, u_c` are linearly independent in the
  grading group (rank = number of parameters for `sl_4 ω_2`, `D_4 ω_1`, `sl_5 ω_2`, `D_4 ω_3`, `sl_6 ω_2`,
  `D_5 ω_1`, `sl_6 ω_3`, `D_5 ω_5`); hence every coefficient of a homogeneous gluing map is a **scalar** (first
  version: "an integer"; integrality is only observed) times the unique monomial of its degree. The
  independence holds for every simply-laced type without the rank computation (09 Lemma 2.3, leaf peeling;
  **post-referee**). 10 §10 also lists as proved that dots are unavoidable, independently of the basis, at
  `sl_4 ω_2` steps 1, 5, `D_4 ω_1` steps 1, 2, 6, 7 and `sl_5 ω_2` steps 1, 2, 4, 5, 7, 8, 9; the input is an exact
  linear-algebra computation (a dotted coordinate of `r`-degree 1 that no homotopy touches) plus the remark
  that all bases of reduced braids agree modulo `r`. (Not in the referee's list; R09_12 §B.2 notes that the
  argument needs in addition that the `r⁰`-part of every representative is dot-free, true at the listed steps
  according to the referee, not stated in the first version.)
* **11** (`11_comparison_map.md` §§1, 4, 5; refereed: `R08_11`, no fatal error; repaired). *Passed the
  referee pass* (repairs of statement, wording or citation only): *Remark 1.1:* for fixed `d'`, (★) of
  Theorem 13(c) is linear in the pair `(h, F)`; its solution set is empty or affine, and the gauge `k` of 06
  Remark 8.0(c) acts by `(h, F) ↦ (h − ζ_mk, F + [d', k])`. *Lemma 4.5′* (called Lemma 4.5 in the first version;
  renumbered because of the clash with Def. 4.5): for `j ∈ Same ∖ I` the forests of the single
  arc `(j, m)` (Conjecture T, section 4) are in bijection with the tree terms of the prefix `w'` at
  `(I ∖ m) ∪ j` with mover `j`, with the same link graph, parents and connector colours (not the same signs:
  they differ by 13's sign `δ`, 11 Remark after Lemma 4.5′). *Lemma 4.11:*
  more generally the unblocked configurations of `w'` at `(I ∖ m) ∪ j` with mover `j` (any link graph)
  are in bijection with the *pure pair configurations rooted at the arc `(j, m)`*: **unblocked** sets of disjoint
  equal-coloured pairs `(a < b)`, `a ∉ I`, `b ∈ I`, containing `(j, m)` (the other pairs then have `b < m`);
  link graphs agree, the mover becoming the node `(j, m)` ("unblocked" added after R08_11). *Proposition 5.1,
  Corollary 5.2:* at a vertex where no forest hangs from any arc `(j, m)` the transport row equals the row of
  Conjecture H; hence the transport formula satisfies (★) for `w = c^{N+1}` and for the words of 07 Theorem H1
  (relative to 07 §§2, 9 — Def. 2.5, Prop. 2.6, Lemma 9.1(b), the last citation added after R08_11 — and to 07
  Theorems H1a, H1; 07 is not refereed). *Proposition 4.6:* the transport formula is the sum of the compatible
  H-terms and of chain hand-overs at the slots excluded by 07 Lemma 9.1(b) (proved for the coefficients,
  relative to 07 Lemma 9.1, Prop. 9.2; the identification of the diagrams uses 07's identity (D), verified on 8
  words, not proved, and — missing in the first version, R08_11 point 1 — the identity of the bubble-sort word
  `β_F` of 11 Def. 4.5 with the basis braid of 07, now 11 Lemma 4.5″). *Proposition 5.3:* an excluded slot of
  the first kind exists only if the colour of `m` occurs at least four times in `w`.
  ***Post-referee*** (written after R08_11, not refereed): *Lemma 4.5″:* the leftmost bubble sort from a
  labelled state `s` to `t` is, letter by letter, the basis-braid word of 01 Def. B.10 (insertion sort); checked
  on 15 627 triples `(I, j, F)` of 31 words (`F08_betaF.py`). *Lemma 5.4* (the referee's Lemma R.1, `Γ` a forest):
  an excluded slot of the second kind (inside a relevant pair `B ∈ F` with `a_B > j`) exists only if the colour
  `c` of `m` occurs at least four times or some colour adjacent to `c` occurs at least four times. *Corollary 5.5:*
  if every colour occurs at most three times, then at every step and vertex the transport row equals the row
  of Conjecture H, **provided 07's diagram identity (D) holds** (Props. 4.6, 5.3, Lemmas 4.5″, 5.4, 07 Lemma 9.1(b));
  so for such words Conjecture T and Conjecture H are the same statement modulo (D).
* **12** (`12_gluing_formula.md` §§0–2; all three statements passed the referee pass `R09_12`, the repairs
  below made after it do not change the substance of the proofs). *Lemma 1.1* (hypothesis `d² = 0` on the
  envelopes and the first-then composition convention now stated): if a gluing component is given by an
  operator `T` on the exterior algebra of the vertices (12 §1), then `D² = 0` on the cone iff
  `Td_{J'} + d_JT = 0`. *`H_0` criterion* (wording repaired: "component", base ring): over the polynomial
  algebra, if the component `G(∅ → ∅)` does not lie in `Σ_{|w'|=1} e_∅Ae_{w'}·d_J(w', ∅)` (homogeneous of the
  degree of `G`, polynomial coefficients), then `G` is not null-homotopic over the polynomial algebra. At every
  step where it was examined (26 steps of `sl_4 ω_2`, `sl_5 ω_2`, `D_4 ω_1`; 7 of `sl_8 ω_1`; R09_12) that span is
  empty, so there the criterion is the degree statement `G(∅ → ∅) ≠ 0`. **Theorem 2.3** (09 Cor. 11.2 with an
  explicit sign rule; R09_12: correct, with one wrong citation in step (a) — "far commutation" for two moves
  in the same block — replaced by the argument of 09 Prop. 8.2, written out in 12): let `c(p)` occur once in
  `P` and let the colours of `J`, and those of `K'`, be pairwise distinct. *Rule 2.1:* let `y_0` be the element
  of `J` below `p` of adjacent colour, `y_{i+1}` the element of `J` below `y_i` of colour adjacent to `c(y_i)`,
  ending at the minimum of `P` (`y_{s+1} := W_L`), and dually `y'_0 < y'_1 < ⋯` in `K'` (ending at `W_R`);
  `t(a → b) = t_{c(a)c(b)}`, `t(y → W) = u_{c(y)}`; `λ = e_Ym/g`, `μ = e_Xm/g` (`g` the gcd, `m` the least monomial
  making all `c_i, c'_i` polynomial); `c_0 = λt(y_0→p)/t(y_0→y_1)`, `c_i = c_{i−1}t(y_i→y_{i−1})/t(y_i→y_{i+1})`, and
  `c'_i` likewise with `μ`; `h_y` = the bare diagram in which `p: B_L → B_R` and `y` moves one region to
  the right. Then `G` = (i) with coefficient `λ` + (ii) with `μ` + `Σ_i (−1)^ic_i h_{y_i} − Σ_i (−1)^ic'_i h_{y'_i}`,
  each term times its exterior sign `ext_sign` (12 §1; as vertex twists: 09 Cor. 11.2), satisfies
  `d_{J'}G + Gd_J = 0`. *Scope:* such steps occur for `ω_1`, `ω_2` (and duals) of `sl_n` and `ω_1` of `D_n`
  among the enumerated cases, not for `E_6`, `E_7` (no colour occurs once there).
* **13** proves nothing new of substance (13 Status): its objects are 11 Lemma 4.11, and that exactness
  of the division at every step implies `d² = 0` is Theorem 13(c) with induction on the length.

*From the write-ups 14 and 15 (2026-11-29). Their proved statements were refereed in `proofs/R14_15_referee.md` (no
fatal error; a sign error in the Koszul reformulation of 14 Prop. 1.1; missing hypotheses in 14 Prop. 1.1 and 3.1; an
overstated corollary and an overstated conclusion in 14; the mod-p logic of 15). All were repaired the same day; the
convention is that of the 08–12 entries above. Notation of 09 (above) and 14 §0: one stack word `w = w'·m`, `C_L`
(`m ∉ I`), `C_R` (`m ∈ I`), `d_L = 1 ⊗ d'`, `d_R = −d' ⊗ 1`, `F : C_R → C_L`; `Ψ` the rightward natural move (`φ` at
every crossing of `m` with a twin); `ζ' = ∏_{a<m, c(a)=c(m)}(x_m − x_a)`; `P` the labelled bigon of `m`.*

* **14** (`14_gluing_division.md` §§1–5; refereed: `R14_15`, no fatal error; repaired).

  *Passed the referee pass*, with repairs of hypotheses or wording only:
  * *Proposition 1.1*, main statement — **since 2026-11-29 in Tier 1** (section 2.9, Theorem 27, in the form of 18 Prop. 5.2).
    Hypotheses, made explicit after R14_15:
    * `p` is outermost in the left stack of `S_{J'}` and in the right stack of `S_J` (12's default chains);
    * X-data `(R^X : a → b'', H^X : b' → b'')` with `R^X` anti-chain and `F^XR^X + [d, H^X] = α x_pι`;
    * Y-data `(R^Y : b' → c, H^Y)` with `R^YF^Y + [d, H^Y] = β x_pι`;
    * `α, β ≠ 0`.

    Then `G = λR^X + μR^Y + λH^X + μH^Y` (`λα + μβ = 0`) is an anti-chain map `S_{J'} → S_J` without `A → C` part.
    Non-triviality is not claimed. Without the first hypothesis the identification of `b'` with `b''` fails:
    `brane_D4_w1` `S_4 → S_2` (`proofs/checks/F14_logs/prop11_all.log`).
  * *Corollary 1.2*, relabelled: for a moving colour that occurs once, the step reduces to the dot lemma for `c_0`
    (`R = Ψ`, `RF = P`). The dot lemma itself is 12 Thm. 2.3 for multiplicity-free blocks, and computed only otherwise.
  * *Proposition 2.1*: if (★) of Theorem 13(c) holds at the last slot, then `(ζΨ)F + [d_L, Ψh] = P` on `C_L`.
  * *Proposition 3.1* (hypothesis `d'² = 0` added after R14_15): if every coefficient of `Ψ − d_Lk + kd_R` is divisible by
    `ζ'`, the quotient `R` is an anti-chain map `C_L → C_R`.
  * *Lemma 4.1*: under the pairing identity, `Q_j = ⌊P_j/ζ_jζ'_j⌋_{x_j}` is a linear form with `x_j`-coefficient
    `(−1)^{N_j}e_j`. The sign was corrected after R14_15; the `Q_j` are triangular.
  * *Lemma 5.1*: the Y-part of the step of `y_j` is the one-stack problem of the prefix `w_{≤j}`.
  * *14 §4.2, the ideal statement*: for the `D_4` prefix `12432`, `(P_1, …, P_5) = (x_1, …, x_4, x_5³)` over `ℚ(r,t,u)`.
    Hence homotopies of the Koszul form `Σ a_j(x)Ψ_j` of the intertwiner cube cannot give the (iii) component at
    `D_4 ω_1` step 0. That the true cube has strictly more null-homotopic central elements is **not** proved
    (downgraded after R14_15).

  ***Post-referee*** (written after R14_15, not refereed):
  * *Lemma 1.0′*: on tree-formula envelopes (Prop. 6's sign), with `p` outermost, `ι = (−1)^{|U∩J|}·e : b' → b''`
    satisfies `d_{b'}ι = ιd_{b''}`. Proof: `p` is neither a member nor a linker of any pair of `J` or `K'`, and is
    crossed by no move. The `K'`-terms of both envelopes agree, and the `J`-terms differ by the sign of `p ∈ I`.
  * *The Koszul clause of Prop. 1.1*, which as first stated had a sign error. With `f = λαx_p` and
    `Kos(f) = (b' ⊕ b'', d_{b'} − d_{b''} + fι)`:
    * `χ_1 = (1, λH^X, λR^X) : S_{J'} → Kos(f)` is a chain map;
    * `χ_2 = (μR^Y, μH^Y, 1) : Kos(f) → S_J` is an anti-chain map;
    * `χ_1χ_2 = G`.

    The first version's `Cone(fι)`, with the total differential `d + d + fι`, is not a complex.
  * Both were checked at 8 components (`F14_prop11.py`; 5 of them new) and, by the referee's implementation, at 12
    (R14_15 §E.2).
  * The literal identification of an X-datum with a one-stack datum of `J·p` needs Koszul twists that are not derived.
* **15** proves nothing of substance (a data file). Its uniqueness criterion (kernel mod `p` ≥ kernel over ℚ, integer
  matrices) passed the referee pass. ***Post-referee:*** *15 Lemma 1.2′*: if the homogeneous system on `M_N` has
  kernel 0 and the normalised anti-chain `G ∈ M_N` is not null-homotopic (12's `H_0` criterion), then the class of `G`
  has exactly one representative in N (10's sense).

*From the write-ups 16–20 (2026-11-29). 16 was refereed in `proofs/R16_referee.md` (no fatal error; its Lemma 3.3 used
beyond its hypothesis; Rule D not implementable from the text as written; overstated interpretations) and repaired the same
day; the convention is that of the 08–15 entries above. 18 was refereed in `proofs/R18_referee.md` and revised; its additions
written after R18 were refereed, together with 19, in `proofs/R19_referee.md` (no fatal and no repairable error, 8 cosmetic
points, applied). The statements of 14, 18, 19 that Theorem 19.3 rests on are now in Tier 1 (section 2.9); the entries below say
which. 17 is finished and not refereed. 20 was refereed in `proofs/R20_referee.md` (no fatal error; four repairable points,
eight cosmetic ones and two strengthenings) and revised. Notation of the 14 entry; in addition `Q := ⌊P/ζζ'⌋_{x_m} = e·x_m + c_0`
with **`e` the `x_m`-coefficient of `Q`** (16's convention, `= (−1)^N` times 14's `e`), `R` a rightward edge (anti-chain
`C_L → C_R`, bare move coefficient 1), `h` the transport row of Conjecture T at the last slot, (★) `Φ = ζF + hd_L − d_Rh`;
(Div) `RF + [d_L, H_div] = Q` on `C_L`, (Div)_X `FR + [d_R, H^X_div] = Q` on `C_R`; (M2) = every colour at most twice in the
stack word.*

* **16** (`16_one_stack.md` §§1, 3; refereed: `R16`, no fatal error; repaired).

  *Passed the referee pass* (repairs of wording, notation or citation only):
  * *The splitting (16 §1):* `H^Y = μH_div − 1⊗K` with (Div) and `[d', K] = μc_0` on `C(w')` is a Y-datum
    (`μRF + [d_L, H^Y] = μe·x_m`); given (Div), a Y-datum with normalisation `μ` exists iff `μc_0 ≃ 0` on `C_L`, for every edge
    homotopic to `R` as well. (The sign of `e` was left open in the first version and fixed after R16.)
  * *The recursion through slots without twin (16 §3.0):* at a slot `n` with `N_n = 0`, `R_n = Ψ_n`, `H_{n,div} = 0` and the 2-cell
    vanishes (naturality of `X_n = Φ_n`); so for a multiplicity-free prefix the dot lemma is the Koszul one (= 12 Thm. 2.3). The
    centrality of `g = f − γ_nQ_n` (a small gap noted by R16) is now argued in the text.
  * *16 Lemma 3.3(a):* at a twin slot `n` (twin `a`, `ζ = x_a − x_n`), for `K_g` a null-homotopy of a central `g` on the prefix,
    `A = 1⊗K_g`, `B = K_g⊗1`, `ω = hA + Bh`: `ζ(BF_n − F_nA) = (hg − gh) − (d_Rω + ωd_L)`, given (★).
  * *16 §3.2′(c):* formal: if `σ(d) = εdε`, the division edge is σ-self-dual and Rule D holds, then `εσ(H_div)ε` satisfies (Div)_X.

  ***Post-referee*** (written after R16, not refereed; from 18 §4 and R16 §E):
  * *16 Lemma 3.3(b)–(d):* under (M2), `hg − gh = −g_aζh` (`g_a` the `x_a`-coefficient); in the recursion `g_a = −γ_ne`, so the
    first version's hypothesis `[h, g] = 0` holds **iff `γ_n = 0`** (15 of the 50 twin levels of 16's computations; R16). The
    2-cell `κ_n = −ζ^{-1}ω` (if `ω` is divisible by `ζ`) solves the recursion's block when `γ_n = 0`, and when `γ_n ≠ 0` **iff**
    (Θ) `F_nH^Y_{n,div} + H^X_{n,div}F_n = e·h` — computed, not proved (section 3). The first version applied the lemma at all
    twin levels and called the `γ_n`-part harmless; that was false (R16 point 1). So 16's recursion is a proof through slots
    without twin and through twin slots with `γ_n = 0` (given the divisibility of `ω`, checked in every run), and otherwise it is
    18 Theorem 4.4 below, given (Div) on both sides and (Θ) at that slot.

* **18** (`18_gluing_mult2.md`; **refereed: `R18`**, no fatal error, four repairable points R1–R4 and nine cosmetic C1–C9;
  revised after it; **its additions written after R18 were refereed in `R19`**: correct, one cosmetic point (C8), applied). Inputs:
  the relations, (F1), (F1′), (F3), 06 Props. 3.2–3.5, 4.2–4.4, Def./Thm. 6.2, Lemma 5.0, 05 Prop. 3.3, 14 Props. 1.1 (main
  statement), 3.1, Theorem 9.

  *In Tier 1 since 2026-11-29* (section 2.9, with the form and report of each item): Lemma 2.1 and Theorem 2.8 with Lemmas 2.2–2.6
  (Theorem 24; R18); Prop. 3.0(a), (b), (c) and Cor. 3.0′ (Theorem 25, Corollary 25.1; (a) R18's argument, (b), (c), Cor. 3.0′
  written after R18; all refereed in R19); Lemma 4.2(a)–(c), Props. 3.6, 4.3, 4.1, Theorem 4.4, Prop. 4.5, Cor. 4.6, Cor. 4.6′
  (Theorem 26; R18, the revised forms, Lemma 4.2(c) and Cor. 4.6′ R19); Lemma 5.1 (odd clauses), Prop. 5.2, Prop. 6.1, Theorem
  18.2(a)–(c) (Theorem 27; R18).

  *Passed R18, unchanged since, kept here* (not used by 19):
  * *Given (★)* (for `h = h_H` it holds by Theorem 25): *Prop. 3.1* (corrected in 18's round 3, before R18), *Cor. 3.2*:
    `ζζ'RF = P − [d_L, W♯]`, `W♯ = ζ'Rh + kΦ − 2ζ'kF`, and (Div) ⟺ a null-homotopy of the central remainder `ρ = P − ζζ'Q`
    congruent to `W♯` modulo `ζζ'`.
  * *Props. 3.3, 3.4:* the first of the two divisions into which (Div) splits, and the leftward division, in the intertwiner world.
  * *Lemma 5.1*, even left-factor clause (corrected by the sign `(−1)^{|U_Y|}` as R18 C1 prescribes; unused).

  ***Not refereed*** (written after R18, not covered by R19):
  * *Remark 6.2:* `R^X(∅ → {p})` is exactly the bare move (the `(a p)`-terms of Prop. 6.1 cancel; `F18_prop61.py`, 13 words).
  * *Theorem 18.2 (c′), (f)* (new after R18) and *(d), (e)* as restated after R18 (R18 found the first versions correct, (d) given
    (★)): restatements of Cor. 4.6′, Prop. 3.0, Props. 3.1–3.4 and Cor. 4.6 / Thm. 4.4. Their ingredients are in Tier 1 or listed above;
    the restated combinations were not re-read by a referee.
  * *Coverage (18 §3.6, corrected after R4; every number re-verified by `F18_coverage.py`, and every list reproduced by R19's own
    classifier):* class A (no twin at `p`, prefix multiplicity-free) and class C need nothing more; class B (= F1 at `p`) needs only
    **(Div)_X** (left stack) or **(Div)_Y** (right stack). Steps with both stack words in {A, C}: `sl_4 ω_2` 4/6, `sl_5 ω_2` **6**/12,
    `sl_6 ω_2` **6**/20, `sl_7 ω_2` **6**/30, `D_4 ω_1`, `D_4 ω_3` 4/8 each, `D_5 ω_1` 4/10 (round 3 had 4 throughout); both in
    {A, B, C}: 6, 10, 12, 12, 6, 6, 6. Both are now Tier 1 (section 2.9, Theorem 28(c) and its table).
  * *Proved assuming:* the gluing theorem 18.1 for multiplicity ≤ 2, assuming at each twin slot the one-sided (Div) at the top slot
    and (Div*) at every prefix twin slot with `γ_b ≠ 0`, the transfer for linked prefix twin pairs and the divisibility of `ω` when a
    prefix has two or more twin pairs (section 4, C10); not null-homotopic assuming in addition the emptiness of the `H_0` span.

* **19** (`19_div_star_F1.md`; **refereed: `R19`**, no fatal and no repairable error, 8 cosmetic points C1–C8 and 3 strengthenings
  S1–S3; C1–C7 applied in 19, C8 in 18). *Family F1* and hypothesis **(H)**: section 2.9 (Theorem 28); after R19 (C1) (H)(ii) asks
  only the inner linker `z` to be free (the referee found the clause for `z'` unused).
  * *In Tier 1 since 2026-11-29* (section 2.9, Theorem 28): **Theorem 19.1** ((Div\*) in F1: 18's edge in closed form, 16's Rule D
    and Rule X correct, `F H^Y + H^X F = e·h`), **Theorem 19.2** (one-stack data of an F1 word), **Theorem 19.3** (the gluing maps at
    every step whose two stack words are in classes A/B/C, with the coverage table of 19 §7), and the lemmas they rest on — Lemma 1.1,
    Lemmas 2.1–2.3, 2.5, 2.7, Prop. 2.4, Table W, the local identities of §§4–6 — re-derived by hand by R19 (Table W in the rows
    W1–W16, V1–V6, V10–V15, Z1–Z6; the other rows through its symbolic model), the case lists of §§4–6 rebuilt independently (the
    model: 79 cells, exactly the text's, with exactly the text's contributions).
  * ***After R19, not independently refereed:*** *Lemma 2.6′* (Rule X′ = Rule X in F1: 16's σ-mirror `εσ(Rule D)ε` equals 16's
    Rule X at every source of every F1 word satisfying (H)). The proof is the referee's (R19 §B.1 item 13, strengthening S2), written
    into 19 and checked line by line by the fixer; computed on 45 words (19) and 18 words (R19, own σ). Not needed for Theorem 19.1.
  * *Computed only:* Remark 2.4′ (the edge in closed form, `λ` replaced by `δP_a`, for every F1 word with a free linker; 5 words, by
    the referee), and Theorem 19.1 on four words violating the first version's (H)(ii) (section 3).

* **17** (`17_many_twins.md`; **done, not refereed**). The one-stack ingredients when the moving element `m` has `N ≥ 2` twins
  `a_1 < ⋯ < a_N` (`a = a_N` the consecutive twin), or one twin and no free linker; *minuscule-type* word = pairing identity at
  every slot. *Proved:*
  * *Lemma 1.1:* (i) the consecutive arc `(a, m)` has exactly two linkers; (ii) if `N ≥ 2`, every linker of `(a, m)` has a twin, and
    the innermost linker of each colour has its consecutive twin below `a` — so for `N ≥ 2` the consecutive arc **never has a free
    linker**; (iii) if `N = 1` and `(a, m)` has no free linker, the innermost linker of each colour has its consecutive twin below `a`.
  * *Prop. 5.2(b):* if `ν` is a non-zero polynomial in the parameters, `νΨ − d_Lk + kd_R` is coefficientwise divisible by `ζ'` and
    `d'² = 0`, the quotient is an anti-chain map (its bare coefficient is not controlled by the argument); *(c):* `R̃F + [d_L, H_div] = νQ`
    and `[d', K] = μc_0` with `ν | μ` give the Y-datum `H^Y := (μ/ν)H_div − 1⊗K` (immediate).
  * The non-existence statements of 17 §§1.3, 2.3 are exact finite certificates for the words listed: non-solvability over ℚ of the
    closed subsystem `|I| ≤ 1` (complete ansatz at the two exhaustive scans, all bijections in the campaigns; monotone ansatz for the
    stack words). In particular no edge with bare coefficient `1` exists at any of the 90 minuscule-type words of the campaigns (all
    bijections), nor any strand-monotone one at the 56 actual stack words tested (section 3).
  Everything else of 17 is computed (section 3) or conjectured (section 4, C10).

* **20** (`20_module_level.md`; **refereed: `R20`**, no fatal error; repairable R1–R4: the "polynomial rebuild" of 20 §6 was
  not the brane, the lift's success was not backed by computed vanishing outside `sl_4 ω_2`, the list "what a theorem needs" was
  incomplete, and the `D_5 ω_5` step-0 sentence was overstated; cosmetic C1–C8; **revised**). A test of (H-mod): the envelopes are
  resolutions of standard-type modules `Δ_J = H_0(S_J)`, and the cup brane is the total complex of resolutions of a strict complex
  of the `Δ`'s.

  *Passed the referee pass* (correct as written; hypotheses and class made explicit after R20, wording only):
  * *Lemma 1.1:* the parameter degrees are linearly independent (09 Lemma 2.3). Assume **(H1)** the unit group of the field `κ` is
    divisible (e.g. `κ` algebraically closed) and **(H2)** the data are homogeneous for the full multigrading `G`. Then for every
    `c ∈ (κ^×)^{params}` there is a graded algebra isomorphism `A_c ≅ A_1` carrying every complex built from such elements
    (envelopes, gluing maps) at `c` to the one at parameters 1. Over the Laurent ring `ℚ[params^{±1}]` (only (H2) needed) every
    multidegree piece is the piece of parameters 1 in the class of that degree. So "parameters 1", "generic non-zero parameters"
    and "the Laurent ring" give the same dimensions, and so does every non-zero rational specialisation, since ranks are
    invariant under field extension; only the polynomial ring differs. (H1) is needed as an isomorphism statement: for
    `sl_4 ω_2`, `G/Λ = ℤ² ⊕ (ℤ/2)⁴` (R20). Not covered: `ℚ[r,t,u]`, vanishing parameters, data homogeneous for `q` only.
  * *Prop. 7.1* (standard obstruction theory). Setting: twisted complexes **indexed by the order ideals** (components only for
    `J_m ⊊ J_k`) and homogeneous of the brane's degrees, built from complexes of projectives on a finite poset with a length
    function. If the Hom-complex homology vanishes at raise `n − 1` (every pair of order `n ≥ 2`) and at raise `n − 2` (`n ≥ 3`)
    in the relevant degree, then a twisted complex with given first-order components (order-2 equations solvable) exists. Any
    two whose first-order components are homotopic to the given ones are related by a gauge `exp(h)` that is the identity on
    the diagonal. The vanishing is automatic at raise ≥ 1 if the *target* envelopes are resolutions. Uniqueness up to envelope
    rescaling needs in addition non-zero path composites on every square (20 §4).
  * The strictness of the module-level complex is automatic once the brane exists (20 §3.3).

  *Corrected as R20 prescribes (C8):* the solvability criterion of 20's per-vertex lift is a **sufficient** condition,
  exactness of the target envelope (the comparison theorem; 20 §6). The first version had "exactly". The module-level picture
  itself is computed (section 3) and conjectured (section 4, C10: 20 Conjecture 7.2 as restated, Expectation 7.3).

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
| Conjecture H: one-step maps are exact chain maps | 168 cycle-free words ≤ 10 strands, incl. `A_5 ω_3`, `D_5 ω_5`; fails at the cyclic step of 3 cyclic words. **But false in general**: among the 491 classes of length ≤ 6 with a colour at least three times (`A_2`, `A_3`, `D_4`, red = first letter) it fails exactly for the cycle-free words `122122` (red 1) and `211211` (red 2) and their copies, last step (also in 07's `klrw`-independent engine); among the 91 cycle-free `A_2` classes of length ≤ 7 with a colour at least four times it fails on 8 | klrw, 06 §7.2; 07 §8; 11 §2.1 |
| One-step maps of `H⁺` (06 Def. 8.1) are chain maps | all 491 classes of length ≤ 6 above; **fails** for the cycle-free words `1221222`, `1222122` (`A_2`, red 1), last step | klrw, 11 Comp. 2.1, 2.2 |
| Conjecture T (transport formula): every step a chain map, i.e. the division is exact with quotient the tree formula (cycle-free words) | all 491 classes above; `A_5 ω_3` (9 strands), `D_5 ω_5` (10); `1221222`, `1222122`; 8 cycle-free words through 13's driver; all 91 cycle-free `A_2` classes of length ≤ 7 with a colour at least four times (11's log `11_logs/transport_check_A2_len7_mult4.log` has 60 of the 93 classes, the 59 cycle-free ones passing; the referee completed it — 11's script on the 33 missing classes, and the referee's own implementation on all 93, R08_11 §D.2). *Independently* (the referee's implementation of 11 Def. 4.5 from its text, in klrw, R08_11 §D.1): 21 new (type, red, word) cases, all exact — `A_2` `12122212` (reds 1, 2), `12212212`, `12112111`, `121222122`; `A_3` `21321232`, `32123213`; `A_4` `213243212`; `A_5` `3214325433`; `A_6` `3425316423` (`Λ³ℂ⁷`); `A_7` `432154326543` (`sl_8 ω_4`, 12 slots); `D_4` `12324212`, `21342132`; `D_5` `32143523`, `3214352313`; `D_6` half-spin stacks of 11 and 12 slots; `E_6` `1342543165423` (13-slot `ω_1` stack); `1222232` (`A_3`), `1222432` (`D_4`), `11111` (`A_2` red 2) — types `A_2`–`A_7`, `D_4`–`D_6`, `E_6`, maximal multiplicities 3–6 | klrw, 11 §4.5, Comp. 4.7; 13 §3.0; R08_11 §D |
| Conjecture T at the first cyclic step: the division is exact and the quotient `= N_T^mon` in every component | all 8 cyclic classes of length 7 (red = first letter); all 44 (word, type, red) cases of length 8 with a cycle-free prefix in 08's data; the 8 threshold pieces (`sl_8 ω_4` 15 slots, `D_6` 13, `E_6 ω_1` and `E_6 ω_6` 14 with patterns B and N, `E_7` 15 B and N); exact (no reference differential) on 16 random cyclic words with cycle-free prefix; re-run by 13 (68 cubes, 15 pieces). *Independently* (the referee's implementation, R08_11 §D.3): 35 cyclic words not in 11's lists — ten of length 8 (`A_3` red 2 `21112211`, `21121211`, `21212211`, `A_3` red 1 `12232122`, i.e. the four `H⁺` failures of 08 that were in no list; `A_2` red 2 `12121122`, `12212122`, `12221122`; `D_4` `12213242`, `13242132`, `21324213`), 14 `A_2` words of length 9 and 11 further `D_4` words of length 8 of 08's `list_division9.txt` — exact, quotient = the stored `N_T^mon` in every component; in particular the G-representative in all 9 length-9 cases where `N_T^mon` is not unique, including the two `H⁺` failures `112212212`, `112221212` | klrw, 11 §§4.3–4.5; 13 §3.0; R08_11 §D.3 |
| Transport rows do not depend on the reduced word `β_F`; a reimplementation from the text of 11 Def. 4.5 alone (07's engine) satisfies (★); a second one, by the referee (klrw, own forest enumeration, bubble sort and signs), satisfies (★) in all cases of the two rows above; the referee found the text of Def. 4.5 complete and unambiguous and both authors' implementations to follow the same reading, letter by letter. (That the leftmost bubble sort of Def. 4.5 *is* the klrw basis braid is proved, 11 Lemma 4.5″, section 2½; checked on 15 627 triples `(I, j, F)` of 31 words, `F08_betaF.py`) | 4 words (3 random reduced words each); 10 words; the cases of the two rows above | klrw / own engine, 11 §4.5; R08_11 §B |
| Transport row vs. the rows of H and `H⁺`, as elements, at every vertex of the last step | 16 words (R08_11 §D.4): equal to H and `H⁺` at all 2 048 vertices of 7 words with multiplicities ≤ 3 (two of them cyclic; consistent with 11 Cor. 5.5); equal to H at all 2 407 vertices with trivial forests (11 Prop. 5.1) and at the 843 further vertices without excluded slots; `≠ H` but `= H⁺` at the 29 vertices with excluded slots of the first kind only; `≠ H⁺` at the 17 with both kinds | klrw, referee's `R08_compareH.py` |
| `G` exists and is unique (complete ansatz) | 17 non-degenerate words with a colour three times. **In general unique only up to null-homotopic maps**: of the 491 classes, 281 solved, all with chain maps modulo null-homotopic ones of dimension 1, 253 unique outright (e.g. `12212`: 16 chain maps, 15 null-homotopic; `122122`: 701 / 700) | klrw, 06 §7.1; 11 §§2.2–2.3 |
| Division with `H⁺` at the first cyclic step is exact | 5 cyclic 7-strand cases (06); all 8 length-7 classes, with quotient `N_T` (11 §4.1); 35 of the 44 length-8 cases above (11 §4.3) and 68 of the 78 words of length 7–8 with cycle-free prefix of 08's systematic lists (all 37 in which the last colour occurs at most three times; with 08's variant `H⁺'`, Def. 8.3: 75 of 78); 13 of the 15 `A_2` words of length 9 that were run (9 of them with non-unique `N_T^mon`, of which 7 give the G-representative; exceptions `112212212`, `112221212`, both with four earlier slots of the last colour; counts corrected in 08 after R08_11 §E.1); the threshold pieces of `sl_8 ω_4`, `D_6` and the B-pieces; **not** the three E-type N-pieces (3 components each); not one step later (`12211221`) | klrw, 06 §8; 08 §8; 11 §§4.1–4.4 |
| First cyclic step, `h` and `F` solved together with `F ≡ F_T mod (r)³` (a linear problem): `F` unique (`= N_T`); the ℓ¹-minimal `h` is `H⁺`; with formula H alone no `F` exists in 3 classes | the 8 cyclic classes of length 7 | klrw, 11 §4.2 |
| Dot-free completion `δ₀ + δ₁ + ε` (`ε` dot-free, in `(r)²`) of a cyclic word | exists only for `1221122`, `2112211`, `2132213` among the 8 cyclic classes of length 7 (unique there), and for 3 of the 16 cyclic `A_2` classes of length 8; **none** at the minuscule thresholds (closed pieces of `sl_8 ω_4` 15, `D_6` 13, `E_6 ω_1`, `E_6 ω_6` 14, `E_7` 15; non-existence on a closed piece is global, 08 §2.2); the obstruction is always at `r³` | klrw, 08 §3 |
| Normal form `N_T^mon` (08 §1.1: `d ≡` tree formula mod `(r)³`, arbitrary monotone dotted terms from `r³` on) exists, contains every tree term, and is unique iff the word has no pure pair-4-cycle (kernel 1 otherwise) | existence: every case tested (08: ≈ 300 full cubes and pieces); the uniqueness criterion: all 28 cases of length 7, the 117 systematic classes of length 7–8 with red = first letter, 121 earlier length-8 cases; unique on the 8 minimal threshold pieces and the 255-vertex `D_6` piece. From length 9 on further gauges without pair-4-cycles (`111212112`: kernel 4); one slot beyond every threshold a pure pair-4-cycle appears (03 Lemma 2.4). Stored data fixed by the gauge condition G (fewest terms) | klrw, 08 §§4, 10, 11 |
| Where `d_F` (dot-free) exists, `d_F = (1+h)N_T(1+h)^{−1}` with a unique two-term dot-free monotone `h` | the 3 classes of length 7 | klrw, 08 §5 |
| Leading dotted part of the cyclic terms of `N_T` for a configuration whose link graph is a 4-cycle through the mover (08 Prop. 6.2: spanning-tree sum; dots `x_a + x_b` on source/sink pairs, none on in-between pairs, `x_j` on the mover) | 576 components (186 files) and 489 further components (153 files), no exception | klrw, 08 §§6, 10 |
| Term generator "tree formula + `NOTES.md` §6 single-cycle element + rule H" `= N_T` | exact at length 7 (8 classes), on the 8 minimal threshold pieces, at 72/72 targeted vertices of the `sl_8 ω_4` threshold; **fails** at 6/12 targeted vertices of `D_6`, 10–12/16 of `E_6`, `E_7`, and on 51 of 89 length-8 words (four missing families, 08 §7) | klrw, 08 §§6–7 |
| After a cyclic step: the transport of the tree terms alone fails exactly when the prefix has a cyclic configuration whose mover has the colour of the new slot; the term-by-term transport of the whole prefix differential fails (rank defect 1, also as a span with free coefficients) | 14 cases; `12211221` (prefix in the gauge `N_T` or `d_F`) | klrw, 11 §§4.7–4.8 |
| The recursion of 13 §6 (section 4): every division exact, `d² = 0`, quotient in the `N_T^mon` family (no non-tree term of `r`-degree ≤ 2, monotone) and equal to 08's stored `N_T^mon` modulo its kernel where stored | first cyclic step: 68/68 cubes, 15/15 pieces; second step: all 28 words `p·c` of 08 §11 (they include the 5 words of 11 §4.8) and the 4 minimal pieces one slot beyond the thresholds; third step: 69/72 words of length 9; length 10: 2/8; 74 of the 89 stored 08 pieces one or two slots beyond the thresholds (14 fail, 1 incomplete); the whole `sl_8 ω_4` poset (closed piece, 138 vertices); capped pieces of the whole `E_6 ω_1` poset (300 vertices) and of `E_7` up to slot 18 (150) pass; the whole `D_6` poset (capped) and `E_7` slot 20 fail | klrw, 13 §§3–4, 7 |
| Bad triples in cycle-free words need a colour four times, are shielded, and the element is word-independent | cycle-free words of length ≤ 9 (`A_3`), ≤ 8 (`D_4`): 552 terms; none in any cycle-free minuscule ideal of `A_7…A_9 ω_4`, `A_10 ω_3`, `D_5…D_8` spinors, `E_6 ω_1`, `E_7 ω_7` | klrw/Python, 01 §B.5–6 |
| `E_6`, `E_7` (Theorem E): 3 of 27, resp. 22 of 56 ideals cyclic; unique minimal cyclic ideal of 14, resp. 15 slots; `μ_c = −ω_4 + ω_5` (`E_6 ω_1`), `ω_3 − ω_4` (`E_6 ω_6`), `ω_3 − ω_4 + ω_7` (`E_7`); non-cyclic ⇒ multiplicities ≤ 3; at `I_c` one minimal configuration of pattern B, one of N, none of T; the 13-slot `E_6` ideal is not cyclic | all ideals, no bound on pairs, three methods + referee | Python, 03 §5, R03 |
| Deodhar ⇔ non-cyclic; type E mismatch | half-spin `D_6…D_9`; `E_6`: 4 non-Deodhar vs 3 cyclic, `E_7`: 25 vs 22 | Python, 03 §7, R03 |
| `ω_1` I-brane = actual gluing (terms, signs up to gauge, coefficients; Ext one-dimensional per step) | `sl_2 … sl_7`; `sl_7` (`glue/data/A6_w1.json`: 448 projectives, 2688 terms) computed for R02 | klrw, 02 §11, R02 G1 |
| Gluing `ω_2`, `D_4`: Ext one-dimensional per step, integral, polynomial after rescaling; chain-map and homotopy dimensions | `sl_4 ω_2`, `sl_5 ω_2`, `D_4 ω_1` | klrw, `GLUING.md` §1, §3 |
| The representative of a gluing step is **not** unique just because the moving colour occurs once | `sl_5 ω_2` step 4 (`p2`, colour 1 once): 70 chain maps, 69 null-homotopic | klrw, 09 §7(f) |
| Square picture (notation: section 2½, 09): after removing the `A → C` terms by a homotopy (needed at `D_4` step 1 only), the gluing component is `G_AB + G_BC + G_BB` with `G_AB : a → b''`, `G_BC : b' → c` anti-chain maps and `G_BB` the homotopy making the square of the four moves of `p` commute; each vertical edge is unique up to homotopy and a scalar | all 6 steps of `sl_4 ω_2`, all 8 of `D_4 ω_1` | klrw, 09 §1 |
| Coefficient rule `λe_X = μe_Y` (09 Thm. 2.1; its monomial part is 09 Prop. 2.2, section 2½) | every adjacent step of the dumps `sl_2 … sl_7 ω_1`, `sl_4 ω_2`, `sl_5 ω_2`, `D_4 ω_1`: 47 of 47 (09 first said 48; corrected after R09_12, which reran the log identically), and 6 of 6 for the `l¹` dump `A3_w2__l1` | Python, 09 §2; R09_12 §F.1 |
| Degree identity of 09 Prop. 2.2 (`deg ρ^X + deg m^X_p − deg e_X = deg ρ^Y + deg m^Y_p − deg e_Y = deg x_p`) and the constancy of `Δ_J − Δ_{J'}` at random vertices (09 Lemma 2.4) | 263 of 263 adjacent steps: `D_6 ω_1` 12, `D_5 ω_5` 20, `sl_6 ω_3` 30, `sl_7 ω_2` 30, `E_6 ω_1` 36, `E_6 ω_6` 36, `E_7 ω_7` 84, `sl_8 ω_1` 7, `D_4 ω_1` 8 (tree-formula envelopes); negative control (drop `r_c^{2N}`) detected | klrw grading, referee's script `R09_degrees.py` (R09_12 §B.1) |
| 09 Thm. 7.1 with the corrected signs (section 2½): the components of (a), the anti-chain blocks `σρ^X`, `σ'ρ^Y`, the bigons (c) as explicit polynomials, `F^XG_AB + G_BCF^Y = τ(λP_X − μP_Y)`, the twisted identity a chain map, and `D² = 0` with the homotopies of Cor. 11.2 | 34 of 34 unique-colour steps, all vertices: `sl_4 ω_2` 4, `sl_5 ω_1` 4, `D_4 ω_1` 4, `sl_5 ω_2` 6 (also with random chains), `sl_6 ω_2` 8, `D_4 ω_3` 4, `D_5 ω_1` 4 (6 of them with a repeated colour in a block); the old sign `(−1)^{|U|}ρ^Y` fails at exactly the 33 steps with `K' ≠ ∅`; flipping one (iii) sign detected at every step | direct composition, `checks/F09_thm71.py` (post-referee); the referee's `R09_signs71.py` on `sl_4 ω_2`, `D_4 ω_1`, `sl_5 ω_1` |
| Edges of the square are renormalised intertwiners: `Nat_e = ζR_e + (dh − hd)` has a polynomial solution, and the true edge is `≃ α_eR_e` (`α = λ, μ, ±1`); `E_X := F^XG_AB ≃ λe_Xx_p`, `E_Y ≃ −μe_Yx_p`, neither null-homotopic | 56 edges, resp. 14 steps (`sl_4 ω_2`, `D_4 ω_1`) | klrw, 09 §§4–5 |
| Between non-adjacent envelopes every anti-chain map of the degree of `D` is null-homotopic, so the higher components are fixed up to gauge by the adjacent ones | 33 pairs (`sl_4 ω_2` 9, `D_4 ω_1` 20, `sl_5 ω_2` 4) | klrw, 09 §6 |
| Intertwiner square (09 Def. 8.3) closes, i.e. relation (8.2) holds in the labelled polynomial ring | with the factors `ζζ'`: at all steps except the four extreme steps of `sl_5 ω_2` and `D_4 ω_1` whose block containing the twin of `p` contains a second twin pair (37 of 41: 1+2+3+4+5 steps of `sl_2 … sl_6 ω_1`, 6/6 `sl_4 ω_2`, 10/12 `sl_5 ω_2`, 6/8 `D_4 ω_1`, log `09_logs/phi_model.log`; 09 first said 34 of 38, corrected after R09_12); with the squared discriminant `D` of the other twin pairs also at the four failing steps, i.e. 41 of 41 | Gröbner bases, 09 §§8.2–8.3 |
| Normal form N (10 Def. 5.2: no strand crosses a red strand from right to left, and a label exchange of a same-coloured pair may be carried by a crossing linker — an element between the two of adjacent colour — only if the innermost free linker is among the crossing ones) exists and is unique | `sl_4 ω_2` all steps (full gluing); `D_4 ω_1` all 7 steps (full gluing, all orders); `sl_5 ω_2` all 9 steps (step-local, first order); `D_4 ω_3` (step-local, without dump). The opposite convention Xout5 has no representative at `D_4 ω_1` steps 1, 7 and `D_4 ω_3` steps 1, 7 (klrw- and tree-built envelopes; step 1 is the first gluing step) and is discarded (10 §9 first called the two conventions "equally good"; corrected after R09_12 §F.5) | klrw, 10 §§5, 7, 12.5 |
| In N, `σ` = mirror ∘ transpose maps the `sl_4 ω_2` cup brane to itself | 452 components, ratios ±1, a vertex-sign coboundary | klrw, 10 §3 |
| Rules for the terms of N (10 §8): 8.1 ((i), (ii) at every source) 34 of 34 components (10 first said 32 and 31; corrected after R09_12); 8.3 (second-order `ω_1` pattern) 10/10; 8.4 (X(b)) 464 source checks; 8.5 (X(y)) on the right side only; 8.2 ((iii q)) fails when pairs interact (192 of 2312 source checks) | `sl_4 ω_2`, `D_4 ω_1` full; `sl_5 ω_2`, `D_4 ω_3` step-local | klrw, 10 §12.7 |
| 12 Rule 2.1 (unique moving colour, closed signs; section 2½) satisfies `D² = 0` by direct composition | 56 of 56 unique-colour steps in nine cases (`sl_4 ω_2`, `sl_5 ω_2`, `D_4 ω_1`, `D_4 ω_3`, `D_5 ω_1`, `sl_6 ω_2` at all vertices, `sl_7 ω_2`, `sl_6 ω_3`, `D_5 ω_5` at sampled vertices); not null-homotopic by the `H_0` criterion at the 30 steps of the first six cases (a degree statement: the span is empty, R09_12); `= N` on all 18 data components, including the two `sl_5 ω_2` steps where 09's generator failed (a sign problem only). *Independently (referee's own implementation from the text):* all Theorem-2.3 steps of `D_6 ω_1` (4, all 1024 sources; also random chains), `D_7 ω_1` (4, 200 sampled), `sl_8 ω_1` (7, all 128), `sl_7 ω_2` (4, all 1024; random chains 300 sampled), `sl_8 ω_2` (4, 256 sampled), negative controls detected; and, outside Theorem 2.3 (12 Conj. 6.1), 28 of 28 unique-colour steps with a repeated colour in a block: `D_6 ω_6` 8 (150 sampled each), `sl_7 ω_3` 20 (120 sampled each) | direct composition, 12 §§2, 4, 6.5; `R09_rule21.py`, R09_12 §B.3 |
| 12's σ-symmetric generator for a repeated moving colour (12 §6) | `= N` on 34 of the 35 adjacent data components (exception: `sl_5 ω_2` `S_9 → S_8` with the data's type-II chain); under 12's hypotheses (H1), (H2) 64 of 68 steps pass (the 4 failures: `D_5 ω_5`), outside them 0 of 20; with these first-order maps and N's higher components the whole `sl_4 ω_2` and `D_4 ω_1` branes satisfy `D² = 0` | direct composition, 12 §§3–6 |
| 14 Prop. 1.1 (section 2½) in action: a true first-order component (`G_AC = 0`) splits through `Kos(x_p)`. `F^XG_AB ≃ c·x_pι`, with `H` unique in the normal-form ansatz `b' → b''`, `c = ±λe_X`; the revised Koszul clause holds (`χ_1` chain, `χ_2` anti-chain, `χ_1χ_2 = G`); the literal cone `d + d + fι` has `D² ≠ 0` | 8 components, 5 new against the referee's (`sl_5 ω_2` steps 3, 6, 9, `S_9→S_8` data chain; `sl_6 ω_2` steps 5, 11; `D_4 ω_1` `S_2→S_1`, `D_4 ω_3` `S_7→S_6`); the referee's own implementation at 12 (incl. the failing steps `D_5 ω_1` step 0, `sl_6 ω_2` step 0 of 12) | klrw, `F14_prop11.py` (post-referee); R14_15 §E.2 |
| 14 Prop. 2.1, the exact natural identity `(ζΨ)F + [d_L, Ψh] = P` on `C_L`, with negative controls | `2312`, `3423412`, `12354321` (14); independently 7 words not used in 14, incl. the two-twin word `345234123` (`124321`, `342312`, `324123`, `45342312`, `43523124`, `34523124`) | klrw, 14 §2; R14_15 §B.1 |
| Rightward edges by division (14 Def. 3.2; one twin `a`, free linker `z`, `k = −r_c(−1)^{#{i∈I:i>z}}`[hand-over `(a m)`, `z` raised]): `Ψ − d_Lk + kd_R` is divisible by `ζ'` at every source, `R` anti-chain | **68 of 70** one-twin stack words (left and right stacks of all steps, 12's chains) of `sl_4 ω_2`, `sl_5 ω_2`, `D_4 ω_1`, `D_4 ω_3`, `sl_6 ω_2`, `D_5 ω_1`, `sl_6 ω_3`, `D_5 ω_5`, for every free linker; the 2 others have no free linker (`D_5 ω_5` step 0 right stack, step 19 left); negative control detected; the referee's reruns (4 cases) identical. With the innermost free linker `μR` = 12's `G_BC` term by term at 25 of the 34 one-twin right stacks (at the other 9, 12 uses a linker with an inner twin) | klrw, 14 §3.3; R14_15 §E.4 |
| Where the edge division fails | two twins: no `k` in the complete ansatz at the non-minuscule `2132132`; no anti-chain edge with `(ii)` in the structured ansatz at `sl_6 ω_3` step 0 (12's `G_BC` there is in that ansatz, hence not anti-chain: 16 of 24 sampled sources); one twin, no free linker (`D_5 ω_5` step 0); the complete-ansatz run at `sl_6 ω_3` step 0 timed out | klrw, 14 §3.4 |
| `RF ≃ ±(e x_m + c_0)` on `C_L` with `c_0` not null-homotopic (complete ansatz of the degree); the Y datum exists exactly with 12's normalisation | `124321` (`D_4 ω_1` step 0); `324123` (`D_4 ω_3` step 0, the referee's rerun). Not a general fact | klrw, 14 §4.1; R14_15 §B.1 |
| Closed formula for 12's normalisation monomials `λ, μ` (14 Prop. 4.2: expansion of `c_0` in the renormalised bigons `Q_j`) | **110 of 114** steps: `sl_4 ω_2` 6/6, `sl_5 ω_2` 12/12, `D_4 ω_1` 8/8, `D_4 ω_3` 8/8, `sl_6 ω_2` 20/20, `sl_6 ω_3` 30/30, `D_5 ω_1` 8/10, `D_5 ω_5` 18/20. The 4 others are failing steps of 12, where 12's monomial has one extra `t`; at `D_5 ω_1` step 0 the smaller predicted one is realised. The referee's reruns (4 cases) are identical | klrw, 14 §4.3; R14_15 §E.4 |
| 12's (iii) coefficients at the base vertex = the expansion coefficients `±μγ_q` | 98 of 130 (four cases), the other 32 in four explained classes | klrw, 14 Obs. 4.3 |
| The Y part `M·(R_div, H)` exists, with the division edge and `H` in a small structured ansatz | at the failing steps of 12 `D_5 ω_1` step 0 (also with the smaller predicted `M`) and `sl_6 ω_2` step 0; complete ansatz at `D_4 ω_1` step 0 | klrw, 14 §4.4 |
| Normal form N (10 Def. 5.2) at first order: exists (exact, direct composition at every source), kernel 0 (mod `p`, hence over ℚ), not null-homotopic (exact `H_0` test; the span at `∅` empty at 122 of the 123 records), hence unique in 10's sense (15 Lemma 1.2′) | 123 first-order records = **109 distinct components** (step × chains) in 15's data: all steps of `sl_5 ω_2`, `sl_6 ω_2` (12's chains), whole-brane first orders of `sl_4 ω_2`, `sl_5 ω_2` (two chain choices), `sl_6 ω_2`, `D_4 ω_1`, `D_4 ω_3`, `D_5 ω_1`, and the failing steps of 12 (`sl_6 ω_3` steps 0, 1, 2; `D_5 ω_1` step 0; `D_5 ω_5` steps 2, 3, 16, 17, step 1 on a piece; `sl_7 ω_2` steps 0, 24, 28, 29). At `sl_6 ω_3` step 0, `D_5 ω_5` step 1: among maps with ≤ 4 dots per term. Every data file re-verified by 15's loader (rerun after R14_15) and 13 files by the referee | klrw, 15 §§1–2, `F14_h0.py`, `F14_count.py`; R14_15 §E.1 |
| **No N at `D_5 ω_5` step 0:** on the piece of the 56 sources with ≤ 2 elements up (closed under `d`, so global), no anti-chain map in `M_N` with `(i)(∅) ≠ 0`; the `H_0` span at `∅` is empty, so `(i)(∅)` is a homotopy invariant | 12's chains; the degree of `λ` and the enlargements `×r_5, u_5, r_3, t_5_3, r_3r_5t_5_3t_3_5u_5`; up to 8 dots; the linker conventions `in,src` (Xin5), `in,src,avail`, `in,sigma`, `out,src`, `out,sigma`: each **inconsistent over ℚ**, with a re-verified certificate of 2–3 rows. Strand-monotone alone: an exact 21-dimensional family, in which 2 Xin5-violating coordinates are rigid. Independently by the referee (own enumeration and solver) | klrw, 15 §2, `F14_d5w5_rerun.py`; R14_15 §E.3 |
| 15's Rule A (attached swaps, with the degree filter) and Rule M3, added to 12's σ-generator: generator `= N` term by term, or `D² = 0` | `= N` at 8 components not used for fitting (`D_5 ω_5` s2, s3, s16, s17; `sl_6 ω_2` s2, s3; `sl_5 ω_2` s0; `sl_7 ω_2` s0, 5676 terms, 750 attached); `D² = 0` at `sl_7 ω_2` s2, s3 and on `D_6 ω_1` (12/12, sampled); **independently** (the referee's implementation from the text): `sl_8 ω_2` s9, s5, `sl_7 ω_3` s16, s11 at all 4096 sources, `sl_8 ω_2` s0, s15 sampled, negative controls detected. Fails: type II at the own pair, multiplicity 3 with non-consecutive exchanges, `sl_6 ω_2` s19, `sl_7 ω_2` s24, 28, 29, `D_5 ω_5` s0, 1, 18, 19, `E_6 ω_1` s0–10 (sampled) | klrw, 15 §4; R14_15 §§B.2(d), E.6 |
| Whole branes in N, all orders (Massey equation exact at every source) | `sl_4 ω_2`, `D_4 ω_1`, `D_4 ω_3`, `D_5 ω_1` (every component unique; support = root pairs); `sl_5 ω_2` (two chain choices), `sl_6 ω_2` (78 non-zero components). 10's Rule 8.3 holds on the five branes it was tested on | klrw, 15 §5 |
| Higher components of N, exact over ℚ in all seven linker conventions (stored lower components): **not unique** (Xin5 kernel 1 at `sl_5 ω_2` `7→4` dump chains, `6→2` canonical; kernels independent of the lower components), **not existing** in Xin5 (`4→0` dump, `3→0`, `9→6`, `9→7` canonical; `sl_6 ω_2` `2→0` in every linker convention, a 5-dimensional `mono` family) | all higher components of both `sl_5 ω_2` branes and `sl_6 ω_2` `S_2→S_0`; the other `sl_6 ω_2` components mod `p` only | klrw, 15 §5.3, `F14_massey_exact.py`; R14_15 §E.5 |
| Non-root higher components in N are non-zero **at order 2** (forced: unique, with non-zero right-hand side from the unique first-order N) | `sl_5 ω_2`: `8→5` (dump), `4→1`, `8→4` (canonical); `sl_6 ω_2`: `4→1`, `7→3`, `9→4`, `12→7`, `13→9` (mod `p`). At order 4 (`sl_5 ω_2`) they depend on choices in non-unique lower components | klrw, 15 §5 |
| *16 (refereed, R16).* The true first-order components split through one-stack data (converse of 14 Prop. 1.1): no `G_AC`, no mixed and no `G_BB` term moving `p` alone; tensor structure with the Koszul sign of the far block; the 166 one-stack data (Y and X) satisfy their equations on the one-stack cube | 83 components with `p` outermost (19 others skipped) of `sl_4 ω_2`, `sl_5 ω_2`, `D_4 ω_1`, `D_4 ω_3`, `D_5 ω_1`, `sl_6 ω_2`, `sl_6 ω_3`, `D_5 ω_5`, `sl_7 ω_2`: **64 571** classified klrw terms (AB 11 002, BC 11 195, BB^X 20 922, BB^Y 21 452; the first version's "72 607" was wrong). *Independently:* the referee's recount from the JSON alone (0 not split; same AB, BC) | klrw, 16 §2; R16 §D.1 |
| *16.* Dot-lemma criterion (16 Prop. 1.4): `f·id` is null-homotopic over `ℚ[r,t,u]` iff every coefficient `γ_j` of `f = Σγ_jQ_j` is a polynomial (complete homogeneous ansatz) | **160** distinct tests on 9 words (`sl_4`, `D_4`, `sl_5`, `D_4 ω_3`, `D_5` with a prefix twin pair), 27 of them decided by degree alone (the first version counted 163 lines, with 3 duplicates). *Independently:* the referee's own solver, 143 of 143 on 5 new prefixes (`E_6 ω_1` ×2, `D_6 ω_6`, `sl_8 ω_3`, `sl_9 ω_2`; 20 decided by degree); 18's own implementation, 16 words, sharp at 18 of 18 controls `μ/v`. The "if" half is proved for multiplicity-free prefixes (18 Prop. 4.1; refereed in R18, Tier 1, section 2.9) | klrw, 16 §1; R16 §D.4; 18 Comp. 4.2 |
| *16.* **Rule D** (16 §3.1: the division homotopy `H_div` on `C_L` for one twin — four primary terms D1–D4, dot completion (A1), attached swaps (A2) on the (A1)-children only, `e` the `x_m`-coefficient of `Q`): (Div) exact at every source | 25 of 25 one-twin Y words of 16's test set (19 not used for fitting; incl. the failing steps of 12 with the data chains) and 46 further words of `D_6 ω_1`, `sl_7 ω_3`, `sl_8 ω_2`. *Independently:* the referee's implementation from the text (with the two repairs of R16) equals 16's code term by term at every source of the 25; **13 new words** chosen by the referee (`E_6 ω_1` ×3, `E_6 ω_6`, `D_6 ω_6` ×4, `D_7 ω_1`, `sl_8 ω_3` ×2, `sl_9 ω_2` ×2; ≤ 10 letters, ≤ 4 interlacings) and the 3 default-chain words of the failing steps (`43523412`, `43523124`, `5645342312`) exact, every sign flip detected; a second reimplementation from the revised text by a separate reader (F16) equals 16's code at every source of the 25 + 13 words. Read literally, the first version's text failed (with 14's `e`: 8 of 8 sources of `2132`; with (A2) on all terms: 9 of the 25 words) | klrw, 16 §3.1; R16 §§B.3, D.2, D.7; `F16_fresh_cmp.py` |
| *16.* σ on one stack (mirror ∘ transpose): `σ(d) = εdε`, the division edge σ-self-dual, **Rule X′** `H^X_div := εσ(H_div)ε` satisfies (Div)_X (16's Rule X proper only 11 of 18, failing on interlaced X words) | 40 of 40 one-twin words of the test set. *Independently* (R16): 25 + 13 words (incl. the 13 new ones): all four statements, σ an anti-automorphism on products of components, and the closed form `ε(I) = (−1)^{Σ_{i∈I}(m−i+N_i)}` (38/38; proved by hand for the `δ₀` terms only); the two-twin edge of `345234123` σ-self-dual at 256/256 | klrw, 16 §3.2′; R16 §§B.3, D.5, D.8 |
| *16, 18.* The identity **(Θ)** `F H^Y_div + H^X_div F = e·h` (`C_R → C_L`, 16's Rule D and Rule X′, 11's transport row `h`), equivalently `Z = e·h` (18) — needed for 16's recursion at twin slots with `γ_n ≠ 0` (section 2½, 16 Lemma 3.3(d)), and the last part of (Div*) (C10) | the referee (R16 §E): at every source of `C_R` of **41 words** (the 25 test words, the 13 new words, the 3 default-chain words; directly on 9, on all via the equivalent `Ξ = ζ(Θ − e·h) = 0`), opposite sign fails at half of the sources; 18: 13 words (9 of them not among the 41: `2312`, `32412`, `324123`, `213243`, `5645`, `564534`, `5645324`, `1234654`, `12346543`), `H^X_div` negated or 0 fails at 16/16; in all, 50 words | klrw, 16 §3.4; R16 §E; 18 §4.3 (`zeh.log`) |
| *16.* Solver-free full one-stack data (edge + homotopy with the least normalisation; dot lemma by 16's recursion with the 2-cell `−ζ^{-1}(hA + Bh)` at every twin slot) | 106 of 106 `N ≤ 1` problems of the test set, with **50 twin levels, 35 of them with `γ_n ≠ 0`** (there the success is evidence for (Θ), not a use of 16 Lemma 3.3; R16 checked `g_a = −γ_ne` at all 50); 73 of 73 words with multiplicity-free prefix by the simpler Koszul formula. *Independently* (R16): the default-chain words `43523124` (128 sources) and `5645342312` (512) | klrw, 16 §§3.3–3.4; R16 §§D.3, D.7 |
| *16.* The generator in 12's two-stack envelopes, solver-free (`G = (−1)^{N_X+N_Y}λ(R^X, H^X) + μ(R^Y, H^Y)`): `D² = 0` by direct composition (12's `check_all`), `H_0` non-trivial, negative controls | whole steps at all sources: `sl_4 ω_2` 6/6, `sl_5 ω_2` 12/12 (+ `S_9→S_8` with the data's type-II chain), `D_4 ω_1` 8/8, `D_4 ω_3` 8/8, `D_5 ω_1` 10/10, `sl_6 ω_2` 20/20 — including the failing steps 1–4 of 12 §7; `sl_6 ω_3` step 2 on 64 sampled sources. Not run (memory): `D_5 ω_5` step 3, `sl_7 ω_2` step 0. Outside the scope: `N ≥ 2`, no free linker, prefix slots with two earlier twins (`D_5 ω_5` steps 0, 19; `sl_7 ω_3` steps 1, 3, 53, 57). *Independently:* the referee's reruns of 4 cases identical; Rule X instead of X′ fails at 12/64 (new control) | klrw, 16 §§3.5–3.6; R16 §D.6 |
| *16.* Higher components, shapes only (coefficients not compared): `A→C` terms in every root higher component (108), in none of the 3 non-root order-2 components of `sl_5 ω_2`; 6 of the 8 order-2 non-root components (`sl_5 ω_2` 3, `sl_6 ω_2` 5) consist of terms of the shape of the linker-gauge homotopy of one edge, 2 only partly (≈ 26 % of the terms of root components have that shape too). The interpretations of 16 §4 are conjectural (R16) | stored branes of 15 | Python on 15's data, 16 §4; R16 §B.5 |
| *16.* At the two-twin step `sl_6 ω_3` step 0 (`345234123`) the **stored representative** `G_BC/μ₀` of the edge is not polynomial (144 of 528 coefficients; `435234123`: 15 of 66; the missing factors are the colour-4 part of `μ₀`). A statement about that representative, not about the homotopy class (R16) | 2 words | klrw, 16 §5; R16 §B.5 |
| *18 (refereed, R18).* Ingredients of 18 Theorem 2.8 (edge by exact division; the bracket = basis braid; Koszul homotopies; division in the intertwiner world; `κ_z` intertwines `G'` exactly), for every free linker; non-free linkers fail | all one-twin stack words of `sl_7 ω_2` (20 words, 28 pairs (word, free linker)), `D_6 ω_1` (8, 10), `D_4 ω_3` (4, 6); non-free linkers fail at 12/12, 6/6, 2/2. *Independently* (R18, own code): 12 further words incl. linked prefix pairs, non-minuscule (M2) words, `21342` with three linkers | klrw, 18 §2.5; R18 §D |
| *18.* (Div) on both sides in the complete ansatz (existence of `H_div`, independent of Rule D); 18 Prop. 3.1 corrected (the round-1 form fails at every source of `2132`, `2312`, `124321`); (Div*) for 16's data on the family F1 (one twin, otherwise multiplicity-free prefix) | 17 words; 5 words; all 26 F1 stack words of `sl_4 ω_2 … sl_7 ω_2`, `D_4 ω_1`, `D_4 ω_3`, `D_5 ω_1`; R18: (Div*) solvable in the complete ansatz on 5 further F1 words (`D_4 ω_4`, `sl_8 ω_2` ×2, `D_5 ω_5`, `E_6 ω_1`), degree forces `c = 0`. Coverage (corrected after R18, R4): gluing map proved (both stack words in {A, C}) at 4, 6, 6, 6, 4, 4, 4 steps of these seven cases (round 3: 4 each), proved given (Div)_X/(Div)_Y in F1 — i.e. via 19 — at 6/6, 10/12, 12/20, 12/30, 6/8, 6/8, 6/10 | klrw, 18 §§3.5–3.6 (`l2_exist.log`, `prop31_corrected.log`, `div_F1.log`, `zeh_F1.log`, `coverage.log`); `R18_logs/divstar_F1.log`, `coverage.log`; `F18_logs/coverage.log` |
| *18, post-referee (proved in 18, refereed in R19; Tier 1, Theorem 25).* 06 Def. 6.2 factorises, `G(w) = diag(G'⊗1, 1⊗G')·Γ_H`, and (★) holds for Conjecture H's `h_H` (18 Prop. 3.0(b), proved there); `h_H` = 06's implementation; controls `h = −r_cÊ` alone and forest signs flipped | 43 one-twin (M2) words (incl. depth-3 trees, both grandchild orientations, two root children, 32 random words of `A_4`, `D_4`, `D_5`), 0 failures; controls fail on all 18 words with a pair linked to the root (R18 had 4 words) | klrw, `F18_factor.py` (`F18_logs/factor_small.log`); `R18_logs/factor.log` |
| *18 (R18 and post-referee).* Lemma 4.2's `Q + e·h` needs the pairing identity at `n`: on `21342` (`D_4` r2) and `12132` (`A_3` r2) `Q + e·h` fails at 16/32 sources, `Q + (δQ)·h` holds at 0/32; the class-C dot lemma with the Koszul `K = Σ_{j≠b}νγ_jY_j` on the tree cube (18 Cor. 4.6′); `R^X(∅→{p})` = bare move (18 Remark 6.2) | 2 words; 16 class-C words (all of 18's table and 7 from `sl_6 ω_3`, `D_5 ω_5`, `sl_8 ω_2`), controls fail at every vertex; 13 words, every free linker (non-free fail) | klrw, `F18_star.py`, `F18_classC.py`, `F18_prop61.py`; `R18_logs/star_21342.log` |
| *19 (proved there; refereed in R19; Tier 1, Theorem 28).* (Div*) in F1 with 16's Rule D, Rule X, `c = 0` (19 Thm. 19.1): closed forms vs reference code, dictionary, weight table, proof model without the algebra (derives the contributions from the label positions), the 98 local identities symbolically (`19_local.py`: arithmetic only, with the contributions as transcribed from the text, R19 C6), and the assembled `[D, 𝔨] = Q̃` in the KLRW algebra. *Independently* (R19, own code, only `06_lib`'s primitives): the assembled identity at every vertex of **15 new words**, a symbolic proof model with generic symbols and spectators adjacent to the linkers (79 cells, exactly the text's), Lemmas 2.3, 2.5 directly in the algebra, Rule X′ = Rule X with an own σ (`σ(d) = εdε`, `σ(R) = εRε`) | 45 / 49 / 33 F1 words (`sl_4…sl_8 ω_2`, `D_4…D_7 ω_1`, `D_4 ω_3`, `E_6 ω_1/ω_6`, `D_6 ω_6`, `sl_8 ω_3`); every sign control fails. R19: `sl_7 ω_3` ×6, `sl_9 ω_2` ×2, `E_7 ω_7` ×2, `D_8 ω_1` ×2 (9 strands), non-minuscule (H) words `63243`, `632453`, `234153`; model at 64 resp. 128 sources; dictionary on 5 new words; σ on 18 words; every control (each of D1–D4, X1–X4 flipped, `R₁` or `(δQ)h` dropped) fails at every word | klrw and Python, 19 §8 (`19_logs/`); R19 §D (`R19_logs/`) |
| *19, beyond its hypotheses (R19; computed only).* Theorem 19.1 on words violating the first version's (H)(ii) for `z'`: exact; with three linkers ((H)(i) violated) (b), (c) fail in every state, (d) in 5 of 8; Remark 2.4′ (19): the edge `R^ψ + R₁` with `λ` replaced by `δP_a`, for F1 words with a free linker, exact (`R^ψ` alone fails) | (ii): `42132`, `21432` (A_4 r2), `12342` (D_4 r4), `42312` (A_4 r2, only the outer linker free); (i): `21342` (D_4 r2); Remark 2.4′: `12342` (D_4 r2), `21342`, `42312`, `123452` (D_5 r2), `1231` (A_3 r1) | klrw, `R19_violate.py`, `R19_edge_general.py` (`R19_logs/violate.log`, `violate2.log`, `edge_general.log`) |
| *18, R19 (independent).* 18 Prop. 3.0(b) — all three blocks of `G = E·Γ_H` — and (★) for `h_H` at every source (own 06 Def. 6.2 and own `h_H`, equal to 06's `step_formula_row`); 06 Conjecture H at every twin slot (18 Cor. 3.0′) | 8 new random (M2) words: `3125312`, `2453423`, `32513421` (A_5), `4231213`, `1325352` (D_5), `54324263` (E_6), `61463545`, `32436426` (D_6); controls fail at 8–48 sources. Conjecture H: `4231213` (3 twin slots), `3243642`, `1213243`, `21321`, `3456345`, `4512345` | klrw, `R19_prop30.py`, `R19_conjH.py` (`R19_logs/prop30.log`, `conjH.log`) |
| *17 (not refereed).* Normalisation of the rightward edge when `m` has `N ≥ 2` twins or no free linker (17 Conjecture N): the bare coefficients of anti-chain edges are the monomial ideal generated by `ν_z = e_z/t_{c(z),c}`, `z` a linker of the consecutive arc with **one** twin; tested: `ν = 1` not solvable, every predicted `ν_z` solvable, no single-variable divisor `ν_z/v` solvable (closed subsystem `|I| ≤ 1`, exact over ℚ) | 90 minuscule-type words, all bijections: `A_5` length 9 `N = 2` (42), `D_5` length 9 `N = 2` (24), `D_5` length 10 `N = 1` without free linker (24), each 90/90; exhaustive scans: `D_5 ω_5` step 0 (`r_3²t_32t_34` the only minimal one of 2380 monomials), `sl_6 ω_3` step 0 (`r_4²t_43t_45`, `r_2²t_21t_23` the only minimal ones of 1820). Actual stack words (monotone ansatz): predicted generators solvable at `sl_6 ω_3` 2/2, `D_5 ω_5` 4/4, `sl_7 ω_3` 8/8, `D_6 ω_6` 20/22, `E_6 ω_1` 16/20 (`ν = 1` fails at all 56); **failures:** `N = 3` (4 words), nested arcs (2 `E_6` words; the recursive Conjecture N′ fits both, one of them fitted), arcs whose linkers all have two twins (4 words, no prediction); a linker with two twins never gives a generator (0 of 22) | klrw, 17 §§1.3, 2.3 (`17_h0scan.py`, `17_campaign.py`) |
| *17.* Existence by local lifting, any multiplicity (`17_lift.py`): the edge with bare coefficient `ν`, the division homotopy `k` (`νΨ = ζ'R + d_Lk − kd_R`) and `H`, each re-checked by direct composition at every source | `D_5 ω_5` step 0 (`ν = r_3²t_32t_34`: `R` 800 terms 512/512, `k` 704 terms 512/512); `sl_6 ω_3` step 0 (both generators: `R` 528 terms 256/256, `k` 1182 resp. 1406 terms); the stored true edge of `sl_6 ω_3` step 0 equals `−r_2²t_21t_23·R_{ν=r_4²t_43t_45}` at all 256 sources, and the two generators give homotopic edges; full lifts on 16 minuscule-type words and `R` at `D_6 ω_6` step 6 R (4224 terms, 2048/2048); `R̃F ≃ νQ` ((Div) with the normalisation) at the two steps, 512/512 and 256/256, control `νQ → νe x_m` fails | klrw, 17 §2 |
| *17.* Rule E (closed formula for the edge, 13 term types; `N ≤ 2`, non-nested; signs fitted across words): `d_LR + Rd_R = 0` at every source | `D_5` length 10 `N = 1`: 24/24 (12 not used in fitting); `D_5` length 9 `N = 2` 24/24 and `A_5` length 9 `N = 2` 42/42 (signs fitted on these 66); actual stack words ≤ 11 letters 28/28, 21 not used in fitting (`sl_7 ω_3`, `D_6 ω_6`, `E_6 ω_1`); equal to the lifted edge at `D_5 ω_5` step 0 (512/512), homotopic to the stored edge at `sl_6 ω_3` step 0; **fails** outside its scope: 12-letter words `sl_7 ω_3` step 59 L, `D_6 ω_6` step 6 R, 856 of 2048 sources | klrw, 17 §3 (`17_rule_e_formula.py`) |
| *17.* Ports to the two-stack envelopes (16's port, 12's `check_all`) | `sl_6 ω_3` step 0 (where 12's rule fails): `D² = 0` at 64 of 64 sampled sources (of 512), `H_0` non-trivial, controls detected. `D_5 ω_5` step 0 (where no N exists): one-stack Y-datum exact at 512/512, two-stack `D² = 0` at 12/12 sampled sources (of 1024), the other `s_X` fails; the `H_0` test did not complete (twice). So a gluing component outside 10's normal form exists there, on the sampled sources; its non-triviality is pending | klrw, 17 §4 |
| *20 (refereed in R20, revised).* With parameters 1 (= any non-zero parameter values = the Laurent ring, 20 Lemma 1.1): every one-stack cube is exact in degrees > 0, with `H_0` only at the class of `e_∅` (one-dimensional per state and simple over a field, free of rank one per state over the Laurent ring; dots acting by 0); the two-stack envelopes are exact in degrees > 0 where computed | one-stack: 46 stack words of `sl_4 ω_2`, `D_4 ω_1`, `D_4 ω_3`, `sl_5 ω_2` (both chain sets), all classes of states. Envelopes: **all envelopes at all classes** for `sl_4 ω_2` (6 × 54; reproduced by R20), `D_4 ω_1` (8 × 324, by R20; 20 had 240 sampled pairs), `D_4 ω_3` (8 × 324, by the fixer after R20, `F20_env.py`); **sampled** for `sl_5 ω_2` with the dump chains (200 of 3780 pairs); **not computed** for `sl_5 ω_2` with the canonical chains | Singular, exact over ℚ; Euler-characteristic control (R20, fixer); 20 §§1.2–1.3; `R20_env.py`, `F20_env.py` |
| *20.* **Over `ℚ[r,t,u]` the envelopes are not resolutions** (`H_1 ≠ 0`, torsion that dies with parameters 1): two stacks — `sl_4 ω_2` `S_1` at `e_∅`, a Tor class (`Tor_1^{R_pol}(H_0C(2), H_0C(213))`) annihilated by `u_2`, `dim H_1 = 1` in its multidegree, checked twice, and reproduced by R20 on an envelope built by hand; one stack — exactly the 16 of the 46 words tested that repeat a colour (e.g. `2132`, red 2; the repeated colour need not be the red one) | `sl_4 ω_2`: every envelope non-exact at some classes (`S_0` 12, `S_1` 8, `S_2`–`S_4` 5, `S_5` 4; reproduced by R20); `D_4 ω_1` 7 of 8, `sl_5 ω_2` 5 of 10 envelopes (sampled classes); one-stack: all 46 words, failing exactly for the 16 with a repeated colour | Singular and finite linear algebra (`20_counterexample.py`, `R20_counter.py`); 20 §§1.2–1.4 |
| *20.* Module maps: in the brane degree `Hom(Δ_k, Δ_m)` is one-dimensional exactly for adjacent pairs and incomparable squares and `0` otherwise, and on each square both path composites are non-zero. At every first-order record `G(∅ → ∅)` is one term `λρ_p`, a module map spanning that `Hom`. Over `ℚ[r,t,u]` the bare `ρ_p` is a module map at none of the 47 records, but not "never": at `sl_4 ω_2` `S_5→S_4`, `λ = 1` (R20). The least monomial `λ_min` making it one, decided at the vertex `{p}` alone and least among the divisors of `λ`, is 12's `λ` at 44 of 47 records. It is smaller at `D_5 ω_1` step 0 (`λ/t_32`) and `D_5 ω_5` steps 2, 17 (`λ/t_34`, `λ/t_35`), where it lifts to a chain map. *R20:* the ideal `{f ∈ ℚ[r,t,u] : fρ_p is a module map}` is **principal, `= (λ_min)`, over all of `ℚ[r,t,u]`** at 10 steps (`sl_4 ω_2` ×6, `sl_5 ω_2` s0, `D_5 ω_1` s0, `D_5 ω_5` s2, s17). At `D_5 ω_5` step 0 the module map exists and is unique up to scalar; **no chain-level map in 12's normalisation is known** (20's lift stopped; 17's component outside N: `D² = 0` at 12 of 12 sampled sources, `H_0` test not completed) | all ordered pairs of 5 branes (`sl_4 ω_2`, `D_4 ω_1`, `D_4 ω_3`, `sl_5 ω_2` with both chain sets), formal parameters and parameters 1 (reproduced by R20 for `sl_4 ω_2`, all 30 pairs); the 47 first-order records of 15's data (R20: 3 reproduced); `D_5 ω_5` step 0; `D_5 ω_1` partially | klrw, exact over ℚ; 20 §§2–3; `R20_first.py`, `R20_lambda.py` |
| *20.* The brane at module level: every ambiguity group (pairs of order ≥ 2) is 0 and every obstruction group is 0 except at the incomparable squares, where the module composite vanishes. So the brane is unique up to gauge and envelope rescaling **within the twisted complexes indexed by the order ideals, in the brane's degrees** (20 Prop. 7.1), and all non-uniqueness of 15 §5.3 is gauge. *R20:* in `sl_4 ω_2` the gauge spaces of order ≥ 2 are empty, so the higher components are literally unique. With parameters 1 the strict module complex is exact except at `ℓ = 0`, with `H_0 = L` one-dimensional at each state `W_L w W_R` (`w` a linear extension of `P`: 2, 2, 5 states, the whole `ψ² = 1` class, R20), simple over a field (free of rank one per state over the Laurent ring), `q`-degree 0: a BGG-type resolution. Over `ℚ[r,t,u]` the module complex is not exact (7, 24, 36 classes), and the whole `sl_4 ω_2` brane has torsion homology in degrees 1–4 (11 classes). For `D_4 ω_1`, `sl_5 ω_2` only the module complex was computed over `ℚ[r,t,u]`; it is not quasi-isomorphic to the brane there | Hom complexes: the 5 branes, formal and parameters 1 (ranks mod p, so a vanishing mod p is one over ℚ; over ℚ by R20 for `sl_4 ω_2`, all 14 pairs, and `sl_5 ω_2`, 7 pairs); module complex: `sl_4 ω_2`, `D_4 ω_1`, `sl_5 ω_2` (both chain sets), all classes (`sl_4` whole brane and `D_4 ω_1` module complex reproduced by R20) | klrw, Singular; 20 §§4–5; R20 §§B.5, B.7 |
| *20 (corrected after R20, R1/R2).* Per-vertex lift of the whole brane from the module maps alone (the comparison theorem made effective). (i) At parameters 1, Laurent monomials restored: the brane is **rebuilt over the Laurent ring** (up to gauge), `D² = 0` by composition, control detected. The first version's "`D² = 0` exactly over `ℚ[r,t,u]`" referred to the complexes rescaled by `M^n`. Their first-order components are `M·λρ_p`, and `M` depends on the particular solutions, so they are **not the brane**. (ii) **Directly over `ℚ[r,t,u]`** from 12's `λρ_p`: `D² = 0` exactly over `ℚ[r,t,u]`, control detected; gauge-equivalent to the stored brane by 20 Prop. 7.1 and the computed vanishing. (iii) *Sufficient condition* of solvability (exactness of the target envelopes at parameters 1) computed completely only for `sl_4 ω_2`, `D_4 ω_1`, `D_4 ω_3`. Elsewhere, and in all of (ii), where the condition fails, the success is verified only after the fact | (i) 5 whole branes (`sl_4 ω_2`, `D_4 ω_1`, `D_4 ω_3`, `sl_5 ω_2` both chain sets; 1–58 s each). (ii) whole branes: `sl_4 ω_2`, `D_4 ω_1`, `sl_5 ω_2` dump (R20, `R20_lift.py`), all five, including `D_4 ω_3` and `sl_5 ω_2` canonical (the fixer, 20's own `Lifter`, `F20_lift.py`); single first-order components: `sl_5 ω_2` steps 0, 1, `D_5 ω_1` step 0 (with `λ/t_32`), `D_5 ω_5` steps 2, 17. Not run: `D_5 ω_1`, `sl_6 ω_2` whole branes; `D_5 ω_5` step 0 (stopped). No argument for the descent `R_L → ℚ[r,t,u]` | klrw; 20 §§6, 6.1, 6.2; R20 §B.6 |
| Cyclic local pieces: all tree terms present (solver's normal form); single-cycle rule fits 95 of 101 components | 32 pieces of `D_6`, `E_6`, `A_7 ω_4`. *(Superseded by the rows on `N_T^mon` above: the single-cycle rule misses four families, 08 §7.)* | klrw, `NOTES.md` §6 |
| Identity N (07 §5.5) | 7 words in `A_2`, `A_3`, `D_4` | own engine, 07 |

The solver rows are weaker than they sound: it looks for corrections only where `d²` fails.

---

## 4. Tier 3: conjectures

*Changes of 2026-11-29 (from 08–13).* **Refuted:** Conjecture H (11); the formula `H⁺` of 06 Def. 8.1
(not a chain map for two cycle-free words) and Conjecture H⁺ of 06 §8.5 (11); the term-by-term
recursion after a cyclic step (11 §4.8); the recursion of 13 §6 as stated (three failing configuration
types, below); a dot-free normal form for cyclic words (08 §3); "the gluing map is unique when the
moving colour occurs once" (09 §7(f)). **Replaced:** Conjecture H by Conjecture T; 08's conjectures
on the `H⁺`/`H⁺'` division (08 §9, C2, C2′) by Conjecture T; 11's recursion (11 §6) by the recursion
of 13; 09's Conjecture D (corrected dot homotopies) is not needed at the steps that motivated it (C10).
**New:** the normal-form conjectures of 08 (under C4′), the recursion of 13, Conjecture R and the
intertwiner square of 09, Conjectures 9.1, 9.2 of 10, Conjectures 6.1, 6.2, 2.4 of 12 (under C10).
*Changes of 2026-11-29 (from 14, 15, after R14_15).* All under C10.
* **Refuted, in the scope stated there:**
  * the existence part of 10's Conjecture 9.1 at first order, at `D_5 ω_5` step 0;
  * 10's Conjecture 9.1 for higher components: N is neither unique nor always existing (`sl_5 ω_2`, `sl_6 ω_2`);
  * 09's root support of the higher components, *in N*, at order 2 (`sl_5 ω_2`, `sl_6 ω_2`). The "suitable gauge"
    version stays open.
* **Settled in part:** 09's Conjecture R, by an explicit `k` for one twin with a free linker (computed, 68/70). It is
  false or needs new shapes for two twins (computed).
* **New:** Conjecture 6.4 of 14; Rules A and M3 of 15 (computed rules).
*Changes of 2026-11-29 (from 16, after R16, and from 18, refereed in R18 and revised, and 19, not refereed).* All under C10.
* **New:** (Div\*) of 18, with its part (Θ) of 16; 16's Rule D, Rule X′ and Prop. 1.4 (the dot-lemma criterion).
* **Settled in part (proved in 18, refereed in R18):** 09's Conjecture R and 14 Conj. 6.4(a) as far as the existence of the exact
  division edge goes, for one twin with a free linker under (M2).
* **Settled in F1 (19 Theorem 19.1, not refereed at the time; refereed since in R19, Tier 1, section 2.9):** (Div\*) and with it (Θ), 16's Rule D and Rule X, for every F1 word satisfying
  (H) (every F1 stack word of a minuscule poset).
* **Corrected after R18:** 18's claim that (★) was known for (M2) (it is proved in F1, 18 Prop. 3.0(a); beyond F1 post-referee,
  18 Prop. 3.0(b)); `Q̃ = Q + e·h` → `Q + (δQ)·h` (false without the pairing identity at `n`); 18's coverage (class C needs no
  (Div\*)). **Settled post-referee (18 Cor. 3.0′, not refereed):** Conjecture H for multiplicity ≤ 2 (see the entry on Conjecture
  H below: false in general).
* **Corrected:** 16 Lemma 3.3 as first stated covered only the twin levels with `γ_n = 0`; 16's interpretations of the
  higher components and of the two-twin edge were overstated (R16). Nothing refuted.
*Changes of 2026-11-29 (after R19 on 19 and on 18's post-R18 additions; 17 finished, not refereed; 20 finished, referee pass in
progress).* All under C10 unless said.
* **Now Tier 1 (section 2.9):** (Div\*) in F1 (19 Theorem 19.1; with it 16's Rule D and Rule X in F1 and (Θ) there); the gluing maps
  at every step whose two stack words are in classes A/B/C (19 Theorem 19.3); (★) for every (M2) one-twin word, and **06 Conjecture H
  for multiplicity ≤ 2** (18 Prop. 3.0, Cor. 3.0′; entry on Conjecture H below).
* **Proved, not independently refereed:** 16's Rule X′ = Rule X in F1 (19 Lemma 2.6′, the referee's proof).
* **New (17, computed):** Conjecture N (normalisation of the edge for two or more twins, or no free linker), Conjecture N′
  (recursive), 17 Conjecture 5.3, Rule E. **New (20, computed):** (H-mod) in the form of 20 §7 and Conjecture 7.2.
* **Refuted (20):** (H-mod) over the polynomial ring as first stated — the envelopes are not resolutions of modules over
  `ℚ[r,t,u]` (torsion `H_1`), nor is the `sl_4 ω_2` brane; "some first-order components are zero on `H_0`" (none is).
* **After R20 (20 refereed, revised).**
  * *Restated:* 20 Conjecture 7.2 is now restricted to **multiplicity ≤ 2, over the Laurent ring**. The general minuscule
    case is 20 **Expectation 7.3**, for which there is no computed evidence beyond first-order `Hom` at 47 records.
  * *Withdrawn:*
    * "5 whole branes rebuilt over `ℚ[r,t,u]`" by rescaling: the rescaled complexes are not the brane;
    * "solvability is exactly the exactness of the target envelope": it is a sufficient condition;
    * "a coordinate restriction" at `D_5 ω_5` step 0;
    * "`L` simple over the Laurent ring": `L` is free of rank one per state there, and simple over a field;
    * "the bare `ρ_p` is never a module map": it is one at `sl_4 ω_2` `S_5→S_4`.
  * *New computed (R20 and the fixer):* the whole branes lift directly over `ℚ[r,t,u]` with 12's `λ` (5 of 5); the ideal of
    admissible normalisations is principal, `(λ_min)`, at 10 steps; all envelopes of `D_4 ω_1` and `D_4 ω_3` are exact at
    parameters 1 at all classes.

**C1′ (tree formula; replaces C1).** For every word (any simply-laced `Γ`, any red colour) without
cyclic configuration — equivalently (Theorem 17) avoiding T, B, N — the tree formula satisfies
`d² = 0`. *Proved:* Theorems 9, 10, 11, 14(c); 07 Cor. 6.1 (not refereed). *Open minuscule cases:*
the non-cyclic minuscule stacks with a colour occurring three times (none occurs more often:
Theorems 18–20, Theorem E; none is covered by Theorem 11 or 07, because a minuscule word has two
neighbour letters between consecutive equal letters, 03 Lemma 2.12): `Λ³ℂ^n`, `Λ^{n−3}ℂ^n` (`n ≥ 6`);
`Λ^kℂ^n`, `4 ≤ k ≤ n−4`, with `λ ⊉ (4,4,4,3)` and a diagonal of three boxes; such half-spin stacks
of `D_n`, `n ≥ 5`; such stacks of `E_6`, `E_7`. Verified only by computation (section 3):
`A_5…A_9 ω_3`, `D_5` spinors, 13-slot `E_6`, 14-slot `E_7`. *Routes:* 05 §10.5, or Conjecture T.
For multiplicities ≤ 3 — which covers every open minuscule case — Conjecture T is the same statement as
Conjecture H **modulo 07's diagram identity (D)**: 11 Cor. 5.5 (section 2½; post-referee, not refereed) shows
that then no hand-over is excluded (11 Prop. 5.3 for the first kind; 11 Lemma 5.4, the referee's Lemma R.1 of
R08_11, for the second) and the transport row is the H row. (The first version of 11 §5 drew this conclusion
from computations; R08_11 point 2.) So these cases still reduce to 07's stages H2/H3,
whose missing identities are listed in 07 §7.4 and 11 §5 (the diagram identity (D), the forest
identities, Identity N).

**Conjecture T (transport formula; 11 §4.5; computed, not proved).** (The proved statements of 11 around it
were refereed in R08_11; the referee found its definition, 11 Def. 4.5, complete and unambiguous and
reimplemented it from the text, section 3.) Let `w = w'·c`
with last slot `m`, `Same` the earlier slots of colour `c`, `I ∋ m`. Put

    h(I) = Σ_{j ∈ Same∖I} Σ_F  ε(I;j,F) (−r_c) κ_F · Z_j · LS_j · W_j · β_F,

where `F` runs over the forests hanging from the single arc `(j, m)` — these are exactly the tree
terms of the prefix `w'` with mover `j` (11 Lemma 4.5′) — `LS_j` is the slide of strand `j` to the far
left, `W_j = ∏ (x_y − x_m)` over the left slots `y` of colour `c` in `(j, m)` read *after* the slide,
`Z_j` the remaining factors of `ζ_m` read at the source, `β_F` the leftmost-bubble-sort word of the remaining
permutation, which is its klrw basis braid (11 Lemma 4.5″) (precise definitions: 11 §4). No chains and no
exclusions enter the definition. *Claim:*
`Φ_m − (d' ⊗ 1)h − h(1 ⊗ d')` is divisible by `ζ_m`, with `d'` the tree formula of `w'`; the quotient
is the tree formula of `w` if `w` is cycle-free, and a member of 08's normal-form family `N_T^mon` if `w` is
cyclic and `w'` is not (unique where `N_T^mon` is unique; in every non-unique case computed it was 08's
G-representative). By Theorem 13(c),(e) the first half implies C1′. *Evidence (exact; section 3):* every step
a chain map for the 491 classes of length ≤ 6 with a colour at least three times (`A_2`, `A_3`, `D_4`,
red = first letter; all cycle-free), for `A_5 ω_3`, `D_5 ω_5`, for the two cycle-free words where `H⁺`
fails, and for all 91 cycle-free `A_2` classes of length ≤ 7 with a colour at least four times (59 in 11's
log, the other 32 in the referee's completion, R08_11 §D.2); first cyclic step, exact with quotient `N_T^mon`: all 8
cyclic classes of length 7, the 44 length-8 cases of 08's data with cycle-free prefix, and the pieces at
every minuscule threshold (`sl_8 ω_4` 15 slots, `D_6` 13, `E_6 ω_1`, `E_6 ω_6` 14, `E_7` 15, patterns T, B
and N); exact (no reference) on 16 further random cyclic words; re-run by 13. *Independent tests by the
referee* (R08_11 §D, own implementation from the text; section 3): 21 new cycle-free cases (`A_2`–`A_7`,
`D_4`–`D_6`, `E_6`, maximal multiplicities 3–6), all exact; 35 new cyclic words at the first cyclic step,
exact with quotient the stored `N_T^mon` (the G-representative in all 9 non-unique length-9 cases); no
counterexample. Proved special cases:
`w = c^{N+1}` and the words of 07 Theorem H1, where the transport formula is the formula of
Conjecture H (11 Cor. 5.2; relative to 07, not refereed). *Open:* a proof (for multiplicities ≤ 3 it is
Conjecture H modulo (D), 11 Cor. 5.5, C1′ above); the rule after a cyclic step: the recursion of 13, below.

**Conjecture H (06 §7.2) — FALSE** (11 §2): smallest counterexample the cycle-free word `122122`
(`A_2`, red 1), 5 failing components at the last step; it fails on 8 of the 91 cycle-free `A_2`
classes of length ≤ 7 with a colour at least four times. It agrees with Conjecture T whenever no
forest exists, so the theorems of 07 (one colour; one colour repeated, others once, under (NN)) are
unaffected. **True when every colour occurs at most twice: 18 Corollary 3.0′ — proved (written after R18), refereed in R19
(correct; one cosmetic point, C8, in Step 2 of the proof of Prop. 3.0(b), applied); Tier 1, section 2.9, Corollary 25.1.** There
06 Def. 6.2 factorises as `G(w) = diag(G'⊗1, 1⊗G')·Γ_H` (18 Prop. 3.0(b)) and (★) follows from 06 Thm. 6.2 and triangular
injectivity (computed exact on 43 words, `F18_factor.py`; by the referee on 8 new words, and Conjecture H at every twin slot of 6
further words, `R19_logs/prop30.log`, `conjH.log`); this gives the one-step maps of the multiplicity-≤ 2 cube in closed form (it
adds nothing to `d² = 0`, which is 06 Cor. 6.3). Consistent with 11: every known counterexample has a colour at least four times. The variant `H⁺` (06 Def. 8.1) is not a chain map for the cycle-free words `1221222`,
`1222122` (`A_2`, red 1; 11 Comp. 2.2), and Conjecture H⁺ of 06 §8.5 (the division with `H⁺` is exact
whenever the prefix is cycle-free) fails at the three `E`-type N threshold pieces and at six words of
length 8 (11 §§4.3–4.4); 08's variant `H⁺'` (08 Def. 8.3) repairs 7 of 08's 10 `H⁺` failures of length
7–8 but not the `E`-type N pieces. By 11 Prop. 4.6, H and `H⁺` are the transport formula with certain
chain hand-overs excluded; for multiplicities ≤ 3 none is excluded, and H is the transport formula modulo
(D) (11 Cor. 5.5, post-referee). The statement is kept for reference: Let `w = w'·c` be without cyclic configuration, `Same = {a < m : c(a) = c}`.
For `I ∋ m`,

    h e_I = Σ_{𝔠,F} ε(I;𝔠,F) (−r_c)^s ∏_{a∈Same∖𝔠}(x_a − x_m) ∏_{p∈F} r_p t_{c_p,c(x_p)} ε_p · β(I; σ_{𝔠,F}),

over the chains `𝔠 = (a_1 < ⋯ < a_s) ⊆ Same ∖ I`, `s ≥ 1`, and the hanging forests `F` of 06 §7.2
(connectors `x_p`, signs `ε_p`, `ε(I;𝔠,F)`; `σ_{𝔠,F}`: `m ↦ a_1`, `a_i ↦ a_{i+1}`, `a_s ↦ m`, pairs
exchanged). Then (★) of Theorem 13(c) holds with `d'` the tree formula of `w'` and `F` the components
`C_R → C_L` of the tree formula of `w`. *Status:* implies C1′ (Theorem 13(e)); proved for one colour
and for one colour repeated with the others once under (NN) (07, not refereed); without (NN) it
reduces to Identity N (computed); hanging forests (stages H2–H4) open; 168 words (section 3).

**The recursion after a cyclic step (13 §6; computed, not proved, not refereed; false as stated).** It
replaces 11's conjectured recursion (11 §6, which was not run as a formula) and the term-by-term
transport, which is false (11 §4.8, section 3). For a word `w` and `k = 1, …, m` let
`Same_k = {a < k : c(a) = c(k)}`, `ζ_k(I) = ∏_{a∈Same_k}(x_a − x_k)` and `Φ_k(I)` the move of the strand `k`
with intertwiners (Theorem 13). Put `d_0 = 0`; given `d_{k−1}`, the components of `d_k` that fix `k` are
those of `d_{k−1}`, and for `I ∋ k ∉ K`

    d_k(I → K) = ζ_k(I)^{−1} [ s_0 Φ_k(I) δ_{K,I∖k} + Σ_{J∋k} d_{k−1}(I→J) h_k(J→K) − Σ_{J∌k, J≠I} h_k(I→J) d_{k−1}(J→K) ],

`s_0 = (−1)^{#{i∈I : i>k}}`, exact division coefficient by coefficient in the `klrw` basis, with the
homotopy (13 §6 writes the one-step map `ζ_k + h_k` as `h_k`)

    h_k(I) = Σ_{s ∈ Same_k∖I} T( the terms of d_{k−1} out of (I∖k) ∪ s that are tree terms or have a bijection
                                 that is not an involution, outside the components of cyclic configurations
                                 with mover s )  +  Σ_Q E_Q .

Here `T` re-routes one `klrw` term `aβ_τ` whose only strand crossing `W` is `s`: the bijection becomes
`τ∘(s k)`, with the factor `δ·(−r_c)·Z_s·LS_s·W_s` of 11 Def. 4.5 and the sign
`δ = ε(I, τ∘(s k))·κ_V(τ)·(−1)^{n_root}` of 13 Def. 2.5′ (`ε` sorts the values of `τ∘(s k)` on `I`, `κ_V(τ)` is
the Koszul sign of the prefix term, `n_root` the number of right exchanges `(τ(b), b)` of `τ` with
`τ(b) < s < b` and `c(b) ∼ c(s)`); on tree terms `T` is exactly 11's transport formula, so for a cycle-free
prefix `h_k` is the homotopy of Conjecture T. `E_Q` is the *cyclic element* of a connected unblocked pure
pair configuration `Q` rooted at an arc `(j, k)` (section 2½, 11 Lemma 4.11) whose link graph has one
cycle, through the arc (13 Defs. 2.1–2.5): the sum over the links `e = (v, w)` of the cycle and their two
ends `u ∈ {v, w}` of `c_e(u) = κ(Q − e)·t_{c(u),c(u')}` (`u'` the other end, `κ` the transport sign and
monomial of the spanning tree `Q − e`) times a drawing of the transport type with one extra dot on a
strand of `u`: at a source or sink of the cycle (nodes ordered by `b`; the arc, with `b = k`, is always a
sink) the dot sits at a touching point of the strands of `u` and `u'` in a drawing where their events are
exchanged (*kiss rule*, 13 Def. 2.4); at an in-between node the dots sit on both strands of `u`, read when
the strand passes the place `j` (*`j`-place rule*, 13 Def. 2.5); plus the *rule-H copies* (13 Def. 2.5 (3u)) in neighbouring components, for
each pair `q ∈ Q` of colour `c(k)` with `b_q < j` and each slot `u < j` of that colour with `u ∉ I` and
`u` in no pair of `Q`. *Claim:* every division is exact, `d_m² = 0` (this already follows from exactness, by Theorem 13(c)),
and `d_m` is 08's `N_T^mon` up to its gauge freedom. *Evidence:* section 3 (13 §7): passes at every first
cyclic step tested (68 cubes, 15 pieces), on all 28 words `p·c` (second step) and the 4 minimal pieces
one slot beyond the thresholds, on 69 of 72 words of length 9 (third step), on 2 of 8 words of length 10,
on 74 of the 89 stored pieces one or two slots beyond the thresholds, and on the whole `sl_8 ω_4` poset. *After the referee pass (`proofs/R13_referee.md`, and 13's REVISION NOTES):* the definition of `h_k` that these runs used is 13 Def. 2.5″, which includes an empirical filter on hand-over terms (`s ∉ K`) not stated above; 67, not 69, of the length-9 words were compared with a stored reference; the 89 piece files are 63 distinct pieces (53 pass, 10 fail); the `sl_8 ω_4` run is a closed piece of 138 of the 2¹⁶ vertices; exactness is observed, not proved, and a passing run gives a differential in 08's `N_T^mon` family, not the homotopy type over the polynomial ring. In minuscule stacks the failure types below first occur at `E_6` 15, `D_6` 15, `E_7` 16 (type 2) and from `D_7` 17 / `sl_9 ω_4` 19 on (types 1, 3); none occurs in `sl_8 ω_4` (13 §4.5). The `D_6` failures are not of type (2). **Three configuration types fail** (13 §4.4, smallest cases):
(1) *several pair choices for one cycle* (two cyclic pure pair configurations with the same arc,
differing in one pair of a colour with ≥ 4 slots; 08's family 3 in homological degree 0): `112211221`
(`A_3`, red 1), step 9, 13 components; also `221122112`, `221322132`, and presumably the six failing
length-10 words; a structured local ansatz is not solvable, the full one too large; (2) *a cycle through
a block* (a pure pair configuration with two interlaced pairs of one colour, excluded by 13 Def. 2.1):
the piece `E6w1_15__7-11-12-14-15`, step 15, 6 components; the missing term was solved exactly and is
one bijection, `(2 7)(3 11)(4 12)(6 14)(10 15)` with coefficient
`−(x_5 − x_15) r_2r_3r_4⁴r_5 t_24t_34t_42t_43t_45²` (13 §4.4(2)); presumably also `D6w6_14__4-7-10-12-13-14`
(step 14, 11 components, not solved), the `E_7` analogues and the whole `D_6` poset; (3) *a tadpole*
(the arc off the cycle): `E_7` slot 20, source `{10,11,15,16,20}`, 6 components. 13 states what remains
plausible: the recursion is correct whenever every relevant pure pair configuration is unblocked with one
cycle through the arc and no colour offers two pair choices for one cycle (not made precise). The
refinements "`T` of non-configuration terms", the `j`-place rule, the Koszul sign of the copies and `δ`
are each forced by fewer than five independent instances (13 §3.5). *Two consequences recorded in 13:*
the extra term of the connecting map of 08's Observation 11.1 / Conjecture 11.2 (transport rule at the
second step) comes out of the division by itself (13 §3.3); and **the sign `δ` corrects 11's script
`11_transport_cyc.py`**, which used the plain sign: without `δ`, `T(tree terms)` differs from 11's
transport row in 40 components of `221322123` and 32 of `122132213` (`δ = −1` there). 13 finds `δ = 1`
throughout for `12211221`, the word on which 11 §§4.7–4.8 tested the term-by-term transport, so those
results are not affected (confirmed by R08_11 §C: `δ = +1` on all 10 transported terms there, and the transported
terms enter with free coefficients, so 11's span statements hold for either sign). After R08_11, 11 defines
`T` with `δ` (11 §4.8, Remark after Lemma 4.5′) and the script's docstring records the plain sign.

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
*Update 2026-11-29 (08, 11 and 13 finished; computed; the proved statements of 08 and 11 refereed in
R08_11, those of 13 not refereed).* Where a dot-free completion
exists it is `N_T` conjugated by a unique two-term gauge (08 §5), so the dotted terms are a normal-form
artefact exactly there; at the thresholds no dot-free completion exists at all, and by 08 Prop. 1.3
(section 2½) a cyclic configuration has no dot-free term of its own shape. The term-by-term rule
("tree formula + single-cycle element + rule H") is exact only for single cycles in sparse words and
misses four families (08 §7); the closed formula that works is the division: Conjecture T at the first
cyclic step, the recursion of 13 after it. 08's own conjectures (08 §9): (C1) `N_T^mon` exists for every
word; (C4) at length ≤ 8 it is unique iff the word has no pure pair-4-cycle (from length 9 on there are
further gauges, and the gauge condition G of 08 §10 is a convention, not a structural one); (C3) 08
Prop. 6.2 (leading dotted part) holds for every configuration whose link graph is a 4-cycle through the
mover; (C5) 08 Conjecture 11.2 (a transport term at the step after a cyclic prefix; 9 of 9 instances); in
the five words of 08's Observation 11.1 this term comes out of 13's division by itself (13 §3.3); (C2), (C2′) on the `H⁺`, `H⁺'` divisions are
subsumed by Conjecture T, whose transport formula is exact, with quotient `N_T^mon`, at the `E`-type N
pieces and at the six length-8 words of 11's list where `H⁺` fails (11 §4.5); four of 08's ten `H⁺`
failures (`12232122`, `21112211`, `21121211`, `21212211`) are in neither 11's nor 13's word lists; they
were run afterwards through 13's recursion (whole cubes, red strand = first letter, `A_3` resp. `A_2`;
log `proofs/checks/13_logs/gap4_coordinator.log`, 2026-11-29): every division is exact, `d² = 0` at all
256 vertices, no non-tree term of `r`-degree ≤ 2 and no non-monotone term, and no cyclic element is used.
That run did not compare the quotient with the stored `N_T^mon`; the referee's run of the transport formula
on these four words (R08_11 §D.3, `A_3` red 2 resp. 1, against 08's stored files) did: exact, quotient
`= N_T^mon` in every component (1 134–1 340 components each).
*Not covered by any rule:* link graphs with two cycles (2 instances in 08's data), 6-cycles (none),
tadpoles (123 records in homological degree −1, 08 §10; one failure of the recursion, above).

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
*Update 2026-11-29 (09, 10, 12 finished, their proved statements refereed in R09_12 and repaired; 14, the gluing maps
by division, `proofs/14_gluing_division.md`, and 15, gluing data beyond the range of the rule, `proofs/15_gluing_data.md`,
finished, refereed in R14_15 and repaired; 16, the one-stack ingredients, refereed in R16 and repaired; 18, the gluing maps for
multiplicity ≤ 2, refereed in R18 and revised; 19, (Div\*) in F1, and 18's post-R18 additions, refereed in R19 — the gluing chain
14 → 18 → 19 is in Tier 1, section 2.9; front 17 finished, not refereed; front 20 refereed in R20 and revised; 21 (first round
done, referee pass and second round in progress) and 22 in progress — see the last item of this list).*
Notation of section 2½ (09). Known: the square picture, the edges as renormalised intertwiners and the
coefficient rule `λe_X = μe_Y` (computed; its monomial part proved, 09 Prop. 2.2); every higher component
is fixed up to gauge by the adjacent ones (computed, 33 pairs); for a moving colour that occurs once a
closed rule, proved when both blocks are multiplicity-free (12 Thm. 2.3); a normal form N (10). The
conjectures:

* **12 Conjecture 6.1 (= Conjecture 2.2; unique moving colour).** For every minuscule representation and
  every adjacent step at which `c(p)` occurs once in `P` and the chains of 12 Rule 2.1 are unique, Rule
  2.1 is a gluing component, not null-homotopic, equal to N (up to the vertex twist `(−1)^{|U|}` and, for
  `klrw`-built envelopes, a vertex coboundary). Proved for multiplicity-free blocks; computed at all 56
  unique-colour steps of nine cases, and by the referee (R09_12, own implementation) at 28 of 28 further
  unique-colour steps with a repeated colour in a block (`D_6 ω_6` 8, `sl_7 ω_3` 20, sampled sources). A proof beyond multiplicity-free blocks would follow from **12
  Conjecture 2.4**: `[d, h_y] = t(y→y_+)X_y + t(y_+→y)X_{y_+}` for chain endomorphisms `X_q` (`= x_q` for a
  colour occurring once, `x_q + r·`(exchange terms) otherwise; `y_+` the next chain element), which makes
  the telescoping formal. 09's Conjecture D (corrected dot homotopies, 09 §12.1) was motivated by the
  failure of 09's generator at `sl_5 ω_2` `S_4 → S_1` and `S_8 → S_7`; with the closed signs the
  uncorrected rule passes there (the off-diagonal exchange residues cancel along the chain, 12 §2;
  10 §12.3 had found the same support and monomials), so it is not needed at those steps.
* **12 Conjecture 6.2 (repeated moving colour).** *Pairs* (12 §6.1): two comparable elements of one colour
  in one stack with no element of that colour between them; their *linkers* are the two elements of the
  stack strictly between them of adjacent colour, inner and outer by depth. Two pairs of one stack are
  *interlaced* if a member of each is a linker of the other, of *type I* or *type II* according to which
  linkers these are (12 §3.5; it depends on the chains). Let `P` be the poset of `Λ^kℂ^n` or of the vector
  representation of `D_n` (or a triality image in `D_4`). If (H1) every interlacing is of type I and there
  is at most one per stack, and (H2) no pair has as linkers two elements forming a pair whose own linkers
  form a pair (nesting depth ≤ 2), then the generator of 12 §§6.2–6.3 is a gluing component, not
  null-homotopic, equal to N. *Evidence:* 64 of 68 steps under (H1), (H2); the four failures are
  `D_5 ω_5` steps 2, 3, 16, 17, so (H1), (H2) are not sufficient for the half-spin `D_5`. *Smallest
  failures outside the hypotheses* (12 §7): two interlacings in one stack (`sl_6 ω_2` step 0, 128 of 256
  sources); nesting depth 3 (`D_5 ω_1` step 0, 22 of 256); type II (`sl_5 ω_2` `S_9 → S_8` with the data's
  chains; unavoidable at `sl_6 ω_3` step 2, 96 of 512); a spectator pair whose outer member is incomparable
  with `p` (`D_5 ω_5` step 3, 112 of 1024). No generator for the higher components (smallest: `sl_4 ω_2`
  `S_2 → S_0`, 21 terms in N, of which 11 exchange terms have no rule).
* **10 Conjectures 9.1, 9.2 (normal form N).** At every gluing step of a minuscule cup brane, glued over
  the polynomial algebra in the normalisation of `GLUING.md` §3, the Ext class has exactly one
  representative in normal form N (all components); its higher components are then determined by the
  first-order ones; σ = mirror ∘ transpose maps the N-form brane to itself up to vertex signs whenever it
  preserves the inner-linker convention (9.1). In N, (i) and (ii) occur at every admissible source with
  the coefficients `λ, μ`; the uncrossed (iii) terms occur as in 10's Rule 8.2 when no element is at the
  same time a member of one pair and a linker of another; for the mover's own pair the exchange term X(b)
  occurs as in Rule 8.4 and, on the right side, the crossed inner-linker term X(y_in) as in Rule 8.5; the
  second-order components contain exactly the `ω_1` terms plus exchange terms (9.2). The opposite linker convention Xout5, called equally good in the first version of 10 §9, has no
  representative at `D_4 ω_1` steps 1, 7 and `D_4 ω_3` steps 1, 7 (10 §§7.5, 12.5; R09_12 §F.5). Open: a linker convention independent of the chains (Xin5 is not
  preserved by σ∘τ for `sl_5 ω_2`, 10 §10).
  **Status after 15 (R14_15; all exact over ℚ):**
  * *First order, where it holds:* N exists and is unique (in 10's sense, 15 Lemma 1.2′) at 109 distinct first-order
    components (section 3).
  * *First order, where it fails:* at `D_5 ω_5` step 0, with 12's chains, there is **no N-representative with
    `(i)(∅) ≠ 0`**. This holds in the degree of `λ` and five enlargements, up to 8 dots, and for the linker conventions
    `in,src`, `in,src,avail`, `in,sigma`, `out,src`, `out,sigma`. The `(i)(∅)` coefficient is a homotopy invariant
    there (empty `H_0` span). So Conjecture 9.1 fails at this step **if** the gluing class has a representative of
    such a degree with `(i)(∅) ≠ 0`, which is not computed: no global solution exists in the data. Other chains were
    not tried; none of 12's chooser's 200 random tries was type-II-free.
  * *Higher components, uniqueness:* false. Xin5 kernel 1 at `sl_5 ω_2` `7→4` (dump chains) and `6→2` (canonical).
  * *Higher components, existence:* false in Xin5, e.g. `sl_5 ω_2` `4→0` (dump), `3→0` (canonical), both of order 2.
    At `sl_6 ω_2` `2→0` there is no solution in any linker convention, and a 5-dimensional `mono` family.
  * So "the higher components are then determined by the first-order ones" fails *in N*. That they are determined up
    to gauge (09 §6) is not affected.
* **09 Conjecture R (rightward renormalisation, 09 §8.1).** For an adjacent step let `Ψ^X : a → b''` be
  the move of `p` rightwards through `X` with the intertwiner `φ` at every same-colour crossing, and
  `ζ'_X = ∏_{y∈J, c(y)=c}(x_p − x_y)`. Conjecture: for every minuscule step there are a polynomial `R^X` and a
  homotopy `k^X` with `Ψ^X = ζ'_XR^X + (dk^X − k^Xd)`, `R^X` is unique up to homotopy, and `G_AB ≃ λR^X`,
  `G_BC ≃ μR^Y` (computed on all 56 edges of `sl_4 ω_2` and `D_4 ω_1`). A closed formula for `k` is open;
  at three steps with a colour twice the sparsest `k` is the exchange of `p` with its twin together with
  one linker between them moving one region to the right. The rightward edges are not mirror images or
  transposes of the leftward ones once the block contains the twin of `p` (09 §10).
  *Status after 14 (computed):*
  * **One twin with a free linker:** an explicit `k`, hence an explicit `R`, exact at 68 of the 70 such stack words of
    eight cases (14 Def. 3.2, section 3). Here `k` is the hand-over at the twin with the free linker `z` raised; a
    free linker is a linker with no slot of its own colour inside it.
  * **Two twins** (complete ansatz at the non-minuscule `2132132`; structured ansatz at `sl_6 ω_3` step 0 right stack)
    and **one twin without a free linker** (`D_5 ω_5` step 0 right stack): no solution in the ansätze tried. The other
    two-twin stacks (`sl_6 ω_3` step 29, `D_5 ω_5` steps 1, 18) and `D_5 ω_5` step 19 were not solved. 12's `G_BC` is not anti-chain at
    `sl_6 ω_3` step 0. Whether `G_AC ≠ 0` is forced there is undecided.
  * The proved part is 14 Prop. 3.1 (exact division ⇒ anti-chain edge, given `d'² = 0`).
* **09 intertwiner square (09 Def. 8.3, §8.3).** In the intertwiner model (envelopes = cones of the
  intertwiner moves) the map `N = αζ_Yζ'_YΨ^X + βζ_Xζ'_XΨ^Y + Σ_jc_jh_j` (`α = e_Y`, `β = e_X`, `h_j` the
  reverse moves of 09 Prop. 8.2) is a gluing component iff the ideal-membership relation (8.2) holds; it
  fails at the four steps with a second twin pair in a block and holds everywhere after multiplying by
  the squared discriminant of the other twin pairs (section 3). For `ω_1` it is the `d = 1` part of the
  I-brane. Conjectured, not attempted: a transport from this model to the true brane through the
  comparison maps `G_{J'}`, `G_J` ("glue in the intertwiner model, then divide").
* **09, further.** `κ = ±1` in Prop. 2.2 in general; Observation 6.1 in general; *reflection support*: in a
  suitable gauge the component `S_k → S_m` is non-zero only if `μ_k = s_βμ_m` for a positive root `β`
  (observed in the dumps of `sl_5 ω_1`, `sl_6 ω_1`, `sl_4 ω_2`, `D_4 ω_1`; 4 non-root non-zero components
  in the raw `sl_5 ω_2` dump, which by Observation 6.1 are gauge-dependent); the dot lemma (09 §7(e)) for
  all minuscule stacks.
  *Root support, status after 15 (R14_15):*
  * **False in N at order 2.** The non-root components `sl_5 ω_2` `8→5` (dump chains), `4→1`, `8→4` (canonical) are
    unique over ℚ, and their right-hand side, built from the unique first-order N, is non-zero; so they are non-zero
    in N. The same holds for 5 order-2 components of `sl_6 ω_2` (mod p).
  * **Not meaningful at order 4.** The non-root components there depend on choices inside non-unique lower components.
  * **Exactly the root pairs** for `sl_4 ω_2`, `D_4 ω_1`, `D_4 ω_3`, `D_5 ω_1`, at every order.
  * "In a suitable gauge" is open: no gauge search was made, and a gauge may leave N at first order.
* **14 Conjecture 6.4 (gluing by division).**
  * (a) At every minuscule step where the moving element has one twin on the relevant side and the arc has a free
    linker, the division of 14 §3 is exact and `R ≃ G_AB/λ` (resp. `G_BC/μ`). *Evidence:* 68/70; equal to 12's
    `G_BC/μ` term by term at 25 of 34.
  * (b) The normalisation of the adjacent gluing class is the closed formula of 14 Prop. 4.2. *Evidence:* 110/114.
  * (c) The (iii) component is `Σ_q μγ_q(1⊗(R_q + H_q))^{ext}` plus a division part plus exchange corrections; the role
    multiplicities of 12 are the expansion coefficients `γ_q`. *Evidence:* 98/130 coefficients; no generator.
* **15 Rules A and M3** (corrections to 12's generator, computed rules). *Rule A*, attached swaps:
  * a term `T` gets the child `T∘swap(π_2)` for every pair `π_2` in the tree state that is linked to `T` through
    exactly one member `z` of an exchanged pair of `T`;
  * `z` must carry a dot of `T` if `T` is dotted;
  * the degree principle must give a polynomial monomial for the child;
  * the sign is `−1` iff `z` is the outer member.

  *Rule M3* lowers by one the `a`-role of an element that is also the inner linker of an interlaced spectator pair.
  *Evidence:* section 3 (the referee tested 6 new components); M3 has 4 positive components and is a candidate.
* ***Update 2026-11-29 (16, refereed in R16 and repaired; 18, refereed in R18 and revised, its post-R18 additions refereed in R19;
  19 refereed in R19; 17 finished, not refereed; 20 refereed in R20 and revised; 21, 22 in progress).*** The gluing
  component of an adjacent step is, by 14 Prop. 1.1 and 18 Prop. 5.2 (Tier 1, section 2.9, Theorem 27), assembled from
  two one-stack data; each is an edge `R` (exact division: proved under (M2), 18 Theorem 2.8, refereed) and a homotopy
  `H = νH_div − 1⊗K` (Y side; `νH_div + K⊗1` on the X side; division part + dot lemma, 16 §1), the edge carrying the
  normalisation `ν` (18 C8). Under (M2) the two homotopies of a twin slot and its edge combine into **one null-homotopy of a single
  chain endomorphism `Q̃ = Q + (δQ)·h`** (`= Q + e·h` under the pairing identity at the slot) of the stack cube (18 Prop. 4.3 / 3.6,
  given (★) with `h` of exchange shape), and the dot lemma is a recursion of such null-homotopies over the twin slots of the prefix
  (18 Theorem 4.4). (★) holds with `h = −r_cÊ` when the prefix at the slot is multiplicity-free (18 Prop. 3.0(a)) and with
  Conjecture H's `h_H` for every (M2) word (18 Prop. 3.0(b), written after R18, refereed in R19). All of this is Tier 1 (section 2.9,
  Theorems 24–27).
  * **(Div\*) (18 §§3.6, 7).** At a one-twin slot `n` of an (M2) stack word (free linker `z`, edge `R_n` of 18 Theorem 2.8): a
    null-homotopy `𝔨_n` of `Q̃_n` on `C(w_{≤n})` whose block `C_L → C_R` is `R_n`. Equivalently: (Div) on `C_L`, (Div)_X on `C_R` and
    `F H^Y_div + H^X_div F = (δQ)·h` up to `d_Rc + cd_L` (18 Prop. 3.6). **Where it is needed (after R18, R4):** at the top slot `p`
    only one side — (Div)_X for the left, (Div)_Y for the right stack; at the outer slot `b` of a prefix twin pair the full (Div\*),
    but only when the twin-slot coefficient `γ_b` of the dot-lemma expansion is `≠ 0` — never in class C (18 Cor. 4.6′, refereed in
    R19). **Proved in F1** (19 Theorem 19.1, refereed in R19; Tier 1, Theorem 28(a)): for every F1 word satisfying (H), with 16's
    Rule D, Rule X and `c = 0`; there also Rule X′ = Rule X (19 Lemma 2.6′, the referee's proof, not independently refereed).
    *Evidence beyond F1:* 16's Rule D and Rule X′ give it with `c = 0` on every word tried — (Θ) on 50 words, (Div) on both
    sides on the 25 + 13 + 40 words of section 3 — no counterexample; R18: solvable at two B2-type slots (`421324`, `675645`).
    *Proved of it in general:* the edge; the first and the leftward division in the intertwiner world (18 Props. 3.3, 3.4);
    `Θ − (δQ)h` is a cycle (R16 §E). *Obstructed:* routes through `Cone(Φ_n)` with prefix-natural homotopies (18 §3.6: 8/8
    non-divisible exchange coefficients at `2132`, `2312`). **Smallest open case now:** a twin slot whose prefix contains one twin
    pair (class B2, e.g. `213243`, `342312`, `124321`), where 16's completion terms (A1), (A2) enter.
  * **What is proved for the adjacent gluing maps (multiplicity ≤ 2).** The map `G` of 18 Prop. 5.2 is an anti-chain map with
    `G(∅→∅) ≠ 0` at every step whose two stack words are in classes A (no twin at `p`, prefix multiplicity-free), B (F1) or C (no
    twin at `p`, one prefix twin pair): 19 Theorem 19.3 — **Tier 1** (section 2.9, Theorem 28(c), with its caveats: only
    `G(∅→∅) ≠ 0` is proved; Prop. 6's sign convention; the polynomial ring). Steps with both words in {A, C} do not use 19 (18
    Thm. 18.2 (c), Cor. 4.6′). Counts (both in {A, B, C} / of which both in {A, C} / all
    steps): `sl_4 ω_2` 6/4/6, `sl_5 ω_2` 10/6/12, `sl_6 ω_2` 12/6/20, `sl_7 ω_2` 12/6/30, `sl_8 ω_2` 12/6/42, `D_4 ω_1`, `D_4 ω_3`
    6/4/8 each, `D_5 ω_1` 6/4/10, `D_6 ω_1` 6/4/12, `D_7 ω_1` 6/4/14, `D_5 ω_5` 4/2/20, `sl_6 ω_3` 12/8/30, `sl_7 ω_3` 4/4/60,
    `E_6 ω_1`, `E_6 ω_6`, `D_6 ω_6`, `sl_8 ω_3` 0 (19 §7, `F18_coverage.py`). *Open for the remaining (M2) steps:* (Div\*) at twin
    slots whose prefix has a twin pair (B2, X); the transfer of (3.1), (3.2) for linked prefix pairs (16's (A2); 18 §3); the
    divisibility of `ω` at the upper twin slots when a prefix has two or more twin pairs (computed in all of 16's runs).
    Non-null-homotopy everywhere needs in addition the emptiness of the `H_0` span (computed at every step examined, not proved).
  * **16 Rule D, Rule X′** (computed rules for `H_div`, `H^X_div`, one twin; section 3) and **16 Prop. 1.4** (the dot-lemma
    criterion) — conjectured for every one-twin step of a minuscule cup brane, resp. every stack word. Rule D (+ completion)
    would prove (Div); a proof is open ("short", 16 RESUME NOTES; 18 §3: no derivation from the second division found).
  * **Two twins, and one twin without free linker (front 17, done, not refereed).** Not covered by 16 or 18. Two twins:
    `sl_6 ω_3` steps 0, 29, `D_5 ω_5` steps 1, 18, `sl_7 ω_3` steps 0, 2, 4, 7, 47, 54, 58, 59; no free linker: `D_5 ω_5` steps 0,
    19 (12's default chains; `proofs/checks/F16_logs/scope.log`). Smallest cases: `sl_6 ω_3` step 0 (`345234123`) and `D_5 ω_5`
    step 0 (`4352341235`). Also not covered by 16's recursion: prefix slots with two earlier twins (`D_5 ω_5` steps 0, 19,
    `sl_7 ω_3` steps 1, 3, 53, 57). *What 17 found* (section 2½ for the proved part, section 3 for the counts): for `N ≥ 2` the
    consecutive arc never has a free linker (17 Lemma 1.1, proved); an edge with bare coefficient `1` exists at no word tested, and
    **17 Conjecture N** (computed): the admissible bare coefficients form the monomial ideal generated by `ν_z = e_z/t_{c(z),c}`
    over the linkers `z` of the consecutive arc with exactly one twin — exact on all 90 minuscule-type words of the campaigns and at
    50 of the 56 actual stack words tested, failing for `N = 3` (4 words) and for nested arcs (2 `E_6` words, where the recursive
    **Conjecture N′** fits; one of the two was used to fit it), with no prediction when every linker has two twins (4 words; such a
    linker never gives a generator, 0 of 22); the edge and its division homotopy `k` exist by local lifting for any multiplicity
    (computed at the two smallest steps, at 16 campaign words, and — `R` only — at `D_6 ω_6` step 6 R; the homotopy `H` at the two
    smallest steps; at `sl_6 ω_3` step 0 the stored edge is `−ν_8·R_{ν_6}`, and the two generators give homotopic edges); **Rule E**, a closed formula for the edge (`N ≤ 2`, non-nested; signs fitted), exact on 90 + 28 words (21 of the
    28 not used in fitting), failing outside its scope (12-letter words, 856/2048 sources); **17 Conjecture 5.3** (any multiplicity:
    (i) Conjecture N; (ii) each generator's edge unique up to homotopy and scalar, with `(Div)` `R̃F ≃ ν_zQ`; (iii) Rule E anti-chain
    for `N ≤ 2`; (iv) the ported gluing component passes `D² = 0` and `H_0`). Ports: `sl_6 ω_3` step 0 passes `D² = 0` (64 sampled
    sources) and `H_0`; `D_5 ω_5` step 0, where no N exists, has a gluing component outside N on the 12 sampled sources (`H_0` test not
    completed). *Open:* a formula for `k`; `N = 3`; arcs without one-twin linker; proofs of Rule E and of Conjecture N. Whether
    `G_AC ≠ 0` is forced there is undecided.
  * **The module-level picture (front 20; refereed in R20 — no fatal error; four repairable and eight cosmetic points, all
    repaired — revised).**
    * *(H-mod), in the form 20's evidence supports* (20 §7; parameters invertible: the Laurent ring, or any field with non-zero
      parameter values, which give the same dimensions by 20 Lemma 1.1, section 2½):
      * (a) every one-stack cube of a stack word is a projective resolution of `L_w`. `L_w` is concentrated on the class of
        `e_∅`, with dots acting by 0. It is free of rank one per state over the Laurent ring, and one-dimensional per state and
        simple over a field;
      * (b) every envelope `S_J` resolves `Δ_J = Ind(L_{w_L} ⊠ L_{w_R})`;
      * (c) in the brane degree `Hom(Δ_k, Δ_m)` is one-dimensional exactly for adjacent pairs (spanned by `G(∅→∅) = λρ_p`) and
        incomparable squares (with both path composites non-zero), and zero otherwise;
      * (d) the cup brane is the unique twisted complex, up to gauge and envelope rescaling, **among those indexed by the order
        ideals in the brane's degrees**, whose first-order components induce these maps;
      * (e) the strict complex `⊕_{ℓ=j}Δ_k → ⊕_{ℓ=j−1}Δ_m` is exact except at `ℓ = 0`, where `H_0 = L` is concentrated on the
        states `W_L w W_R`, `w` a linear extension of `P`: free of rank one per state over the Laurent ring, simple over a field.
        This is a BGG-type resolution of `L` by the `Δ`'s.
    * *Computed* (section 3):
      * (a) on 46 one-stack words of `sl_4 ω_2`, `D_4 ω_1`, `D_4 ω_3`, `sl_5 ω_2`;
      * (b) on all envelopes at all classes of `sl_4 ω_2`, `D_4 ω_1` (R20) and `D_4 ω_3` (fixer), on 200 of 3780 sampled pairs of
        `sl_5 ω_2` (dump), and not at all for `sl_5 ω_2` (canonical);
      * (c) on all pairs of 5 branes, 47 first-order records and `D_5 ω_5` step 0;
      * (d) on the 5 branes;
      * (e) on `sl_4 ω_2`, `D_4 ω_1`, `sl_5 ω_2` (both chain sets);
      * the brane rebuilt from the module maps alone by a per-vertex lift, **over the Laurent ring** (5 branes) and **directly
        over `ℚ[r,t,u]`** with 12's `λ` (5 branes; three by R20, all five by the fixer with 20's code), `D² = 0` exactly. The
        first version's "rebuilt over `ℚ[r,t,u]`" by rescaling the Laurent lift with `M^n` gave a different object, not the
        brane (R20 R1).
    * *The lift's success* is predicted by computed vanishing (exactness of the target envelopes, a sufficient condition) only
      for `sl_4 ω_2`, `D_4 ω_1`, `D_4 ω_3` at parameters 1. Elsewhere, and in every direct `ℚ[r,t,u]` lift, it is verified only
      after the fact.
    * *Over the polynomial ring* (where the stored branes live):
      * (a), (b), (e) are **false**. The envelopes have torsion `H_1` (`sl_4 ω_2` `S_1`, annihilated by `u_2`; the 16 of the 46
        one-stack words tested that repeat a colour). The `sl_4 ω_2` brane has torsion homology in degrees 1–4; for `D_4 ω_1`,
        `sl_5 ω_2` only the module complex was computed;
      * (c) holds with the normalisation `λ_min` forced at `H_0`: 12's `λ` at 44 of 47 records and smaller at 3; the ideal of
        admissible normalisations is principal, `(λ_min)`, at 10 steps (R20). The bare `ρ_p` can itself be the module map
        (`sl_4 ω_2` `S_5→S_4`, `λ = 1`);
      * (d) holds in the five cases by the computed vanishing of the Hom-complex groups over `ℚ[r,t,u]`; no argument explains
        it.
    * **20 Conjecture 7.2 (restated after R20).** For minuscule `(g, ω_k)` with every colour at most twice in `P`, (a), (b),
      (c), (e) hold over the Laurent ring. Then (d) follows from 20 Prop. 7.1, and the brane is the BGG-type resolution of `L`.
      **20 Expectation 7.3:** the same for every minuscule `(g, ω_k)`. It is an expectation only, with no computed evidence
      beyond first-order `Hom` at 47 records (including `sl_6 ω_3`, `D_5 ω_5`).
    * *What a theorem needs* (20 §7, list completed after R20). Over the Laurent ring:
      1. one-stack exactness `H_{>0}(C(w)) = 0`. For multiplicity ≤ 2, 06 Cor. 9.4 gives it after localising at the discriminant
         `Δ` (Theorem 23), and what remains is that `H_{>0}` has no `Δ`-torsion. Beyond multiplicity 2 the localised statement
         itself is unproved (it needs 06's comparison map), and cyclic stacks have no tree cube;
      2. exactness of induction (freeness of `A` over the separated subalgebra, from (F1); for two red strands section 2½);
      3. `Hom(Δ_{J'}, Δ_J)` of rank one in the gluing degree;
      4. `Hom(Δ_k, Δ_m) = 0` for non-square pairs of order 2 (only to get strictness for free);
      5. on each square, `Hom` of rank one with both path composites non-zero;
      6. the class of twisted complexes: indexed by the order ideals, in the brane's degrees;
      7. non-triviality of the first-order classes.

      Over `ℚ[r,t,u]` there is no resolution statement to use. One needs the vanishing of the specific Hom-complex groups (true
      in the five cases) and the existence of the lift with `λ_min`. **The descent from the Laurent ring to `ℚ[r,t,u]` has no
      argument**; the rescaling of 20 §6 is not one.
  * *Status of 09 Conjecture R and 14 Conjecture 6.4(a) after 18:* for one twin with a free linker and (M2) the explicit division
    edge is exact and anti-chain — **proved** (18 Theorem 2.8, refereed in R18). That it is homotopic to the true `G_AB/λ`, `G_BC/μ`
    is still computed only (14: equal term by term at 25 of 34; 16 §2: every stored component splits through such data).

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
* **Section 2½, 08–13, by kind** (09, 10, 12 refereed in R09_12, 08, 11 in R08_11, with post-referee parts
  as stated in section 2½): combinatorial — 11 Lemmas 4.5′, 4.11, Prop. 5.3, and the post-referee 11
  Lemmas 4.5″ (bubble sort = basis braid), 5.4 (second-kind slots); degrees and the linear
  independence of the parameter degrees — 09 Prop. 2.2 with Lemmas 2.3, 2.4, 10 Prop. 5.3 (given its rank
  computation, or by 09 Lemma 2.3), 08 Props. 1.3, 1.4 (which use 04 Cor. 7.2, hence (F1)); only the
  presentation — 09 Thm. 7.1, Prop. 8.2, Cor. 11.2, 12 Lemma 1.1, Thm. 2.3. *14 (R14_15):* formal homological algebra —
  14 Prop. 1.1 with its Koszul clause and Lemma 1.0′ (the sign rule of `formula.py`, Prop. 6); the presentation and
  (F1′) — 14 Props. 2.1 (given (★)), 3.1 (injectivity of `ζ'·`); polynomial algebra — 14 Lemma 4.1 and the ideal
  statement of 14 §4.2; combinatorial — 14 Lemma 5.1; linear algebra — 15 Lemma 1.2′. *16 (R16), 18 (R18; its post-R18 parts R19, except Remark 6.2), 19 (R19; Lemma 2.6′ not independently refereed) — the gluing chain in Tier 1, section 2.9:*
  formal homological algebra — the splitting of 16 §1, 18 Lemma 5.1, Prop. 5.2, Prop. 4.3, Theorem 4.4 (given Lemma 4.2); the
  presentation and (F1′) — 16 Lemma 3.3, 18 Lemmas 2.2–2.6, Theorem 2.8 (with 06 Thm. 6.2), Prop. 3.0 (06 Def. 6.2 and the
  product rule 06 (6.1)), Lemma 4.2, Prop. 4.5, 19 Lemmas 2.1–2.7, 2.6′ and Theorem 19.1 (bracket calculus, a finite
  list of polynomial identities); combinatorial — 18 Lemma 2.1, the coverage classification and 18 Cor. 4.6′(a) (`γ_b = 0`), 19 Lemma 1.1.
* **Tier 2** would have to be redone by verified code; every `klrw`-based row rests on the unproved
  identification of Definition A.1 with `klrw`.
* **Fixed definitions:** §1.1 with its signs; `β` = 01 Def. B.10 (other reduced words only where
  Theorem 16 allows); `κ` in the exterior-algebra form of 06 §6.1.
