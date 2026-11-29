# 12 — A generator for the adjacent gluing maps of the cup (I-) brane, tested by direct composition

## REVISION NOTES (fixer, 2026-11-29, in response to `R09_12_referee.md`)

Point numbers are those of the report's §C. Changes made after the report are **not refereed**.
* **C3 (Theorem 2.3, proof step (a)).** The citation "far commutation for `h_y`, `y ≠ s`" was wrong when `s`
  and `y` lie in the same block (both moves cross the red strand and the inner strands). Replaced by the
  argument of 09 Prop. 8.2, written out case by case (no pair crossed twice, both products reduced diagrams
  of one bijection, no bad braid move in a multiplicity-free block). The rest of the proof is unchanged;
  added: the referee's independent tests and the scope remark (R09_12 §B.3), and the pointer to the
  restated 09 Corollary 11.2 / corrected 09 Theorem 7.1.
* **C5 (H_0 criterion, §0).** "the term `λρ^X` of `G(∅→∅)`" → "the component `G(∅→∅)`"; the conclusion is now
  "not null-homotopic over the polynomial algebra" (the span enumerated has polynomial coefficients); the
  sign `G(∅→∅) = −Σ h d_J` and the reason why only one-element vertices contribute are written out; the
  referee's observation recorded: at every step examined the span is empty, so the test reduces to
  `G(∅→∅) ≠ 0` (a degree statement). Also noted at §3.4.
* **C8 (Lemma 1.1).** Hypothesis `d_{J'}² = d_J² = 0` and the first-then composition convention stated.
* **C11.** Smallest failing source of `D_5 ω_1` step 0 corrected in §4 and §7 item 3 to the one in the log,
  `p1=BL p2=C p3=C p4=BR p5=BR …` (`12_logs/scale_D5_w1.log`, confirmed by me; same in the referee's rerun).
* Conjecture 6.1: the referee's new evidence (`D_6 ω_6`, `sl_7 ω_3`: 28 of 28 unique-colour steps with
  repeated colours in the blocks) added as computed. §7 Status: referee status recorded.
* Disagreement (minor, on a reason only): R09_12 §B.3 justifies "over the polynomial ring" by "the degree
  pieces are finite-dimensional over ℚ only with polynomial coefficients". I did not adopt that sentence:
  by the independence of the parameter degrees (09 Lemma 2.3) a fixed braid and dot monomial admit at
  most one parameter monomial of a given degree, and the `q`-degree fixes the number of dots, so the degree
  pieces are finite-dimensional over the Laurent ring too. The reason the conclusion is stated over the
  polynomial algebra is that the span tested is enumerated with polynomial coefficients; the Laurent span
  can be larger. The repair itself is as the referee asked.

## RESUME NOTES (keep up to date)

* **Finished.**
  * `checks/12_lib.py`: tree-formula envelopes built lazily per vertex (two punctures, global numbering,
    klrw basis braids), generated maps, the direct-composition test `d_{J'}G + G d_J = 0`, the exterior
    signs (`ext_sign`, `strand_sign`).
  * Step 1 (unique moving colour, `checks/12_unique.py`): Rule 11.1 with a **closed** sign rule passes at
    every unique-colour step of sl_4 ω_2 (4), sl_5 ω_2 (6, incl. the two twin-pair steps where 09 failed),
    D_4 ω_1 (4), D_4 ω_3 (4), D_5 ω_1 (4, no data), sl_6 ω_2 (8/8, no data); all vertices;
    negative controls detected; H_0 non-triviality test positive everywhere. Equal to N term by term on
    all 18 data components (§2.5).
  * Step 2 (repeated colour, `checks/12_full.py` + `checks/12_sigma.py`): σ-symmetric generator; = N on 34
    of 35 adjacent data components (§3.4); D² = 0 at every step of sl_4 ω_2, D_4 ω_1, D_4 ω_3, sl_5 ω_2.
  * Step 3 (scale, `checks/12_scale.py`): §4 tables (sl_6 ω_2, D_5 ω_1 all vertices; sl_6 ω_3, sl_7 ω_2,
    D_5 ω_5 sampled). Step 4 (`checks/12_higher.py`, `checks/12_massey.py`): §5 (whole sl_4 ω_2 and D_4 ω_1
    branes close with the generated first-order maps + N's higher components).
  * Step 5 (2026-11-29): §6 = the self-contained statement (definitions 6.1, terms 6.2, X part / coefficients /
    signs 6.3, Conjectures 6.1–6.2, coverage table 6.5); §7 = status and the open points with their smallest
    counterexamples (all computed: `typeII_fail_A4_w2.log`, `defect_*.log`, `second_order_A3_w2_S2S0.log`);
    H_0 test of the σ-generator positive at all 56 steps of sl_4, sl_5, D_4 ω_1, D_5 ω_1, sl_6 ω_2
    (`h0_sigma.log`).
* **Doing now:** — (round finished). An unrequested E_6 ω_1 sampled run was stopped after 5 steps: all five
  have a repeated moving colour (multiplicities 2–4) and many type-II interlacings, and fail, as expected
  (log `scale_E6_w1.log`).
* **Next (if resumed):** the open points of §7 in this order: role multiplicities for two interlacings (sl_6 ω_2
  step 0, already wrong at the base vertex), nesting depth 3 (D_5 ω_1 step 0), spectator pairs incomparable with
  `p` (D_5 ω_5 step 3), type II (sl_5 `S_9→S_8`, data chain), a generator for second-order components.
* **Machine:** shared; at 12:00 the load was ≈ 55 on 14 cores and sampled runs were starved (stopped, then
  relaunched sequentially, `12_scale.py`); later runs took 5–40 s per step.
* **Where:** logs `checks/12_logs/`: `unique_*.log` (step 1), `scale_*.log` (σ-generator, every case incl.
  sl_4, sl_5, D_4), `compare_sigma_final.log` (vs N), `massey_*.log` (§5), `defect_D5_w5_s3.log`; scripts §8.

---

## 0. Conventions and tools

Everything as in `PROOFS.md` §1, 09 §0, 10 §§1, 12 (products first-then; a component `v → w` is an element
of `e_v A e_w`; envelopes are products of two tree-formula stacks with the global numbering — left stack
innermost first, then the right stack innermost first — and klrw basis braids). One adjacent step:
`J' = J ⊔ {p}`, `p` minimal in `P ∖ J`; `X` = the block `J` with `W_L`, `Y` = the block `K' = P ∖ J'` with
`W_R`. Default chains (`12_lib.StepData`): left word of `S_J` = `J` in the order of the linear extension,
left word of `S_{J'}` = that plus `p` (outermost); right word of `S_{J'}` = `K'` innermost = maximal first,
right word of `S_J` = that plus `p` (outermost). Data comparisons use the chains of the data.

A vertex is the set `U` of elements with `ε = 1` (`BL` in the left stack, `C` in the right stack).
**Test by direct composition** (`12_lib.check_all`): for every (or every sampled) source vertex `U` of
`S_{J'}`, `Σ_u d_{J'}(U,u)G(u) + Σ_w G(U,w)d_J(w) = 0`, with `d` the tree formula computed at the vertices
needed, `G` the generated map; no hom space, no solver.

**Convention check [computed].** The stored N-representatives of 10 (tree-formula records), multiplied by
the vertex sign `(−1)^{|U|}`, satisfy `d_{J'}G + G d_J = 0` for my envelopes at every source (all 6
components of sl_4 ω_2, `12_data.py`); so 10's maps and mine differ by exactly that vertex twist.

**Non-triviality (H_0 test)** (`12_unique.h0_test`) **[revised after R09_12 §C.5]**. Work over the
polynomial algebra (base `ℚ[r, t, u]`, the parameters not inverted). If `G = d_{J'}h − hd_J` for a homotopy `h`
with coefficients in the polynomial algebra (which may be taken homogeneous of the degree of `G`, since
`G` and the differentials are homogeneous), then at the bottom vertex `∅` of `S_{J'}` (no outgoing `d_{J'}`)
`G(∅→∅) = −Σ_{w'} h(∅,w') d_J(w',∅)`, and every component of `d_J` into `∅` starts at a one-element vertex
(every term of the tree formula lowers `|U|` by one), so `G(∅→∅)` lies in the span
`Σ_{|w'|=1} e_∅ A e_{w'} · d_J(w',∅)` of the degree of `G`. If the **component** `G(∅→∅)` is not in this span
(finite linear algebra over ℚ: the homogeneous elements of a fixed degree with polynomial coefficients,
enumerated by `09_lib.monomials_of_degree`), `G` is **not null-homotopic over the polynomial algebra**.
*Proof.* `d_{J'}` has no component out of `∅`. ∎ (A sufficient test; it does not see classes that vanish on
`H_0`. The first version said "the term `λρ^X` of `G(∅→∅)`"; for Rule 2.1 the component consists of this
one term, and `12_unique.h0_test` always tested the whole component.) *Observation (R09_12 §B.3, §E):* at
the degree of the gluing map the span is **empty** — no homogeneous homotopy component out of `∅` exists —
at every step where it was examined (all 26 adjacent steps of `sl_4 ω_2`, `sl_5 ω_2`, `D_4 ω_1`, repeated
colours included, with 12's enumerator and with the referee's own, `R09_logs/h0_span_sizes.log`; the 7
steps of `sl_8 ω_1`, `R09_logs/h0_A7_w1.log`). There the test is a pure degree statement: it reduces to
`G(∅→∅) ≠ 0`. This explains why it never failed (§§2.5, 3.4); that the span is empty in general was not
shown.

**Degree principle** (10 Prop. 5.3, used constructively in `12_full.ParamSolver`): the parameter monomial
of a term is the unique solution `e ∈ ℤ^{params}` of `Σ e_i deg(param_i) = deg(target) − deg(source) +
offset − deg(braid) − deg(dots)`; the offset is fixed by `(i)` at `∅`, and the whole map is multiplied by
the least monomial making every term polynomial.

## 1. Exterior-algebra signs

Identify the vertex `U` of an envelope `E` with the wedge `g_U` of odd generators `g_q` (`q ∈ U`) **in the
slot order of `E`**. The tree formula is then an intrinsic operator: `κ(I;j,F) = ⟨g_J, ι_R(g_j) θ_F g_I⟩`
(`ι_R` = right contraction, `θ_F` = in-place replacement `g_b ↦ g_a`, `= ε_L(g_a)ι_L(g_b)`), times the
connector sign, which is constant on each configuration type (the connector is a pair member or the mover,
whose state is fixed). [Read off from `formula.Stack.koszul`.]

**Lemma 1.1 [proved].** Let `T` be an operator `Λ(g) → Λ(g)` (with algebra-element coefficients) and put
`G(U → U2)` = coefficient of `g_{U2}` (slot order of `S_J`) in `T g_U` (slot order of `S_{J'}`). Assume
`d_{J'}² = 0` and `d_J² = 0`. Then the cone `S_{J'} ⊕ S_J` with `D = d_{J'} + d_J + G` (twisted-complex
convention, 09 §0) satisfies `D² = 0` iff `T d_{J'} + d_J T = 0` as operators — compositions of operators
being read with the algebra coefficients multiplied in the order of application (first-then, the
convention of 09 §0), so that this operator identity is the matrix identity `d_{J'}G + Gd_J = 0`. *(Revised
after R09_12 §C.8: the hypothesis `d² = 0` on the envelopes and the composition convention were implicit.)* *Proof.* Embed `S_{J'}` as `a ∧ Λ(g)` for one more odd generator
`a`; right contractions `ι_R(g_s)` and `ι_L(a)` commute (both odd, `ι_R(ξ)m = (−1)^{|m|+1}ι_L(ξ)m`), so
the total differential is `Σ ι_R(g_s)(…) + ι_L(a)T` and its square is `ι_L(a)(T d_{J'} + d_J T)`. ∎

So a sign rule = a choice of `T`. Two exterior signs are used (`12_lib`):

* `ext_sign(U → U2; p ↦ y)` = sign of `P ∘ R_{p→y}`, `P = (−1)^{|U|}`, `R` = in-place replacement
  (`ε_R(g_y)ι_R(g_p) = ε_L(g_y)ι_L(g_p)`), read in the target slot order;
* `strand_sign(U → U2; σ)` (for terms with label exchanges): `P`, then every source generator is
  **transported along its strand** (`g_q ↦ g_{σ(q)}` if the strand of `q` ends up), the generators of strands
  ending down are replaced in place by those of the strands starting down and ending up (matched in slot
  order), then sorted into the target slot order. For terms without exchange the two agree.

## 2. The unique moving colour

**Rule 2.1 (09 Rule 11.1 with closed signs).** Let `c(p)` occur once in `P`. X-chain `y_0 > y_1 > … > y_s`
(`y_0` the element of `J` below `p` of adjacent colour, `y_{i+1}` the one below `y_i` of colour adjacent to
`c(y_i)`; `y_{s+1} := W_L`), Y-chain `y'_0 < … ` in `K'` dually (`… := W_R`); `t(a→b) = t_{c(a)c(b)}`,
`t(y→W) = u_{c(y)}`; `e_X, e_Y` as in 09 §2; `λ = e_Y·m/g`, `μ = e_X·m/g` (`g = gcd`, `m` the least monomial
making all `c_i, c'_i` polynomial); `c_0 = λt(y_0→p)/t(y_0→y_1)`, `c_i = c_{i−1}t(y_i→y_{i−1})/t(y_i→y_{i+1})`,
`c'_i` likewise with `μ`. Then

    G = P ∘ [ λ ρ^X Π_{p∉U} + μ ρ^Y Π_{p∈U} + Σ_i (−1)^i c_i h_{y_i} R_{p→y_i} − Σ_i (−1)^i c'_i h_{y'_i} R_{p→y'_i} ],

`ρ^X`: `p: A→BR`, `ρ^Y`: `p: BL→C`, `h_y`: `p: BL→BR` and `y` one region to the right (`A→BL` in `X`,
`BR→C` in `Y`) — bare klrw basis braids of the identity bijection, dot-free; matrix entries read in the slot
orders as in Lemma 1.1. Equivalently, coefficient × `ext_sign`: `(i)` `+λ`, `(ii)` `+μ`, `(iii y_i)` `(−1)^i c_i`,
`(iii y'_i)` `−(−1)^i c'_i`. (In bipartite form: the sign of `(iii y)` is `−η(y)` on the X side and `+η(y)` on the
Y side, `η(y) = ±1` the product of the Dynkin bipartite signs of `c(y)` and `c(p)` — the chain alternates
classes.)

**Conjecture 2.2 (theorem-shaped).** For every minuscule representation, every adjacent step whose moving
colour occurs once in `P`, with tree-formula envelopes (any chains), the map `G` of Rule 2.1 satisfies
`d_{J'}G + G d_J = 0`, is homogeneous, and is not null-homotopic; it equals the normal form N of 10 (up to the
vertex twist `(−1)^{|U|}` and, for klrw-built envelopes, a vertex coboundary).
*Hypotheses used in the rule:* the chains are unique (each `y_i` has exactly one element of adjacent colour
below it in `J`; true in all cases tested — the script reports otherwise).

**Theorem 2.3 [proved] (09 Cor. 11.2, with the explicit sign rule).** Conjecture 2.2 (the chain-map part)
holds if in addition the colours of `J` are pairwise distinct and so are those of `K'`.
*Proof.* Lemma 1.1 reduces `D² = 0` to `T d_{J'} + d_J T = 0` for the operator in brackets composed with `P`.
The blocks are multiplicity-free, so `d_{J'}, d_J` are `δ₀ = Σ_s m_s ι_R(g_s)` (no exchange pairs). (a) For
`s ≠ p` and any piece other than `h_s`, the diagram `m_s` (from `d_{J'}` before the piece, resp. from `d_J`
after it) and the piece's diagram `D` satisfy `m_s·D = D·m_s` as elements between the same idempotents, while
`ι_R(g_s)` anticommutes with `P` and commutes with `Π`, `R_{p→y}` (`s ∉ {p, y}`): these contributions cancel.
The diagram identity, case by case *(written out after R09_12 §C.3; the first version cited "far
commutation" also for `s, y` in the same block, which is wrong: both moves cross the red strand and the
inner strands of that stack)*:
  * `D = ρ^X`, `s ∈ J`, or `D = ρ^Y`, `s ∈ K'`: naturality of `ρ^X`, `ρ^Y` (09 Theorem 7.1(b), first half —
    its proof is unaffected by the sign correction of 09 §7);
  * `D = ρ^X`, `s ∈ K'`; `D = ρ^Y`, `s ∈ J`; `D = h_y` with `s` and `y` in different blocks: the two diagrams
    move disjoint sets of strands at disjoint positions ((R1));
  * `D = h_y` with `s ≠ y` in the same block (say `X`; `Y` is the same with the right stack): this is 09
    Prop. 8.2, `Φ_sΨ_y = Ψ_yΦ_s` for `s ≠ y`. Here directly: `m_s` moves the strand of `s` from the right
    to the left of `W_L`, crossing `W_L` and the strands of the slots inner to `s` once each; `h_y` moves
    the strand of `y` back from the left to the right of `W_L`, crossing `W_L` and the strands of the slots
    inner to `y`; the strand of `p` (between the blocks) and the block `Y` are not touched. In either
    product (`m_s` then `h_y`, or `h_y` then `m_s`) no pair of strands is crossed twice: the only pair
    crossed by both factors could be `{s, y}`, and it is crossed only by the move of the outer of the two
    slots. So both products are reduced diagrams of the same bijection (identity labels, same end states).
    The block's colours are pairwise distinct, so no braid move between them is bad (a bad triple
    `(c, c', c)` or `(k, W, k)` needs two black strands of one colour); by Matsumoto (F3) and the exact
    braid and commutation relations (R1), (R4) the two products are equal. (In the language of 09 Prop. 8.2:
    the multiplicity-free cube is its own intertwiner cube, `φ = ψ` at every crossing, `m_s = Φ_s`,
    `h_y = Ψ_y`.)

(b) `s = p`: `T` and `ι_R(g_p)` give
`P ι_R(g_p)(λ m^X_pρ^X − μρ^Y m^Y_p) = P ι_R(g_p)(λP_X − μP_Y)` (09 Thm. 7.1(c): bigons `P_X = Q(p,y_0)` or
`u_k x_p`). (c) `s = y` for a chain piece: `P[ε_R(g_y)ι_R(g_p)ι_R(g_y)(m_y h_y) − ι_R(g_y)ε_R(g_y)ι_R(g_p)(h_y m_y)]`
`= −P(ε_Rι_R + ι_Rε_R)(g_y) ι_R(g_p) P_y = −P ι_R(g_p) P_y`, with `P_y = m_yh_y = h_ym_y` the bigon of `y` with
the strands inner to it — by the minuscule identity for `y` (no element of its colour below it) exactly one
factor `Q(y, y_{+})` or `u x_y` (09 Cor. 11.2). Summing: `P ι_R(g_p)[λP_X − μP_Y − Σ_X(−1)^ic_iP_{y_i} +
Σ_Y(−1)^ic'_iP_{y'_i}]`; the bracket vanishes by the telescoping (`Σ_i(−1)^ic_iP_{y_i} = λt(y_0→p)x_{y_0}`, the
same for Y with `μ`) and `λt(p→y_0) = μt(p→y'_0)` (`λe_X = μe_Y`). (d) All other composites vanish
(`ι_R(g_p)² = 0`, `ε_R(g_y)` on `g_y`-containing monomials). ∎ (This replaces 09's sign recipe by an explicit
one; checked against the computation: it is what `12_unique.py` implements.)

*Referee pass (R09_12 §B.3).* The proof was rechecked line by line: correct, with the one wrong citation in
step (a) repaired above (post-referee wording of step (a); the argument is that of 09 Prop. 8.2). The
referee's own implementation of Rule 2.1 from the text passes direct composition at every Theorem-2.3 step
of five cases not used here — `D_6 ω_1` (4 steps, all 1024 sources; also with random chains), `D_7 ω_1` (4,
200 sampled), `sl_8 ω_1` (7, all 128, `p` the minimum and the maximum included), `sl_7 ω_2` (4, all 1024; random
chains, 300 sampled), `sl_8 ω_2` (4, 256 sampled) — with negative controls detected (`R09_logs/rule21_*.log`).
*Scope.* "For every minuscule representation" in Conjecture 2.2 is wider than the cases where the
hypotheses of Theorem 2.3 can hold: no colour occurs once in the posets of `E_6 ω_1`, `E_6 ω_6`, `E_7 ω_7`,
and among the enumerated cases the steps under Theorem 2.3 occur for `ω_1`, `ω_2` (and duals) of `sl_n` and
`ω_1` of `D_n` only (none in `sl_6 ω_3`, `sl_7 ω_3`, `sl_8 ω_3`, `D_5 ω_5`, `D_6 ω_6`; `R09_logs/thm23_coverage.log`).
In 09's matrix language the map of Rule 2.1 is 09 Corollary 11.2 (restated there after R09_12 with these
signs as explicit vertex twists); its blocks `a → b''`, `b' → c` are the corrected 09 Theorem 7.1(b).

**Where the proof stops when a block has a twin pair.** Then `d` has exchange terms and `[d, h_y]` is no
longer diagonal: computed (`12_residual.py`), at sl_5 ω_2 `J = {p1..p4}, p = p5`, the off-diagonal part of
`[d, h_{p3}]` is `−r_2t_23·c_0·E` and that of `[d, h_{p1}]` is `+r_2u_2·c_1·E` (`E` = the pure exchange of the
pair `(p1,p4)` together with `p5: BL→BR`); they cancel by the same telescoping relation `c_0t_23 = c_1u_2`;
the same at `J = {p1}, p = p2` on the Y side (pair `(p3,p6)`). *Conjecture 2.4:* `[d, h_y] = t(y→y_+)X_y +
t(y_+→y)X_{y_+}` with chain endomorphisms `X_q` (`= x_q` for a colour occurring once, `x_q + r·(exchange
terms)` otherwise), so the telescoping is formal. Not proved.

**2.5 Results [computed].** (`12_unique.py`, logs `12_logs/unique_*.log`.)

| case | unique-colour steps | sources checked | D² = 0 | H_0 non-trivial | negative controls | vs N (data) |
|---|---|---|---|---|---|---|
| sl_4 ω_2 | 4 | all (16) | 4/4 | 4/4 | detected | exact, 4/4 |
| sl_5 ω_2 | 6 | all (64) | 6/6 | 6/6 | detected | coboundary 6/6 (4 with factor `r_3t_34` / `r_2t_21`) |
| D_4 ω_1 | 4 | all (64) | 4/4 | 4/4 | detected | coboundary 4/4 |
| D_4 ω_3 | 4 | all (64) | 4/4 | 4/4 | — | coboundary 4/4 |
| D_5 ω_1 | 4 | all (256) | 4/4 | 4/4 | detected | no data |
| sl_6 ω_2 | 8 | all (256) | 8/8 | 8/8 | detected | no data |

The two sl_5 steps where 09's generator failed (`J={p1}, p=p2`; `J={p1..p4}, p=p5`) pass with the closed
rule; **09's failure was a sign problem only**, as 10 §12.3 suspected. The negative controls: flipping the
sign of one `(iii)` term at one source, or doubling `(ii)`, is detected every time.

## 3. The repeated moving colour

### 3.1 Signs **[computed on all tree records]**

With `strand_sign` as reference, the ratio coefficient / sign is **constant on each term type** in all
tree-formula records (sl_4 ω_2 steps 1, 5; D_4 ω_3 steps 1, 2, 6, 7). The constants follow one rule
(`N_X`, `N_Y` = numbers of elements of colour `c(p)` in `J`, `K'`; `N(y)` = number of elements of colour
`c(y)` inner to `y` in its stack of `S_J`; `η` as in §2):

    (i) (−1)^{N_X} λ,   (ii) (−1)^{N_Y} μ,   (iii y): −η(y)(−1)^{N(y)}·|c_y| (y ∈ X),  +η(y)(−1)^{N(y)}·|c_y| (y ∈ Y),

the exchange corrections of `p`'s own pair carry the sign of `(ii)`, those of a spectator pair `(a', b')` the
sign of `(iii b')` (up to one global sign per record, the normalisation of 10). For a unique colour this is
Rule 2.1. The factors `(−1)^{N}` are the signs of the renormalised bigons (09 Obs. 5.1).

### 3.2 The Y-side rules (`12_full.py`)

Treat `p` as the outermost element of the right stack of `S_J`, in state `BR` ("down") in all `G_BB` terms.
A *pair* = two consecutive comparable elements `a` (inner) < `b'` (outer, by depth) of one colour in one
stack; linkers `z_in`, `z_out` (inner/outer by depth) = the elements between them of adjacent colour (always
two). The pair `(b, p)` is `p`'s own pair (side R: partner `b ∈ K'`). For every pair of the right stack (a
spectator pair only if `b'` is comparable with `p`):

| `b'` | term (all with `p: BL→BR`) | present iff | coefficient (monomial from the degree) |
|---|---|---|---|
| down | **T1** (= X(b) for the own pair): the strand of `b'` goes up into `a`'s slot, `a`'s strand to `b'`'s slot | `a` down, `#(z up) ≥ 1` | one: `∝ r t_{c,c(z_up)}`; two: dots `t_{c,c(z_out)}Q(b',z_in) + t_{c,c(z_in)}Q(a,z_out)` |
| down | **T2** (= X(y_in)): `z_in` raised, strands of `a, b'` exchanged, regions kept | `z_in` down | dotted `Q(z_out, a)` iff `a` down and `z_out` up |
| up | **T3**: `a` raised into `b'`'s slot | `a` down, `#(z down) ≥ 1` | dotted (same polynomial as T1) iff both down |
| up | **T4**: `z_in` raised, exchange | `z_in` down, `a` up | dotted `Q(z_out, b')` iff `z_out` down |

and `(iii q)` (`q` comparable with `p`, movable) with integer multiplicity: 1 by default; if `q` has a *role* the
sum of the role values: `q = z_in`: `[z_out up]` (b' down) resp. `[z_out, a both down or both up]` (b' up);
`q = a`: 1 (b' down) resp. `[#(z up) ∈ {0, 2}]` (b' up). Same rules (Rule 8.2(b) only) for pairs of the left
stack. `Q(y,z) = t(y→z)x_y + t(z→y)x_z`, dots at the source.

**The ±2 [answered].** At D_4 step 1 (`p = p1`, own pair `(p6, p1)` with linkers `p5, p2`, which are
themselves a pair) the coefficient 2 of `(iii p5)` is the sum of two role values: `p5` is `z_in` of the own
pair (value `[p2 up]`) and `a` of the spectator pair `(p5, p2)` (value `1` or `[#(z up) ∈ {0,2}]`): **two
coinciding terms of the rule, no new rule** (both are uncrossed `(iii p5)` diagrams).

### 3.3 The left side is the σ-image (`12_sigma.py`)

`σ` = mirror ∘ transpose (10 §3) is implemented on klrw elements (word reversed, letters `i ↦ N−i`, sign
`−1` per crossing of two equal black colours, dots moved to the other end with mirrored indices, then
re-expanded in the klrw basis by klrw's multiplication). The mirrored step: poset reversed, red colours
exchanged, `J^σ = P ∖ J'`, chains `(right, left)`; vertices `U ↦ P ∖ U`. **σ-symmetric generator:**

    G = Ypart(step) + α · ε σ(Ypart(mirrored step)) ε,

`ε` the vertex signs with `σ(d^σ) = ε d ε` (determined along one chain of elementary moves per vertex, the
ratio asserted to be ±1 on each move used; that they form a coboundary on *all* components is not checked
separately — it is implied wherever the final `D² = 0` test passes), `α` the monomial and sign fixing `(i)` to `(−1)^{N_X}·λ·strand_sign` with `λe_X = μe_Y`.
**Answer to the brief's question: yes** — on side L, Rule 8.5's failures (10 §8) are a basis effect: the
σ-image of the side-R rule, re-expanded in the klrw basis, is the side-L N-representative exactly (sl_4 step
5: 35/35 terms; D_4 ω_3 steps 6, 7: 172/172, 210/210).

### 3.4 Results on the data [computed]

| case | components | D² = 0 (direct, all vertices) | = N term by term |
|---|---|---|---|
| sl_4 ω_2 (tree) | 6 | 6/6 | 6/6 exact (signs included) |
| D_4 ω_3 (tree: steps 1, 2, 6, 7) | 8 (all) | 8/8 | 4/4 tree records exact |
| D_4 ω_1 (klrw) | 8 | 8/8 | 8/8 (coboundary; factor `t_21`, `u_1t_21` at 2) |
| sl_5 ω_2 (klrw) | 13 | 12/13 components (data chains); 12/12 steps (type-I chains) | 12/13 (coboundary) |
| D_4 ω_3 (klrw, all 7 steps) | 8 | 8/8 | 8/8 (coboundary) |

**Non-triviality** (H_0 test of §0 applied to the σ-generator, `12_h0.py`, log `12_logs/h0_sigma.log`): positive
at every step of sl_4 ω_2 (6), sl_5 ω_2 (12), D_4 ω_1 (8), D_5 ω_1 (10), sl_6 ω_2 (20), repeated colours
included (56 of 56 steps). (At every step where the span was examined it is empty, so this is the degree
statement `G(∅→∅) ≠ 0`, §0, R09_12.)

### 3.5 Interlaced pairs

Two pairs `π_1, π_2` of one stack are *interlaced* if a member of each is a linker of the other (as
intervals: `lo_1 < lo_2 < hi_1 < hi_2`, adjacent colours — the linked pairs of the tree formula). With
`a(π_1)` a linker of `π_2` and `b'(π_2)` a linker of `π_1`: **type I** if `a(π_1) = z_in(π_2)` and
`b'(π_2) = z_out(π_1)`, **type II** if `a(π_1) = z_out(π_2)` and `b'(π_2) = z_in(π_1)` (depends on the chain).

**Dot completion (type I) [computed: fitted on sl_5 `S_1→S_0`, 2 + 2 terms; validated on sl_6 ω_2].** A
dotted term whose dot polynomial contains `x_q`, `q = z_in` of a pair `(a', b')` with `a'` down and `b'` up (the
state in which the tree formula exchanges that pair when `q` moves), is completed by the term with the same
strands composed with the label swap of `(a', b')` (regions kept), monomial from the degree, same sign as the
dotted term; and for an element whose only roles are "`a` of the own pair" and another role, the own-pair
role does not add. (The dot `x_q` on a linker is not a chain endomorphism; the completion is the exchange part
of the operator `X_q` of Conjecture 2.4.) With this, **sl_5 `S_1→S_0` equals N exactly (212/212 terms) and
`D² = 0` at all 64 sources**; the completion with the opposite sign fails (52/64).

**Type II is open.** The σ-transported data of sl_5 `S_9→S_8` (`12_typeII.py`) show a family of double
exchanges: the raise of the own pair's inner linker (= outer member of the spectator pair) comes in all its
exchange-corrected versions (T1/T3 of the spectator pair) combined with the own pair's exchange —
recursive trees of corrected raises. Not formulated. Since the chains are free, the generator chooses
chains without type II where possible (`12_scale.choose_chains`, random linear extensions): possible at
both sl_5 steps (then **all 12 steps of sl_5 ω_2 pass D² = 0**) and at all steps of sl_6 ω_2 tested, not
possible at some steps of sl_6 ω_3.

## 4. Scale: cases without data [computed, `12_scale.py`, logs `12_logs/scale_*.log`]

σ-symmetric generator, chains chosen type-II-free when possible, direct composition at all sources (D_5
ω_1, sl_6 ω_2: 256 vertices per envelope) or at sampled sources.

| case | steps | sources / step | pass | fail | failing steps: configuration |
|---|---|---|---|---|---|
| sl_5 ω_2 (data exist) | 12 | all 64 | 12 | 0 | — |
| D_5 ω_1 | 10 | all 256 | 8 | 2 | 0, 9 (`p1`, `p8`): three **nested** pairs `(p1,p8) ⊃ (p2,p7) ⊃ (p3,p6)` |
| sl_6 ω_2 | 20 | all 256 | 18 | 2 | 0, 19 (`p1`, `p8`): three pairs in an interlacing chain (two type-I interlacings) |
| sl_7 ω_2 | 30 | 12 sampled | 24 | 6 | 0, 2, 3, 24, 28, 29: two or three interlacings (all type I) |
| sl_6 ω_3 | 30 | 24 sampled | 24 | 6 | 0, 1, 2, 27, 28, 29: type II unavoidable (200 random chains), colour 3 three times at 0, 29 |
| D_5 ω_5 | 20 | 16 sampled | 12 | 8 | 0, 1, 18, 19: type II / mixed, a colour three times; 2, 3, 16, 17: one type-I interlacing only (mechanism at step 3 in §7: a spectator pair whose outer member is incomparable with `p`) |

By configuration (sampled cases: all sampled sources):

| configuration of the step | sl_6 ω_2 | sl_7 ω_2 | sl_6 ω_3 | D_5 ω_1 | D_5 ω_5 |
|---|---|---|---|---|---|
| unique colour (any interlacing) | 8/8 | 10/10 | 12/12 | 4/4 | 4/4 |
| repeated, no interlacing | 6/6 | 6/6 | 4/4 (mult 3, partners on **both** sides) | 4/6 (depth-3 nesting fails) | 6/6 (incl. 2 with partners on both sides) |
| repeated, one type-I interlacing | 4/4 | 8/8 | 8/8 | — | 2/6 |
| two or more interlacings / type II | 0/2 | 0/6 | 0/6 | — | 0/4 |

**All unique-colour steps pass** in every case (D_5 ω_1: 4, sl_6 ω_2: 8, sl_7 ω_2: 10, sl_6 ω_3: 12, D_5 ω_5: 4;
the σ-generator is Rule 2.1 there); with the dedicated generator `12_unique.py` (all vertices, H_0 test,
negative controls) D_5 ω_1 4/4 and sl_6 ω_2 8/8. **Repeated colour, at most one interlacing (type I), nesting
depth ≤ 2:** sl_5 ω_2 6/6, sl_6 ω_2 10/10, sl_7 ω_2 14/14, sl_6 ω_3 12/12 (4 of them with the moving colour three
times and partners on both sides), D_4 ω_1, ω_3 all, D_5 ω_1 4/4 — but D_5 ω_5 only 8/12 (steps 2, 3, 16, 17
fail). Apart from D_5 ω_5 the failures are exactly the configurations absent from the data used to fit the
rules (two interlacings, type II, nesting depth 3).

**Smallest failing component, D_5 ω_1 step 0** (`J = ∅`, `p = p1`, default chains; 22 of 256 sources fail;
smallest failing source `p1=BL p2=C p3=C p4=BR p5=BR p6=BR p7=BR p8=BR` (corrected after R09_12 §C.11: as in `12_logs/scale_D5_w1.log`)). The defect consists of
double exchanges `(p2,p7)&(p3,p6)` (e.g. `[p1:BL>BR p2:C>C(p7) p3:BR>BR(p6) p6:BR>BR(p3) p7:BR>BR(p2)]`) and
the pure label swap `[p1:BL>BR p2:C>C(p7) p7:BR>BR(p2)]`: the spectator pair `(p7,p2)` with `b' = p2` up has
two linkers `p6, p3` that are **themselves a pair** — nesting depth three, where D_4 (depth two) was the
only data. The correct map must contain exchange-corrected versions of T3/T4 of `(p7,p2)` with the exchange
of `(p6,p3)` (the dots `x_{p6}, x_{p3}` of the dotted T3 sit on members of a pair and need the same kind of
completion as the dots on linkers in §3.5). Not determined (a local solve on this component was not run:
256 + 256 vertices, beyond the time of this round).

## 5. Higher components [computed, `12_higher.py`, `12_massey.py`; logs `12_logs/massey_*.log`]

**Global sign.** Encode the whole brane in `Λ(a_q : q ∈ P) ⊗ Λ(g)`, `S_J ↔ (∧_{q∈J} a_q)∧Λ(g)` (`a`'s in the
order of the linear extension), the component `S_{J+p} → S_J` being `ι_L(a_p)∘T` (Lemma 1.1). In matrix
form: the generated component is multiplied by `(−1)^{#{q ∈ J : q before p}}`. With this sign:

* **incomparable movers** (two paths `S_k → S_{l_1}, S_{l_2} → S_m`): the two composites `G G` are equal
  up to exactly this sign (ratio `−1`, no monomial), so `Σ_l g_{kl}g_{lm} = 0` and no second-order component is
  needed (as N has none, 10 Rule 8.3): sl_4 ω_2 `S_4→S_1`, D_4 ω_1 `S_5→S_2`;
* **the whole brane** (sl_4 ω_2, D_4 ω_1, where 10 has full N-gluings): my generated first-order maps and
  10's stored higher components, transported by one set of vertex signs per envelope (a GF(2) system on all
  first-order coordinates, solvable: 168 equations / 102 unknowns, resp. 1294 / 520), satisfy the
  twisted-complex equation `d g_{km} + g_{km} d = −Σ_l g_{kl}g_{lm}` for **every** component: sl_4 ω_2 orders 2
  (4 components) and 3 (2), D_4 ω_1 orders 2 (6), 3 (6), 4 (2), 5 (2), each with a scalar `c_{km}` that is
  ±1 or the inverse of my normalisation monomial (`1/t_21` into `S_0`, `1/(u_1t_21)` out of `S_7`); and the
  sums of products vanish at every component that is zero in N (sl_4: 2, D_4: 3, all non-root-type pairs, 09
  Obs. 6.2). **So with the generated first-order maps the full cup brane closes, D² = 0 on all components.**
* **Not done:** a *generator* for the second-order components. They contain the ω_1 terms `(i)₂, (ii)₂,
  (iii)₂` (10 Rule 8.3) plus exchange terms in every computed case (all comparable mover pairs of sl_4 ω_2,
  D_4 ω_1, sl_5 ω_2, D_5 ω_1 involve a repeated colour — `sl_n ω_1` aside, two comparable unique-colour movers
  never occur in these cases), and no rule for those exchange terms was formulated; the test above uses N's
  components. Open.

## 6. The formula as it stands (self-contained statement)

### 6.1 Data and definitions

* **Input.** A minuscule poset `P` with colouring `c : P → Γ` (`Γ` simply laced), red colours `k = kL`
  (left) and `k* = kR` (right), a fixed linear extension `p_1, p_2, …` of `P` (the *index*), an order ideal `J`
  and an element `p` minimal in `P ∖ J`; `J' = J + p`, `K' = P ∖ J'`. *Chains:* a linear extension of `J` (the
  left stack of `S_J`, innermost first) and a reverse linear extension of `K'` (the right stack of `S_{J'}`,
  innermost first); `S_{J'}` has left stack `J`-chain + `p`, right stack the `K'`-chain; `S_J` has left stack the
  `J`-chain, right stack `K'`-chain + `p` (`p` outermost in both).
* **Envelopes.** `S_{J'}`, `S_J` = the tree formula of `NOTES.md` §2 for the two-stack word (global
  numbering: left stack then right stack, innermost first), klrw basis braids. A *vertex* is the set `U` of
  elements with `ε = 1`; the state of `q` is `A`/`BL` (left stack, `ε = 0/1`) or `BR`/`C` (right stack). *Down* =
  `A` or `BR`, *up* = `BL` or `C`. The *depth* of `q` is its position in its stack (1 = innermost). In `G_BB`
  terms below, `p` counts as the outermost element of the right stack of `S_J`, in state `BR` (down).
* **Pairs.** In a stack word, a *pair* `π = (a, b')` = two elements of one colour `c_π`, comparable, with no
  element of that colour strictly between them in `P`, `a` the inner one (smaller depth). Its *linkers* are the
  elements of the stack strictly between `a` and `b'` in `P` with colour adjacent to `c_π` (there are always two,
  10 §12.6); `z_in`, `z_out` = the inner and the outer linker (by depth). The *own pair* is the pair of the right
  stack of `S_J` with `b' = p` (it exists iff `p` has a same-coloured element above it in `K'`); the other pairs of
  the right stack are *spectator* pairs. Pairs `π_1, π_2` of one stack are *interlaced* if `a(π_1)` is a linker of
  `π_2` and `b'(π_2)` a linker of `π_1`; **type I** if `a(π_1) = z_in(π_2)`, `b'(π_2) = z_out(π_1)`, **type II** if
  `a(π_1) = z_out(π_2)`, `b'(π_2) = z_in(π_1)`.
* **Numbers.** `N_X = #{q ∈ J : c(q) = c(p)}`, `N_Y = #{q ∈ K' : c(q) = c(p)}`; for `y ≠ p`, `N(y)` = the number of
  elements of colour `c(y)` inner to `y` in its stack of `S_J`; `η(y) = β(c(y))β(c(p)) ∈ {±1}` for a fixed
  bipartition `β : Γ → {±1}` of the Dynkin tree. `t(a→b) = t_{c(a)c(b)}`, `Q(y,z) = t(y→z)x_y + t(z→y)x_z`
  (dots at the source, on the strands of `y`, `z`).
* **Exterior sign** of a term `U → U2` with strand bijection `σ` (`σ(q)` = the element at whose target slot the
  strand of `q` ends): `strand_sign = (−1)^{|U|} · sgn`, where `sgn` is the sign of the permutation sorting the
  sequence obtained from `U` (written in the slot order of `S_{J'}`) by replacing each `q` by `σ(q)` if
  `σ(q) ∈ U2`, and the `q` whose strands end down by the targets `σ(q')` of the strands `q' ∉ U` with
  `σ(q') ∈ U2` (matched in increasing slot order), into the slot order of `S_J` (`12_lib.strand_sign`). Without label
  exchange this is the sign of `(−1)^{|U|}` composed with in-place replacement `g_p ↦ g_y` (§1).

### 6.2 The terms of the Y part (right stack of `S_J`)

At a source `U` of `S_{J'}` with `p ∈ BL` (all terms lower `p` to `BR`, except (ii)):

| name | condition at `U` | target `U2`, bijection `σ` | dots | type sign `κ` |
|---|---|---|---|---|
| (ii) | — | `U2 = U` (`p: BL→C`), `σ = id` | — | `(−1)^{N_Y}` |
| (iii q) | `q ∈ K'` down, `q` comparable with `p`, multiplicity `μ(q) ≠ 0` | `U2 = U − p + q`, `σ = id` | — | `η(q)(−1)^{N(q)}` |
| T1 | `b'` down, `a` down, `#(z up) ≥ 1` | `U − p + a`, `σ = (a b')` | iff both `z` up: `x_{b'}, x_{z_in}, x_a, x_{z_out}` | of π |
| T2 | `b'` down, `z_in` down | `U − p + z_in`, and `− a + b'` if `a` up; `σ = (a b')` | iff `a` down, `z_out` up: `x_{z_out}, x_a` | of π |
| T3 | `b'` up, `a` down, `#(z down) ≥ 1` | `U − p + a`, `σ = (a b')` | iff both `z` down: `x_{b'}, x_{z_in}, x_a, x_{z_out}` | of π |
| T4 | `b'` up, `a` up, `z_in` down | `U − p + z_in`, `σ = (a b')` | iff `z_out` down: `x_{z_out}, x_{b'}` | of π |
| DX | a dotted term above with a dot on `q = z_in(π_2)` of a pair `π_2 = (a_2,b_2)` disjoint from π and `p`, `a_2` down, `b_2` up | its `U2 − b_2 + a_2`, `σ ∘ (a_2 b_2)` | — | that of the dotted term |

T1–T4 are taken for the own pair and for every spectator pair whose `b'` is comparable with `p`; "of π" =
`(−1)^{N_Y}` for the own pair, `η(b')(−1)^{N(b')}` for a spectator pair. A dotted entry is the sum of the listed
dots, each with integer coefficient `+1` times its own monomial (for T1/T3 this is, up to the common monomial,
`t_{c,c(z_out)}Q(b',z_in) + t_{c,c(z_in)}Q(a,z_out)`; for T2 `Q(z_out,a)`, for T4 `Q(z_out,b')`).
*Multiplicity of (iii q):* `μ(q) = 1` if `q` has no role; otherwise the sum over its roles of
`[z_out up]` (`q = z_in` of a pair with `b'` down), `[z_out and a both up or both down]` (`q = z_in`, `b'` up),
`1` (`q = a` of a spectator pair, `b'` down), `[#(z up) ∈ {0,2}]` (`q = a`, `b'` up); being `a` of the own pair
is not a role.

### 6.3 The X part, the coefficients, the map

* **X part** (`(i)`, `(iii q)` for `q ∈ J`, the exchange terms of the pairs of the left stack): the σ-image of
  the Y part of the **mirrored step** (poset reversed, `kL ↔ kR`, ideal `P ∖ J'`, chains (right, left), vertices
  `U ↦ P ∖ U`), `σ` = mirror ∘ transpose of 10 §3 applied to klrw elements and re-expanded in the klrw basis,
  conjugated by the vertex signs `ε` with `σ(d^σ) = εdε` (one chain of elementary moves per vertex).
* **Monomials (degree principle).** Put `e_X = r_c^{2N_X}∏_{z∈J, c(z)∼c} t(p→z)·u_k^{[c=k]}`,
  `e_Y = r_c^{2N_Y}∏_{z∈K', c(z)∼c} t(p→z)·u_{k*}^{[c=k*]}` (`c = c(p)`), `λ_0 = e_Y/gcd`, `μ_0 = e_X/gcd`. The
  degree offset of the map is that of `λ_0ρ^X` at `∅`; every term's parameter monomial is the unique monomial
  `m` with `deg m = deg_{S_J}(U2) − deg_{S_{J'}}(U) + offset − deg ψ_w − deg(dot)`; finally every term is
  multiplied by the least monomial making all monomials polynomial. The X part is rescaled so that its `(i)`
  term at `∅` is `(−1)^{N_X}·λ·strand_sign` with `λ e_X = μ e_Y` (`μ` the coefficient of `(ii)`).
* **The map:** `G(U) = Σ_terms κ · strand_sign · m · (dots) · ψ_w`, Y part + X part. **Unique colour:** this is
  Rule 2.1 exactly (`λ, μ, c_i, c'_i` the telescoping monomials, `κ(iii y) = ∓η(y)`).
* **Composition across steps** (the whole brane): multiply the component `S_{J+p} → S_J` by
  `(−1)^{#{q∈J : index(q) < index(p)}}` (§5).

### 6.4 Statements

**Conjecture 6.1 (unique colour; theorem-shaped).** For every minuscule representation, every step with
`c(p)` occurring once and unique chains (§2), Rule 2.1 is a non-null-homotopic gluing component equal to N.
*Proved* (Theorem 2.3) when the blocks are multiplicity-free; *computed* at all 56 unique-colour steps of nine cases (§2.5, §4, table 6.5).
*Computed by the referee (R09_12 §B.3, own implementation; `R09_logs/rule21_D6_w6_unique.log`,
`rule21_A6_w3_unique.log`):* also at all 8 unique-colour steps of `D_6 ω_6` (150 sampled sources each; at 4 of them
both blocks have a repeated colour) and all 20 of `sl_7 ω_3` (120 sampled sources each; every one has a block
with a repeated colour) — 28 of 28 steps outside Theorem 2.3, cases not in table 6.5; applied literally to a
repeated moving colour it fails (`D_6 ω_1`, 8 of 8 such steps), as expected.

**Conjecture 6.2 (repeated colour).** Let `P` be the poset of `Λ^kℂ^n` or of the vector representation of `D_n`
(or a triality image in `D_4`). If the chains satisfy (H1) every interlacing is of type I and there is at most
one per stack, and (H2) no pair has as linkers two elements forming a pair whose own linkers form a pair
(nesting depth ≤ 2), then `G` of §6.2–6.3 satisfies `d_{J'}G + G d_J = 0`, is not null-homotopic, and equals N
(vertex twist `(−1)^{|U|}`, vertex coboundary on klrw envelopes, an overall monomial). (H1), (H2) are **not**
sufficient for the half-spin `D_5` (§7).

### 6.5 Coverage (all by direct composition; `*` = sampled sources)

| case | steps | unique colour | repeated, (H1)+(H2) | repeated, outside | = N (data) | H_0 |
|---|---|---|---|---|---|---|
| sl_4 ω_2 | 6 | 4/4 | 2/2 | — | 6/6 exact | 6/6 |
| sl_5 ω_2 | 12 | 6/6 | 6/6 (type-I chains) | data chain at `S_9→S_8` (type II): fails | 12/13 | 12/12 |
| D_4 ω_1 | 8 | 4/4 | 4/4 | — | 8/8 | 8/8 |
| D_4 ω_3 | 8 | 4/4 | 4/4 | — | 8/8 (4 exact) | — |
| D_5 ω_1 | 10 | 4/4 | 4/4 | 0/2 (depth 3) | no data | 10/10 |
| sl_6 ω_2 | 20 | 8/8 | 10/10 | 0/2 (two interlacings) | no data | 20/20 |
| sl_7 ω_2* | 30 | 10/10 | 14/14 | 0/6 (two or three interlacings) | no data | — |
| sl_6 ω_3* | 30 | 12/12 | 12/12 (4 with colour ×3, partners on both sides) | 0/6 (type II unavoidable) | no data | — |
| D_5 ω_5* | 20 | 4/4 | 8/12 | 0/4 (type II) | no data | — |

Totals: **unique colour 56/56 steps**; repeated colour under (H1)+(H2) **64/68** (the 4 failures: D_5 ω_5);
outside (H1)+(H2) 0/20 (plus the sl_5 component with the data's type-II chain). Higher components: §5 (whole sl_4 ω_2 and D_4 ω_1 branes close).

## 7. Status

**Proved (in this file).** Lemma 1.1 (exterior sign calculus for a gluing component; given `d² = 0` on the
envelopes); Theorem 2.3: Rule 2.1 with the closed sign rule is a gluing component when `c(p)` occurs once and
both blocks are multiplicity-free (09 Cor. 11.2 with explicit signs); the H_0 non-triviality criterion (over the
polynomial algebra). *Referee status:* all three passed the referee pass `R09_12_referee.md` (one pass by a
separate agent inside the project): Theorem 2.3 correct with one wrong citation in step (a), Lemma 1.1 and the
H_0 criterion correct with cosmetic gaps. The repairs (step (a) of Theorem 2.3 written out with 09 Prop. 8.2;
the hypothesis and composition convention of Lemma 1.1; "component" and the base ring in the H_0 criterion)
were made after the report and are not refereed; they do not change the substance of the proofs.

**Verified by exact computation (direct composition, base ℚ, polynomial algebra; tree-formula envelopes).**
* Rule 2.1 (unique moving colour): every unique-colour step of sl_4 ω_2, sl_5 ω_2, D_4 ω_1, D_4 ω_3, D_5 ω_1 (all
  vertices, H_0 non-trivial, negative controls detected), sl_6 ω_2 (all vertices), sl_6 ω_3, sl_7 ω_2, D_5 ω_5
  (sampled vertices, through the σ-generator); = N on all 18 data components; including the twin-pair steps
  where 09's sign recipe failed (now explained: a sign problem only) and steps with exchange terms in the
  blocks (exchange residues cancel along the chain, `12_residual.py`).
* σ-symmetric generator (all steps, repeated colour included): **= N on 34 of the 35 adjacent data
  components** — exactly, signs included, on the 10 tree records (sl_4 ω_2: 6, D_4 ω_3: 4); support, |coeff|
  and signs up to a vertex coboundary (and an overall monomial at 6) on the klrw records (D_4 ω_1: 8/8, D_4 ω_3:
  8/8, sl_5 ω_2: 12/13) — and D² = 0 at all sources of these 34 (`12_logs/compare_sigma_final.log`); the
  exception is sl_5 `S_9→S_8` with the data's (type-II) chain; with a type-I chain that step passes D² = 0
  too. At scale as in §4.
* The left side is the σ-image of the right side, in the klrw basis (answers the brief).
* ±2 = two coinciding role contributions of `(iii q)` (no new rule).
* The whole sl_4 ω_2 and D_4 ω_1 branes close with the generated first-order maps (§5).

**Conjectured.** Conjectures 2.2 = 6.1 (unique colour), 6.2 (repeated colour, types A and D_n ω_1 under (H1),
(H2)), 2.4 (dot operators `X_q`).

**Fitted on few instances (marked, against the ~5-instance standard).** T3, T4 and the role values at
`b'` up (one component, D_4 step 1, + its triality and σ-images); the dot completion (sl_5 `S_1→S_0`, 4 terms).
Their validation is the scale test of §4 (no data): they pass in every configuration of that type there.

**Failed / open (smallest counterexamples).** (Logs in `checks/12_logs/`.)
1. **The one data component where the generator differs from N:** sl_5 ω_2 `S_9→S_8` (`p = p6`, `J = {p1..p5}`)
   with the data's chains (left stack of `S_9` = `p1 … p6`), where the own pair `(p3,p6)` and the pair `(p1,p4)` are
   interlaced of **type II**. Generator 204 terms, N 234, common 172 (62 coordinates of N missing — double
   exchanges of `(p1,p4)` and `(p3,p6)` and exchange-corrected raises of `p4`, e.g.
   `[p1:A>A(p4) p3:BL>BR(p6) p4:A>BL(p1) p6:BL>BL(p3)]` at 15 sources); `D² = 0` fails at 44 of 64 sources, smallest
   `p1=A p2=A p3=BL p4=A p5=A p6=A` (`typeII_fail_A4_w2.log`). With a type-I chain the same step passes. Rule
   for type II: open (§3.5: recursive trees of corrected raises).
2. **Two interlacings in one stack:** sl_6 ω_2 step 0 (`J = ∅`, `p = p1`, pairs `(p4,p1),(p6,p3),(p8,p5)` in an
   interlacing chain, type-I chain): 128 of 256 sources fail; the smallest failing source is the base vertex
   `p1=BL`, all others `BR`, with an uncancelled diagonal dot remainder `[p1:BL>BR] ∝ t_34 x_{3,2} + t_43 x_{4,2}`
   — the role multiplicities `μ(q)` of `(iii q)` are wrong for an element with roles in two interlaced pairs —
   and missing label swaps of `(p8,p5)` and `(p6,p3)` (`defect_A5_w2_s0.log`).
3. **Nesting depth 3:** D_5 ω_1 step 0 (`J = ∅`, `p = p1`; `(p8,p1) ⊃ (p7,p2) ⊃ (p6,p3)`): 22 of 256 sources fail,
   smallest `p1=BL p2=C p3=C p4=BR p5=BR p6=BR p7=BR p8=BR` (log `scale_D5_w1.log`; corrected after R09_12 §C.11); defect = double exchanges `(p2,p7)&(p3,p6)` and the
   label swap of `(p7,p2)` (§4).
4. **Type II unavoidable:** sl_6 ω_3 step 2 (`J = {p1}`, `p = p4`; no type-II-free chain among 200): 96 of 512
   sources fail, smallest `p1=A p2=C p3=BR p4=BL p5..p9=BR`, defect = label swap of the pair `(p6,p2)` with
   double exchanges with `(p9,p5)` (`defect_A5_w3_s2.log`). Also D_5 ω_5 steps 0, 1, 18, 19, E_6 ω_1.
5. **(H1)+(H2) not sufficient:** D_5 ω_5 step 3 (`J = {p1,p2}`, `p = p5`, half-spin): 112 of 1024 sources fail,
   smallest `p1=A p2=A p3=C p4=BR p5=BL p6=BR p7=BR p8=C p9=BR p10=BR`; defect = label swap of the pair `(p7,p3)`
   (`b' = p3` *incomparable* with `p`, so §6.2 gives it no terms) and double exchanges with `(p9,p6)`
   (`defect_D5_w5_s3.log`); likewise steps 2, 16, 17.
6. **Higher components:** no generator. Smallest case: sl_4 ω_2 `S_2→S_0` (movers `p1 < p3`), 21 terms in N:
   the ω_1 part `(i)₂ [p1:A>C p3:A>BR]` (`t_23`, ×4), `(ii)₂ [p1:BL>C p3:A>C]` (`u_2`, ×4), `(iii)₂ [p1:BL>C
   p3:A>BR p4:BR>C]` (`t_23`, ×2) and 11 exchange terms `p1 ↔ p4` of order `r_2`
   (`second_order_A3_w2_S2S0.log`); the exchange terms have no rule yet. What is established: with the
   generated first-order maps N's higher components (rescaled) close the sl_4 ω_2 and D_4 ω_1 branes, and at
   incomparable squares no higher component is needed (§5).
7. Proofs: Conjecture 2.4 (dot operators `X_q`, which would prove Conjecture 6.1 beyond multiplicity-free
   blocks); a closed product formula for the monomials (the generator uses the exact degree principle).

## 8. Scripts (`proofs/checks/`, run with `python3` = sage's python)

| script | content |
|---|---|
| `12_lib.py` | posets, lazily built tree-formula envelopes, braids/elements, `ext_sign`, `strand_sign`, `check_all` (direct composition) |
| `12_unique.py` | Rule 2.1 with the closed signs; homogeneity, H_0 test, negative controls (`--h0 --negctrl --sample N`) |
| `12_residual.py` | per-piece defects of Rule 2.1 (cancellation of exchange residues) |
| `12_data.py` | 10's stored N-maps inside 12's framework; convention check |
| `12_compare.py` | term-by-term comparison generator vs N (`--gen unique/full/sigma --check`) |
| `12_show.py` | a stored N-map grouped by move type, with the exterior signs |
| `12_full.py` | Y-side rules (§3.2), dot completion (§3.5), degree-principle monomials |
| `12_sigma.py` | σ on klrw elements; the σ-symmetric generator (§3.3) |
| `12_typeII.py` | σ-transport of a side-L N-map to the mirrored side-R step (type II analysis) |
| `12_scale.py` | type-II-avoiding chain choice; the generator on all steps of a case (§4) |
| `12_defect.py` | smallest failing sources and move patterns of the defect at one step |
| `12_higher.py`, `12_massey.py` | §5: incomparable squares; the whole brane with N's higher components |
| `12_h0.py` | H_0 non-triviality test of the σ-generator at every step of a case |
| `12_typeII_fail.py` | the data component where the generator differs from N (sl_5 `S_9→S_8`) |
