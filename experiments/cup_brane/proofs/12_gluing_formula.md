# 12 — A generator for the adjacent gluing maps of the cup (I-) brane, tested by direct composition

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
* **Doing now:** — (round finished). An unrequested E_6 ω_1 sampled run was stopped after 5 steps: all five
  have a repeated moving colour (multiplicities 2–4) and many type-II interlacings, and fail, as expected
  (log `scale_E6_w1.log`).
* **Next (if resumed):** type-II interlacing (recursive corrected raises, §3.5), nesting depth 3 (D_5 ω_1
  step 0), two interlacings (sl_6 ω_2 step 0), a generator for second-order components.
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

**Non-triviality (H_0 test)** (`12_unique.h0_test`). If `G = dh − hd`, then at the bottom vertex `∅`
(no outgoing `d`) `G(∅→∅) = Σ_{w'} h(∅,w') d_J(w',∅)` lies in `Σ_{|w'|=1} e_∅ A e_{w'} · d_J(w',∅)`. If the
term `λρ^X` of `G(∅→∅)` is not in this span (finite linear algebra over ℚ in one degree), `G` is **not
null-homotopic**. *Proof.* `d_{J'}` has no component out of `∅`. ∎ (A sufficient test; it does not see
classes that vanish on `H_0`.)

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
`G(U → U2)` = coefficient of `g_{U2}` (slot order of `S_J`) in `T g_U` (slot order of `S_{J'}`). Then the
cone `S_{J'} ⊕ S_J` with `D = d_{J'} + d_J + G` (twisted-complex convention, 09 §0) satisfies `D² = 0` iff
`T d_{J'} + d_J T = 0` as operators. *Proof.* Embed `S_{J'}` as `a ∧ Λ(g)` for one more odd generator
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
`s ≠ p` and any piece, `m_s` commutes with the piece's diagram (naturality, 09 Thm. 7.1(b), and far
commutation for `h_y`, `y ≠ s`), while `ι_R(g_s)` anticommutes with `P` and commutes with `Π`, `R_{p→y}`
(`s ∉ {p, y}`): these contributions cancel. (b) `s = p`: `T` and `ι_R(g_p)` give
`P ι_R(g_p)(λ m^X_pρ^X − μρ^Y m^Y_p) = P ι_R(g_p)(λP_X − μP_Y)` (09 Thm. 7.1(c): bigons `P_X = Q(p,y_0)` or
`u_k x_p`). (c) `s = y` for a chain piece: `P[ε_R(g_y)ι_R(g_p)ι_R(g_y)(m_y h_y) − ι_R(g_y)ε_R(g_y)ι_R(g_p)(h_y m_y)]`
`= −P(ε_Rι_R + ι_Rε_R)(g_y) ι_R(g_p) P_y = −P ι_R(g_p) P_y`, with `P_y = m_yh_y = h_ym_y` the bigon of `y` with
the strands inner to it — by the minuscule identity for `y` (no element of its colour below it) exactly one
factor `Q(y, y_{+})` or `u x_y` (09 Cor. 11.2). Summing: `P ι_R(g_p)[λP_X − μP_Y − Σ_X(−1)^ic_iP_{y_i} +
Σ_Y(−1)^ic'_iP_{y'_i}]`; the bracket vanishes by the telescoping (`Σ_i(−1)^ic_iP_{y_i} = λt(y_0→p)x_{y_0}`, the
same for Y with `μ`) and `λt(p→y_0) = μt(p→y'_0)` (`λe_X = μe_Y`). (d) All other composites vanish
(`ι_R(g_p)² = 0`, `ε_R(g_y)` on `g_y`-containing monomials). ∎ (This replaces 09's sign recipe by an explicit
one; checked against the computation: it is what `12_unique.py` implements.)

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
at every step of sl_4 ω_2 (6), sl_5 ω_2 (12), D_4 ω_1 (8), repeated colours included.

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
smallest failing source `p1=BL p2=C p3=BR p4=C p5=BR p6=BR p7=BR p8=BR`). The defect consists of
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

## 6. The formula as it stands

**Input.** A minuscule poset `P` (colours, order, red colours `k = kL`, `k* = kR`), an ideal `J`, `p` minimal
in `P ∖ J`; chains: a linear extension of `J` (left stack of `S_J`, innermost first), a reverse linear
extension of `K' = P ∖ (J+p)` (right stack of `S_{J+p}`), with `p` outermost in the left stack of `S_{J+p}` and
in the right stack of `S_J`; envelopes = tree formula (two punctures, global numbering, klrw basis braids).

**Output.** `G : S_{J+p} → S_J`, a sum of terms `ε · m · x^α · ψ_w` (klrw basis braid `ψ_w` of the strand
bijection, dots `x^α` at the source, parameter monomial `m`, integer `ε`):

1. **Support (Y side, pairs of the right stack of `S_J`, `p` its outermost element, "down"):**
   `(ii)` at every source with `p ∈ BL`; `(iii q)` for `q ∈ K'` comparable with `p` and movable, with the
   role multiplicities of §3.2; T1–T4 for `p`'s own pair and for every spectator pair whose outer member is
   comparable with `p` (§3.2 table); the dot completion of §3.5 for dots on inner linkers.
   **(X side)** = σ of the Y side of the mirrored step (§3.3), i.e. `(i)`, `(iii q)` for `q ∈ J`, and the
   mirrored exchange terms, re-expanded in the klrw basis.
2. **Monomials:** the unique parameter monomial of the multidegree of the term (degree principle), times the
   least monomial making all terms polynomial; for a unique colour these are the telescoping coefficients
   `λ, μ, c_i, c'_i` of Rule 2.1, with `λe_X = μe_Y`.
3. **Dots:** only in T1/T3 (`t_{c,c(z_out)}Q(b',z_in) + t_{c,c(z_in)}Q(a,z_out)`) and T2/T4 (`Q(z_out,a)`,
   `Q(z_out,b')`), each `Q` with coefficients +1 (before the sign).
4. **Signs:** `ε = κ_type × strand_sign` with `κ`: `(i)` `(−1)^{N_X}`, `(ii)` `(−1)^{N_Y}`, `(iii y)`
   `∓η(y)(−1)^{N(y)}` (− on X, + on Y), exchange terms of the own pair: as `(ii)`, of a spectator pair
   `(a',b')`: as `(iii b')`, dot completions: as the completed term; times the global sign
   `(−1)^{#{q∈J : q before p}}` when components of different steps are composed (§5).

**Theorem-shaped conjecture 6.1.** Let `P` be the poset of `Λ^kℂ^n` (type A) or of the vector representation
of `D_n` (and its triality images in `D_4`). For chains with (H1) every interlacing of type I and at most one per
stack, and (H2) nesting depth of pairs ≤ 2, `G` is a non-null-homotopic gluing component
(`d_{J+p}G + G d_J = 0`), equal to the normal form N of 10 (up to the vertex twist `(−1)^{|U|}` / a vertex
coboundary on klrw envelopes, and a monomial). For a unique moving colour (Rule 2.1) the only hypothesis is
the uniqueness of the chains, for every minuscule representation.
*Not sufficient in general:* the half-spin `D_5 ω_5` steps 2, 3, 16, 17 satisfy (H1), (H2) and fail (§7).

**Proved:** Lemma 1.1 (sign calculus), Theorem 2.3 (unique colour, multiplicity-free blocks; with the
explicit sign rule). **Computed:** everything in the tables of §§2.5, 3.4, 4, 5.

## 7. Status

**Proved (in this file).** Lemma 1.1 (exterior sign calculus for a gluing component); Theorem 2.3: Rule 2.1
with the closed sign rule is a gluing component when `c(p)` occurs once and both blocks are multiplicity-free
(09 Cor. 11.2 with explicit signs); the H_0 non-triviality criterion.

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

**Conjectured.** Conjecture 2.2/6.1; Conjecture 2.4 (dot operators `X_q`).

**Fitted on few instances (marked, against the ~5-instance standard).** T3, T4 and the role values at
`b'` up (one component, D_4 step 1, + its triality and σ-images); the dot completion (sl_5 `S_1→S_0`, 4 terms).
Their validation is the scale test of §4 (no data): they pass in every configuration of that type there.

**Failed / open (smallest counterexamples).**
* Type-II interlacing (chain dependent): sl_5 ω_2 `S_9→S_8` with the data's chains (and step 0 with the
  default chains); the data show recursive double exchanges (§3.5). Avoidable by the chain choice for
  sl_5, sl_6 ω_2, sl_7 ω_2; not for sl_6 ω_3 (steps 1, 2, 27, 28), D_5 ω_5 (0, 1, 18, 19), E_6.
* Two interlacings in one stack: sl_6 ω_2 step 0 (`J = ∅`, `p = p1`; pairs `(p1,p4),(p3,p6),(p5,p8)` in a chain):
  128 of 256 sources fail.
* Nesting depth 3: D_5 ω_1 step 0 (`J = ∅`, `p = p1`), 22 of 256 sources; defect described in §4.
* D_5 ω_5 steps 2, 3, 16, 17 (half-spin; (H1), (H2) hold). Step 3 (`J = {p1,p2}`, `p = p5`, all 1024 sources: 112 fail; `12_logs/defect_D5_w5_s3.log`):
  the defect is the label swap of the pair `(p7,p3)` (`p3` up, `p7` down; `p3` is *not* comparable with `p`,
  so the rules give that pair no terms) and double exchanges with `(p9,p6)`, `p6` being a linker of `(p3,p7)`
  and a member of `(p6,p9)` — the same recursion as in D_5 ω_1 step 0: pairs whose linkers are pair members
  need nested completions, also for pairs not comparable with `p`.
* Second-order generator (§5): not formulated.
* A closed product formula for the monomials (the generator uses the degree principle, which is exact);
  not derived.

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
