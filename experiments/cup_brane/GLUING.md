# Gluing the stable envelopes: the full cup (I-) brane

Status marks as in `NOTES.md`: **[verified]** = exact computation, **[conjecture]** =
extrapolation, **[proved]** = written proof in `proofs/`, refereed inside the project (mark added
2026-11-27; the corrections of that date are marked "Update"; master list: `PROOFS.md`),
**[proved, not refereed]** = written proof in `proofs/` that no referee has read (mark added
2026-11-29, with the updates of that date and §5).
Conventions of `klrw/standard_ebranes.py`: all scalings on, parameters
invertible (Laurent ring), gluing along the linear extension of the weight poset, each step
a cone over the unique Ext class.

## 1. Data

`glue/glue.py` re-implements `standard_ebranes` step by step without Gurobi (solver patches
in `glue/patches.py`, applied by monkeypatching; nothing under `klrw/` is changed) and
records every gluing map. Glued complexes in `glue/data/`:

| case | envelopes | projectives | terms (gluing) | remarks |
|---|---|---|---|---|
| `sl_2 … sl_6`, `ω_1` | 2 … 6 | 4, 12, 32, 80, 192 | 4, 24, 96, 320, 960 | chain map unique, no homotopies |
| `sl_7`, `ω_1` (added) | 7 | 448 | 2688 (1344) | as above; `glue/data/A6_w1.json`, computed for `proofs/R02_referee.md` (§5, G1) |
| `sl_4`, `ω_2` | 6 | 96 | 465 (265) | dots and `r^{±1}` appear |
| `sl_5`, `ω_2` | 10 | 640 | 6294 (4238) | coefficients ±1, ±2 |
| `D_4`, `ω_1` | 8 | 512 | 4598 (2966) | coefficients ±1, ±2 |

**[verified]** for every case: the Ext group is one-dimensional at every step; the dump
rebuilds with `d² = 0`; all coefficients are integers; after rescaling each envelope by a
unit monomial all exponents are non-negative and the complex is defined over the polynomial
(non-inverted) algebra over ℤ. For `sl_2 … sl_5 ω_1` and `sl_4 ω_2` the result equals the
output of the real `standard_ebranes`.

> **Update (table).** In the `ω_1` rows the column "terms" counts all terms of the glued complex;
> the gluing maps carry half of them (2, 12, 48, 160, 480; 1344 for `sl_7`). The `sl_7` dump was
> produced by `glue/glue.py`; Ext is one-dimensional at each of its 6 steps (no boundaries), and
> it agrees term by term with the formula of §2 (signs up to the vertex gauge
> `(−1)^{k(k−1)/2 + l(l−1)/2}`).

General observations **[verified on these cases]**:

* `u` enters exactly here: `u_i` for the colours of the red strands occurs in the gluing maps
  of every case except `sl_2`, and cannot be removed by homotopies or by rescaling the
  envelopes. (Inside a stable envelope `u` never occurs.)
* No gluing component is an identity map.
* `r` and dots occur in the gluing maps only when a colour repeats (`ω_2`, `D_4`).
* For `ω_2` and `D_4` the chain map is far from unique (large spaces of null-homotopic maps),
  so a normal form has to be chosen before looking for a formula. Not done yet. *(Update
  2026-11-29: done, the normal form N of `proofs/10_gluing_normal_form.md`; see §5.)*

## 2. Closed formula for `sl_{n+1}`, `ω_1`

Here every colour occurs once, the stable envelopes are uncorrected cubes, and the gluing
maps are unique. The whole I-brane has `(n+1)·2ⁿ` projectives.

> **Update (status): the formula below is a theorem for every `n ≥ 1`** **[proved:
> `proofs/02_omega1_ibrane.md`, refereed in `proofs/R02_referee.md`; `PROOFS.md` Theorem 22]**.
> Proved, for the algebra presented by generators and relations with two red strands (no basis
> theorem needed): (A) `d² = 0` over the Laurent ring; (B) every term is homogeneous for the full
> multigrading, with explicit vertex degrees, and each coefficient is the unique Laurent monomial
> of its degree; (C) between envelopes there are no homotopies, and the gluing data `S_k → C_{k−1}`
> are the integer multiples of the formula's map, so `Hom` in the degree of the differential is
> free of rank one and the complex is the iterated cone over the unique Ext classes; no
> first-order gluing component is null-homotopic; (D) over the Laurent ring it is a projective
> resolution of the module that is free of rank one at the idempotent `W_1 1 2 ⋯ n W_n` (dots
> acting by 0) and 0 elsewhere — the simple module there after base change to a field in which
> the parameters are non-zero. With the
> `q`-grading alone the `Hom` is free of rank one over the Laurent ring (`02` Thm. 7.3′; proof
> written after the referee report, not refereed). *Code-dependent inputs* (`02` Status), needed
> only to identify this complex with the output of `standard_ebranes`: `klrw` implements the
> two-red-strand presentation; `stable_envelope` for `ω_1` is the uncorrected product of two
> cubes; the shift and cone conventions of `standard_ebranes`; Ext is computed over ℚ in `klrw`'s
> full multigrading. All are confirmed by the actual gluing for `n ≤ 6` (`sl_2 … sl_7`).
>
> *Polynomial model* (`02` Cor. 6.5): rescaling `S_k` by `f(k) = ∏_{y≤k} π_y`,
> `π_y = ∏_{x=y}^{n} t_{x,x+1} · ∏_{x=1}^{y−1} t_{x,x−1}` (with `t_{1,0} = u_1`, `t_{n,n+1} = u_n`), makes
> every coefficient a product of `π`'s, hence polynomial, and `d² = 0` holds over the polynomial
> ring; for `n ≥ 2` this is the least such rescaling.

**Vertices.** `(k; A, C)` with `0 ≤ k ≤ n`, `A ⊆ {1,…,k}`, `C ⊆ {k+1,…,n}`; `B` = the other
colours. The idempotent is

    [A, decreasing]  W_1  [B, increasing]  W_n  [C, decreasing].

`k` labels the envelope (`k` strands around the first puncture). Homological degree
`k + #{c ≤ k : c ∈ B} + #C`. Each colour is in one of four states: `A`; `B_L` (`c ≤ k`, in
`B`); `B_R` (`c > k`, in `B`); `C`.

**Terms out of `(k; A, C)`.**

* *internal:* one colour `c ≤ k` moves `B → A`, or one colour `c > k` moves `C → B`;
* *gluing to the envelope `l = k − d`, `d ≥ 1`* — the colours `l+1, …, k` change stack:
  * (i) if they are all in `A`: all go to `C`, except `k`, which goes to `B`;
  * (ii) if `l+1 ∈ B` and the others are in `A`: all go to `C`;
  * (iii) if `l+1 ∈ B` and the others are in `A`: `l+1 → C`, `k → B`, the others `→ C`
    (for `d = 1`: `k` stays in `B`), and one further colour moves one region to the right —
    any `c ≤ l` from `A` to `B`, or any `c > k` from `B` to `C`.

Each term is the unique reduced diagram between the two idempotents, without dots.

**Coefficients.** Put `τ_x = t_{x,x−1} / t_{x,x+1}` with `t_{1,0} := u_1`, `t_{n,n+1} := u_n`.

| term | coefficient |
|---|---|
| internal, (i) | 1 |
| (ii) | `∏_{x=l+1}^{k} τ_x` |
| (iii), extra colour `c ≤ l` | `∏_{x=c}^{l} τ_x^{−1}` |
| (iii), extra colour `c > k` | `∏_{x=l+1}^{c} τ_x` |

(This is the normalisation of `standard_ebranes`; the coefficients are the unique Laurent
monomials of the right multidegree once the internal terms and the terms (i) with `d = 1`
have coefficient 1.)

**Signs.** Exterior-algebra rule: give every colour two odd generators `a_c, g_c`, ordered
`a_1, …, a_n, g_n, …, g_1`, and let the state of colour `c` be `1` (`B_R`), `a_c` (`A`),
`g_c` (`C`), `a_c g_c` (`B_L`). With contractions `ι`, wedging `ε` and `ρ_c` = "replace `a_c`
by `g_c`", acting in the order written (rightmost first):

| term | operator |
|---|---|
| internal | `ι(g_c)` |
| (i) | `(−1)^{d+1} · ι(a_k) ∏_{l<c<k} ρ_c` |
| (ii) | `∏_{l+1<c≤k} ρ_c · ι(a_{l+1})` |
| (iii), `d ≥ 2` | `± ε(g_c) ι(a_k) ∏_{l+1<x<k} ρ_x ι(a_{l+1})` |
| (iii), `d = 1` | `± ε(g_c) ι(g_k) ι(a_k)` |

with `± = (−1)^{(l+1−c)+d}` for an extra colour `c ≤ l` and `(−1)^{c−k}` for `c > k`. In this
basis the envelope `S_k` is multiplied by `(−1)^{k(k−1)/2}` relative to `standard_ebranes`.

**Evidence.**

* The formula reproduces the glued complexes for `sl_3 … sl_6` exactly — terms, signs and
  coefficients (24, 96, 320, 960 terms; `glue/omega1_formula.py`) **[verified]**.
* Built from the formula alone, the complex is homogeneous and satisfies `d² = 0` for
  `sl_7`, `sl_8`, `sl_9` (448, 1024, 2304 projectives; 2688, 7168, 18 432 terms), none of
  which were used to find it (`glue/omega1_build.py`) **[verified]**.
* That it is the cone of the unique Ext classes for `n ≥ 6`, and the formula for all `n`, is
  a **[conjecture]**. *(Update: now **[proved]** for all `n`, see the status note above; and
  `sl_7` (`n = 6`) has also been glued directly, §1.)*

Remarks: per colour the four states `B_L → A ⊕ C → B_R` form the three-term resolution of
the `sl_2` cup; the I-brane is the part of the tensor product of these `n` complexes in which
the colours in `{A, B_L}` precede those in `{B_R, C}`, with the higher terms (i)–(iii) as
corrections. The number of components `S_k → S_l` depends only on `n` and `d = k − l`.

> **Update (this remark is misleading; `proofs/02` §10).** Among the gluing terms only (i) and
> (ii) with `d = 1` (`ι(a_k)` on the boundary colour) are of tensor-product type. The terms (iii) raise a
> second colour; they are not corrections of tensor-product terms but are forced by the linear
> relation `Σ_x (−1)^x T_x Q_x = 0` between the bigon polynomials `Q_x` of the `n+1` edges
> `W_1–1, 1–2, …, n–W_n` (`T_x = τ_1⋯τ_x`; `02` Lemma 5.1, §7.3). The full tensor
> product of the `n` three-term complexes is not itself a complex (`02`, failed approach 3). The
> number of components `S_k → S_l` is `2^{n−d−1}(n − d + 4)` (`02` §10, checked in R02).

## 3. `ω_2` and `D_4`: work over the polynomial algebra

Over the Laurent ring the gluing maps for `ω_2` and `D_4` are defined only up to large
spaces of homotopies. Rescaling each envelope by a unit monomial makes the glued complex
polynomial, and **over the polynomial algebra most of the freedom disappears**
(`glue/glue_poly.py`, base ℚ, parameters not inverted) **[verified]**:

| `sl_4`, `ω_2`, step (element that changes stack) | chain maps | null-homotopic |
|---|---|---|
| 1 (`p1`, colour 2) | 7 | 6 |
| 2 (`p3`, colour 3), 3 (`p2`, colour 1), 4 (`p3`) | 1 | 0 |
| 5 (`p4`, colour 2) | 7 | 6 |

(`p1 … p4` are the elements of the 2×2 minuscule poset, colours 2, 1, 3, 2.) With the
opposite sign of the shift there is no chain map at all, so the polynomial normalisation is
forced.

In poset language (`glue/poset_table.py`, `glue/poly_step.py`) every element is in one of
four states — `A`, `B_L` (in the ideal: left / right of the first red strand), `B_R`, `C`
(not in the ideal: left / right of the second red strand) — exactly as in the `ω_1` formula.
The unique maps of steps 2–4, where the element `p` that changes stack has a colour occurring
once, have the `ω_1` shape:

* (i) `p: A → B_R` and (ii) `p: B_L → C`, each with coefficient `u_2`;
* (iii) `p: B_L → B_R` together with one neighbour of `p` in the poset moving one region to
  the right (`p1: A → B_L` or `p4: B_R → C`), with coefficient `t_{2,c(p)}`.

Steps 1 and 5 (the element changing stack has colour 2, like its partner in the other stack)
contain the same three kinds of terms with coefficients `1`, `r_2² t_21 t_23`, … and, in
addition, terms of order `r_2` in which `p1` and `p4` exchange labels, some with one dot;
there a 6-dimensional family of homotopies remains and a normal form is still to be chosen.

The same computation for the larger cases (chain maps / null-homotopic maps at steps 1, 2, …,
over the polynomial algebra; Ext is one-dimensional at every step):

* `D_4`, `ω_1`: 173/172, 59/58, 1/0, 1/0, 1/0, 33/32, 228/227
* `sl_5`, `ω_2`: 208/207, 58/57, 1/0, 70/69, 79/78, 21/20, 94/93, 87/86, 230/229

So the gluing map is unique only at a few steps (3 of 7 for `D_4`, 1 of 9 for `sl_5 ω_2`);
elsewhere large families of homotopies remain even over the polynomial algebra, and a
normal form is needed.

> **Update 2026-11-29 (uniqueness is not a property of the moving colour; `proofs/09` §7(f)).** The
> description of steps 2–4 of `sl_4 ω_2` above suggests that the gluing map is unique when the
> element that changes stack has a colour occurring once. **This is false in general:** in `sl_5 ω_2`
> step 4 moves `p2`, whose colour 1 occurs once in the poset, and there are 70 chain maps, 69 of them
> null-homotopic (the list above) **[verified]**. The homotopies there are label exchanges of the
> other repeated colours inside the two blocks, so whether the representative is unique depends on the
> whole step. What is unique in every case computed is the class (Ext is one-dimensional at every step)
> and, at the 14 steps of `sl_4 ω_2` and `D_4 ω_1` where it was computed, each edge of the square of §5
> up to homotopy and a scalar (`proofs/09` Prop. 1.3) **[verified]**. The terms of steps 1 and 5 "of order
> `r_2` in which `p1` and `p4` exchange labels, some with one dot" are, by `proofs/09` §9, the `r`-part of
> the intertwiner surviving the division by `ζ' = x_p − x_y` together with gauge terms; their dots cannot
> be removed by any homotopy, in any basis of reduced braids with dots at either end (`proofs/10` §2.3;
> **[proved, not refereed]**, resting on an exact rigidity computation), and the 6-dimensional
> family is fixed by the normal form N of `proofs/10` (§5). The description of steps 2–4 itself is
> confirmed: (iii) `= t_{2,c(p)}(H_{p1} − H_{p4})` with the reverse moves `H` of the chain elements
> (`proofs/09` §7(e)).

## 4. Open

* A rule for the steps in which the element changing stack has a repeated colour, and for the
  components between non-adjacent envelopes; then the same for `sl_5 ω_2` and `D_4`. (Still
  open on 2026-11-27: `PROOFS.md` C10; work in progress in `proofs/09_gluing_structure.md` and
  `proofs/10_gluing_normal_form.md`. Homology over the polynomial ring is open even for `ω_1`.)
  *(Update 2026-11-29: partly done, §5 — a closed rule for a moving colour occurring once, a rule with a
  known range and known failures for a repeated one; the components between non-adjacent envelopes
  are determined up to gauge by the adjacent ones, but their exchange terms have no rule. Fronts
  `proofs/14_gluing_division.md` and `proofs/15_gluing_data.md` are finished and refereed, §6.)*
* The memory use of the Ext computation (about 16 GB for `sl_5 ω_2`) limits the brute-force
  gluing to roughly these sizes. *(Update 2026-11-29: `proofs/10` §12.2 builds the envelopes from the
  tree formula without the solver, and `proofs/12` tests generated maps by direct composition, with no
  hom space; this reaches `D_5 ω_1`, `sl_6 ω_2` at all vertices and `sl_7 ω_2`, `sl_6 ω_3`, `D_5 ω_5` at
  sampled vertices.)*

## 5. What is now known (pointer to `proofs/09`, `10`, `12`; added 2026-11-29)

The proved statements of the three files were refereed in `proofs/R09_12_referee.md` (2026-11-29: no fatal
error; one sign error, in 09 Theorem 7.1(b),(d)) and repaired; parts rewritten after the report are
post-referee (not refereed). Exact statements, hypotheses, statuses and test counts:
`PROOFS.md` §2½ (proved), §3 (computed), C10 (conjectures). Notation: an *adjacent step*
`S_{J'} → S_J` with `J' = J ⊔ {p}`, `c = c(p)`; `X` = the left stack of `S_J` (the strands of `J` and
`W_L`), `Y` = the right stack of `S_{J'}` (the strands of `K' = P ∖ J'` and `W_R`); the states
`A, B_L, B_R, C` of §2.

* **The square** (`proofs/09` §1) **[verified: all 6 steps of `sl_4 ω_2`, all 8 of `D_4 ω_1`]**. The
  vertices of both envelopes are (vertex of `X`) × (position of `p`) × (vertex of `Y`), with three
  positions `a = pXY` (`p` in `A`), `b = XpY` (`p` in `B_L` or `B_R`, the same position) and `c = XYp`
  (`p` in `C`). After removing the `a → c` part by a homotopy (needed only at `D_4` step 1) the gluing
  map is `G_AB` (`a → b`) + `G_BC` (`b → c`) + `G_BB`, and one step is the homotopy-commutative square of
  the four ways the strand `p` passes a whole block: leftwards through `X` and through `Y` (parts of the
  envelopes), rightwards through `X` (`G_AB`, whose leading term is (i)) and through `Y` (`G_BC`, leading
  term (ii)); `G_BB` is the homotopy that makes the square commute (the terms (iii)). Each edge is unique
  up to homotopy and a scalar. Over the polynomial algebra all four edges are renormalised
  intertwiners, "`Ψ/ζ`" up to homotopy and a scalar: `p` crossing the block with the intertwiner at every
  same-colour crossing, divided by the product of the differences of the dots of `p` and of the elements
  of its colour in the block (56 edges) **[verified]**. For the leftward edges this is the one-stack
  statement of `proofs/06`; for the rightward ones it is new, and that it holds at every minuscule step
  is `proofs/09` Conjecture R. The rightward edges are not mirror images or transposes of the leftward
  ones once the block contains an element of the colour of `p`.
* **The coefficient rule** (`proofs/09` §2). With `λ`, `μ` the coefficients of (i), (ii),
  `e_X = r_c^{2N_X} ∏_{y∈J, c(y)∼c} t_{c,c(y)} · u_k^{[c=k]}` (`N_X` the number of elements of `J` of colour
  `c`) and `e_Y` the same for `K'` and the colour `k*` of `W_R`: `λe_X = μe_Y` at every adjacent step of
  the dumps **[verified: 47 of 47]**; that `λe_X/(μe_Y)` is a rational number, for every minuscule
  representation **[proved: 09 Prop. 2.2, refereed (R09_12); the two gaps found there closed post-referee,
  09 Lemmas 2.3, 2.4]**. For `ω_1` it is `μ/λ = τ_k` of §2. The mechanism: `p` going
  once round a block and back is, up to homotopy, `e·x_p` (09 §5).
* **Higher components** (`proofs/09` §6) **[verified: 33 pairs in `sl_4 ω_2`, `D_4 ω_1`, `sl_5 ω_2`]**:
  between non-adjacent envelopes every anti-chain map of the right degree is null-homotopic, so the
  higher components are fixed, up to gauge, by the adjacent ones; conjecturally, in a suitable gauge,
  `S_k → S_m` is non-zero only if `μ_k = s_βμ_m` for a positive root `β`.
* **The normal form N** (`proofs/10` Def. 5.2): no strand crosses a red strand from right to left, and a
  label exchange of a same-coloured pair is carried by a crossing linker only if the innermost free
  linker crosses. It exists and is unique at every step of `sl_4 ω_2` and `D_4 ω_1` (full gluing, all
  orders), `sl_5 ω_2` (step-local) and `D_4 ω_3` **[verified]**; in general this is 10 Conjecture 9.1 (the
  opposite linker convention has no representative at `D_4 ω_1` and `D_4 ω_3` steps 1, 7). Every
  coefficient is a scalar times the unique monomial of its degree **[proved, refereed (R09_12): 10 Prop. 5.3,
  given a rank computation; without it by 09 Lemma 2.3, post-referee]**; in N the scalars are `±1` except
  four `±2` at `D_4` step 1 (and its triality image), which `proofs/12` §3.2 explains as two coinciding
  terms of its rule.
* **A moving colour that occurs once: a closed rule** (`proofs/09` Rule 11.1; signs in closed form,
  `proofs/12` Rule 2.1). The terms (i), (ii), and one term (iii) for each element of two chains: `y_0` the
  element of `J` below `p` of adjacent colour, `y_{i+1}` the element of `J` below `y_i` of colour adjacent
  to `c(y_i)`, down to the minimum of `P`, and dually upwards in `K'`; the coefficients telescope,
  `c_0 = λ t(y_0→p)/t(y_0→y_1)`, `c_i = c_{i−1} t(y_i→y_{i−1})/t(y_i→y_{i+1})` (`t(a→b) = t_{c(a)c(b)}`,
  `t(y→W) = u`), exactly as in the `ω_1` formula of §2. **[proved: 12 Thm. 2.3, refereed (R09_12; one
  citation repaired); = 09 Cor. 11.2, restated post-referee with these signs as explicit vertex twists]**
  when the colours of `J` are pairwise distinct and so are those of `K'`. Steps of this kind (corrected
  coverage, R09_12 §C.10): all of `ω_1`; `sl_4 ω_2` steps 2–4 (4 adjacent pairs); `D_4 ω_1` steps 3–5 (4);
  **four** of the six unique-colour steps of `sl_5 ω_2` — `S_3 → S_2`, `S_5 → S_2`, `S_6 → S_3`, `S_6 → S_5`
  (the first version listed only `S_3 → S_2`); 4 each in `D_4 ω_3`, `D_5 ω_1`, `sl_6 ω_2`, `sl_7 ω_2`, `sl_8 ω_2`,
  `D_6 ω_1`, `D_7 ω_1`; none in `sl_6 ω_3`, `sl_7 ω_3`, `sl_8 ω_3`, `D_5 ω_5`, `D_6 ω_6`, `E_6`, `E_7`
  (`proofs/checks/R09_logs/thm23_coverage.log`). As vertex signs (tree-formula envelopes): (i) carries
  `(−1)^{|U|}` and (ii) carries `−(−1)^{|U_X|}` (`U` = the elements in `B_L` or `C`, `U_X` = those of `J`), not
  `(−1)^{|U|}` as 09 Theorem 7.1 first stated.
  **[verified]** at all 56 unique-colour steps of nine cases, at the Theorem-2.3 steps of `D_6 ω_1`,
  `D_7 ω_1`, `sl_8 ω_1`, `sl_7 ω_2`, `sl_8 ω_2` and at 28 further unique-colour steps with repeated colours in
  the blocks (`D_6 ω_6`, `sl_7 ω_3`) — these two by the referee's own implementation (R09_12 §B.3) —, and equal to N on all 18
  components with data; in general it is 12 Conjecture 6.1.
* **A repeated moving colour: a rule with a known range** (`proofs/12` §§3–6). A generator (rules for the
  exchange terms of the pairs of the right stack, the left side obtained as the image under
  σ = mirror ∘ transpose) equals N on 34 of the 35 adjacent components with data **[verified]**.
  12 Conjecture 6.2: for `Λ^kℂ^n`, the vector representation of `D_n` and triality images in `D_4` it is
  correct when the chains satisfy (H1) at most one interlacing of pairs per stack, of type I, and (H2)
  nesting depth ≤ 2 (definitions: `proofs/12` §6.1) **[verified on 64 of 68 steps; the 4 failures are at
  `D_5 ω_5`, so (H1), (H2) do not suffice for the half-spin `D_5`]**. Smallest failures outside the
  hypotheses: two interlacings (`sl_6 ω_2` step 0), nesting depth 3 (`D_5 ω_1` step 0), type II
  (`sl_5 ω_2` `S_9 → S_8` with the chains of the data; unavoidable at `sl_6 ω_3` step 2). With the
  generated first-order maps and N's higher components the whole `sl_4 ω_2` and `D_4 ω_1` branes satisfy
  `D² = 0`; for the exchange terms of the higher components there is no rule.
* **The intertwiner model** (`proofs/09` §8): in the intertwiner cube of a stack the reverse moves are
  exact homotopies of the labelled bigon polynomials **[proved, refereed (R09_12): 09 Prop. 8.2]**, so the
  gluing condition for the intertwiner square becomes an ideal membership; after multiplying by the
  squared discriminant of the other twin pairs it holds at every step computed **[verified]**, and for
  `ω_1` it is the `d = 1` part of §2. The passage back to the true brane has not been made. Fronts
  `proofs/14_gluing_division.md` (the gluing maps by division) and `proofs/15_gluing_data.md` (gluing
  data beyond the range of the rule): §6.

## 6. Update 2026-11-29: gluing by division and gluing data (pointer to `proofs/14`, `15`)

Both files were refereed together in `proofs/R14_15_referee.md` (no fatal error) and repaired. Parts written after
the report are post-referee (not refereed). Exact statements and counts: `PROOFS.md` §2½ (14 Prop. 1.1 etc.), §3 (the
14/15 rows), C10. Notation of §5.

* **Reduction to one stack** (`proofs/14` Prop. 1.1) **[proved, refereed; hypotheses made explicit after the report]**.
  * *Hypotheses:* `p` outermost in both stacks (12's default chains), and `G_AC = 0`.
  * *Statement:* an X-datum and a Y-datum give a gluing component `G = λR^X + μR^Y + λH^X + μH^Y`. An X-datum is the
    rightward edge `R^X` through `X` with a homotopy `H^X` such that `F^XR^X ≃ α x_p`; a Y-datum is the same for `Y`.
  * *Koszul form* (corrected post-referee; the first version had a sign error): `G` is the composite of a chain map
    `S_{J'} → Kos(x_p)` and an anti-chain map `Kos(x_p) → S_J`, where `Kos = (b' ⊕ b'', d − d + fι)` and
    `ι = (−1)^{|U∩J|}`.
  * *So:* the gluing problem of a step is, up to homotopy, two one-stack problems. Front `proofs/16` works on these.
  * *Checks:* the converse (true components split this way) at 8 + 12 components **[verified]**.
* **Edges by division, and where it fails** (`proofs/14` §3) **[verified]**.
  * *One twin with a free linker* (a linker with no slot of its own colour inside it): the rightward edge is an exact
    division `R = (Ψ − [d, k])/ζ'`, with an explicit hand-over homotopy `k`. Exact at 68 of 70 one-twin stack words of
    eight cases. With the innermost free linker it equals 12's edge term by term at 25 of 34.
  * *That exact division gives an anti-chain edge* is proved (14 Prop. 3.1, given that the prefix's tree formula is a
    differential).
  * *Where it fails:* with two twins (`sl_6 ω_3` step 0; there 12's own edge is not anti-chain), and with one twin but
    no free linker (`D_5 ω_5` step 0).
  * *The normalisations:* 12's `λ, μ` have a closed formula (110 of 114 steps).
  * *The square-filling component (iii) is not a division.* It is the dot lemma for a constant term `c_0`, which is
    not null-homotopic at the two words computed. Koszul-form intertwiner homotopies cannot produce it (`D_4`).
* **Rule A** (`proofs/15` §4) **[verified on the stated components; a computed rule]**.
  * *The rule:* 12's generator needs *attached swaps*. A term `T` gets the extra term `T∘swap(π_2)` for every pair
    `π_2` in the tree state linked to `T` through exactly one member `z` of an exchanged pair of `T`. If `T` is dotted,
    `z` must carry a dot of it, and the child must have a polynomial monomial (degree filter). The sign is `−1` iff
    `z` is the outer member. Rule M3 is a multiplicity correction.
  * *Evidence:* with A + M3 the generator equals N at 8 unfitted components and satisfies `D² = 0` at 6 more tested by
    the referee (`sl_8 ω_2`, `sl_7 ω_3`). It fails at type II at the own pair, at multiplicity 3, and at some mirrored
    chains.
* **What is refuted** (`proofs/15` §§2, 5; exact over ℚ) **[verified]**.
  * *The normal form N of `proofs/10` need not exist.* At `D_5 ω_5` step 0, with 12's chains, no N-representative
    with non-zero (i) at the empty vertex exists. This holds in the degree of `λ` and five enlargements and for five
    linker conventions. 10 Conj. 9.1 therefore fails there if the gluing class has such a representative.
  * *Higher components:* N is neither unique (`sl_5 ω_2`) nor always existing (`sl_5 ω_2`, `sl_6 ω_2`).
  * *Root support:* the non-root components of `sl_5 ω_2` (and `sl_6 ω_2`) are non-zero in N already at order 2
    (forced). At higher order the statement depends on choices. "Root support in a suitable gauge" remains open.
  * *What holds:* at first order, N exists and is unique at 109 distinct components computed.

## 7. Update 2026-11-29: one null-homotopy per step (pointer to `proofs/16`, `18`, `19`; fronts `17`, `20`; `21`, `22` in progress)

`proofs/16_one_stack.md` was refereed in `proofs/R16_referee.md` (no fatal error) and repaired; parts written after the report
are post-referee (not refereed). `proofs/18_gluing_mult2.md` was refereed in `proofs/R18_referee.md` (no fatal error; four
repairable points) and revised after it. `proofs/19_div_star_F1.md` and the parts of 18 written after R18 were refereed in
`proofs/R19_referee.md` (no fatal and no repairable error; 8 cosmetic points, applied). **The chain 14 → 18 → 19 behind the
gluing maps below is now Tier 1** (`PROOFS.md` §2.9, Theorems 24–28: one referee pass by a separate agent inside the project;
nobody outside has checked it). Front `proofs/17_many_twins.md` is finished and **not refereed**; front `proofs/20_module_level.md`
was **refereed** in `proofs/R20_referee.md` (no fatal error; four repairable and eight cosmetic points, all repaired) and revised.
Exact statements and counts: `PROOFS.md` §2.9, §2½ (16–20), §3 (the 16–20 rows), C10 (the update item). Notation of §§5–6.

* **The picture.** By 14's reduction (§6), an adjacent gluing component is two one-stack data, one per stack: an X-datum for the
  left stack `J·p` and a Y-datum for the right stack `K′·p`, each an edge `R` and a homotopy `H` with `RF + [d, H] ≃ (monomial)·x_p`.
  16 splits `H` into a *division part* `H_div` (`RF + [d, H_div] = Q`, the renormalised bigon `Q = ⌊P/ζζ'⌋`) and a *dot lemma* for
  its constant term `c_0` on the prefix. 18 shows that, when every colour occurs at most twice in each stack, the edge and the two
  division homotopies of a twin slot are **one null-homotopy of a single chain endomorphism `Q̃ = Q + (δQ)·h`** (`= Q + e·h` for
  stack words, which satisfy the pairing identity) of that stack's cube, `h` the transport row of 06 Conjecture H, and that the
  dot lemma is a recursion of such null-homotopies over the twin slots of the prefix. The relation (★) behind `h` is proved when
  the prefix at the slot is multiplicity-free (refereed argument) and, post-referee, for all of multiplicity ≤ 2 (18 Prop. 3.0).
* **Proved.** (16, refereed) the splitting; the recursion through slots without twin; the identity behind the 2-cell at a twin
  slot. (18, refereed in R18; Tier 1) the edge is an exact division for every one-twin stack word with a free linker, and a free
  linker always exists in this range; any one-stack data assemble to an anti-chain gluing map with `G(∅ → ∅) ≠ 0`; the recursion
  through a twin slot given (★) and one local statement (18 Theorem 4.4, which is what 16's computations compute). (18, written
  after R18, refereed in R19; Tier 1) (★) for every one-twin word of multiplicity ≤ 2, hence 06's Conjecture H for multiplicity ≤ 2
  (18 Prop. 3.0, Cor. 3.0′); class C — no twin at `p`, one twin pair in the prefix — needs no local statement at all (18 Cor. 4.6′).
  (18, not refereed) the `(a p)`-terms of `G(∅ → ∅)` vanish (18 Remark 6.2). (19, refereed in R19; Tier 1) the local statement
  **(Div\*) in the family F1** (one twin pair in the stack word, at the top slot): 16's Rule D and Rule X are correct there (19
  Theorem 19.1); there also Rule X′ = Rule X (19 Lemma 2.6′, the referee's proof, not independently refereed).
* **Steps with a proved gluing map — refereed, Tier 1** (`PROOFS.md` §2.9, Theorem 28(c); multiplicity ≤ 2; classes of the two
  stack words: A = no twin at `p`, prefix multiplicity-free; B = F1; C as above; 12's default chains, so `p` is outermost in both
  stacks). Anti-chain with `G(∅ → ∅) ≠ 0`:
  * *both words in {A, C}* — by 18 alone (R18, and Cor. 4.6′, R19, when a word is in class C): `sl_4 ω_2` 4 of 6,
    `sl_5 ω_2` 6 of 12, `sl_6 ω_2` 6 of 20, `sl_7 ω_2` 6 of 30, `sl_8 ω_2` 6 of 42, `D_4 ω_1`, `D_4 ω_3` 4 of 8, `D_5 ω_1` 4 of 10,
    `D_6 ω_1` 4 of 12, `D_7 ω_1` 4 of 14, `D_5 ω_5` 2 of 20, `sl_6 ω_3` 8 of 30, `sl_7 ω_3` 4 of 60;
  * *both words in {A, B, C}* — by 19 Theorem 19.3 (R19: correct, modulo the refereed results of 18 and 14 Prop. 1.1; a class-B
    word needs only (Div)_X on the left, (Div)_Y on the right): `sl_4 ω_2` 6 of 6, `sl_5 ω_2` 10, `sl_6 ω_2` 12, `sl_7 ω_2` 12, `sl_8 ω_2` 12,
    `D_4 ω_1`, `D_4 ω_3` 6 each, `D_5 ω_1`, `D_6 ω_1`, `D_7 ω_1` 6 each, `D_5 ω_5` 4, `sl_6 ω_3` 12, `sl_7 ω_3` 4; none in `E_6 ω_1`,
    `E_6 ω_6`, `D_6 ω_6`, `sl_8 ω_3`. Per-step lists: 19 §7 and `PROOFS.md` §2.9; recomputed by `proofs/checks/F18_coverage.py`
    and by the referee's own classifier (R19, 17 cases).
  * *What "proved" means here:* the map `G` of 18 Prop. 5.2 is an anti-chain map and `G(∅ → ∅) ≠ 0`; that it is not
    null-homotopic (the `H_0` span) is computed, not proved; the envelopes are in the sign convention of `PROOFS.md` Prop. 6 (the
    passage to 12's global-numbering signs is a vertex coboundary, computed only); everything is over the polynomial ring.
* **Open.**
  * *Twin slots whose prefix contains a twin pair* (classes B2, X): (Div\*) there — computed with 16's rules on every word tried,
    not proved; and, for (Div) itself in the tree world, the transfer for linked prefix twin pairs (16's (A2)) and the
    divisibility of `ω` at the upper twin slots when a prefix has two or more twin pairs. ((★) there: 18 Prop. 3.0(b), post-referee.)
    Smallest cases: `213243` (`sl_5 ω_2` step 11), `342312` (`sl_5 ω_2` step 0), `124321` (`D_4 ω_1` step 0).
  * *Two twins* (`sl_6 ω_3` step 0, `D_5 ω_5` steps 1, 18, …) and *one twin without a free linker* (`D_5 ω_5` steps 0, 19): front 17
    (below) — computed, nothing beyond 17 Lemma 1.1 proved.
  * *Non-triviality of the class:* that `G(∅ → ∅)` is not null-homotopic needs the emptiness of the `H_0` span in the degree of `G`
    (computed at every step examined, not proved); proved is only `G(∅ → ∅) ≠ 0`.
  * Beyond multiplicity 2 nothing of this is proved. Front `proofs/22_pipeline.md` (a pipeline producing a verified resolution
    from the module maps) builds whole branes, gluing maps of all orders included, up to `sl_6 ω_2` and `D_5 ω_1` (components up
    to order 7). For `sl_6 ω_3` and `D_5 ω_5`, the two smallest cases with a colour three times in a stack, the first-order
    gluing map of step 0 is built and verified (`D² = 0` at every source); the whole `sl_6 ω_3` brane is built and verified (155 pairs,
    components up to order 8, `D² = 0` at all 10 240 sources). Front `proofs/21_koszul_route.md` (a direct Koszul-type
    resolution, which would bypass gluing maps altogether) is decided over `ℚ` only for multiplicity at most 2; modulo a prime
    it holds in a weaker sense (one offset per summand type) for those two stacks and for the cups of `D_5 ω_1`, `sl_6 ω_2`.
    Front `proofs/23_minres_combinatorics.md` gives a conjectural closed form for the terms of that resolution. See
    `proofs/STATUS.md`, rows 21 to 23.
* **Two or more twins, or no free linker** (`proofs/17_many_twins.md`; **computed, not refereed**; counts `PROOFS.md` §3).
  * *Proved* (17 Lemma 1.1): when `p` has two or more twins, the arc to its consecutive twin never has a free linker.
  * *The normalisation:* an edge with bare coefficient 1 exists at none of the words tested (at the actual stack words: none
    among strand-monotone edges); the admissible bare coefficients form
    the monomial ideal generated by `ν_z = e_z/t_{c(z),c}`, `z` over the linkers of that arc with exactly one twin (17 Conjecture N):
    exact on all 90 minuscule-type words of the campaigns (exhaustive scans at `D_5 ω_5` step 0 and `sl_6 ω_3` step 0) and at 50 of the
    56 actual stack words tested; it fails for three twins (4 words) and for nested arcs (2 `E_6` words, fitted by a recursive
    Conjecture N′), and predicts nothing when every linker has two twins.
  * *Construction:* the edge, its division homotopy `k` and the homotopy `H` by local lifting (`17_lift.py`; the method works for any
    multiplicity; computed at the two smallest steps, the edge and `k` also at 16 campaign words); at
    `sl_6 ω_3` step 0 the stored true edge is `−ν_8·R_{ν_6}`, and the two generators give homotopic edges. A closed formula,
    **Rule E** (two twins, non-nested; signs fitted), is exact on 90 minuscule-type words and 28 actual stack words (21 not used in
    fitting), and fails outside its scope (12-letter words: 856 of 2048 sources).
  * *Gluing components outside the normal form N:* at `sl_6 ω_3` step 0 the ported component passes `D² = 0` (64 sampled sources)
    and the `H_0` test; at `D_5 ω_5` step 0, where N does not exist (§6), it passes `D² = 0` at 12 sampled sources, the `H_0` test
    not completed.
  * *Open:* three twins; nested arcs; a formula for the division homotopy `k`; proofs of Rule E and of Conjecture N.
* **The module-level picture** (`proofs/20_module_level.md`; **computed; refereed in `R20`**: no fatal error, all points
  repaired; revised. Only Lemma 1.1 and Prop. 7.1 are proved, the rest is computation and conjecture).
  * *With invertible parameters* (Laurent ring, or any non-zero parameter values: the same dimensions, 20 Lemma 1.1, proved,
    for data homogeneous in the full multigrading and a field with divisible unit group, or for ranks over any field). Computed on
    `sl_4 ω_2`, `D_4 ω_1`, `D_4 ω_3`, `sl_5 ω_2` (both chain sets):
    * every one-stack cube of a stack word (46 words) is a projective resolution of a module concentrated on one class of
      states, free of rank one per state over the Laurent ring and simple over a field;
    * the envelopes `S_J` resolve standard-type modules `Δ_J = H_0(S_J)`. This was checked at all classes for `sl_4 ω_2`,
      `D_4 ω_1` and `D_4 ω_3`, sampled for `sl_5 ω_2` (dump chains, 200 of 3780 pairs), and not computed for `sl_5 ω_2`
      (canonical chains);
    * `Hom(Δ_k, Δ_m)` in the brane degree is one-dimensional exactly for adjacent pairs (spanned by `G(∅ → ∅)`, one term `λρ_p`)
      and incomparable squares (both path composites non-zero), and zero otherwise. This holds at all pairs of the 5 branes, the
      47 first-order records and `D_5 ω_5` step 0;
    * the cup brane is the unique twisted complex (up to gauge and envelope rescaling, **among those indexed by the order
      ideals in the brane's degrees**) with these module maps. In `sl_4 ω_2` even the higher components are literally unique;
    * it is a **BGG-type resolution of a module `L`** concentrated on the states `W_L w W_R`, `w` a linear extension of the
      poset: free of rank one per state over the Laurent ring, simple over a field. This is the module complex, checked on
      `sl_4 ω_2`, `D_4 ω_1`, `sl_5 ω_2`.
  * *Rebuilding the brane:* a per-vertex lift from the module maps alone (the comparison theorem made effective).
    * It rebuilds the 5 whole branes **over the Laurent ring**.
    * Run **directly over `ℚ[r,t,u]`** from 12's `λρ_p`, it also rebuilds them over the polynomial ring, with `D² = 0` exactly
      (R20 on three branes, the fixer on all five).
    * (The first version's "rebuilt over `ℚ[r,t,u]`" rescaled the Laurent lift by a monomial `M` that depends on the
      per-vertex choices. Its gluing maps are `M·λρ_p`: a different object, not the brane.)
    * The success is predicted by computed vanishing (exact target envelopes, a sufficient condition) only for `sl_4 ω_2`,
      `D_4 ω_1`, `D_4 ω_3` at parameters 1. Elsewhere, and for every direct `ℚ[r,t,u]` lift, it is verified only after the fact.
    * The descent from the Laurent ring to `ℚ[r,t,u]` has no argument.
  * *Over the polynomial ring* (where the stored branes live):
    * the envelopes have torsion homology in positive degrees (e.g. `sl_4 ω_2` `S_1`, a class killed by `u_2`), and so does the
      `sl_4 ω_2` brane (the only brane computed as a whole there);
    * the bare move `ρ_p` is a module map at none of the 47 records, but it is one at `sl_4 ω_2` `S_5 → S_4`, where `λ = 1`;
    * the least normalisation making it one is 12's `λ` at 44 of 47 records and smaller at 3 (`D_5 ω_1` step 0, `D_5 ω_5`
      steps 2, 17), where it lifts to a chain map;
    * the ideal of admissible normalisations is principal, `(λ_min)`, at 10 steps (R20);
    * at `D_5 ω_5` step 0 the module map exists and is unique up to scalar, but no chain-level map in 12's normalisation is
      known (17's component outside N: `D² = 0` at 12 of 12 sampled sources, `H_0` test not completed).
  * *Conjectured* (20 Conjecture 7.2, restated after R20): this holds over the Laurent ring **for every minuscule `(g, ω_k)` with
    every colour at most twice in the poset**. For every minuscule case it is only an expectation (20 Expectation 7.3; no computed
    evidence beyond first-order `Hom`). *What a proof needs* (20 §7), over the Laurent ring:
    * one-stack exactness without torsion at the discriminant (06 §9 gives exactness after inverting it, for multiplicity ≤ 2
      only; beyond, even that is unproved, and cyclic stacks have no tree cube);
    * exactness of induction;
    * rank-one `Hom` at adjacent pairs and at squares, with non-zero path composites;
    * the class of twisted complexes (indexed by the order ideals);
    * non-triviality of the first-order classes.

    Over `ℚ[r,t,u]`, in addition, the descent.
* **Computed (16).** Rule D (an explicit `H_div`, one twin; σ gives the other side) exact on 25 + 13 + 46 words, also as
  reimplemented from the text by the referee and by a fresh reader; the whole component built without solver passes
  `D² = 0` and the `H_0` test at all 64 steps of `sl_4 ω_2`, `sl_5 ω_2`, `D_4 ω_1`, `D_4 ω_3`, `D_5 ω_1`, `sl_6 ω_2` (all sources),
  among them the failing steps `sl_6 ω_2` step 0 and `D_5 ω_1` step 0 of 12, and also at `sl_5 ω_2` `S_9→S_8` with the type-II data
  chain (all sources) and `sl_6 ω_3` step 2 (sampled) **[verified]**. Not run as whole steps: `D_5 ω_5` step 3, `sl_7 ω_2` step 0 (memory).
* **Not covered by a proof.** Two twins (`sl_6 ω_3` step 0, `D_5 ω_5` steps 1, 18, …) and one twin without a free linker
  (`D_5 ω_5` steps 0, 19): front `proofs/17_many_twins.md`, done, computed only (above). 16's reading of the higher components is a
  shape observation only.
