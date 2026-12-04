# 41. An exact certificate for the relations by evaluation at finitely many integer points (sl_7 ω_3, condition 2)

## RESUME NOTES

### CURRENT STATE (2026-12-03 23:51) — started

* Started 23:41 (brief read). Reading done: 39 (all), 39_lib / 39_rel / 39_verify / 39_idem / 39_klrw(_full), 26 Lemma 26.1,
  26.15, 40 Thm 40.1 / Cor. 40.4, 35 Thm 35.2′ / Lemma 35.2″, 01 Prop. A.3 / Thm A.5.
* Plan: (1) the lemma (§2) — the sketch is right in substance; the gap is the exactness of the vanishing at the point,
  closed here by exact integer arithmetic at integer points (no modulus); (2) `checks/41_lib.py` (exact engine, a port of
  39's engine to Python integers with a power-of-`L` denominator), tests on sl_6 ω_3 / D_5 ω_5 and against klrw;
  (3) predictions `checks/41_data/pred_41.txt`, then the run on all 1 115 500 blocks of sl_7 ω_3.
* Nothing running.

## 0. Answer (kept current)

(pending)

## 1. The question

Front 39 built a complex `X` for sl_7 ω_3 at `r = t = u = 1` (`39_data/kosz_A6_w3.json.gz`) and verified conditions 1, 3,
4 of 26 Lemma 26.15 exactly. For condition 2 (`d² = 0`) it proved exactly that the coefficient vector of every `d²`
component lies in the stored relation space `R̃(T, V)` (`39_data/rel_A6_w3.json.gz`), but that **every row of `R̃(T, V)`
is a true relation among the explicit elements** only (i) exactly in klrw at 5.9 % of the blocks and (ii) in the
"evaluation form" everywhere (values modulo `P = 2³¹ − 1` at random points; probabilistic). The brief proposed a one-point
argument; this file attacks it, repairs it, proves it (§2), implements it with exact integer arithmetic (§3), tests it
(§4) and runs it on all 1 115 500 blocks (§5).

Notation (39 §1, 40 §0′). `A` = the algebra at parameters 1 over ℚ; types `T` with source state `x_T`, degree-0
idempotent `g_T` (divided powers for whole types, 35 Thm 35.2′'s formula idempotent for complements) and offset `o_T`;
`P′_T = Ag_T⟨o_T⟩`, `B_k(T, V) = Hom(P′_T, P′_V)_k = (g_TAg_V)_{k+o_T−o_V}`, `C′_TV = dim_q Hom(P′_T, P′_V)`. For a block
`(T, V)` with middles `U_1 < … < U_n`, the 2-paths are `P_i := Z_{TU_i}Z_{U_iV}` (39's explicit arrow elements, "first,
then"), `R(T, V) := {μ ∈ ℚⁿ : Σ μ_iP_i = 0 in A}` the true relation space, `R̃(T, V)` the stored one, `b := [q²]C′_TV`.
The polynomial representation `ρ` (01 Def. A.2, a right module by 01 Prop. A.3): for `a ∈ e(s)Ae(t)` and `f ∈ ℚ[y_s]`,
`f·a = Σ_π c_π(a)·π(f)`, `π` over the colour-preserving bijections `s → t`, `c_π(a)` rational functions of the
variables of `t`.

## 2. The lemma and its proof

### 2.1 The proposed argument, attacked

* **The hole.** The sketch is right in its linear algebra but its decisive step — "`R̃·M(y₀) = 0` at one point" — must be
  an *exact* vanishing of rational numbers. Front 39's evaluation form computes the entries modulo one prime `P`; a
  vector with `μ·M(y₀) ≡ 0 (mod P)` need not satisfy `μ·M(y₀) = 0`. Concretely, if `μ ∈ R` and `P_U ≠ 0`, then
  `μ + P·e_U` passes every test modulo `P` at every integer point and is not a relation. This is not hypothetical: §4.3
  constructs such wrong relations and they pass modulo `P` (20/20) and are rejected by the exact test (20/20). Equally,
  "`R̃ mod P = ker M(y₀) mod P`" does not give `R̃ = R` over ℚ (`[1, 0]` and `[1, P]` have the same reduction). So one prime
  never suffices without a bound on the size of the numbers. [proved here]
* **Repair chosen here: exact arithmetic at integer points, no modulus.** At an integer point all coefficients are
  rationals with denominators dividing a power of `L = lcm` of the same-colour differences (here `L = 2`), so the engine
  can carry exact integer numerators and one denominator per operator (§3). This needs no a-priori height bound and no
  "shadow" computation; the multi-prime-with-height-bound variant of the brief would also work but needs a rigorous
  bound, which is more code to trust for no gain at this size (§3.4 compares the costs).
* **The rank condition is necessary**, not decoration: at a degenerate integer point `M(y₀)` can lose rank, and then
  vectors outside `R` vanish exactly at `y₀`. §4.3: at the point with values centred at 0, 4955 of 9216 off-diagonal
  blocks of sl_6 ω_3 (first types 0–199) lose rank, and at every one of them a vector outside `R̃` vanishes exactly there
  and is non-zero at the good point (so it is not a relation); the certificate rejects all of them because its rank
  condition fails.
* **Faithfulness is not used.** Front 36/R36 turned "the operator vanishes" into "the element vanishes" by the
  faithfulness of `ρ` (01 Thm A.5(v)). The dimension count does this job here: once the evaluation has rank `b` on a
  space of dimension `≤ b`, it is injective there (Lemma 41.1(i)). What is used about `ρ` is only that it is a
  representation (01 Prop. A.3).

### 2.2 Where the coefficients live

**Lemma 41.0 [proved here].** Let `Δ_t := Π (y_p − y_q)` over the pairs `p < q` of black positions of `t` of the same
colour. For every `a ∈ e(s)Ae(t)`:
(a) `ρ(a)` has a unique expansion `f ↦ Σ_π c_π(a)·π(f)` with `c_π(a) ∈ ℚ(y_t)`, and `a ↦ c_π(a)` is ℚ-linear;
(b) every `c_π(a)` lies in `ℤ[y_t][Δ_t^{−1}]` if `a` is a ℤ-combination of words in the generators (in
`ℚ[y_t][Δ_t^{−1}]` in general);
(c) for a point `z` (a value for every black strand of `t`) whose same-colour coordinates are pairwise distinct, and for
a set `κ` of bijections `s → t`, `φ_{κ,z}(a) := Σ_{π∈κ} c_π(a)(z)` is a well-defined ℚ-linear functional on `e(s)Ae(t)`;
if `z` is integral, `φ_{κ,z}(a)` is a rational number with denominator dividing `D·L^m` for some `m`, where `D` is a common
denominator of the scalar coefficients used to write `a` and `L` the lcm of the same-colour differences of `z`.
*Proof.* (a) Existence for generators: a dot multiplies by `y_p`; a same-colour crossing is `(f − s_if)/(y_i − y_{i+1})`
(two terms, coefficients `±1/(y_i − y_{i+1})`); any other crossing is `Q·s_if` with `Q ∈ {1, y_i + y_{i+1}, y_i, y_{i+1}}`
at parameters 1 (01 Def. A.2). If `f·a = Σ_π c_π(a)π(f)` and `g·b = Σ_σ c_σ(b)σ(g)`, then
`f·(ab) = (f·a)·b = Σ_{σ,π} c_σ(b)·σ(c_π(a))·(σ∘π)(f)` — a composite of the same form; so every word, hence every element,
has such an expansion. Uniqueness: the maps `f ↦ π(f)` are pairwise distinct homomorphisms of the multiplicative monoid
`ℚ[y_s] ∖ 0` into `ℚ(y_t)^×` (distinct substitutions of variables), hence linearly independent over `ℚ(y_t)` (Artin's lemma,
as in the proof of 01 Thm A.5(ii)). So `c_π(a)` is determined by `ρ(a)`, which is determined by `a` because `ρ` is a
representation of `A` (01 Prop. A.3), and linearity is clear. (b) The generators' coefficients lie in
`ℤ[y][Δ^{−1}]`; in the composition formula, `σ` is colour-preserving, so `σ(Δ_t) = ±Δ_{t′}` and `σ(c_π(a))` stays in
the localised ring; sums and products stay in it. (c) Evaluation at `z` is a ring homomorphism `ℚ[y_t][Δ_t^{−1}] → ℚ`
because `Δ_t(z) ≠ 0`. For integral `z`, each word's coefficient at `z` is a product of integers and of factors
`±1/(z_p − z_q)` (one per same-colour letter), and `1/(z_p − z_q) ∈ L^{−1}ℤ`. ∎
*Remark.* The functionals front 39's engine computes are exactly these: `φ_{κ,z}` with `κ` a right coset `πS_{x_T}` of the
run group of the source state ("classes on `M_{x_T}`") and `z` a point of the `G`-orbit of a base point (39 §1.1). That the
engine's composition of class-summed operators returns `φ_{κ,z}` of the product is a property of the code (it uses that
the first factor ends with the idempotent of `x_U`, so its image is run-symmetric); it is tested exactly against klrw
products expanded generator by generator, where no class sum is taken before the end (§4.2).

### 2.3 The certificate

**Lemma 41.1 (exact certificate by finitely many points) [proved here].** Let `P_1, …, P_n` be elements of a subspace
`W ⊆ e(s)Ae(t)` with `dim_ℚ W ≤ b`. Let `F = (φ_1, …, φ_m)` be linear functionals as in Lemma 41.0(c) (any finite set of
classes and admissible points), and `M := (φ_j(P_i)) ∈ ℚ^{n×m}`. Put `R := {μ ∈ ℚⁿ : Σ μ_iP_i = 0}`.
(i) If `rank_ℚ M ≥ b`, then `rank_ℚ M = dim span(P_i) = b`, `F` is injective on `span(P_i)`, and `R = {μ : μM = 0}`;
in particular `dim R = n − b`.
(ii) If in addition `R̃ ⊆ ℚⁿ` is a subspace with `μM = 0` for every `μ` in a spanning set of `R̃` (exact equality of
rational numbers), then `R̃ ⊆ R`. If moreover `dim R̃ = n − b`, then `R̃ = R`.
(iii) For a prime `p` dividing no denominator of `M`, `rank_{𝔽_p}(M mod p) ≤ rank_ℚ M`; and `rank(M̄Π) ≤ rank M̄` for every
matrix `Π` over `𝔽_p`. So (i)'s hypothesis may be certified by a rank computed modulo `p`, of `M` or of any projection of it.
*Proof.* (i) `M` is the matrix of the linear map `ℚⁿ → ℚ^m`, `μ ↦ F(Σ μ_iP_i)`, which factors through
`ℚⁿ → span(P_i) → ℚ^m`. Hence `b ≤ rank M ≤ dim span(P_i) ≤ dim W ≤ b`: equality throughout, and the second factor
`F|_{span(P_i)}` has rank `= dim span(P_i)`, i.e. it is injective. So `Σ μ_iP_i = 0 ⟺ F(Σ μ_iP_i) = 0 ⟺ μM = 0`, and
`dim R = n − rank M = n − b`. (ii) By (i), `μM = 0` gives `μ ∈ R`; a spanning set of `R̃` in `R` gives `R̃ ⊆ R`; equal
dimensions give equality. (iii) A non-zero `r × r` minor of `M mod p` is the reduction of the same minor of `M`, which is
therefore non-zero; and `rank(XY) ≤ rank X`. ∎

**Corollary 41.2 (condition 2 of Lemma 26.15) [proved here].** Let `X` be a complex whose components are `c·Z_TU` and
such that, for every source summand `x` (type `T_0`, level `≥ 2`) and target `z` (type `T_2`), the coefficient vector
`v(T_1) = Σ_{y of type T_1} c_{xy}c_{yz}` lies in `R̃(T_0, T_2)`. If at every block `(T, V)` the hypotheses of Lemma 41.1(i),
(ii) hold with `P_i = Z_{TU_i}Z_{U_iV}` and `W = B_2(T, V)`, then `d² = 0`. (`R̃ ⊆ R` suffices; the equality `R̃ = R` is not
needed.) *Proof.* `d²(x)_z` is right multiplication by `Σ_{T_1} v(T_1)Z_{T_0T_1}Z_{T_1T_2}`, which is `0` because `v ∈ R̃ ⊆ R`. ∎

**What the equality `R̃ = R` adds.** Nothing for Lemma 26.15 or Cor. 40.4 (they use only `d² = 0` and the three other
conditions). It says that the relation spaces from which 39 built `X` are the true kernels of `B_1 ⊗ B_1 → B_2`, so that
39's Koszul spaces are literally Theorem 40.1(4)'s `K_h` (not just spaces of the right dimension), and it confirms 39's
construction of `R` itself (§7.2).

### 2.4 The hypotheses of Lemma 41.1 at the three kinds of block

The only kind-dependent inputs are `W ∋ P_i` with `dim W ≤ b`, and a choice of points at which the rank reaches `b`.
* `W = B_2(T, V) = (g_TAg_V)_{2+o_T−o_V}`: each `Z_TU` lies in `g_TAg_U` and has degree `1 + o_T − o_U` (its coset has
  `δ = 1`, 35 Lemma 35.1(a); checked at every arrow by 39), so `P_i ∈ W`. And `dim W = [q²]C′_TV` by the definition of
  `C′`. What makes `b` a **number known in advance** is the computation of `C′`:
* **(W) and (D), whole `T, V`:** `C′_TV = G_{x_Tx_V}` of 26 Lemma 26.1 [proved in 26, refereed R26/R26b], from the basis
  theorem (01 Thm A.5, KIHRT Prop. 4.16) and the divided-power decomposition `Ae_s ≅ Ag_s⟨N_s⟩ ⊗ F_s` [lit, KL]. By 26
  Lemma 26.2, `[q²]G = |Δ_2|` (the `δ = 2` double cosets) when `T ≠ V` and no coset has `δ ≤ 0`, and
  `#runs + |Δ_2|` when `T = V` (the identity coset contributes `[q²]H_{id} = #runs`) — the same numbers as 37 Thm 37.3′ and
  38 Thm 38.2 (39 checked `b = [q²]C′_TV` at every whole block). No positivity is needed here.
* **(C), a complement end:** `C′_TV` is bilinear in the classes `[P′_T]`, which are 26's combinations
  `m_x − Σ_W c_W[P′_W]` **provided** `g_T` is the idempotent of 35 Thm 35.2′(c) [proved in 35, modulo 30 Thm 30.1(d′)
  (positivity), (H1), (H2′); refereed R35/R38 except Lemma 35.2″]. The formula `g_T = g_x − Σ_W a_Wb_W/λ_W` is that idempotent
  iff every recorded `λ_W` equals the true scalar of `b_Wa_W = λ_Wg_W`. **This is now checked exactly** (§4.1, 9962 / 9962
  scalars, by Lemma 41.1 with `b = 1`: `b_Wa_W` lies in the line `(g_WAg_W)_0`, so one exact evaluation at a point where
  `g_W` is non-zero determines its scalar). So at (C) blocks `b` rests on exactly the input on which 39's (F1) and the
  family hypotheses of Cor. 40.4 already rest; nothing new is assumed. (For the certificate only `dim W ≤ b` is used.)
* **Points.** Any finite set of admissible points is allowed; the `G`-orbit is not needed as such. *Off the diagonal* the
  classes at the base point of **one** integer value set reach `b` at every block of sl_6 ω_3, D_5 ω_5 and sl_7 ω_3 (§4,
  §5) — the first factor is still evaluated on its whole orbit, because evaluating a product at `z` needs the first factor
  at the points `z∘σ`. *On the diagonal* one orbit is not enough: the identity class of a 2-cycle carries the linear form
  `Σ_R p_R e_1(R)` in the run sums (38 Thm 38.2), and on one orbit the colour-wise sums `Σ_{R of colour c} e_1(R)` are
  constant, which loses up to `#colours − 1` dimensions (39 §5(d) met exactly this). So diagonal blocks use all classes at
  all points of 8 orbits (8 ≥ 6 colours).
* **Complement elements.** The elements at (C) blocks involve `1/λ_W` (here `±1`), the recorded cosets, and the arrows by
  Rule SHORT; all enter as exact rationals. Rule SHORT's choice and its scalar do not matter for the certificate (any
  non-zero element of the line `B_1(T, U)` gives a valid component; 39 §6(B)).

### 2.5 What the correctness of the conclusion rests on

(1) Lemma 41.0/41.1 [proved here]; (2) `ρ` is a representation (01 Prop. A.3, refereed R01); (3) `dim B_2(T, V) ≤ b`:
26 Lemma 26.1 (whole), plus 35 Thm 35.2′ with the exact `λ`'s at complements (§2.4); (4) **the engine code**: that it
computes `φ_{κ,z}` of the given products exactly — the letters of 01 Def. A.2, composition, class sums (ported from 39,
tested against 39's engine at the same points, against klrw products, and on the stored cases; §4); (5) that the stored
data are read correctly (relations, cosets of the arrows, decompositions and `λ`'s); (6) Python's integer arithmetic. Not
used: randomness, faithfulness of `ρ`, klrw (used only as a test), the evaluation form modulo `P`.

## 3. Implementation

(pending)

## 4. Tests and controls

(pending)

## 5. The sl_7 ω_3 run

(pending)

## 6. What is not covered

(pending)

## 7. D_6 ω_6: cost, and exact construction of the relations

(pending)

## 8. Hypotheses with status

(pending)

## 9. Files

(pending)
