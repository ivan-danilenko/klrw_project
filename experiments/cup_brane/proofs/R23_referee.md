# R23 — Referee report on `23_minres_combinatorics.md`

## RESUME NOTES (referee; saved incrementally)

* 2026-11-29 17:15, start. Reviewed version: the committed file (commit `9a31a31`, 370 lines, §§0–8). While the review ran,
  a second agent appended a "ROUND 2" (§9 ff., file mtime 17:41, uncommitted) and new scripts (`23_env*.py`, `23_onered.py`,
  `23_gtchart.py`, `23_count.py`, `23_hyp.py`). **These are not reviewed here**; only their header was read (to avoid
  duplicating a repair).
* Timeline from mtimes, in-log watchdog stamps and git: all of 23's round-1 files were produced 16:29–17:10 (commit at
  17:12). 21's round-6 agent ran concurrently (r6 logs 16:31–17:14, untracked) and found the missing D_5 ω_1 types
  (log closed 16:42:52) and sl_6 ω_2 types (16:46:29) by a model-free certified search. 23 (round 1) does not mention it.
* Done, all with the referee's own scripts (`checks/R23_*.py`, logs `checks/R23_logs/`, data `checks/R23_data/`):
  zero fibre (7, 15, 34, 143, 561, 124, 449; all conormal; identical ideals to the author's), choice tests, integrable-system
  test, literature (Webster 1904.05415, BFN 1604.03625 App. B), type-by-type matches with own IH (34/34, 143/143, 124/124),
  lemma checks, localisation/arrows (all reproduced), round-6 comparison (D_5 449 = 449, sl_6 561 = 561), timeline.
  No job of the referee is running. Report complete.

## Verdict in brief

No fatal error. Everything numerical that 23 claims and that I could recompute is correct, and I could recompute almost
all of it independently. The zero fibre is well defined, does not depend on the choices the text leaves open, and is
conic Lagrangian in every computed case. The type-by-type agreement with the KLRW data is a real test, not a circular
one. The strongest evidence is one that 23 does not cite: 21's certified round-6 type lists for D_5 ω_1 (449 types) and
sl_6 ω_2 (561 types). They were found by a search that does not use the model, and they coincide exactly with the model.
The problems are about wording, status and the weight of evidence, not about the mathematics:
* §0's Conjecture 2.1(ii) is wrong under its most natural reading, which is about the summands of a minimal resolution.
* The D_5 status is stale.
* In D_5 the identification of types with components by (fixed points, Ext) is not one-to-one.
* The 1156 / 20449 / 15376 "localisation" checks of §5.1 carry much less independent weight than the text suggests.
* The literature does not support the "expected shape" at all, and the text says as much.

## Verdicts per claim

| claim (place in 23) | verdict |
|---|---|
| Λ well defined; components 7, 15 (ℙ², ℙ³), 34, 143, 561 (Gr(2,4..6)), 124, 449 (Q⁶, Q⁸) (§0, §3.2, §4) | **correct** — reproduced with independent code; the ideals are identical to the author's (§1.2) |
| "all Lagrangian", "each the conormal of its projection" (§3.2, §4, §8) | **correct**, but **unproved in 23**: its scripts check only the dimension. I checked conormality of every chart piece (§1.2) |
| definition of Λ through BFN highest-weight minors, slice `1 + x/t`, `exp(x/t)` (§2 item 2) | **correct with a restriction.** BFN/KWWY use the lowest-weight minors `Δ_{w₀ϖᵢ,w₀ϖᵢ}`; that choice gives the identical Λ (tested). Degrees, independence and commutativity are consistent with BFN (§1.3–1.4). The slice identification itself is not checked |
| combinatorial rules (aligned rank-2 strata; joins with `max F < min P`) (§3.2, §4) | **correct for n ≤ 6 (type A) and n ≤ 5 (D)** (computed), conjectural beyond |
| Prop. 3.1, Cor. 3.2 (ω_1) | **correct**. Cor. 3.2 can be upgraded: the fixed-point dictionary follows from 21 Prop. 2.2(3) (repair R7) |
| Lemma 3.3, Lemma 4.2 [proved] | **correct.** The proofs were checked line by line, and the formulas agree with KL / Białynicki-Birula / small resolutions on all 34 + 143 + 124 components (§4) |
| type-by-type agreement sl_4 ω_2 34/34, sl_5 ω_2 143/143, D_4 ω_1 124/124 (§3.2, §4) | **correct**, with E(T) taken in the brane's vertex projectives. **False** if E(T) is read off a minimal resolution: 31/34 (§2.2, error E1) |
| sl_6 ω_2: 4 types predicted, then found (§3.2) | **correct**. The prediction is time-stamped before the probe run, and 21 round 6 found the same 4 independently (§3) |
| D_5 ω_1: "443 of 449, 6 not found", "mirror argument" (§4.1, §8) | **stale**. 21 §11.5 (certified) has all 449. The 6 "missing" types are among its 22 new ones, with exactly the predicted (E, Ext) (§3, E2) |
| D_5 "type by type" | **restriction**: the two joins `Q₁₂∗Q₃₄₅` and `Q₁₂₃∗Q₄₅` have the same fixed points and the same IP. Here (E, Ext) does not determine the component (E3) |
| arrows = μ-pairs: 90/90, 563/563, 474/474 (§5) | **correct**, reproduced with my own exact-containment μ-prediction. The sheaf-side rule is heuristic (Ext¹ = μ is assumed, not proved, for these IC sheaves) |
| block totals = localisation, 1156/20449/15376; dim B^! = 1668/47972/38450 (§5.1) | **numerically correct**, but **overstated as evidence**. It is equivalent to a KLRW-side reciprocity, which I verified, plus 6 / 90 / 72 local-IH values a = 2 (§5, E4). The localisation formula needs equivariant formality, which is not stated |
| "predicted before computed" (dim B^!) | **order of events correct** (time stamps), but this is **not** independent of the pair totals (E4) |
| 946 → 948 | **a bug fix, not a model adjustment**. The stated rule counts all divisors, and the join is a divisor of Q⁶ (§6) |
| Conjecture 2.1 in general; differential (§6) | conjectural, correctly labelled |

## 1. Is Λ well defined, and is it what the text says?

### 1.1 Reconstruction from the text alone

* **Type A.** `T*Gr(k,n) = {(V,x): x(ℂⁿ) ⊂ V ⊂ ker x}`; Λ = {x_[m] nilpotent for m = 1..n−1}, x_[m] the leading m×m block.
* **Type D.** `T*Q = {(ℓ=[u], x = u∧w)}`; Λ = {det(exp(x/t)|_F) ≡ 1 for F = ⟨e_1..e_i⟩ (i ≤ n) and F = ⟨e_1..e_{n−1}, e_{−n}⟩}.

Both are unambiguous once the coordinate order is fixed. The order is the one that matches the weight labelling of the
fixed points (e_a∧e_b ↔ ε_a+ε_b, e_{±j} ↔ ±ε_j), and the KLRW side uses the same labelling (envelope J_k ↦ ω − Σ_{p∈J_k} α_{c(p)},
recomputed in `R23_match.weights_of_envelopes`). In my charts (A, B) and (a, b) are Darboux coordinates. The Liouville
form is `Σ B_ab dA_ba` in type A and `Σ_j b_{−j} da_j` in type D. I derived both from the trace pairing; type D uses
`⟨x, ∂_{a_j}⟩ = ⟨∂u/∂a_j, w⟩ = b_{−j}`.

### 1.2 Independent recomputation (`checks/R23_zerofibre.py`)

My code is independent of 23's in four ways:
* it uses power sums tr(x_[m]^j) instead of the e_j;
* it uses Singular's `minAssChar` (characteristic sets) instead of `minAssGTZ`;
* it is my own implementation of the charts and closures;
* it adds a conormal test: the (c+1)-minors of [Jac(I_K); covector] must lie in the prime.

| X | components | all conormal | distinct fixed sets | log |
|---|---|---|---|---|
| ℙ², ℙ³ | 7, 15 | yes | 7, 15 | `zf_A_1_3.log`, `zf_A_1_4.log` |
| Gr(2,4), Gr(2,5), Gr(2,6) | 34, 143, 561 | yes | 34, 143, 561 | `zf_A_2_{4,5,6}.log` (6 min for n = 6, 0.33 GB) |
| Q⁶, Q⁸ | 124, 449 | yes | **123, 436** | `zf_D_4.log`, `zf_D_5.log` |

* The (fixed set, dim) multisets equal the combinatorial rules of §§3.2, 4. I re-implemented those rules from the text
  (`R23_compare.py`, logs `compare_*.log`), and they also equal the author's JSON.
* The homogeneous ideals of the closures K are identical to the author's in all five cases (`R23_sameideals.py`,
  `sameideals.log`). So these are the same varieties K_T, not merely the same counts.
* Λ is conic, because the z^j-coefficient is homogeneous of degree j in the fibre coordinates. It is Lagrangian in every
  computed case, because every component is a conormal. There is no proof for general n.

### 1.3 Does the answer depend on choices the text does not fix? (`compare_n45_D4.log`)

* **Type A, trailing blocks instead of leading** (Gr(2,4), Gr(2,5)): the set of components is *identical*. Trailing
  blocks are BFN's lowest-weight minors.
* **Type A, a permuted coordinate flag (1,3,2,4)** (Gr(2,4)): Λ is relabelled. 33 of 34 components coincide; {12|34} is
  replaced by {13|24}. So the flag matters. The standard flag, which is tied to the weight labelling, is the one the
  KLRW data select: of the three ℙ¹×ℙ¹ only {12|34} is a type. This is part of the test, not a free parameter.
* **Type D, dropping the spin minors** (F_1..F_{n−1} only, or without F'_n): identical Λ. The spin minors are redundant
  on T*Q.
* **Type D, the opposite isotropic flag** (lowest-weight minors): identical Λ.
* **Type D, g = 1 + x/t instead of exp(x/t)**: still 124 components, but only 114 in common. That g is not orthogonal,
  and its H_1 has the wrong degree (1 instead of v_1 = 2), so it is not a natural alternative.

No natural choice gives a different count.

### 1.4 Is it an integrable system, and is it the BFN one? (`R23_integrable.py`, `integrable.log`)

In the chart at the base point:
* **Degrees.** The z-degrees of the minors are exactly BFN's v_i: [1,2,1], [1,2,2,1] for Gr(2,4), Gr(2,5); [2,2,2,2,2],
  [2,…,2] for Q⁶, Q⁸, with the spin pair counted as H_{n−1}H_n, H_n², H_{n−1}².
* **Independence.** The Jacobian of the coefficient functions has rank N = dim X at a random point.
* **Commutativity.** All pairwise canonical Poisson brackets vanish identically (6, 15, 45, 66 pairs). In type D this is
  not automatic, since the minors of exp(x/t) on isotropic flags are not invariants of a subalgebra chain. It holds.

**Literature.**
* **Webster, arXiv:1904.05415 (v5, 2024).** I read the introduction, Thm. B, Cor. C, Thm. 4.11 and Thm. 5.9 from the
  arXiv PDF. Established there:
  * a Coulomb branch is a principal Galois order;
  * the completion at a maximal ideal of the GT subalgebra is an equivariant Borel–Moore homology convolution
    (Steinberg) algebra of a space of flags × representations;
  * for orthogonal Gelfand–Zetlin algebras (type A, all highest weights ω_{n−1}), the integral GT category is Morita
    equivalent to T̄, the KLRW algebra modulo positive-degree central elements;
  * the classes of simple GT modules form a dual canonical basis;
  * a classification by red-good words.

  **Not** in the paper: any statement about irreducible components of a fibre of the integrable system, Lagrangians, IC
  sheaves on T*(G/P), or Koszul duality. The word "Lagrangian" does not occur. Its geometry is on the Higgs side
  (Steinberg spaces of quiver representations). So the paper gives no support to Conjecture 2.1(i)–(iii), and 23's
  wording ("expected shape … not checked against the paper's statements") is accurate. The citation should say
  explicitly that nothing in it implies the model.
* **BFN, arXiv:1604.03625, App. B, Thm. B.22** (quoting KWWY14, Thm. 3.12). The Cartan currents H_i(z) are expressed
  through the generalized minors Δ_{w₀ϖ_i, w₀ϖ_i} of g. These are lowest-weight minors, not the highest-weight minors of
  23 §2 item 2. This is harmless (§1.3: the same Λ) but should be corrected.
* **Not checked by anyone:** the identification of W^{ω+ω*}_0 with the orbit closure via `1 + x/t` / `exp(x/t)`, i.e.
  that these maps are the Poisson isomorphisms of BFN/KWWY. The commutativity and degree checks above are necessary
  conditions only.

## 2. Is the matching a real test or partly circular?

### 2.1 What is computed on each side

* **Zero-fibre side:** exact over ℚ from the definition. It has no KLRW input and no tunable parameter (§1.3).
* **Combinatorial rules:** fitted to the zero fibre and then checked equal to it (n ≤ 6 / 5). They play no role in the
  comparison, which can be made zero fibre ↔ KLRW directly. My `R23_match.py` reads components from my zero-fibre JSON,
  not from the rules.
* **IH side:** mathematical. I recomputed it without the author's lemmas: KL polynomials for the 33 / 131 / 113
  W-translates of Schubert varieties (containment tested by the coordinate ideal), Białynicki-Birula for smooth ones,
  small resolutions for the rest (§4).
* **KLRW side:** 21's computations, made without the model:
  * types and Ext polynomials from `21_data/top_*.json` (21_top, refereed by R21) and, for sl_4, the exact
    `minres_A3_w2.json` (R21b);
  * E(T) = the envelopes k at which a vertex projective of the brane has a summand of type T;
  * sl_6 and D_5: probe and round-6 rows.

  23_fixed.py only translates envelopes to weights.
* **Matching:** E(T) = K^T together with Ext_T = t^{codim K} IP(K; t²). Both are non-trivial and come from different
  sides. The only post-hoc element is the choice of these invariants after §1's numerology.

**Injectivity.**
* *Type A* (n ≤ 6): the fixed set determines the component (561 distinct of 561). This is also clear from the rule:
  a, b lie in the same block iff e_a∧e_b ∉ K.
* *Type D*: the fixed set does not determine the component. Q⁶ and the join share all 8 fixed points. In Q⁸, 12 fixed
  sets are shared, one of them by three components: Q⁸ and the two joins of §0's verdict table.
* *The two joins in Q⁸* have the same fixed set **and** the same IP, (1,2,3,4,4,3,2,1), so **(E, Ext) does not determine
  the component** (E3). On the KLRW side the round-6 data have two types with that same (E, Ext). The counts agree, but
  which type is which join is not decided by these invariants (arrows would decide it).
* *KLRW side*: E(T) alone is not injective in D (cover and join type in D_4). (E, Ext) is injective in all exact cases.

### 2.2 Referee's recomputation (`R23_match.py`, `R23_local.py`; logs `match_*.log`, `local_*.log`)

| case | IP obtained by | types matched (E_all, Ext) |
|---|---|---|
| sl_4 ω_2 | KL 33, BB 1 | **34/34, bijective** |
| sl_5 ω_2 | KL 131, BB 7, small 5 | **143/143** |
| D_4 ω_1 | KL 113, BB 2, small 9 (8 cones over Q², the join) | **124/124** |

**The exact minimal resolution does not satisfy (ii) (E1).**
* With E_min(T), the envelopes carrying a *surviving* summand of type T in the R21b-checked minimal resolution
  `minres_A3_w2.json`, only **31/34** types match.
* The three exceptions are Schubert divisors. Their 6 survivors sit in only 4 of the 5 fixed points, e.g. envelopes
  12, 23, 23, 23, 24, 34 for a divisor with fixed points {12, 13, 23, 24, 34} (`minres_envelopes.log`).
* Which summands survive is a choice: 21 §7.4 after R21b says "found, not forced", since 12 of the 14 cancelling blocks
  offer 2–4 candidate Serre summands. A minimal resolution therefore carries no canonical envelope labels.
* So "the envelopes S_J in which P_T occurs" (§0, (ii)) is true only for the vertex projectives of the iterated cone,
  which is §1's E(T), and false for a minimal resolution.
* (Data aside: `minres_A3_w2.json` numbers two summands of the Serre state `1 2 W2 2 W2 3` in the opposite order from
  `top_A3_w2.json`, types 0 ↔ 1. This is harmless but worth a note in 21.)

**Stronger version, verified.** Let n_T(p) = Σ_a |Σ_{v∈S_p} (−1)^{h(v)} [P_v : P_T⟨a⟩]|, computed from 21_top's
decompositions alone. Then n_T(p) = a_{K_T}(p), the total local IH of K_T at p, for **every** type and every fixed
point: 34/34, 143/143, 124/124 types. This includes n = 2 at all 6 / 90 / 72 singular incidences. It refines the
fixed-point dictionary from sets to multiplicities, and it is the right precise form of (ii).

## 3. "Prediction before data"; the D_5 types (`round6_*.log`)

* **sl_6 ω_2, order of events.**
  * The 4 unmatched components are listed in `23_logs/match2_n6.log` (mtime 16:39:46).
  * The targeted probe run started at 16:44:17 (watchdog stamp inside `probe23_A5_w2.log`) and ended at 16:48:22.

  The order supports the claim.
* **Were the probes targeted?** No. The families (no black strand left of W_L, none right of W_R, mirror images of 21's
  probes) are structural. Each probe returns whatever type its character sees. They gave 82 distinct types, all in the
  model, 4 of them new. A type outside the model in those 181 classes would have been seen. But 181 classes cannot
  exclude types elsewhere.
* **The decisive check is not in 23.** 21 §11.5 ran a model-free search (`--missing`, decomposition of Ē(s) at deficit
  states) and certified coverage with the trace certificate, 3840/3840, mod p, seed 23. Its log closed at 16:46:29. My
  comparison:
  * **all 561 certified types are model types, and every model type occurs**;
  * the summands total 4273;
  * its 4 new types are exactly 23's 4 predicted ones (same E and Ext).

  So the sl_6 prediction was confirmed twice, once by a method that knows nothing of the model.
* **D_5 ω_1: what the data actually say.** 21 §11.5 (log `r6_missing_D5_w1_s23.log`, closed 16:42:52, before 23's
  D_5 rule and zero fibre at 16:52–16:54) found 22 new types, all linear. Both certificates hold at 2560/2560. My
  comparison:
  * **449 certified types = the model's 449 types** (multiset of (E, Ext)); none outside the model, none missing;
  * total 2854 summands;
  * the 22 new types are exactly the model's 22 "missing" ones, including the 6 that 23 §4.1 lists as not found
    (ℙ²'s ⟨e_5,e_{−2},e_{−3}⟩, … and the curve ⟨e_{−2},e_{−3}⟩, with the predicted Ext t⁶[3], t⁷[2]).

  23's own targeted probes found 16 of the 22 (443 in all), all model types. 23 §4.1's "mirror argument" and §8's
  "6 not found" are superseded. The refutation test of §8 ("a D_5 minimal resolution with fewer than 2854 summands once
  coverage is certified") has in fact been run and passed.
* **dim B^! "predicted before".** `dimdual.log` has mtime 17:05:41; `dualall_D4_w1` started 17:07:31 and `dualall_A4_w2`
  17:09:06. The order is correct. But Σ_p A(p)² is just the sum of the pairwise predictions, so the totals add nothing
  beyond the pair test (E4).
* *Caveats.* These are mod-p data with random parameters at one seed (the new types at seed 23 only). On the model side,
  sl_6 and D_5 use the Lemma 3.3 / 4.2 IP, which I verified against independent IH only up to Gr(2,5), Q⁶ (§4).
  `23_probe.py` imports `21_probe.py`, which another agent was editing at the same time (it shows as modified in git):
  the probe run is reproducible only against the 16:44 version.

## 4. The lemmas marked proved

* **Prop. 3.1.** Correct. x_[m] = v_[m]φ_[m]^T has rank ≤ 1, so it is nilpotent iff its trace vanishes. Together with
  φ(v) = 0 this gives v_iφ_i = 0 for all i, so the fibre at [v] is N*_{[v]}ℙ_{supp v}.
* **Cor. 3.2.** Correct, and the text is honest that it is numerical only. It can be upgraded (R7).
* **Lemma 3.3.** Each step is right:
  1. Ỹ is a Gr(2,m)-bundle over ∏ℙ^{b_j−1}, and it maps birationally onto K.
  2. In the chart V = graph(φ: V_0 → W) with W ⊇ ℂ^{B_J}, the block conditions use disjoint sets of entries of φ. So
     K ≅ smooth × ∏_{j∈J} D(2, b_j) locally, and Ỹ is compatible with this.
  3. The IC stalk of D(2,b) at 0 is H⁰ ⊕ H²_prim(ℙ¹×ℙ^{b−1}) = 1 + s.
  4. The remainder s²[b−2] is symmetric about the middle degree b+1, as a skyscraper summand must be.
  5. The fibres over the strata are constant.
  6. The supports are the closures Z̄_{J'} = K(π∖J').

  The only thing implicit is that the local product structure holds at every point of each stratum, which the chart
  argument gives. *Numerical check:* the formula equals my KL/BB/small IP on all 34 + 143 components (`local_A*.log`).
  My explicit KL check of the Schubert divisor of Gr(2,4): P_{base,divisor} = 1 + q, IP = (1+s)(1+s+s²) ✓.
* **Lemma 4.2.** Correct:
  * the affine cone of K is ℂ^H × ∏ Q̂_B in disjoint variables;
  * the IC stalk at the vertex of the cone over Q^{2b−2} is 1 + s^{b−1} (primitive cohomology in degrees ≤ 2b−2);
  * Künneth applies;
  * the stalk equals the primitive IH of K in degrees ≤ d (cone over a projective base), so IP = Σ ℓ_k s^k [d−2k+1];
  * the degree condition 2·deg ℓ ≤ d holds, since |H| + |π| ≥ 1.

  The formula equals my IP on all 124 components of Q⁶ (`local_D4_w1.log`). My explicit KL check: the Schubert divisor
  of Q⁶ is the cone over Q⁴, with P_{vertex,divisor} = 1 + q² and IP = 1+s+2s²+2s³+s⁴+s⁵ ✓. That is §1's
  t(1+s)(1+s²)² after the shift.
* **The 14 singular non-Schubert components, by my own small resolutions.**
  * *sl_5, blocks {ab},{cd},{e}:* Ỹ has ℙ¹ fibres over the two disjoint curves Z_j, which have codimension 3, so Ỹ is
    small. IP = (1+s+s²)(1+s)².
  * *D_4 cone over Q² with point vertex:* the small resolution ℙ_{ℙ¹}(O⊕O(−1)²) gives IP = 1+2s+2s²+s³.
  * *The join Q₁₂∗Q₃₄:* the small resolution ℙ(O(−1,0)²⊕O(0,−1)²) over ℙ¹×ℙ¹ has ℙ¹ fibres over Q₁₂ ⊔ Q₃₄, of
    codimension 3. IP = [4](1+s)² = (1,3,4,4,3,1).

  All agree with the lemmas and with the data.

## 5. The Koszul-dual claims

* **Sheaf-side quantity:** dim Ext*(IC(K_T), IC(K_c)) on X. The localisation formula Σ_p dim i_p^*IC_T · dim i_p^!IC_c =
  Σ_p a_T(p)a_c(p) needs:
  * finitely many T-fixed points;
  * T-equivariant Ext free over H_T(pt), i.e. equivariantly formal. A sufficient condition is that both IC sheaves are
    pointwise pure;
  * self-duality, i_p^! IC = D i_p^* IC.

  Pointwise purity holds here: Schubert translates by KL theory, the others because their local models are products of
  cones over smooth projective varieties, whose stalks are pure. §5 states the purity hypothesis only for the arrows;
  §5.1 should state it too.
* **KLRW-side quantity:** dim e_T(B^!)e_c of the quadratic dual. This equals Ext(L_T, L_c) only if B is Koszul, which is
  unknown.
* **Reproduced** (`local_*.log`, my own a_K(p) from KL polynomials and small resolutions; the Koszul spaces and arrows are
  from the author's `23_dualall` data, computed with 21's code, which I did not rerun):
  * localisation totals 1156/1156, 20449/20449, 15376/15376;
  * arrows 90/90, 563/563, 474/474, from my own general μ-rule: exact ideal containment, odd codimension c, and the
    coefficient of s^{(c−1)/2} of the local IH along the smaller component, by KL at x₀ = max u⁻¹(K'^T);
  * Koszul totals symmetric; graded diagonal blocks of the 28 / 88 / 83 smooth types = H*(K) (`diag.log`).
* **Weight of the evidence (E4).** The KLRW data satisfy, on their own, the reciprocity
  dim e_T B^! e_c = Σ_p n_T(p) n_c(p) for **all** pairs (1156, 20449, 15376), with n_T(p) the envelope multiplicities of
  §2.2. This is computed from 21_top's decompositions and the Koszul spaces only, with no model. Since n_T(p) = a_T(p)
  (§2.2), the localisation agreement is equivalent to that reciprocity, a BGG-type identity for the envelope filtration,
  plus the per-point values a = 2 at 6 / 90 / 72 singular incidences.

  Calling it "all 1156 / 20449 / 15376 pairs" therefore overstates the independent content. The real new information is
  the multiplicity refinement of the fixed-point dictionary, and that is good evidence. The "predicted" dim B^! is a
  corollary of it.
* **"So the model is really B^! ≅ Ext*(⊕IC)" (§0).** This should read "numerically, block totals only (graded only for
  the 6400 linear-space pairs of D_4, which I did not recheck)".

## 6. Status discipline

* **946 vs 948.** The rule stated in §5 is "codimension-one inclusions". The first script used strict fixed-point
  inclusion as a proxy for inclusion. The proxy is false in type D: J(Q₁₂,Q₃₄) ⊂ Q⁶ is a divisor with the same fixed
  points. Repairing the script implements the stated rule, so it is a bug fix, and the text reports it honestly. My
  exact-containment computation gives the same 474 pairs. Note that `23_arrows.py` still uses the fixed-point proxy in
  type A. There it is valid, because for rank-2 strata K' ⊂ K iff N' ⊂ N and π' is coarser than π|_{N'}, iff
  K'^T ⊂ K^T. The text should say so.
* **Labels.** [proved] / [computed] / conjectural are used correctly. Exceptions:
  * the Lagrangian claims (computed only by dimension);
  * the stale D_5 lines (§0 table "449 / 427", §4.1, §8 "443 of 449", "6 others mirror images");
  * §0's "(ii)" wording (E1);
  * the weight given to §5.1 (E4).

  Nothing conjectural is presented as a theorem. The literature paragraph is candid.

## Errors and gaps, ranked

1. **E1 (moderate; §0 Conjecture 2.1 (ii), §2 item 3).** "The envelopes S_J in which P_T occurs are exactly the fixed
   points of K_T" is false for the summands of a minimal resolution. `minres_A3_w2.json` has 3 Schubert-divisor types
   whose survivors visit only 4 of their 5 fixed points, and the survivors depend on the elimination. It is true, 34/34,
   143/143, 124/124, for the vertex projectives of the brane (§1's E(T)). In that form it even holds with multiplicities:
   n_T(p) = a_T(p).
2. **E2 (moderate; §0 table, §4 "D_5 ω_1", §4.1, §8).** The D_5 status is stale. 21 §11.5's certified data (449 types,
   2854 summands, 2560/2560) coincide exactly with the model, including the 6 types reported as not found. The same
   holds for sl_6 (561/561), where 23 relies on its own uncertified probes. This is the strongest evidence for the model,
   and it is missing.
3. **E3 (moderate-minor; §4 "Comparison", D_5).** In Q⁸, (fixed set, IP) does not separate the joins Q₁₂∗Q₃₄₅ and
   Q₁₂₃∗Q₄₅. "Type by type" is meaningful there only up to this pair; arrows or Koszul blocks would separate them. 23's
   D_4 remark ("told apart by the Ext polynomial") does not extend to D_5.
4. **E4 (moderate-minor; §0, §5.1, §8).** The localisation agreement of all pairs is equivalent to a KLRW-internal
   reciprocity, which holds without the model, plus 6 / 90 / 72 singular local-IH values. It should not be counted as
   1156 / 20449 / 15376 independent confirmations. The "predicted" dim B^! adds nothing beyond it. The
   equivariant-formality / pointwise-purity hypothesis of the localisation formula is not stated.
5. **E5 (minor; §3.2, §4, §8).** "All Lagrangian" and "each the conormal" were asserted from a dimension count. They
   are true in all computed cases (referee check) and unproved in general.
6. **E6 (minor; §2 item 2).** BFN/KWWY's Cartan is generated by the lowest-weight minors Δ_{w₀ϖᵢ,w₀ϖᵢ} (BFN App. B,
   Thm. B.22), not the highest-weight ones. The zero fibre is the same (tested in types A and D). The spin minors are
   redundant on T*Q. The order of the coordinate flag must be stated, since a permuted flag changes Λ.
7. **E7 (minor; §3.1, Cor. 3.2, §8).** "The fixed-point dictionary for ω_1 was not checked" can be replaced by a proof
   (R7).
8. **E8 (minor; reproducibility).** `23_probe.py` imports a `21_probe.py` that was changing during the run. Pin it (copy
   the version used, or record its hash).

## Repairs for a fixer

* **R1.** State (ii) as: *for every envelope S_p of the iterated cone, the signed multiplicity
  n_T(p) = Σ_a |Σ_{v∈S_p} (−1)^{h(v)}[P_v : P_T⟨a⟩]| equals the total local IH a_{K_T}(p)*. In particular P_T occurs in
  a vertex projective of S_p iff p ∈ K_T. Add the minres counterexample to show why it cannot be phrased through a
  minimal resolution. Cite `R23_local.py`, which verifies this in all three exact cases. (The appended round 2, §9 P1,
  seems to go in this direction: graded, via hyperbolic stalks. I did not review it.)
* **R2.** Replace the D_5 lines of §0 (table), §4, §4.1 and §8 with: "21 §11.5 (certified, mod p, seed 23): 449 types =
  the model, type by type up to the pair of E3; 2854 summands". Add the sl_6 statement "21 §11.5: 561 = model; its 4 new
  types are the 4 predicted". Keep the timeline: prediction 16:39, 23 probes 16:44–16:48, 21 round 6 16:44–16:46,
  independent. Mark the mirror argument as superseded.
* **R3.** In §4 note that (E, Ext) does not determine the component in D_5 (the two joins), and say how they would be
  separated (arrows to the cones over Q⁶ / Q⁴ …).
* **R4.** In §5.1 add the KLRW-internal reciprocity (verified, no model) and reformulate the evidence. The model-dependent
  content is n_T(p) = a_T(p), with 6 / 90 / 72 non-trivial values. State the equivariant-formality / pointwise-purity
  hypothesis and why it holds for these K. Tone down "B^! ≅ Ext*(⊕IC)" in §0.
* **R5.** Mark the Lagrangian/conormal claims as "verified by R23 (`R23_zerofibre.py`) for these cases; unproved in
  general".
* **R6.** In §2 item 2, write the BFN Cartan as Δ_{w₀ϖᵢ,w₀ϖᵢ} (BFN 1604.03625 Thm. B.22 / KWWY Thm. 3.12) and note:
  "the highest-weight minors give the same Λ (R23)". State the flag/weight convention, note that the spin minors are
  redundant, and say that nothing in Webster 1904.05415 implies (i)–(iii).
* **R7 (ω_1 dictionary).** By 21 Prop. 2.2(3), the vertices of type b are the (k; A, C) with b_k = 1, so
  E(b) = {e_{k+1} : b_k = 1} = ℙ_S^T with S = {k+1 : b_k = 1}, |S| = |b|. With Prop. 3.1 this proves all three parts of
  Conjecture 2.1 numerically for ω_1, for all n. It still has to be checked that the vertex (k; A, C) lies in the
  envelope with weight ε_{k+1} (02's conventions); the appended round 2 asserts this.
* **R8.** In `23_arrows.py`, document that fixed-set inclusion = inclusion for rank-2 strata, with the proof above. Pin
  the imported `21_probe.py`.

## What the referee ran (all `proofs/checks/`, pure Python or sage, each ≤ 0.4 GB under `22_watch.py --mem-gb 6`)

| script | purpose | logs (`R23_logs/`) |
|---|---|---|
| `R23_zerofibre.py` | own zero fibre, conormal test, variants (chains, spin, opp, noexp) | `zf_*.log` |
| `R23_compare.py` | rules re-implemented from the text; vs author; variants | `compare_*.log` |
| `R23_sameideals.py` | exact ideal equality with the author's components | `sameideals.log` |
| `R23_integrable.py` | degrees v_i, Jacobian rank, Poisson brackets; explicit KL polynomials | `integrable.log` |
| `R23_match.py` | KLRW types (21 data) vs own components with own IH (KL/BB) | `match_*.log` |
| `R23_local.py` | local IH, lemma checks, n_T(p) = a_T(p), localisation, reciprocity, μ-arrows | `local_*.log`, `incid.log` |
| `R23_diag.py` | Koszul symmetry, smooth diagonal blocks | `diag.log` |
| `R23_round6.py` | 21 round-6 / 23 probe types vs model (sl_6, D_5) | `round6_*.log` |
| (inline) | survivors of `minres_A3_w2.json` per envelope | `minres_envelopes.log` |

Not rechecked: the KLRW-side Koszul spaces and arrows themselves (author's `23_dualall` runs with 21's code), the D_4
graded linear-space comparison (6400 pairs), the D_4 ω_3 remark, §2's remark on the cyclotomic quotient, and anything in
the appended round 2.
