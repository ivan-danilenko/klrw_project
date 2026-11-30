# 23 — A combinatorial model for the terms of the minimal resolution of the cup

## RESUME NOTES (keep up to date; saved after every result)

* 2026-11-29, start. Read: README_FOR_PROVERS, 21 (resume notes, both revision blocks, §§0, 2, 4, 6, 7.3, 7.4, 9, 10),
  20 §§1–3, 02 §§0–1. Data used: `checks/21_data/types.json` (exact type lists with Ext polynomials for sl_4 ω_2, D_4 ω_1,
  sl_5 ω_2), probe files.
* First observation (§1): in all three exact cases `z_T + deg_s P_T = dim G/P` for every type, i.e. every Ext polynomial
  has the shape `t^{codim K}·P(K; t²)` of the cohomology of a subvariety `K ⊂ G/P` shifted by its codimension.
  All W-translates of Schubert varieties of `G/P` appear, with their intersection cohomology (§1.2); there are extra types.
* Working hypothesis (§2): types = irreducible components of the zero fibre of the Coulomb-branch (Gelfand–Tsetlin)
  integrable system on `T^*(G/P)`; `Ext^*(L, L_T) = IH^{*−codim}(K_T)`, `K_T` the projection of the component.
* **Results so far (type A, ω_2).** `checks/23_gt.py` (Singular primary decomposition, exact over ℚ): the GT nilfibre of
  `T^*Gr(2,n)` has **34, 143, 561** components for `n = 4, 5, 6` (and `2^{n+1}−1` for `T^*P^n`, n = 2, 3). They are the
  conormals of the closures of the rank-2 matroid strata `(L, π)` whose parallel classes of size ≥ 2 are pairwise
  *aligned* (`23_rank2.py`, same counts, same fixed-point families). The **set of envelopes in which a type occurs = the
  fixed-point set of its K** (`23_fixed.py`), so types can be matched one by one (`23_match2.py`): sl_4 ω_2 34/34,
  sl_5 ω_2 143/143 matched, **Ext polynomial = `t^{codim}·IP(K)` for every type**; sl_6 ω_2: all 557 probe types matched with
  equal Ext polynomials, **4 model components unmatched** = prediction of 4 types the probes missed (3 T-curves with
  fixed points {16,56}, {12,16}, {12,15}, `t⁷(1+t²)`; one 3-fold, loops {3,4}, blocks {1},{2,5},{6}, `t⁵(1+2s+2s²+s³)`),
  total 4273 = 4261 + 12 summands.
* **Prediction confirmed (sl_6 ω_2):** `23_probe.py` (21's probe method, imported unchanged; 181 new probes: states with
  no black strand left of `W2` / right of `W4`, and mirror images of 21's probes; seed 23, p 134217689; log
  `checks/23_logs/probe23_A5_w2.log`): all linear, **exactly 4 new types, exactly the 4 predicted** (fixed points and Ext
  polynomials as predicted), nothing else. sl_6 ω_2: 561 types, 4273 summands (`23_logs/match2_n6_union.log`).
* **Type D (D_n ω_1, `G/P = Q^{2n−2}`):** `23_gtD.py` (zero fibre of the highest-weight minors of `exp(x/t)` on
  `T^*Q`, isotropic flag `e_1 ⊂ ⟨e_1,e_2⟩ ⊂ …`): **124** components for D_4, **449** for D_5. Combinatorial rule
  `23_modelD.py`: (fully zero indices F, half-zero H with signs, partition of the rest P into blocks of size ≥ 2 with
  quadrics `Σ_{j∈B} y_j y_{−j} = 0`), blocks pairwise aligned, `max F < min P`; `K` = iterated join of quadrics and a linear
  space, `IP(K) = Σ_k ℓ_k s^k[d−2k+1]`, `ℓ = ∏_B(1+s^{|B|−1})`. Same (fixed set, dim) families as the zero fibre for D_4 and
  D_5. **D_4 ω_1: 124/124 types matched with Ext polynomials, total 554, terms by h equal.** D_5 ω_1: all 427 probe types
  matched; model predicts **449 types, 2854 summands** (22 types missing from the probes: 13 P³, 6 P², 1 curve, 2 cones).
* **Arrows (Ext¹ between simples) = KL μ-function of the IC sheaves:** 180 = 180, 1126 = 1126, 948 = 948, and pair by pair
  90/90, 563/563, 474/474 (sl_4 ω_2, sl_5 ω_2, D_4 ω_1; `23_arrows.py`, `23_arrowcmp.py`). (An earlier "946 vs 948" was a bug
  of mine: the inclusion test required a strict fixed-point inclusion, missing the join `⊂ Q^6`, which has all 8 fixed points.)
* D_5 targeted probes done (§4.1): 443 types found, all model types; the remaining 6 model types are the mirror images of
  found types.
* **Whole Koszul dual** (`23_dualall.py`, every target type; §5.1): for **all** ordered pairs of types the total Koszul-space
  dimension equals the localisation value `Σ_p a_T(p)a_c(p)` of `dim Ext^*(IC(K_T), IC(K_c))`: sl_4 ω_2 1156/1156 (total
  1668), sl_5 ω_2 20449/20449 (total **47972**, predicted before the run), D_4 ω_1 15376/15376 (total **38450**, predicted
  before the run). Graded: all 6400 pairs of linear-space types of D_4 have the clean-intersection Ext
  `t^{d_K+d_K'−2d_M}[d_M+1]`.
* **State at hand-back:** write-up complete (§§0–8). No process left running. If resumed: graded comparison of `B^!` with
  `Ext(IC, IC)` for singular pairs; block ranks of the differential vs restriction/Gysin ranks (§6); a proof of the
  combinatorial rules; other minuscule cases (only the zero-fibre side can be computed now).

## 0. Summary

**Model (Conjecture 2.1).** For the cup of a minuscule pair `(g, ω)` let `X = G/P_ω` (the minuscule flag variety,
`N = dim X`), `M = T^*X` (the resolved Coulomb branch `\tilde W^{ω,ω^*}_0`, in which the cup is the zero section), and
`Λ ⊂ M` the zero fibre of the Coulomb (Gelfand–Tsetlin) integrable system. Then `Λ` is a conic Lagrangian, so
`Λ = ⋃_T T^*_{K_T}X` for finitely many irreducible `T`-stable `K_T ⊂ X`, and

* the indecomposable projective types `T` occurring in the minimal resolution of the cup are in bijection with the
  components of `Λ`;
* the envelopes `S_J` in which `P_T` occurs are exactly the `T`-fixed points `J ∈ K_T`;
* `Σ_h dim Ext^h(L, L_T) t^h = t^{codim K_T} · IP(K_T; t²)` (intersection cohomology Poincaré polynomial).

So the term of the minimal resolution in degree `h` is `⊕_T P_T⟨h⟩ ⊗ IH^{h − codim K_T}(K_T)^*`.

**Explicit combinatorics** (§3, §4): for `ω_1` of `sl_{n+1}` the `K` are the coordinate subspaces of `ℙ^n` (2^{n+1}−1);
for `ω_2` of `sl_n` the closures of the rank-2 matroid strata of `Gr(2,n)` whose parallel classes of size ≥ 2 are pairwise
*aligned* (one entirely before the other in `1 < 2 < ⋯ < n`); for `ω_1` of `D_n` iterated joins of a coordinate linear space
and quadrics `{Σ_{j∈B} y_j y_{−j} = 0}` on *aligned* blocks `B`, with the fully vanishing indices before the blocks. In each case
the IH polynomial has a closed formula (Lemma 3.3, Lemma 4.2).

**Evidence** (every statement [computed] with script and log in the sections below):

| case | types: model / computed | summands: model / computed | how computed | result |
|---|---|---|---|---|
| sl_{n+1} ω_1 | 2^{n+1}−1 | Σ | 21 Prop. 2.2 (proved) | agrees for all n (§3.1, proof) |
| sl_4 ω_2 | 34 / 34 | 100 / 100 | exact (21, R21) | type by type: fixed points and Ext polynomial |
| sl_5 ω_2 | 143 / 143 | 692 / 692 | exact | type by type |
| sl_6 ω_2 | 561 / 557 → **561** | 4273 / 4261 → **4273** | probes (21) + **targeted probes (23)** | the 4 missing types predicted, then found |
| D_4 ω_1 | 124 / 124 | 554 / 554 | exact | type by type; terms by h equal |
| D_5 ω_1 | 449 / 427 | 2854 / 2762 | probes (21) | every probe type is a model type; 22 predicted missing |

The components of `Λ` were computed independently of the KLRW data (Singular, exact over ℚ): `T^*ℙ^2, T^*ℙ^3`: 7, 15;
`T^*Gr(2,4), Gr(2,5), Gr(2,6)`: 34, 143, 561; `T^*Q^6, T^*Q^8`: 124, 449.

**Beyond the cup (the whole Koszul dual).** The arrows of the basic algebra (`Ext¹` between simples) are exactly those
predicted by the Kazhdan–Lusztig μ-function of the IC sheaves `IC(K_T)` — 180, 1126, 948 arrows, pair by pair (sl_4 ω_2,
sl_5 ω_2, D_4 ω_1) — and for every pair of types the total dimension of the Koszul space `e_T(B^!)e_c` equals the torus-
localisation value of `dim Ext^*(IC(K_T), IC(K_c))`: all 1156, 20449, 15376 pairs; `dim B^! = 1668, 47972, 38450` (the last
two predicted before they were computed). So the model is really `B^! ≅ Ext^*(⊕_T IC(K_T))` (numerically), with the cup
`↦ ℂ_X[N]`.
**The differential** (§6, conjectural): dual to the restriction and Gysin maps between the `IH^*(K_T)`; for ω_1 this is
exactly 21 Prop. 2.3(2) (computed there for n ≤ 7).

## 1. Shape of the Ext polynomials in the exact cases [computed, from `21_data/types.json`; `23_fixed.py`]

Write `s = t²`. In every type of sl_4 ω_2, D_4 ω_1, sl_5 ω_2 the Ext polynomial is `t^{z_T} P_T(s)` with `P_T` palindromic
and **`z_T + deg P_T = N = dim G/P`** (4, 6, 6) — the shape of `H^{*−codim K}(K)` for a subvariety `K` of dimension
`deg P_T`. Numbers of types with `deg P_T = 0` and `1`: 6, 12 (sl_4 ω_2); 8, 24 (D_4); 10, 30 (sl_5): the numbers of
`T`-fixed points and of `T`-stable curves of `Gr(2,4)`, `Q^6`, `Gr(2,5)`. All `W`-translates of all Schubert varieties occur,
with their IH Poincaré polynomial (e.g. the Schubert divisor of `Gr(2,4)`: `IP = (1+s)(1+s+s²)`, 6 translates; of `Q^6`:
the cone over `Q^4`, `IP = 1+s+2s²+2s³+s⁴+s⁵`, 8 translates — this is the polynomial `t(1+s)(1+s²)²` that refuted 21's
"products of flag varieties" guess). Extra types: 1 (sl_4), 11 (D_4), 12 (sl_5).

**The fixed-point dictionary [computed].** For every type `T` let `E(T)` be the set of envelopes `S_k` with a vertex
projective containing `P_T` (21's `top_*.json` decompositions), and translate `k ↦` the weight of `J_k`. In all three exact
cases `|E(T)|` is the number of `T`-fixed points of a subvariety with the Ext polynomial of `T` (e.g. the cover: all; the
Schubert divisors of `Gr(2,4)`: 5 of 6), and in §§3–4 `E(T)` is exactly `K_T^T`.

## 2. The model

**Conjecture 2.1.** As stated in §0. Ingredients:

1. `M = T^*X`. For type A, `\overline W^{ω_k+ω_{n−k}}_0 ≅ \overline{O_{(2^k,1^{n−2k})}} ⊂ gl_n` (Mirković–Vybornov), resolved by
   `T^*Gr(k,n) → gl_n`, `(V, x) ↦ x` (`x(ℂ^n) ⊂ V ⊂ ker x`) [standard; used here only as a definition of `M`].
2. `Λ`. On the slice, the Coulomb branch Cartan subalgebra `H^*_{G_v}(pt)` is generated by the coefficients of the
   highest-weight matrix coefficients `H_i(g) = ⟨v^*_{ω_i}, g v_{ω_i}⟩ ∈ 1 + t^{−1}ℂ[t^{−1}]` (degree `v_i`); `Λ = {H_i ≡ 1 ∀i}`.
   Type A, `g = 1 + x/t`: `H_i = det(1 + x_{[i]}/t)`, so `Λ` = **GT nilfibre** `{x_{[i]} nilpotent, i = 1..n−1}`
   (`x_{[i]}` = leading principal `i×i` block). Type D, `g = exp(x/t) = 1 + x/t + x²/2t²` (`x³ = 0` on `T^*Q`): principal
   minors on the isotropic flag `e_1 ⊂ ⟨e_1,e_2⟩ ⊂ ⋯ ⊂ ⟨e_1..e_n⟩` and `⟨e_1..e_{n−1}, e_{−n}⟩`. *(The identification of the
   slice with `{1 + x/t}` resp. `{exp(x/t)}` and of the BFN Cartan with these minors is the standard picture
   (BFN; Webster–Weekes–Yacobi for GT in type A), recalled from memory and not checked here; for this note it is the
   definition of `Λ`, and §§3–4 test it only through the KLRW data.)*
3. The bijection types ↔ components is realised by the fixed-point dictionary of §1.

*Why this is natural (expectation, not used).* Webster, *Gelfand–Tsetlin modules in the Coulomb context*, arXiv:1904.05415
(Ann. Represent. Theory 1 (2024) 393–437; existence and title checked by a web search, statements not read),
identifies integral Gelfand–Tsetlin modules over quantised Coulomb branches with modules over (weighted) KLRW algebras;
the zero fibre of the GT system is the classical limit of integral GT weights, so simple modules ↔ components of `Λ` is
the expected shape (not checked against the paper's statements). The Ext formula is that of a Koszul duality sending
the simple `L_T` to `IC(K_T)` and the cup to the constant sheaf `ℂ_X[N]`: `Ext^h(ℂ_X[N], IC(K)) = IH^{h−codim K}(K)`.
The 6 types of sl_4 ω_2 whose representative state (21) has no black strand left of `W_L` have as `K` exactly the 6
Schubert varieties of one Borel (point `12`, curve `{12,13}`, the two `ℙ²`, the divisor `{V ∩ ℂ^{12} ≠ 0}`, `Gr(2,4)`;
`23_logs/fixed_A3_w2.log`) — consistent with the cyclotomic quotient being a parabolic-category-O block (not checked that
the cyclotomic quotient kills exactly the other 28).

## 3. Type A

### 3.1 sl_{n+1} ω_1 (`X = ℙ^n`) [proved]

**Proposition 3.1.** For `x = vφ^T` in the minimal orbit (`φ(v) = 0`), `x_{[m]}` nilpotent for all `m` iff `v_iφ_i = 0` for
all `i`; the components of `Λ ⊂ T^*ℙ^n` are the conormals `T^*_{ℙ_S}ℙ^n` of the `2^{n+1}−1` coordinate subspaces
`ℙ_S = ℙ(ℂ^S)`, `S ≠ ∅`.
*Proof.* `x_{[m]} = v_{[m]}φ_{[m]}^T` has rank ≤ 1, so it is nilpotent iff its trace `Σ_{i≤m} v_iφ_i` vanishes; for all `m` this
is `v_iφ_i = 0 ∀ i`. On `T^*_{[v]}ℙ^n = {φ : φ(v) = 0}` this says `supp φ ∩ supp v = ∅`, i.e. `φ ∈ (T_{[v]}ℙ_{supp v})^⊥`: the
union of the conormals of the `ℙ_S`, each irreducible of dimension `n`. ∎ (Checked: `23_gt.py 1 3`, `1 4`, logs
`23_logs/gt_1_3.log`, `gt_1_4.log`: 7, 15 components.)
**Corollary 3.2.** Conjecture 2.1 holds for sl_{n+1} ω_1 numerically, for all `n`: by 21 Prop. 2.2 the types are
`b ∈ {0,1}^{n+1}∖0` with `Ext = t^{z(b)}[|b|]_s`; with `S = {x : b_x = 1}`, `ℙ_S ≅ ℙ^{|b|−1}` has codimension
`n+1−|b| = z(b)` and `IP = [|b|]_s`. ∎ (The fixed-point dictionary `E(b) = S` was not checked by computer for ω_1.)

### 3.2 sl_n ω_2 (`X = Gr(2,n)`)

**Components [computed].** `23_gt.py K N` (charts of `T^*Gr(k,n)`, minimal primes by Singular `minAssGTZ`, closure of the
projection by its Plücker ideal; logs `23_logs/gt_2_{4,5,6}.log`, data `23_data/gt_2_*.json`; 4 s, 16 s, 176 s, ≤ 0.43 GB):
34, 143, 561 components, all of dimension `2(n−2)` (Lagrangian), each the conormal of its projection `K`.

**Combinatorial description [computed for n ≤ 6].** A rank-2 matroid on `[n]` realised by `V ∈ Gr(2,n)` is a set `L` of
loops (`V ⊂ x_i^⊥`) and a partition `π` of `N = [n]∖L` into `m ≥ 2` parallel classes. Let
`K(L,π) = {V ⊂ ℂ^N : rank(V → ℂ^B) ≤ 1 ∀B ∈ π}` (closure of the stratum), `dim K = |N| + m − 4`, fixed points: `e_a ∧ e_b`
with `a, b` in different blocks. **The components of `Λ` are the `K(L, π)` with the blocks of size ≥ 2 pairwise aligned**
(`max B < min B'` or `max B' < min B`). `23_rank2.py` enumerates them (34, 143, 561, 2122 for n = 4..7) and `23_match2.py`
checks that the fixed-point families equal those of `23_gt.py` for n = 4, 5, 6 (`23_logs/match2_n*.log`). Example: of the
three `ℙ^1×ℙ^1 = {V = ℓ⊕ℓ' : ℓ ⊂ ℂ^{ab}, ℓ' ⊂ ℂ^{cd}}` in `Gr(2,4)` only `{12|34}` is a component; the `W`-translates of
Schubert varieties are the cases with at most one block of size ≥ 2.

**Lemma 3.3 (IH of `K(L, π)`) [proved; standard facts used: decomposition theorem, IH of cones].** Let the blocks have
sizes `b_1..b_m`. Then `IP(K) = [Gr(2,m)]·∏_j[b_j] − Σ_{∅≠J' ⊆ {j: b_j ≥ 3}, m−|J'| ≥ 2} IP(K(π∖J'))·∏_{j∈J'} s²[b_j−2]`,
`[b] = 1+s+⋯+s^{b−1}`, `π∖J'` = the blocks of `J'` turned into loops.
*Proof.* `Ỹ = {(V, λ_1..λ_m) : λ_j ∈ ℙ(ℂ^{B_j}), V ⊂ λ_1⊕⋯⊕λ_m}` is a `Gr(2,m)`-bundle over `∏ℙ^{b_j−1}` and maps
birationally onto `K`. At `V_0 ∈ K` let `J = {j : V_0|_{B_j} = 0}`; in a chart `V = graph(φ: V_0 → W)` with `W` a coordinate
complement (`W ⊇ ℂ^{B_J}`, since `V_0 ⊂ ℂ^{N∖B_J}`), the conditions for different blocks involve disjoint blocks of
coordinates of `φ`, so locally `K ≅ (smooth) × ∏_{j∈J} D(2, b_j)`, `D(2,b)` = 2×b matrices of rank ≤ 1, and `Ỹ` is the
product of the image resolutions (fibre `ℙ^{b−1}` over 0). `D(2,b)` is the affine cone over the Segre `ℙ^1×ℙ^{b−1}`; its
IC stalk at 0 is the primitive cohomology in degrees ≤ b (Gysin sequence of the link), `1 + s` for `b ≥ 2`, so
`Rπ_*ℂ = IC ⊕ (skyscraper ⊗ s²[b−2])` locally. The fibres over the strata `Z_{J'}` are the constant `∏_{j∈J'}ℙ(ℂ^{B_j})`
(trivial monodromy) and `\bar Z_{J'} = K(π∖J')`; the decomposition theorem gives
`H^*(Ỹ) = ⊕_{J'} IH^*(K(π∖J')) ⊗ ∏_{j∈J'} s²[b_j−2]`. ∎ (Every IP produced is palindromic of degree `dim K`, asserted in
`23_rank2.py`.)

**Comparison [computed].** `23_rank2.py N --types-json` / `--probe-log`, `23_match2.py N FIXED` (logs
`23_logs/rank2_n{4,5,6}.log`, `match2_n{4,5,6}.log`, `match2_n6_union.log`):
* sl_4 ω_2 (exact, 21): 34 types ↔ 34 components, each with `E(T) = K^T` and Ext polynomial `t^{codim K}IP(K)`; all six
  Ext classes; total 100; terms by h `1,6,10,24,18,24,10,6,1`.
* sl_5 ω_2 (exact): 143 ↔ 143, same checks; total 692.
* sl_6 ω_2 (21's probes, seed 23, p 134217689, `21_logs/cert_A5_w2_s23.log`): the 557 probe types are 557 distinct
  components with the predicted Ext polynomials (also the singletons `t³[1,4,7,7,4,1]`, `t⁴[1,2,3,2,1]`); **4 components
  unmatched**: curves `{16,56}`, `{12,16}`, `{12,15}` (`t⁷(1+t²)`) and `K(L={3,4}, π={1|25|6})` (`t⁵[1,2,2,1]`).
* **Test of the prediction** (`23_probe.py`, log `23_logs/probe23_A5_w2.log`, data `23_data/probe23_A5_w2.json`; 245 s,
  0.62 GB): 181 new probe classes (no black strand left of `W2`, or right of `W4`, or the mirror image `σ` of one of 21's
  probes; `σ` = reverse the word, `c ↦ 6−c`, `W2 ↔ W4`). All linear; 82 distinct types; **exactly 4 not seen before, and
  they are the 4 predicted** (`5 W2 W4 4 4 3 3 2 2 1` → `{12,16}`; `W2 W4 4 4 3 3 2 2 1 5` → `{12,15}`;
  `5 4 4 3 3 2 2 1 W2 W4` → `{16,56}`; `5 4 4 3 3 W2 2 2 1 W4` → `{12,15,16,26,56}`, `t⁵[1,2,2,1]`). Now 561 types, 4273
  summands, terms by h `1,15,42,118,207,367,481,619,573,619,481,367,207,118,42,15,1`. (Coverage is still not certified;
  what is shown is that the probes have found every model type and no other.)
* *Mirror symmetry* [computed]: the type sets of sl_4 ω_2, sl_5 ω_2 and D_4 ω_1 are closed under `σ` (fixed points
  `i ↦ n+1−i`, resp. `±j ↦ ∓j`), as is the model; the sl_6 ω_2 probe set was not (its mirror adds `{12,15}`).

## 4. Type D, ω_1 (`X = Q^{2n−2} ⊂ ℙ^{2n−1}`)

**Components [computed].** `23_gtD.py N` (charts of `T^*Q` around the 2n fixed points, `x = u∧w`, zero fibre of the minors
of `exp(x/t)`, closure of the projection in `ℙ^{2n−1}`; logs `23_logs/gtD_4.log`, `gtD_5.log`; 16 s, 105 s, ≤ 0.4 GB): **124**
components for `D_4`, **449** for `D_5`, all Lagrangian.

**Combinatorial description [computed for n = 4, 5].** Coordinates `y_{±1..±n}`, `Q = {Σ_j y_jy_{−j} = 0}`. Data
`(F, H, π)`: `F` = indices with `y_j = y_{−j} = 0`, `H` = indices with exactly one of `y_{±j}` zero (a sign), `π` = partition of
`P = [n]∖(F∪H)` into blocks of size ≥ 2. `K(F,H,π) = {y : those coordinates vanish, Σ_{j∈B} y_jy_{−j} = 0 ∀B ∈ π}`, the
iterated join of `ℙ(ℂ^H)` and the smooth quadrics `Q_B ⊂ ℙ^{2|B|−1}`; `d = dim K = |H| + Σ_B(2|B|−1) − 1`; fixed points
`e_{±j}` (`j ∈ H` with its sign, `j ∈ P` both). **The components are the `K(F,H,π)` with the blocks of `π` pairwise aligned and
`max F < min P`** (`23_modelD.py`; equal (fixed set, dim) multisets with `23_gtD.py` for n = 4, 5, `23_logs/modelD_4.log`).
In D_4 this selects, among the non-linear ones: `Q^6`; the 8 cones over `Q^4`; the join `J(Q_{12}, Q_{34})`
(`Q ∩ {y_1y_{−1} + y_2y_{−2} = 0}`; not `{13|24}`, `{14|23}`); the 24 cones over `Q^2` with a `ℙ^1` vertex; `Q^4` on `{2,3,4}`
only; 8 cones over `Q^2` with point vertex (`F = {1}`, or `F = {2}, H = {1}`); `Q^2` on `{3,4}` only.

**Lemma 4.2 (IH of `K(F,H,π)`) [proved; standard facts: IH of cones].** The affine cone of `K` is `ℂ^H × ∏_B \hat Q_B`; the
IC stalk of `\hat Q_B` at 0 is the primitive cohomology of `Q^{2|B|−2}` in low degrees, `1 + s^{|B|−1}`, so the IC stalk of the
affine cone of `K` at 0 is `ℓ(s) = ∏_B(1 + s^{|B|−1})`; this stalk is the primitive part of `IH^*(K)` in degrees ≤ d, hence
`IP(K) = Σ_k ℓ_k s^k [d−2k+1]`. ∎ (E.g. the join: `ℓ = (1+s)²`, `d = 5`: `[6] + 2s[4] + s²[2] = [1,3,4,4,3,1]`, the
`t(1+s)²(1+s+s²+s³)` type of 21 §2.2.)

**Comparison [computed].**
* D_4 ω_1 (exact): **124 ↔ 124**, every type with `E(T) = K^T` and Ext polynomial `t^{codim}IP(K)`; total 554; terms by h
  `1,9,26,35,83,76,94,76,83,35,26,9,1` = 21 §2.2 (`23_logs/modelD_4.log`). (The cover and the join share all 8 fixed points;
  they are told apart by the Ext polynomial.)
* D_5 ω_1 (21's probes, seed 23, `21_logs/cert_D5_w1_s23.log`): **all 427 probe types are model types** (fixed set and Ext);
  the model has 449 types, total 2854, terms by h `1,12,52,105,145,279,316,352,330,352,316,279,145,105,52,12,1`; the 22 not
  found: 13 `ℙ^3`, 6 `ℙ^2`, 1 curve, 2 cones with `ℙ^2` vertex over `Q^2` (`23_logs/modelD_5_vs_probes.log`). Targeted probes:
  §4.1 below.
* D_4 ω_3: not compared type by type (21 found the same numbers as for ω_1; triality maps the model for ω_1 to one for ω_3).

### 4.1 D_5 ω_1: targeted probes [computed, mod p 134217689, seed 23; coverage not certified]

`23_probe.py 22_data/brane_D5_w1.json.gz --old 21_data/cert_D5_w1_s23.json` (families left, right, mirror; log
`23_logs/probe23_D5_w1.log`, data `23_data/probe23_D5_w1.json`; 227 s, 0.50 GB): 352 new probe classes, **all linear**,
125 distinct types, **16 not seen before, all 16 model types** (fixed set and Ext). Union with 21's probes (by footprint,
`23_data/fixed_D5_w1_union.json`): **443 types, all model types**; 6 model types still not found: the `ℙ²`
`ℙ⟨e_5,e_{−2},e_{−3}⟩`, `⟨e_5,e_{−2},e_{−4}⟩`, `⟨e_{−2},e_{−3},e_{−4}⟩`, `⟨e_{−2},e_{−3},e_{−5}⟩`, `⟨e_{−2},e_{−4},e_{−5}⟩` and the
curve `ℙ⟨e_{−2},e_{−3}⟩` (`23_logs/modelD_5_vs_union.log`). *Mirror argument:* under `±j ↦ ∓j` (with or without
`ε_5 ↦ −ε_5`) the images of the 443 found types not among them are exactly 6, and these are the 6 missing model types. The
type sets of all exact cases are mirror-closed (§3.2); the mirror symmetry is expected from the reflection anti-automorphism
of the algebra (not proved here). So **if the D_5 type set is mirror-closed, all 449 model types occur**. Probing the mirror
images of the representatives of the 6 partners gives nothing new: those 6 states were already among 21's probes, and their
probe characters see other summands (`23_logs/probe23b_D5_w1.log`).

## 5. Arrows: `Ext¹` between simples [computed]

If `L_T ↦ IC(K_T)` is part of a Koszul duality with pointwise pure IC sheaves, `dim Ext¹(L_T, L_{T'})` (`= dim B_1`) is the
Kazhdan–Lusztig μ-function: non-zero only for `K' ⊂ K` (or `K ⊂ K'`) of odd codimension `c`, equal to the coefficient of
`s^{(c−1)/2}` in the local IH of the bigger variety along the smaller. In the model: `c = 1` (divisors), and the vertex strata
of the singularities: type A, `K' = K(π∖{j})` for a block `j` of size 2 (`c = 3`, local IH `1+s`); type D, `K' = K` with a block
`B` zeroed (`c = 2|B|−1`, local IH `1 + s^{|B|−1}`), when that is a type. `23_arrows.py` (log `23_logs/arrows.log`):

| | inclusions | μ-pairs | predicted arrows | computed (21 §§2.2, 4) |
|---|---|---|---|---|
| sl_4 ω_2 | 84 | 6 | 180 | **180** |
| sl_5 ω_2 | 513 | 50 | 1126 | **1126** |
| D_4 ω_1 | 433 | 41 | 948 | **948** |

(The D_4 inclusions include the join `J(Q_{12},Q_{34}) ⊂ Q^6`, whose fixed-point set is all of `Q^6`'s; a first version of the
script required strict fixed-point inclusion and found 946. The vertex stratum `Q_{12}` of the join is not a type, and no
arrow is predicted or found for it.)

### 5.1 Pair by pair, and the whole Koszul dual [computed, mod p = 2147483629, seed 11]

`23_dualall.py` (21_top.run and 21_dual's arrow / relation / recursive Koszul-space code, copied without change of method,
run for **every** target type instead of the cover only; it also records each type's envelope set and cup-Ext polynomial)
and the pure-Python comparators `23_arrowcmp.py`, `23_dualcmp.py`.

*sl_4 ω_2* (log `23_logs/dualall_A3_w2.log`, data `23_data/dualall_A3_w2.json`; 5 s, 0.26 GB; comparisons
`23_logs/arrowcmp_A3_w2.log`, `dualcmp_A3_w2.log`):
* at the cover the Koszul spaces equal the multiplicities (as in 21); total over all pairs **1668** (= 21 §4.2);
* the 34 types map bijectively to the model components (fixed set + Ext polynomial);
* **arrows: the 90 computed pairs (180 arrows, all symmetric) are exactly the 84 codimension-one inclusions and the 6
  μ-pairs** (each Schubert divisor with its vertex point);
* **for all 1156 ordered pairs `(T, c)`, `Σ_h dim e_T K_h e_c = Σ_p a_T(p) a_c(p)`**, the torus-localisation value of
  `dim Ext^*(IC(K_T), IC(K_c))` (`a_K(p)` = total local IH of `K` at the fixed point `p`: 1 at smooth points, 2 at the vertex
  of a Schubert divisor); Koszul spaces symmetric in `(T, c)`;
* diagonal blocks `e_TKe_T` (graded): `H^*(K)` for every smooth `K` (point, `ℙ^1`, `ℙ^2`, `ℙ^1×ℙ^1`, `Gr(2,4)`), and
  `1 + 3t² + 3t⁴ + t⁶` (total 8 = 4·1 + 2²) for the six singular divisors.

So for sl_4 ω_2 the whole quadratic dual `B^!` — which is `Ext^*(⊕L_T, ⊕L_T)` wherever the simples have linear
resolutions — has, block by block, the dimensions of `Ext^*(⊕ IC(K_T), ⊕ IC(K_T))` predicted by localisation.

*D_4 ω_1* (log `23_logs/dualall_D4_w1.log`; 64 s, 0.76 GB; `arrowcmp_D4_w1.log`, `dualcmp_D4_w1.log`) and *sl_5 ω_2*
(`dualall_A4_w2.log`; 64 s, 0.79 GB; `arrowcmp_A4_w2.log`, `dualcmp_A4_w2.log`), the totals 38450 and 47972 having been
predicted by `23_dimdual.py` before these runs:
* at the cover: equal to the multiplicities (as in 21); all types map bijectively to model components;
* arrows: **474 / 474** pairs (948 arrows) for D_4, **563 / 563** (1126) for sl_5, exactly the predicted pairs;
* block totals: **15376 / 15376** (D_4), **20449 / 20449** (sl_5) pairs equal to `Σ_p a_T(p)a_c(p)`; totals **38450**,
  **47972**; Koszul spaces symmetric in `(T, c)`;
* graded, D_4: for all 80² pairs of linear-space types (coordinate isotropic subspaces, clean intersections `M`) the Koszul
  space is `t^{d_K+d_K'−2d_M}[d_M+1]_{t²}`, the Ext of the constant sheaves (6400 / 6400; `23_dualcmp.py … --graded-linear`);
* diagonal blocks: `H^*(K)` for smooth `K`; e.g. `(1+t²)^5` for the join (8 fixed points, `a = 2` at each).
(Graded comparison for singular pairs: not done.)

## 6. The differential (conjectural)

By 21 Lemma 4.4 the minimal resolution is the Koszul complex `B ⊗_{B_0} K_•e_cover`, `K_h e_cover = ⊕_T Ext^h(L, L_T)^*`, with
`d` given by the Yoneda products `Ext^{h−1}(L, L_{T'}) ⊗ Ext^1(L_{T'}, L_T) → Ext^h(L, L_T)`. In the model these are
`IH^*(K_{T'}) → IH^{*+?}(K_T)`: for a divisor `K_{T'} ⊂ K_T` the Gysin map (degree +2 in `IH`, i.e. `h−1 ↦ h`), for
`K_T ⊂ K_{T'}` a divisor the restriction, and for μ-pairs the corresponding maps through the local IH. **Prediction:**
`d = Σ_{arrows a: T → T'} a ⊗ (i^* or i_*)^∨`. *Check for ω_1:* `H^*(ℙ_S) = ⟨1, ω, …, ω^{|S|−1}⟩` (`ω` the hyperplane
class); the restriction `H^*(ℙ_{S∪x}) → H^*(ℙ_S)`, `ω^j ↦ ω^j`, gives the terms `(b, j) → (b⊕e_x, j)` with `b_x = 0`, and the
Gysin map `H^*(ℙ_{S∖x}) → H^{*+2}(ℙ_S)`, `ω^{j−1} ↦ ω^j`, the terms `(b, j) → (b⊕e_x, j−1)` with `b_x = 1` — exactly the term list
of 21 Prop. 2.3(2) and its "Reading" (every term of the formula is of this form and every such pair is a term, computed
there for n ≤ 7); coefficients not compared. Since positivity
holds (21 §2.2), a degree-0 isomorphism of minimal linear complexes is block-diagonal in the types, so the ranks of the
blocks `P_T⟨h⟩ ⊗ V → P_{T'}⟨h−1⟩ ⊗ V'` are invariants; comparing them with the ranks of `i^*`, `i_*` is the natural test
(not done).

## 7. Models killed, and by which data

| model | prediction | killed by |
|---|---|---|
| types = canonical basis of `U^-_δ` for the Crawley-Boevey quiver (21 §6) | 49 (sl_4 ω_2) | 34 types (21) |
| types = the `W`-translates of the Schubert varieties of `G/P` | 33 / 131 / 113 | 34 / 143 / 124: the extra types `ℙ^1×ℙ^1 = {12|34}` (sl_4), 12 (sl_5), 11 (D_4) |
| types = all strata of the matroid (GGMS) stratification, i.e. the common refinement of the Schubert stratifications for all Borels `⊃ T` | 36 (`Gr(2,4)`), 171 (`Gr(2,5)`) | only `{12|34}` of the three `ℙ^1×ℙ^1` occurs; 143 for sl_5 |
| types = positroid (projected Richardson) varieties | 33 for `Gr(2,4)`, 4 divisors | all 6 Schubert divisors occur, `{14|23}` does not |
| the type set is `W`-stable | 3 `ℙ^1×ℙ^1` in `Gr(2,4)` | 1 |
| `Ext(L, L_T) = t^{codim}·H^*(K_T)` (ordinary cohomology) | `1+s+2s²+s³` for the Schubert divisor of `Gr(2,4)` | data `1+2s+2s²+s³ = IP` (6 types) |
| `Ext(L, L_T) = t^z·H^*(products of flag varieties)` (21, refuted by R21) | — | explained: `t(1+s)(1+s²)²` is `IP` of the cone over `Q^4` |
| arrows = codimension-one inclusions only | 168 (sl_4 ω_2) | 180: the 6 μ-pairs (Schubert divisor, its vertex) are arrows |

## 8. Status

**Proved** (from standard facts, cited in the text):
* Proposition 3.1: the GT nilfibre of `T^*ℙ^n` is the union of the conormals of the `2^{n+1}−1` coordinate subspaces;
  Corollary 3.2: with 21 Prop. 2.2, Conjecture 2.1's Ext formula holds for sl_{n+1} ω_1, all `n` (the fixed-point dictionary
  for ω_1 was not checked).
* Lemma 3.3 (IH of the rank-2 matroid varieties `K(L,π)`) and Lemma 4.2 (IH of the iterated joins `K(F,H,π)`), from the
  decomposition theorem and the IC stalk of a cone over a smooth projective variety (primitive cohomology in low degrees).
  Consistency checks: every polynomial palindromic of degree `dim K`; its total = the localisation sum `Σ_p a_K(p)`
  (asserted in `23_dimdual.py` for all components of all five cases).

**Computed** (exact over ℚ: the components of `Λ`; mod p with random parameters: everything from the KLRW algebra):
* components of `Λ`: 7, 15 (`T^*ℙ^2, T^*ℙ^3`), 34, 143, 561 (`T^*Gr(2,n)`, n = 4, 5, 6), 124, 449 (`T^*Q^6, T^*Q^8`), all
  Lagrangian; their fixed-point families agree with the combinatorial rules of §§3.2, 4 (n ≤ 6 resp. n ≤ 5);
* type-by-type agreement (fixed points `=` envelope sets, Ext polynomial `= t^{codim}IP`): sl_4 ω_2 (34), sl_5 ω_2 (143),
  D_4 ω_1 (124) — complete; sl_6 ω_2: 561 = model after the targeted probes (the 4 predicted types found, nothing else);
  D_5 ω_1: 443 of 449, all found types in the model, the 6 others mirror images of found types;
* arrows = KL μ-pairs, pair by pair: sl_4 ω_2 (90/90), sl_5 ω_2 (563/563), D_4 ω_1 (474/474);
* whole Koszul dual: all block totals = localisation values (1156, 20449, 15376 pairs; `dim B^! = 1668, 47972, 38450`);
  graded for the 6400 linear-space pairs of D_4.

**Conjectural:** Conjecture 2.1 in general (all minuscule pairs); the combinatorial rules of §§3.2, 4 for all `n`; the
sheaf-model reading of `B^!` (§§5–6); the differential as dual restriction/Gysin maps (§6; checked only for ω_1 through
21 Prop. 2.3).

**What would refute the model:** a type of sl_6 ω_2 or D_5 ω_1 outside the model (none in 2365 + 1908 probes); a probe type
whose envelope set is not the fixed-point set of a component; a D_5 ω_1 minimal resolution with fewer than 2854 summands
once coverage is certified; a block of the Koszul dual of sl_6 ω_2 / D_5 ω_1 with total `≠ Σ_p a_T(p)a_c(p)` (predictions:
`dim B^! = 1220409`, `817462`; the analogous predictions 47972, 38450 for sl_5 ω_2, D_4 ω_1 were confirmed).

**Not done:** graded comparison of `B^!` with `Ext(IC, IC)` (localisation gives only totals); the block ranks of the
differential against the ranks of restriction / Gysin maps; other minuscule cases (sl_6 ω_3 = `Gr(3,6)`, D_5 spin, E_6, E_7:
no cup data exists; the zero fibre can be computed by the same scripts in principle); a proof of the combinatorial rules for
all `n`; a proof that the KLRW block is Koszul dual to a category of sheaves on `G/P` (literature route: Webster,
arXiv:1611.06541 and 1904.05415, hypotheses not checked here).

## Scripts (`proofs/checks/`)

| script | what | run |
|---|---|---|
| `23_gt.py` | components of the GT nilfibre of `T^*Gr(k,n)` (Singular) | `sage -python 23_gt.py K N [--json]` |
| `23_gtD.py` | components of the zero fibre on `T^*Q^{2n−2}` (D_n ω_1) | `sage -python 23_gtD.py N [--json]` |
| `23_rank2.py` | rank-2 model (types, IH, Ext classes) vs data | `python3 23_rank2.py N [--types-json F KEY \| --probe-log LOG]` |
| `23_modelD.py` | type-D model vs zero fibre / data | `python3 23_modelD.py N [--gt J] [--fixed J]` |
| `23_fixed.py` | envelope sets → fixed points of every type | `python3 23_fixed.py top CASE` / `cert CERT BRANE22` |
| `23_match2.py` | type-by-type matching, rank 2 | `python3 23_match2.py N FIXED [GT]` |
| `23_probe.py` | targeted probes (21_probe imported) | `sage -python 23_probe.py BRANE22 --old CERT [--families ...] [--states ...]` |
| `23_arrows.py` | predicted arrow counts | `python3 23_arrows.py` |
| `23_dimdual.py` | localisation prediction of `dim B^!` | `python3 23_dimdual.py` |
| `23_dualall.py` | Koszul spaces for all pairs + arrows + envelope sets | `sage -python 23_dualall.py BRANE15 OUT` |
| `23_arrowcmp.py`, `23_dualcmp.py` | pairwise comparisons with the model | `python3 23_arrowcmp.py A\|D N DUMP` |
| `23_arrowdump.py` | (superseded by `23_dualall.py`) arrow dump | — |
