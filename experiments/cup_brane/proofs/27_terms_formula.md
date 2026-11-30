# 27 — A formula for the terms of the minimal resolution of the cup

## RESUME NOTES (keep at the top; updated after every finished result)

* 2026-11-30 ~07:40 start (front 27, new agent). Read: README_FOR_PROVERS; 25 §0.0; 23 resume notes, §0, §§1–4, §§9–10,
  §20, §§23–24; 26 resume notes, §0, §3, §§7–10; 24 not yet (§0, §7 to read). Scripts `checks/27_*.py`, data
  `checks/27_data/`, logs `checks/27_logs/`.
* Data used (documented in §1): `checks/26_data/terms_CASE.json` (per-type Ext polynomials, all nine KLRW cases);
  `checks/23_data/{hyp_A4,hyp_A5,hyp_A6,hyp_D4,hyp_D5,ip_A_3_6,ip_Dq_6}.json` (complete geometric component lists with
  fixed points, `dim K`, `IP`, hyperbolic stalks).
* 07:59 **§3 families done** (`27_families.py`, log `27_logs/families.log`): P^n total `(1+t)^n[n+1]_t` (proved);
  quadric: `IP = [h+p]_s ∏_B (1+s^{|B|−1})` (Lemma 27.3, proved from 23 Lemma 4.2) and a closed double sum for the totals
  of D_n ω_1, = 26's data for n = 4, 5, 6 and = sl_4 ω_2 for n = 3; Gr(2,n) model = 26's data n = 4, 5, 6 (multisets).
* 07:59 **§4 Richardson count** (`27_richardson.py`, log `27_logs/richardson.log`): in all 7 complete geometric cases,
  `#{K : (p_min, p_max) = (p, p′)} = P(μ_p − μ_{p′})` (175 + … pairs, 0 failures); dim distribution per pair depends only
  on β = μ_p − μ_{p′}; it is NOT Lusztig's `q^{#parts}` (killed by β = α_1+2α_2+α_3). Predictions for the partial
  threshold data recorded in §4.3 (~08:00) before running them.
* 08:02 §4.3 P27.1 holds on all partial data (956 pairs, E_6 included); P27.2 fails (dims depend on the interval).
* 08:11 §5.0 held-out prediction for D_5 ω_5 recorded. 08:05–08:20 `27_qgroup.py` (quantum group, no KLRW): **Theorem 27.1
  verified type by type** sl_4 ω_2, D_4 ω_1, sl_5 ω_2, sl_6 ω_2, D_5 ω_1 (34, 124, 143, 561, 449 types); per-envelope
  coefficients = hyperbolic stalks (multisets) in all envelopes of the first four (`27_envcmp.py`), label twist `w_0`.
* 08:20–08:26 §6: Richardson IP formula (27.6) = 23's IP for all 516 Richardson pairs; every translated Schubert and every
  Richardson variety is a component (7 complete cases); P27.3 (recorded 08:25) holds on the partial data incl. E_6;
  translated Richardson varieties = 1089/1120 of Gr(3,6) etc.; lower bounds at the thresholds (§6.2).
* 08:36 vectorised `27_qgroup_fast.py` (validated: sl_5 ω_2, sl_6 ω_2 identical results, envelopes 10/10, 15/15).
  §4.4: (R1) also from the quantum group alone (envelope supports of canonical basis elements), 5 cases.
* 08:37–08:41 §4.4 (R1) on the quantum side; §6.3 P27.4 recorded 08:40; translated-Richardson summand shares; matroid
  selection rules R1 (refuted on Gr(3,6)) / R2 (necessary only). `27_qgroup_fast.py` optimised (reduceat, one-point
  selection of S_β), batch restarted 08:41:32.
* 08:42 P27.5 (recorded 08:42) holds incl. held-out sl_7 ω_3 (KL Ext of (S)∪(R) ⊂ 26's multiset).
* 08:55 **held-out D_5 ω_5: Theorem 27.1 holds type by type, 1630 / 1630 (incl. 76 complements)**; P27.4 holds (R1 126/126,
  (S) 1115/1115, (R) 126/126 on the KLRW side); 23's partial stalks ⊂ quantum-group coefficients in 16/16 envelopes.
* 08:57–08:59 sl_6 ω_3: Theorem 27.1 1120/1120 after a global sign `(−1)^N` (statement corrected to `(−q)^N`;
  `27_signcheck.py` re-evaluates all outputs: 7/7); type-by-type P1 from the quantum group in six cases (`27_typecmp.py`).
* 08:41–09:16 batch (`checks/27_batch_qgroup.sh`, `27_qgroup_fast.py` under the watchdog, one of my jobs at a time):
  D_5 ω_5 done (379 s, 2.1 GB), sl_6 ω_3 done (79 s, 1.0 GB); **D_6 ω_1 stopped by me at 09:16** after 19 min in the choice of
  `S_β` (226800 words at the top weight; log `27_logs/qgroup_D6_w1_stopped_slow_selection.log`). Note: these runs overlapped
  with other fronts' jobs on the machine (22's loader, 26's fibre runs, R26b), each under its own watchdog.
* 08:59 `27_typecmp.py`: per-envelope coefficients = hyperbolic stalks type by type in six cases (15497 pairs).
* 09:05–09:15 coordinator's question (tight monomials): §9 — whole states = tight monomials of the tensor product, computed
  for all states of sl_4 ω_2, D_4 ω_1, sl_5 ω_2 (132/132, 2104/2104, 2104/2104, class by class); the literature (abstracts)
  has no classification of tight monomials beyond low rank, none for tensor products → not a usable rule.
* State at hand-back: see the end of the RESUME NOTES / §7. If resumed: (1) D_6 ω_1 quantum-group run (S_β selection is
  slow for the 226800 words of the top weight; a smarter choice of `S_β`, e.g. Lyndon/good words, would fix it); (2) the
  selection rule for translated Richardson types (§6.1, R2 + constraints between flats of different ranks); (3) the
  non-Richardson types (joins of quadrics, three big classes, 31 components of Gr(3,6)); (4) a canonical bijection
  Richardson pair ↔ crystal label (§4.4 heuristic: Lusztig's nilpotent variety over the open Richardson cell).

## 0. Summary

**Indexing of the types (Lie-theoretic).** Types ↔ canonical basis `B` of `(U_q^- ⊗ V(ω) ⊗ V(ω*))_0` (Webster), counted by
`Σ_{λ,λ′} P(λ+λ′)`. Geometrically (23's model), **for every pair of fixed points `p ≤ p′` the components with
`(p_min, p_max) = (p, p′)` number exactly `P(μ_p − μ_{p′})`** (Observation 27.5 (R1); computed: 7 complete cases, 516 pairs;
partial threshold data, 956 pairs incl. E_6; 0 failures; and, with no geometric input, as a statement about supports of
canonical basis elements, §4.4). So a type is a triple (lowest fixed point `λ`, highest `−λ′`,
one of the `P(λ+λ′)` Kostant partitions / elements of `B(∞)_{−(λ+λ′)}`) — lead (a)'s indexing, realised by Richardson pairs.
The canonical bijection with crystal labels is not found (the leading terms of `b_T` do not give it, §5.4).

**The formula (lead (c)) — Theorem 27.1.** With `q = v^{−1}`, `x = 1 ⊗ coev = Σ_λ (−v)^{ht(ω−λ)} 1 ⊗ v_λ ⊗ v′_{−λ}`:

  `Σ_h dim Ext^h(L, L_T)(−q)^h = (−q)^N · [b_T](x)`  (coefficient of the canonical basis element `b_T` in `x`),

i.e. `[L] = Σ_λ (−q)^{ht(λ−w_0ω)} 1 ⊗ v_λ ⊗ v′_{−λ}` expanded in `B`; equivalently `E_T(t) = Σ_J t^{|J|} d_{J,T}(t)` with
`d_{J,T}(−q) = [b_T](1 ⊗ v_{w_0μ_J} ⊗ v′_{−w_0μ_J})`, a "Kazhdan–Lusztig
polynomial of the tensor product" (coefficient of a canonical basis element in a pure tensor), which equals 23's hyperbolic
stalk `t^{N−|J|}η_{K_T,p_J}`. Status: proved modulo two literature inputs (Webster's `K_0` theorem with its form; KIHRT's
`L_co` ↔ invariant vector) together with 26 (26.6) and 25 Cor. 25.7; **verified by an independent quantum-group computation
(no KLRW algebra, no Cartan matrix) type by type** — §5.3: sl_4 ω_2, D_4 ω_1, sl_5 ω_2, sl_6 ω_2, D_5 ω_1 and the
**held-out D_5 ω_5 (1630 / 1630, prediction recorded before the run)**, and sl_6 ω_3 (1120 / 1120, 117 complements; `N` odd
fixed the sign `(−q)^N`). Per envelope, **type by type**: `d_{J,T}` = 23's hyperbolic stalks for every type of six cases
(15497 non-zero pairs); D_5 ω_5: 23's partial stalks are sub-multisets in all 16 envelopes.

**Idempotents (coordinator's pointer, §9).** 26's whole states are exactly the tight monomials of the tensor product
(computed for all states of three cases), its complements the non-monomial canonical basis elements; the tight-monomial
literature classifies only low rank, so it does not give the missing rule.

**Closed forms.** (i) sl_{n+1} ω_1: total `(1+t)^n[n+1]_t` [proved]. (ii) D_n ω_1: `E_T = t^{codim}[h+p]_{t²}∏_B(1+t^{2|B|−2})`
(product form of 23's Lemma 4.2) and a closed double sum for the totals [proved given 23's model; = data for n = 4, 5, 6;
predictions D_7…D_10]. (iii) For general minuscule pairs, two families with **Kazhdan–Lusztig closed forms**: translated
Schubert varieties `wX_μ` (`E = t^{codim}IP(X_μ)`) and Richardson varieties `R(u,w)` with
`IP(R(u,w)) = Σ_{u≤x≤w} P_{x,w}(s) s^{ℓ(x)−ℓ(u)} P_{w_0x,w_0u}(s^{−1})` (27.6) — all of them are types in every computed case
(complete and partial, E_6 included), and the **translated** Richardson varieties account for almost all types (Gr(2,4),
Gr(2,5): all; Gr(3,6): 1089 of 1120; Q^{10}: 1521 of 1624), with IP by (27.6). Which translates occur is open.

**What fails (killed, with the data):** product formulas for the totals (4273 prime, 554 = 2·277, no nontrivial
polynomial factors except `(1+t²)`, `(1+t⁴)`, `[5]_t` in single cases); Lusztig's `q^{#parts}` as the dimension statistic
(sl_4 ω_2, β = α_1+2α_2+α_3); `Σ_{λ,λ′} Σ_π t^{N−m}[m+1]_{t²}` (exact for ω_1, gives 84 ≠ 100 for sl_4 ω_2) and the
coefficient of `e^0` in `ch_tV·ch_tV*·∏(1+te^{−α})/(1−t²e^{−α})` (114 ≠ 100); `(1+t)^N P(G/P)(t)` (96 ≠ 100);
dimension distribution as a function of β alone across different `G/P` (Q^8 vs OGr(5,10)); leading terms of `b_T` as
Richardson labels; translates by Gelfand–Tsetlin-adapted Borels as the selection rule.

**Thresholds.** No complete prediction: the formula is a canonical-basis computation as costly as 26's, and the
geometric model lacks a selection rule. Lower bounds from the KL families (§6.2): sl_8 ω_4 ≥ 1 690 190 summands
(45 882 of 97 301 types), D_6 ω_6 ≥ 291 350 (13 584 of 32 948), E_6 ω_1 ≥ 319 613 (16 542 of 50 604), conditional on (S), (R)
being types.

## 1. Data used

| file | what | used for |
|---|---|---|
| `checks/26_data/terms_CASE.json` (CASE = A3_w2, A4_w2, A5_w2, A5_w3, A6_w3, D4_w1, D5_w1, D5_w5, D6_w1) | list `types`, each with a representative state (`member`), its combination (complements) and `ext` = coefficients of `Σ_h dim Ext^h(L, L_T) t^h` (A6_w3: only `h ≤ 13`, completed by palindromicity, 26 Prop. 26.13); `terms_by_h` totals | all comparisons of Ext polynomials (multisets) |
| `checks/23_data/hyp_A{4,5,6}.json`, `hyp_D{4,5}.json` | 23's model components for Gr(2,4..6), Q^6, Q^8: `desc`, `dimK`, `codim`, `ip`, `per = {fixed point: [|J|, η]}` (η as `[[exponent, mult]]`) | Richardson pairs, per-envelope sums |
| `checks/23_data/ip_A_3_6.json`, `ip_Dq_6.json` | all 1120 / 1624 components of Λ ⊂ T^*Gr(3,6), T^*Q^{10} (cell method): `cell` (= p_max), `fixed`, `dimK`, `IP`, `codim`, `eta` | same |
| `checks/23_data/ip_Dspin_5_combined.json`, `ip_A_3_7_combined.json.gz`, `ip_A_4_8_new.json`, `ip_Dspin_6_combined.json`, `ip_E6_cells0_16.json` | 23's **partial** component lists (round 7): same fields (`IP` absent for components with untreated singularities); E_6 fixed point `k` ↔ the `k`-th weight of `V(ω_1)` ordered by (height, `ω_1 − μ` lexicographically) (`23_e6.weights()`) | §4.3, §6.0 tests on complete cells |

## 2. Conventions

`N = dim G/P_ω`, `s = t²`, `[m]_s = 1 + s + … + s^{m−1}`. Types `T`; `E_T(t) = Σ_h dim Ext^h(L, L_T) t^h`
(Webster's positive normalisation; linear by 25 Cor. 25.7). Geometric model (23 Conj. 2.1): `E_T = t^{codim K_T} IP(K_T)(t²)`.
`P(β)` = Kostant partition function, `P_q(β) = Σ_{Kostant partitions} q^{#parts}`.

## 3. Closed formulas in the three families with a combinatorial model

### 3.1 sl_{n+1} ω_1 (X = P^n) [proved]

Types `S ⊆ [n+1]`, `S ≠ ∅` (21 Prop. 2.2), `E_S = t^{n+1−|S|} [|S|]_{t²}`.

**Proposition 27.2 [proved].** `Σ_S E_S(t) = (1+t)^n [n+1]_t`; in particular `(n+1)2^n` summands.
*Proof.* `Σ_{k≥0} C(n+1,k) t^{n+1−k}(1 − t^{2k})/(1 − t²) = ((1+t)^{n+1} − t^{n+1}(1+t)^{n+1})/(1 − t²) = (1+t)^n(1 − t^{n+1})/(1 − t)`. ∎
(Per envelope: every envelope contributes `t^{|J|}(1+t)^n`, 23 §9.1.)

### 3.2 D_n ω_1 (X = Q^{2n−2})

Model (23 §4; computed n = 4, 5 against KLRW data, n = 6 by the geometry, 23 §23.1): types `(F, H, ε, π)`: `F, H ⊆ [n]`
disjoint, `ε ∈ {±}^H`, `π` a set partition of `P = [n] ∖ (F ∪ H)` into blocks of size ≥ 2, pairwise aligned, `max F < min P`;
`d = dim K = h + 2p − m − 1` (`h = |H|`, `p = |P|`, `m` = number of blocks); `(h, p) ≠ (0, 0)`.

**Lemma 27.3 [proved, from 23 Lemma 4.2].** `IP(K) = [h+p]_s · ∏_{B ∈ π} (1 + s^{|B|−1})`.
*Proof.* 23 Lemma 4.2: `IP = Σ_k ℓ_k s^k [d − 2k + 1]_s` with `ℓ = ∏_B (1 + s^{|B|−1})`, `deg ℓ = p − m`, and
`2 deg ℓ ≤ d` because `h + m ≥ 1`. So `IP = (ℓ(s) − s^{d+1} ℓ(s^{−1}))/(1 − s)`, and `s^{d+1}ℓ(s^{−1}) = s^{d+1−(p−m)} ℓ(s) = s^{h+p} ℓ(s)`. ∎
(Checked against Lemma 4.2's sum for every type, `27_families.py`.)

So **`E_T(t) = t^{2n−1−h−2p+m} [h+p]_{t²} ∏_B (1 + t^{2|B|−2})`**, and since aligned blocks are consecutive runs of `P`
and `max F < min P` fixes the relative order of `F` and `P`, the number of types with given `(h, p)` and block sizes
`(b_1, …, b_m)` (a composition of `p`, parts ≥ 2) is `C(n, h) 2^h`. Hence:

**Proposition 27.4 [proved, given the model].** For D_n ω_1,
`Σ_T E_T(t) = Σ_{h,p ≥ 0, h+p ≤ n, (h,p) ≠ (0,0)} C(n,h) 2^h t^{2n−1−h−2p} [h+p]_{t²} c_p(t)`,
`Σ_p c_p(t) x^p = (1 − Σ_{b ≥ 2} t (1 + t^{2b−2}) x^b)^{−1}`; `#types = Σ_{h,p} C(n,h) 2^h F_{p−1} − 1` (`F` Fibonacci,
`F_{−1} := 1`, number of compositions of `p` into parts ≥ 2).

*Check* [computed, `27_families.py`]: the multisets of Ext polynomials equal 26's data type by type for n = 4, 5, 6 (124,
449, 1624 types; 554, 2854, 14020 summands); the closed sum equals the type-by-type sum; for n = 3 it gives sl_4 ω_2
(`D_3 = A_3`, `Q^4 = Gr(2,4)`): 34 types, terms `1,6,10,24,18,24,10,6,1` = 26's sl_4 ω_2 — a consistency check across
the two models. Predictions (model-conditional, conjectural): D_7 ω_1: 5874 types, 66632 summands; D_8 ω_1: 21249,
309118; D_9 ω_1 1407946 summands; D_10 ω_1 6320984 (terms by h in `27_logs/families.log`).

### 3.3 sl_n ω_2 (X = Gr(2,n))

Model (23 §3.2): `K(L, π)`, `L` loops, `π` a set partition of `[n] ∖ L` into `m ≥ 2` blocks, blocks of size ≥ 2 pairwise
aligned; `dim K = n − |L| + m − 4`; `IP` by 23 Lemma 3.3 (a recursion over subsets of the blocks of size ≥ 3).
[computed] = 26's data as multisets for n = 4, 5, 6. Unlike the quadric case, `IP` is **not** a product of cyclotomic-type
factors in general (e.g. blocks `(1,1,3,3)`: `1+3s+5s²+6s³+7s⁴+6s⁵+5s⁶+3s⁷+s⁸`, irreducible over ℚ); what holds:
`m = 2`: `[b_1][b_2]`; `m = 3` with one block `b ≥ 2` and two singletons: `[2][b+1]` (from `[3][b] − s²[b−2] = [2][b+1]`).

## 4. The Lie-theoretic indexing of the types: Richardson pairs

### 4.1 Statement and evidence

For a component `K` let `p_min(K)`, `p_max(K)` be its Bruhat-minimal and -maximal fixed points (both exist: §20.0 of 23 for
`p_max`; `p_min` by the opposite cocharacter), with weights `μ_min ≥ μ_max`.

**Observation 27.5 (R1) [computed, 7 complete geometric cases].** For every pair of fixed points `p ≤ p′`:
`#{K : p_min(K) = p, p_max(K) = p′} = P(μ_p − μ_{p′})`.
(`27_richardson.py`, log `27_logs/richardson.log`: Gr(2,4) 20 pairs, Gr(2,5) 50, Gr(2,6) 105, Gr(3,6) 175, Q^6 35, Q^8 54,
Q^{10} 77 — all equal, 0 failures.)

Summed over `p` this is 23's per-cell count (`p′ = p_J`: `Σ_λ P(λ − μ_J) = dim(U(n⁻) ⊗ V(ω))_{μ_J}`), summed over both
it is Webster's count `Σ_{λ, λ′} P(λ + λ′)`. So the natural indexing of the types is

  **T ↔ (λ, λ′, b),  λ ∈ wt V(ω), λ′ ∈ wt V(ω*), b ∈ B(∞)_{−(λ+λ′)}**,   with `μ_{p_min(K_T)} = λ`, `μ_{p_max(K_T)} = −λ′`,

which has the shape of the labelling of Lusztig's canonical basis of `U_q^- ⊗ V(ω) ⊗ V(ω*)` by `b ◇ v_λ ◇ v′_{λ′}`.
*[Correction, ~08:22, after §5.4:]* the two labellings have the same counts but are **not** the same bijection in the obvious
convention: the leading pure tensor of the canonical basis element of the sl_4 ω_2 type `2 1 3 2 W2 W2` (a point, so
`p_min = p_max`) lies in the block `λ = ω`, `λ′ = ω*` (`β = ν`). So (R1) is, for now, an equality of numbers that refines
Webster's count; a canonical bijection (Richardson pair ↔ crystal label) is not identified.

### 4.2 The q-refinement: what fails

* `Σ_{K in the pair} q^{dim K}` **depends only on β = μ_p − μ_{p′}** in all 7 cases (and agrees between different cases
  containing the same β up to a Dynkin embedding, e.g. `α_1+2α_2+α_3` in Gr(2,4), Gr(2,5), Gr(2,6), Gr(3,6), and as
  `2α_2+α_3+α_4` in Q^6) [computed]. The `IP` multiset per pair is **not** a function of β (Gr(2,5): β = α_2+α_3+α_4 has
  top component `P^3` for one pair, the singular Schubert 3-fold for another).
* It is **not** `P_q(β)` (Lusztig's q-analogue, `q^{#parts}`): equal for every multiplicity-free β, but for
  `β = α_1+2α_2+α_3`: `P_q = 2q²+2q³+q⁴`, dims `4q³+q⁴`. **Killed.** Consequently the global distribution of `dim K` is not
  `Σ_{λ,λ′} P_q(λ+λ′)` (sl_4 ω_2: `[6,12,11,4,1]` vs `[6,12,9,6,1]`; `27_dimdist.py`).
* Every pair contains exactly one component of maximal dimension `ht β` (the Richardson variety `X_{p′} ∩ X^{p}`) [computed].

### 4.3 Predictions for the partial threshold data, recorded 2026-11-30 ~07:59–08:00 (before running on these files)

*[Timing corrected 08:29 from file times: this text was written after `27_logs/richardson.log` (07:59:25) and before
`checks/27_richardson_partial.py` was created (08:00:04); the first completed run is `27_logs/richardson_partial.log`, 08:02:24.]*

On 23's partial component lists (`23_data/ip_Dspin_5_combined.json`, `ip_A_3_7_combined.json.gz`, `ip_A_4_8_new.json`,
`ip_Dspin_6_combined.json`, `ip_E6_cells0_16.json`; whichever are readable): (P27.1) for every pair `(p, p′)` the number of
components found is `≤ P(μ_p − μ_{p′})`, with equality whenever the cell of `p′` is complete (23 §23.4 lists the complete
cells); (P27.2) the dim distribution of a complete pair equals the one recorded for the same β in the 7 cases, whenever β
occurs there.

**Result (08:02; `27_richardson_partial.py`, log `27_logs/richardson_partial.log`, 5 s):**
* **P27.1 holds**: no pair exceeds `P(β)`, and in every complete cell every pair has exactly `P(β)` components — OGr(5,10)
  95 pairs (14 complete cells), Gr(3,7) 360 pairs (31 complete cells), Gr(4,8) new cells 175 pairs (11), OGr(6,12) 191 pairs
  (21), E_6/P_1 135 pairs (cells 0–16) — **956 pairs, 0 violations**; also every component has a unique `p_min` and
  `p_max = ` its cell point. So (R1) holds on all available geometric data, E_6 included.
* **P27.2 fails** (7 of 209 comparable pairs): the dim distribution is not a function of β alone across different
  `G/P` — e.g. `β = α_1+2α_2+2α_3+α_4+α_5` of D_5: `Q^8` gives `(0,1,6,12,9,18,8,1)`, OGr(5,10) gives
  `(0,1,6,9,17,12,9,1)`. Within one `G/P` it was a function of β in all 7 complete cases. So the refinement depends on the
  interval `[p, p′]` of the minuscule poset, not only on its content β.

### 4.4 (R1) on the quantum-group side [computed, no geometric input]

With §5's notation, call the **support** of a canonical basis element `b ∈ B` the set of weights `λ ∈ wt V(ω)` with
`[b](1 ⊗ v_λ ⊗ v′_{−λ}) ≠ 0`. **Observation 27.5′.** Every support has a unique maximal and a unique minimal element (weight
order), and `#{b ∈ B : max supp b = λ_1, min supp b = λ_2} = P(λ_1 − λ_2)` for all `λ_1 ≥ λ_2`.
(Via the envelope dictionary `μ_J = w_0λ` and P1 this is (R1).) `27_r1_qgroup.py` on the quantum-group output
(`27_logs/r1_qgroup_small.log`): sl_4 ω_2 20 / 20 pairs, D_4 ω_1 35 / 35, sl_5 ω_2 50 / 50, sl_6 ω_2 105 / 105, D_5 ω_1 54 / 54;
no type without a unique min/max; no empty pair with `P > 0`. This is a statement about Lusztig's canonical basis alone
and refines `dim 𝕍_0 = Σ_{λ ≥ λ′} P(λ − λ′)`. *Heuristic:* the components with given `(p_min, p_max)` are the conormals
that live generically over the open Richardson cell; `P(β)` is the number of components of Lusztig's nilpotent variety
`Λ_β` (`B(∞)_{−β}`), so one expects the part of `Λ` over the open Richardson cell to be a family of such varieties —
not checked.

## 5. The canonical-basis formula (lead (c))

### 5.0 Held-out prediction, recorded 2026-11-30 08:11 (before any run of `27_qgroup.py` on D_5 ω_5)

The quantum-group computation of §5.2 (no KLRW algebra, no Cartan matrix; only 26's list of representative states and
complement combinations as the canonical basis), run on **D_5 ω_5**, will give for every one of the 1630 types a
coefficient `q^N [b_T](1 ⊗ coev)` equal to `E_T(−q)` with `E_T` = 26's Ext polynomial (`26_data/terms_D5_w5.json`), totals
`1,26,109,211,496,773,1312,1567,2253,2103,2406,…` = 20108; and per envelope the multisets of
`[b_T](1 ⊗ v_{w_0μ_J} ⊗ v′_{−w_0μ_J})` will be `t^{N−|J|}η` of the KLRW per-envelope data, as in §5.3 for the small cases.
(Known before: the totals and 26's file — the formula has no free parameter, so this tests the identification
`[L] = q^{N}·(1 ⊗ coev)` and the code, not a fit.) *[08:25: the per-envelope part can be tested only where per-envelope
data exist; for D_5 ω_5 there are none apart from 21's one stack. The per-envelope test is therefore made on the cases with
complete geometry (§5.3).]*

### 5.1 Statement

Notation: Lusztig's quantum group `U = U_v(g)` (Lusztig's book, conventions of 3.1: `Δ(E_i) = E_i ⊗ 1 + K̃_i ⊗ E_i`,
`Δ(F_i) = F_i ⊗ K̃_{−i} + 1 ⊗ F_i`), `f` = Lusztig's algebra (`U^- = f`), `B(∞)` its canonical basis, `V(ω)`, `V(ω*)`
minuscule with weight bases `v_λ`, `v′_{λ′}` on which all `E_i, F_i` act by 0/1 matrices (`v_ω`, `v′_{ω*}` highest).
`𝕍 := f ⊗ V(ω) ⊗ V(ω*)` with `U^-` acting on `f` by left multiplication and on `𝕍` through `Δ^{(2)}` (the "Verma module at
infinity": `K̃` never acts on the `f` factor), `𝕍_0` its weight-0 part (dimension = number of types, Webster).
`Ψ = Θ ∘ (‾ ⊗ ‾)` the bar involution of a tensor product (Lusztig 24.1, 27.3), `B = {b_T}` the canonical basis of `𝕍_0`.
For a KLRW state `s = a | W_ω | b | W_{ω*} | c` let `m_s ∈ 𝕍` be the vector obtained from `1 ∈ f` by applying `F_x` for the black
letters `x` of `s` from left to right (left multiplication on `f` before `W_ω`, tensoring with `v_ω` at `W_ω`, with `v′_{ω*}` at
`W_{ω*}`, `Δ`, `Δ^{(2)}` afterwards), each maximal run `x^a` as a divided power `F_x^{(a)}`. `m_s` is `Ψ`-invariant.

**Theorem 27.1 (canonical-basis formula for the terms).** Put `q := v^{−1}` and
  `x := 1 ⊗ coev = Σ_{λ ∈ wt V(ω)} (−v)^{ht(ω−λ)} · 1 ⊗ v_λ ⊗ v′_{−λ}`  (the `Δ(E)`-invariant vector of `V(ω) ⊗ V(ω*)` in `𝕍_0`).
For every type `T`, with `b_T = [P′_T]` the canonical basis element of `T`:

  **`Σ_h dim Ext^h(L, L_T) (−q)^h = (−q)^N · [b_T](x)`**   (the coefficient of `b_T` in the expansion of `x` in `B`);

i.e. **`[L] = (−q)^N x = Σ_λ (−q)^{ht(λ − w_0ω)} · 1 ⊗ v_λ ⊗ v′_{−λ}`** (the invariant vector normalised by 1 at the lowest
weight) and `E_T(−q)` is the coefficient of `b_T` in `[L]`. *[Sign corrected 08:59: the first statement had `q^N`, which is
the same for even `N`; the odd case sl_6 ω_3 (`N = 9`) showed every coefficient negated, `27_logs/signcheck.log`.]*

Equivalently (BGG form): with `P_λ := 1 ⊗ v_λ ⊗ v′_{−λ}` and, for an envelope `J` (fixed point `p_J` of weight `μ_J`,
`|J| = ht(ω − μ_J)`), `λ_J := w_0 μ_J` (so `ht(λ_J − w_0ω) = |J|`), `[L] = Σ_J (−q)^{|J|} P_{λ_J}` and

  **`E_T(t) = Σ_J t^{|J|} d_{J,T}(t)`,  `d_{J,T}(−q) := [b_T](P_{λ_J})`** (`q = v^{−1}`; no sign),

and `d_{J,T}` is the hyperbolic stalk `t^{N−|J|} η_{K_T, p_J}` of 23's model (P1).

**Status.**
* `[P′_T] = b_T` with `m_s ↦ [A e_s]`: Webster's theorem (`K_0` of `T̃` = `U^- ⊗ V(ω) ⊗ V(ω*)`, indecomposable projectives =
  canonical basis; 23 §10, 24 §2, as read there) [lit, not re-read here]. The formula: **[computed, type by type]** in the
  cases of §5.3; **[expected in general]**: by 26 (26.6) (a theorem) `E(−q) = C′(q)^{−1} e_c` with `C′` the Gram matrix of `B`
  for Webster's form, so the formula is equivalent to `⟨m_s, (−q)^N x⟩ = dim_q e_s L` for all states `s` (the graded character of
  `L`); vanishing for `s` with a black strand outside the red strands is immediate (the `f`-component of `m_s` has positive
  degree, resp. `x` is `Δ(E)`-invariant and `E` kills `1 ∈ f`), and the values on the states between the red strands are the
  `K_0`-statement that `L = L_co` categorifies the coevaluation (KIHRT; statement not re-read here). So the theorem rests
  on one literature identification, which the computations of §5.3 confirm in eight cases.
* `x` is bar-invariant, so `[b_T](x)` is bar-invariant and `(−q)^N[b_T](x)` is palindromic about `q^N`: this is 26's Prop. 26.13
  (palindromic Ext type by type) from the quantum-group side.
* The BGG form is the same identity written out (`x = Σ_λ (−v)^{ht(ω−λ)} P_λ`, and `ht(ω − w_0 μ_J) = N − |J|`); the
  identification of `d_{J,T}` with `Ext(Δ_J, L_T)` and with the hyperbolic stalks is **[computed]** (§5.3), as multisets per
  envelope.

### 5.2 Method of the check (`checks/27_qgroup.py`, `checks/27_envcmp.py`; sage only for linear algebra mod p)

Everything at numeric `v` modulo `p = 8388593`, at `2W + 3` random values (`W = N`, or `2N` with `--env`; the first runs
used `W = 2N + 2`); the `f`-components of vectors are kept as
combinations of words and mapped to coordinates by the iterated derivations `Φ(y)_{w′} = {}_{w′}r(y)` (Lusztig 1.2.13;
`Φ(θ_w)_{w′}` = the quantum shuffle sum over colour-preserving bijections), restricted to a set `S_β` of `P(β)` words with
`{θ_w}_{w∈S_β}` a basis of `f_β` (chosen by rank at a random `v`). The columns `b_T` are 26's representative states
(`m_s`) and, for complements, 26's integer combinations of `m_s` (`26_data/terms_CASE.json`) — the only input from 26. The
system `Σ_T a_T b_T = x` (and `= P_λ` for every `λ`) is solved at each point; `a_T` is interpolated as a Laurent polynomial
in `v` (window `|e| ≤ W`, two extra points as a consistency check: 0 inconsistencies in every run). No KLRW product, no
Cartan matrix, no brane. `27_qgroup_fast.py` is the same computation vectorised over the points, with static insertion tables
for the shuffles (validated: identical results on sl_5 ω_2, sl_6 ω_2).

### 5.3 Results [computed]

| case | types | `(−q)^N[b_T](x) = E_T(−q)` with 26's Ext, type by type | totals | per envelope: `[b_T](P_{λ_J})` = `t^{N−|J|}η` (23's geometry), multisets |
|---|---|---|---|---|
| sl_4 ω_2 | 34 | **34 / 34** | 100 | **6 / 6** envelopes |
| D_4 ω_1 | 124 | **124 / 124** | 554 | **8 / 8** |
| sl_5 ω_2 | 143 | **143 / 143** | 692 | **10 / 10** |
| sl_6 ω_2 | 561 | **561 / 561** | 4273 | **15 / 15** |
| D_5 ω_1 | 449 | **449 / 449** | 2854 | **10 / 10** |
| sl_6 ω_3 | 1120 (117 complements) | **1120 / 1120** (with the sign `(−q)^N`, `N = 9`) | 12366 | **20 / 20** multisets, and **type by type at all 22400 (type, envelope) pairs** (8612 non-zero), types ↔ components by (support, dim) (`27_typecmp_A5w3.py`, `27_logs/typecmp_A5_w3.log`) |
| **D_5 ω_5 (held out, §5.0)** | 1630 (76 complements) | **1630 / 1630** | 20108, by `h` = 26's | geometry incomplete: 23's computed stalks (1318 + 36 components) are a **sub-multiset** in **16 / 16** envelopes (`27_envcmp_partial.py`, `27_logs/envcmp_D5_w5_partial.log`) |

**Type by type (`27_typecmp.py`, log `27_logs/typecmp_all.log`):** matching types to components by (envelope support,
Ext polynomial) — no 21/26 type maps — every type's complete per-envelope profile `(d_{J,T})_J` equals the hyperbolic stalks
`(t^{N−|J|}η_{K_T,p_J})_J` of its component: sl_4 ω_2 34/34, D_4 ω_1 124/124, sl_5 ω_2 143/143, sl_6 ω_2 561/561, D_5 ω_1
449/449 (one key shared by the two joins of Q^8, equal as a multiset), sl_6 ω_3 1120/1120 — **15497 non-zero (type,
envelope) pairs**. So 23's P1 holds on the quantum-group side in these cases: `Ext(Δ_J, L_T) = [b_T](P_{λ_J})|_{q=−t} =
t^{N−|J|}η_{K_T,p_J}`. (A first matching through `23_data/map26_A5_w3.json` + `gr36_eta.json` `type` fields gave only 34
agreements: those two files use different type numberings; not used.)

**Held-out result (08:55, `27_qgroup_fast.py D5_w5 --env`, 379 s, 2.1 GB; log `27_logs/qgroup_D5_w5.log`): the §5.0 prediction
holds — all 1630 types, including the 76 complements, totals `1,26,109,211,496,773,1312,1567,2253,2103,2406,…` = 20108; no
interpolation inconsistency.** (Earlier attempts of the same computation were stopped for speed / memory and replaced; logs
`qgroup_D5_w5_v*_stopped_*.log`.)

(logs `checks/27_logs/qgroup_CASE.log`, `envcmp_small.log`; data `checks/27_data/qgroup_CASE.json`: coefficients of `x` and of
every `P_λ` as Laurent polynomials in `v`.) Negative controls built in: the other orientation `t = −v` matches **0** envelopes
in every case; the identity label map (`λ_J = μ_J` instead of `w_0μ_J`) matches only the self-dual envelopes (4 / 6, 4 / 8,
6 / 10, …). Sign/shift conventions found, not fitted per type: one global factor `(−q)^N` and one global label twist `w_0`
(the runs of `27_qgroup*.py` print the comparison with `q^N`; `27_signcheck.py` re-evaluates all outputs with `(−q)^N`:
7 / 7 cases, every type, `27_logs/signcheck.log`).

### 5.4 The leading terms of `b_T` are not the Richardson labels [computed]

Lusztig's `b ◇ v_λ ◇ v′_{λ′}` has leading pure tensor in the block `(λ, λ′)`, corrections with higher `λ′`
(`27_leadcmp.py`: the block with lowest `λ′`, then lowest `λ`, is unique for every type in all four small cases). Per
leading block the number of types is `P(λ + λ′)`, as for the Richardson pairs, but the Ext multisets per block do not match the
Richardson pairs under the natural identifications (3 / 20, 5 / 35, 4 / 50, 5 / 105 blocks; `27_logs/leadcmp_small.log`).

## 6. Two closed-form families of types: translated Schubert varieties and Richardson varieties

### 6.0 Prediction P27.3, recorded 2026-11-30 08:25 (before running on the partial data)

On 23's partial component lists (OGr(5,10), Gr(3,7), Gr(4,8) new cells, OGr(6,12), E_6/P_1 cells 0–16): every `W`-translate
`wX_μ` of a Schubert variety and every Richardson variety `R(u, w) = X_w ∩ X^u` whose Bruhat-maximal fixed point lies in a
**complete** cell is a component (same fixed-point set and dimension), and where 23 computed its `IP`, it equals the
Kazhdan–Lusztig value (`IP(X_μ)`, resp. the formula of §6.1).

**Result (08:25:40; `27_translates_partial.py`, log `27_logs/translates_partial.log`): P27.3 holds** — OGr(5,10) 473 members in
complete cells, all components, 472 IPs compared, all equal; Gr(3,7) 2154 / 2154, IP 2154 / 2154; Gr(4,8) new cells 969 / 969,
969 / 969; OGr(6,12) 1247 / 1247, 1244 / 1244; **E_6/P_1 (cells 0–16) 1144 / 1144, IP 1110 / 1110**. No failure.
(Members through fixed points that occur in no component of the partial lists are skipped.)

### 6.1 Statements

Let `W^P ≅ W·ω` with the Bruhat order (= weight order, `p ≤ p′` iff `μ_p − μ_{p′} ∈ Q_+`), `ℓ(p) = ht(ω − μ_p)`,
`P_{x,w}(q)` the Kazhdan–Lusztig polynomials of the minuscule `G/P` (IC stalk of `X_w` at `x`; computed from scratch in
`27_richardson_ip.py`: parabolic module induced from the trivial `H_J`-module, Soergel's normalisation), `X_w` the Schubert
variety through `p_w` (closure of the `B`-orbit; `X_ω` = the point), `X^u` the opposite one.

**(S) Translated Schubert types.** For every `w ∈ W` and every Schubert variety `X_μ`, `wX_μ` is a type with
`E = t^{N−ℓ(μ)} IP(X_μ)(t²)`, `IP(X_μ)(s) = Σ_{ν ≤ μ} s^{ℓ(ν)} P_{ν,μ}(s)`. Number: `C(g, ω) = Σ_{μ} |W|/|W_{J(μ)}|` (24 Lemma 24.18).

**(R) Richardson types.** For every pair `u ≤ w` in `W^P`, the Richardson variety `R(u,w) = X_w ∩ X^u` is a type, with
`E = t^{N − ℓ(w) + ℓ(u)} IP(R(u,w))(t²)` and

  **`IP(R(u,w))(s) = Σ_{u ≤ x ≤ w} P_{x,w}(s) · s^{ℓ(x)−ℓ(u)} P_{w_0x, w_0u}(s^{−1})`.**                (27.6)

*Proof of (27.6) [proved, given the local product structure of Richardson varieties in a `T`-equivariant form].*
Knutson–Woo–Yong, *Singularities of Richardson varieties*, arXiv:1209.4146, Thm. 1.1 (read on ar5iv, 2026-11-30): for a local
invariant `𝒫` stable under products with affine space and multiplicative under products, `𝒫(xP, X^v_w) = f(𝒫(xP, X_w),
𝒫(xP, X^v))`, proved through a local isomorphism (up to an affine factor) of a neighbourhood in the Richardson variety with
a product of local charts of the two Schubert varieties, **for every `G/P`** (reduction to `G/B`). That the isomorphism is
`T`-equivariant (needed for the hyperbolic stalks below) was not checked in the source; the formula is in any case verified
in all computed cases. Take the cocharacter whose attracting set at `x` is the opposite cell `X°^x` and whose repelling set is the
cell `X°_x`. By Braden's hyperbolic localisation and Künneth, the hyperbolic stalk of `IC(R)` at `x` is the stalk of the
first factor (`IC` stalk of `X_w` at `x`: `P_{x,w}`, the factor is attracting) times the costalk of the second (repelling,
of dimension `ℓ(x) − ℓ(u)`, stalk `P_{w_0x,w_0u}` by the `w_0`-symmetry `X^u = w_0X_{w_0u}`, costalk = `s^{ℓ(x)−ℓ(u)}`·stalk(`s^{−1}`)
in the `IH`-grading). Kirwan's decomposition (purity) sums the hyperbolic stalks to `IP`. ∎ For `u = top` it is the classical
`IP(X_w) = Σ_x s^{ℓ(x)} P_{x,w}`.

**[computed]** In all 7 complete geometric cases (`27_translates.py`, `27_richardson_ip.py`; logs `27_logs/translates.log`,
`richardson_ip.log`) **every member of (S) and of (R) is a component of Λ, with the predicted IP** — (S): 33, 131, 473, 883,
113, 373, 1201 translates for Gr(2,4), Gr(2,5), Gr(2,6), Gr(3,6), Q^6, Q^8, Q^{10} (so for Gr(3,6) all 883 = `C(g, ω)`
translates occur, the upper end of 24's bound `393 ≤ |𝒞| ≤ 883` in the geometric model); (R): 20, 50, 105, 175, 35, 54, 77
Richardson varieties = the number of Bruhat intervals, each the unique top-dimensional component of its Richardson pair
(§4), IP = (27.6) for all 516. And on the partial threshold data (P27.3 above), including E_6. Status in general:
**conjectural** (that they are types); their Ext polynomials are then theorems of KL theory given 23's model.

**(TR) Translated Richardson types [computed].** Identifying a component with `wR(u,v)` by fixed-point set and dimension
(`27_trrich.py`, log `27_logs/trrich.log`; the IP then agrees in every case): the components that are `W`-translates of
Richardson varieties number **34 / 34** (Gr(2,4)), **143 / 143** (Gr(2,5)), 560 / 561 (Gr(2,6)), **1089 / 1120** (Gr(3,6)),
123 / 124 (Q^6), 436 / 449 (Q^8), 1521 / 1624 (Q^{10}); in summands: 100 / 100, 692 / 692, 4249 / 4273, 10830 / 12366,
538 / 554, 2598 / 2854, 11588 / 14020 (`27_logs/trrich_summands.log`). So the Ext polynomial of the great majority of types is a KL
expression (27.6). The exceptions: joins of ≥ 2 quadrics (`J(Q_{12}, Q_{34})` in Q^6 …), rank-2 strata with three big
classes (`{12|34|56}` in Gr(2,6)), 31 seven-dimensional components of Gr(3,6) with 18 fixed points. **Not every translate is
a component** (Gr(2,4): 36 translates, 34 components; Gr(3,6): 1813, 1089), and the selection rule is open: the obvious
candidate — translates by the `2^{n−1}` permutations adapted to the Gelfand–Tsetlin chain (Kostant–Wallach Borels) — **fails**
in both directions already for Gr(2,4) (`27_gtborel.py`, log `27_logs/gtborel.log`). A matroid rule (type A; `27_cyclicflats.py`, log
`27_logs/cyclicflats.log`; the fixed points of a `T`-stable `K ⊂ Gr(k,n)` are the bases of its generic matroid, 23 §20.0):
*R1* "any two non-nested cyclic flats have aligned non-loop parts" reproduces Gr(2,n)'s aligned-blocks rule and all of
`P^n`, is exact on Gr(2,4), Gr(2,5), Gr(2,6) (no false positive among the 36 / 171 / 798 translates), but fails on Gr(3,6)
(120 components violate it, e.g. two lines `{1,2,4}`, `{3,4,5}` meeting in a point); *R2* "non-nested cyclic flats **of the
same rank** have aligned differences (`max(A∖B) < min(B∖A)` or vice versa)" holds for all 1120 components of Gr(3,6) (and all
of Gr(2,n)) but also for 145 translated Richardson varieties that are not components (e.g. cyclic flats `∅, 46, 1235, [6]`,
where a parallel pair crosses a 4-point line). So R2 is necessary (in the computed cases), not sufficient; the correct rule
must also constrain flats of different ranks. Not pursued further.

### 6.2 Closed-form contributions at the thresholds (lower bounds, conditional on (S), (R) being types)

`27_translates.py --thresholds` (log `27_logs/translates_thresholds.log`, data `27_data/translates_terms.json`): the union
of the families (S) ∪ (R) (distinct varieties counted once):

| case | types in (S) ∪ (R) / all types | summands from them / actual | coverage |
|---|---|---|---|
| sl_4 ω_2 | 34 / 34 | 100 / 100 | 100 % |
| sl_5 ω_2 | 137 / 143 | 636 / 692 | 92 % |
| sl_6 ω_2 | 493 / 561 | 3345 / 4273 | 78 % |
| D_4 ω_1 | 117 / 124 | 502 / 554 | 91 % |
| D_5 ω_1 | 382 / 449 | 2182 / 2854 | 76 % |
| sl_6 ω_3 | 929 / 1120 | 8558 / 12366 | 69 % |
| D_6 ω_1 | 1217 / 1624 | 8724 / 14020 | 62 % |
| D_5 ω_5 | 1154 / 1630 | 10532 / 20108 | 52 % |
| sl_7 ω_3 | 5301 / 7914 | 87716 / 191770 | 46 % |
| **sl_8 ω_4** | **45882 / 97301** | **≥ 1 690 190** | — |
| **D_6 ω_6** | **13584 / 32948** | **≥ 291 350** | — |
| **E_6 ω_1** | **16542 / 50604** | **≥ 319 613** | — |

(terms by `h` of the three lower bounds in the log). These are lower bounds for the threshold totals (given that (S), (R) are
types, which held in every complete cell of 23's partial data); the coverage falls with the size, so they are far from
the totals.

## 8. Lead (b): per-envelope totals [computed, from 23's hyperbolic stalks, §5.3's identification]

`F_J(t) := Σ_T t^{|J|} d_{J,T}(t)` (the minimal resolution of `Δ_J`, shifted): no product form — e.g. Gr(2,4):
`F(1) = 16, 17, 17, 17, 17, 16` (17 prime); Gr(2,5): 64, 69, 72; Gr(3,6): 520, 587, 618, 651 (587 prime). Observed: for the
two extremal envelopes `F` is palindromic, and `F_J(1) − #{T ∋ p_J}` is constant along `J` for Gr(2,n), Q^{2n−2}
(1 for Gr(2,4), 9 for Gr(2,5) and Q^6), not for Gr(3,6) (166, 183, 188, 194). The equal totals 520 of the sl_6 ω_3 stack
`321432543` and the D_5 ω_5 stack `532143253` (also equal type counts, 354 = `dim(U(n⁻)⊗V(ω))_μ` in both) are `2^9 + 8`:
`2^9` would be the count if every vertex projective of the 9-letter cube were indecomposable and nothing cancelled
(`F(t) = Σ_I t^{|I|} n_{s_I}(−t)`, `n_s(q)` = graded number of indecomposable summands of `P_s`, a `K_0` identity), and the
excess comes from the cube vertices with runs / decompositions. The two distributions differ (1,20,45,87,107,… vs
1,19,54,77,109,…); no product formula.

## 9. Whole states = tight monomials (coordinator's question, 09:05–09:15)

**Question.** Are front 26's whole states Lusztig's *tight monomials* (monomials in divided powers that belong to the
canonical basis), with red strands (tensor-product version), and does the literature on tight monomials give the missing
rule for the idempotents?

**(1) Identification [argument + computed].** For a state `s`, `m_s` (§5.1: divided powers on runs) is `Ψ`-invariant and
integral, and is the class of `Ag_s` in Webster's identification (§5). 26's criterion "whole iff `[q^0]G_ss = 1`" is
`⟨m_s, m_s⟩ ∈ 1 + qℤ[[q]]` for the Euler form. By Lusztig's characterisation of the canonical basis (bar-invariant
integral elements with `(b, b) ∈ 1 + v^{−1}ℤ[[v^{−1}]]` are `±` canonical basis elements; for `f`: Lusztig's book 14.2; for
tensor products of based modules the same characterisation, 27.3 — from memory) and positivity (the sign is +), **whole ⟺
`m_s ∈ B` ⟺ `s` is a tight monomial of `U_q^- ⊗ V(ω) ⊗ V(ω*)`** (a monomial `F_{x_m}^{(a_m)} ⋯` applied to the
highest-weight vectors in the order of the state). *Computed* (`checks/27_tight.py`, log `27_logs/tight.log`): expanding
`m_s` in `B` for **every** state of the block — sl_4 ω_2 180 states, D_4 ω_1 5040, sl_5 ω_2 5040 — the states with `m_s ∈ B`
are exactly 26's whole states: **132 / 132, 2104 / 2104, 2104 / 2104, and class by class 34/34, 124/124, 143/143** (number of
states per type equal to 26's `whole_CASE.json`). The tight monomials of `f` itself (all black strands left of both red
strands) are among them (8, 70, 74 states; e.g. for `A_3`, weight `α_1+2α_2+α_3`: `θ_1θ_2^{(2)}θ_3`, `θ_2θ_1θ_3θ_2`,
`θ_2^{(2)}θ_1θ_3`, … — 5 canonical basis elements, all monomial, as Lusztig showed for `A_3` in small weights).
*The local criterion.* 26's necessary condition "consecutive runs `c^{(a)} u c^{(b)}` need `⟨wt(u), α_c^∨⟩ ≥ a + b`" is, for
`u = j^{(b)}` with `j` adjacent to `c`, Lusztig's `A_2` condition (`θ_i^{(a)}θ_j^{(b)}θ_i^{(c)} ∈ B` iff `b ≥ a + c`; the canonical
basis of `A_2` consists of these monomials — the standard description, Lusztig, *Canonical bases arising from quantized
enveloping algebras*, JAMS 1990, recalled from memory) — as the coordinator suggests; with red letters in `u` the weight `ω_k` of a red
strand enters `wt(u)` (the tensor-product version). It is not sufficient in general (26 §1.3: fails in D_6 ω_6, E_6 ω_1,
sl_8 ω_4), consistent with the literature: tightness is not a local condition beyond rank 2.
*Complements* (26 §1.7, `g_s − Σ ε_T`, first where a colour occurs three times: sl_6 ω_3 117, D_5 ω_5 76, sl_7 ω_3 1278) are
then the **non-monomial canonical basis elements**; their classes are 26's integer combinations `m_s − Σ m_t` (checked:
these combinations are exactly the canonical basis elements used in §5.3 — all 117 / 76 types match their Ext). This is the
same phenomenon as Xi's non-monomial canonical basis elements of `f` in type `A_3` [lit, as reported by the abstracts below].

**(2) Does the literature classify tight monomials? — No [lit, abstracts only].** What I found (generic searches,
2026-11-30): Lusztig (1993) gave a criterion and showed that in types `A_1, A_2, A_3` the monomials attached to the Lusztig
cones are tight; in `A_3`, 8 of the 10 regions of linearity of the reparametrisation correspond to families of tight
monomials and the remaining canonical basis elements, found by Xi, are not monomials; Marsh extended the cone result to
`A_4` (Carter–Marsh, arXiv:math/0008050, `A_4` regions of linearity); counterexamples of Xi and Reineke show that the cone
statement fails in higher rank, "with fewer and fewer tight monomials" (survey statements in arXiv:math/0008040); Bédard
(*Represent. Theory* 8 (2004)) gives a criterion for some monomials in simply-laced finite type. Nothing treats the
tensor-product (red-strand) monomials; in Webster's picture these are monomials of `f` for the Dynkin diagram extended by one
vertex per red strand (attached to `k`, resp. `k*`), which for our cases is a non-finite (often wild) diagram, where even less
is known. Algorithms exist (e.g. Antor, arXiv:2308.16254: canonical bases via pairing monomials, finite ADE type), and they are
the same in kind as 26's (Gram matrices of monomials + Lusztig–Shoji-type triangularity). **So the literature does not give a
classification usable as the missing rule for the idempotents at the thresholds**; the indexing set is "Lusztig's canonical
basis of `(U_q^- ⊗ V(ω) ⊗ V(ω*))_0`" (Webster, *Canonical bases and higher representation theory*, arXiv:1209.0051 — cited
after the coordinator, not read), with the tight monomials = whole states and the non-monomial elements = complements.

## L. Literature used, and what was checked

* Lusztig, *Introduction to quantum groups*: conventions for `Δ`, `f`, the derivations `r_i`, `{}_ir` (1.2.13), `Θ` and the
  canonical basis of tensor products (4.1, 24.1, 27.3) — from memory; the conventions are pinned down numerically by the
  computations of §5.3 (any wrong convention would have produced non-polynomial or non-matching coefficients).
* Webster (KIHRT 1309.3796 `tilde-iso`; 1904.05415): `K_0(T̃) ≅ U^- ⊗ V(ω) ⊗ V(ω*)`, projectives ↔ canonical basis;
  KIHRT §co-evaluation: `L_co` categorifies the invariant vector — as read and reported by 23 §§10, 12 and 24 §1
  (Prop. 24.1); not re-read here.
* Knutson–Woo–Yong, arXiv:1209.4146, Thm. 1.1 — statement and its validity for `G/P` read on ar5iv (2026-11-30).
* Kostant–Wallach (Gelfand–Zeitlin Borels) — only as the motivation of a candidate rule that failed.

## 7. Status

**Proved.**
* Prop. 27.2: sl_{n+1} ω_1 totals `(1+t)^n[n+1]_t` (from 21 Prop. 2.2).
* Lemma 27.3: product form `IP = [h+p]_s ∏_B(1+s^{|B|−1})` of 23's Lemma 4.2; Prop. 27.4: closed sum for the D_n ω_1 totals —
  both given 23's model (which is computed, not proved, beyond n ≤ 6).
* (27.6): the IH Poincaré polynomial of a Richardson variety of a minuscule `G/P` by KL polynomials, given the local
  product structure of Richardson varieties (Knutson–Woo–Yong arXiv:1209.4146 Thm. 1.1, for `G/P`; its `T`-equivariance
  not checked) and the standard facts (Braden, Kirwan/purity).
* Theorem 27.1 **modulo** Webster's `K_0` identification (projectives = canonical basis, Euler form = q-Shapovalov form,
  `[Ae_s] = m_s`) and KIHRT's `L_co` ↔ invariant vector; from these, 26 (26.6) and 25 Cor. 25.7 give the formula (§5.1).

**Computed (exact identities mod a prime, interpolated; or exact over ℤ).**
* Theorem 27.1 type by type, by a quantum-group computation independent of KLRW products and Cartan matrices (§5.3):
  sl_4 ω_2, D_4 ω_1, sl_5 ω_2, sl_6 ω_2, D_5 ω_1, sl_6 ω_3, held-out D_5 ω_5 (D_6 ω_1 attempted, stopped: too slow).
* Per envelope: quantum-group coefficients = 23's hyperbolic stalks, type by type in six cases (15497 pairs), label twist `w_0`.
* (R1) Richardson count, 1472 pairs; (S), (R) are components with KL IP, 7 complete cases + partial data incl. E_6;
  translated Richardson varieties = most components.
* Whole states = tight monomials of the tensor product (all states of sl_4 ω_2, D_4 ω_1, sl_5 ω_2; §9); (R1), (S), (R)
  on the KLRW side for D_5 ω_5 (P27.4) and sl_6 ω_3; P27.5 (multiset containment) for held-out sl_7 ω_3.

**Conjectural.** That (S), (R) are types in general (hence their KL Ext polynomials); (R1) in general; the D_n ω_1 and
Gr(2,n) models for n beyond the computed range (their counts equal Webster's count for Gr(2,7..9), Q^{12}, Q^{14}:
2122, 7869, 28863, 5874, 21249 — `27_logs/gr2n_model_totals.log`).

**Open / not done.** A selection rule for the translated Richardson types; the remaining non-Richardson types (joins of
quadrics, rank-2 strata with three big classes, 31 seven-dimensional components of Gr(3,6)); a canonical bijection
Richardson pair ↔ crystal label; the threshold totals (only lower bounds).

**Failed candidates** — see §0.

### Scripts (`checks/`)

| script | what |
|---|---|
| `27_lib.py` | root systems, minuscule weights, q-Kostant partition functions, loader for 26's terms |
| `27_dimdist.py` | `dim K` distribution vs `Σ P_q` (killed) |
| `27_families.py` | P^n, Q^{2n−2}, Gr(2,n) closed forms vs 26's data |
| `27_richardson.py`, `27_richardson_partial.py` | (R1) on complete / partial geometric data, P27.1–P27.2 |
| `27_qgroup.py` | Theorem 27.1 by the quantum group (sage only for linear algebra mod p); `--env`: pure tensors |
| `27_envcmp.py` | per-envelope coefficients vs hyperbolic stalks |
| `27_leadcmp.py` | leading terms of `b_T` vs Richardson pairs (negative) |
| `27_richardson_ip.py` | KL polynomials of minuscule `G/P` from scratch; (27.6) vs 23's IP |
| `27_translates.py`, `27_translates_partial.py` | families (S), (R): components? IP? threshold lower bounds; P27.3 |
| `27_trrich.py`, `27_gtborel.py` | translated Richardson varieties; the GT-Borel rule (negative) |
| `27_candidates.py` | generating-function candidates for the totals (negative) |
| `27_qgroup_fast.py` | the same, vectorised over the evaluation points (used for D_5 ω_5, sl_6 ω_3; D_6 ω_1 stopped) |
| `27_signcheck.py` | re-evaluation of all quantum-group outputs with the sign `(−q)^N` |
| `27_typecmp.py`, `27_typecmp_A5w3.py` | per-envelope coefficients vs hyperbolic stalks, type by type |
| `27_envcmp_partial.py` | D_5 ω_5: 23's partial stalks as sub-multisets |
| `27_r1_qgroup.py`, `27_sr_qgroup.py`, `27_sr_multiset.py` | (R1), (S), (R) on the quantum-group / KLRW side; P27.4, P27.5 |
| `27_cyclicflats.py` | matroid selection rules R1 (refuted), R2 (necessary only) |
| `27_batch_qgroup.sh` | batch for the larger quantum-group runs (watchdog) |

### 6.3 Prediction P27.4, recorded 2026-11-30 08:40 (D_5 ω_5 quantum-group run in progress, its output not yet written)

On the KLRW side (types of 26, envelope supports from the quantum group, `27_r1_qgroup.py`, `27_sr_qgroup.py` — no
geometric input; validated on sl_4 ω_2, D_4 ω_1, sl_5 ω_2, sl_6 ω_2, D_5 ω_1: all (S), (R) members found, (R1) exact,
`27_logs/{r1,sr}_qgroup_small.log`): for **D_5 ω_5** (where the geometry is incomplete, 1479 / 1630) every one of the 1115
translated Schubert varieties and 126 Richardson varieties is a type, with envelope support = its fixed points and Ext =
the KL value; and (R1) holds for all Bruhat pairs of `OGr(5,10)`, with every type having a unique min / max envelope.
Same for sl_6 ω_3 and D_6 ω_1 (geometry complete there, so these are consistency checks). *[sl_6 ω_3 done: (R1) 175 / 175,
(S) 883 / 883, (R) 175 / 175, `27_logs/{r1,sr}_qgroup_A5_w3.log`; D_6 ω_1 not run, §5.3.]*

**Result (08:56; `27_logs/r1_qgroup_D5_w5.log`, `sr_qgroup_D5_w5.log`): P27.4 holds for D_5 ω_5** — every type has a unique
min / max envelope, (R1) holds for all 126 Bruhat pairs (126 / 126); all 1115 translated Schubert varieties and all 126
Richardson varieties are found as types (envelope support = fixed points, Ext = KL value). So for D_5 ω_5 — whose geometry
is incomplete — (R1), (S), (R) are established on the KLRW side, given P1 for the support identification.

### 6.4 Prediction P27.5, recorded 2026-11-30 08:42 (held-out sl_7 ω_3; before the comparison was run)

The multiset of KL Ext polynomials `t^{N−d}IP` of the 5301 members of (S) ∪ (R) for **sl_7 ω_3** (Gr(3,7)) is contained in
the multiset of 26's 7914 Ext polynomials (`26_data/terms_A6_w3.json`, completed by palindromicity); likewise for D_5 ω_5
(1154 members in 1630), sl_6 ω_3 (929 in 1120), D_6 ω_1 (1217 in 1624).

**Result (08:42; `27_sr_multiset.py`, log `27_logs/sr_multiset.log`): P27.5 holds** — sl_7 ω_3: all 5301 KL Ext polynomials
(41 distinct) occur in 26's multiset with sufficient multiplicity; also D_5 ω_5 (1154 in 1630), sl_6 ω_3, D_6 ω_1 and the five
small cases. (A necessary condition only: it does not identify the types.)
