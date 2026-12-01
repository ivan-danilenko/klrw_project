# 29 — The missing projectives: a rule for every indecomposable projective of the block, and D_6 ω_6

## RESUME NOTES (keep at the top; saved after every finished step)

**State at the end (2026-12-01 ≈ 01:15):** D_6 ω_6 family complete and certified (32 948, §§4, 6); Conjecture 29.A computed
in four cases (§§2.1, 4.7, 4.8); the D_6 ω_6 cover state is not whole and the cup's cover is type 32 805 (§4.9); D_6 ω_6
terms with that cover for `h ≤ 10` (§6). Nothing of mine runs. **To continue the terms:** `cd proofs/checks; python3 22_watch.py --mem-gb 8 --timeout 43200 --log
29_logs/thresh_D6_w6.log -- python3 29_thresh.py D6_w6 --family 29_data/types_D6_w6.json.gz --cover 32805 --hmax 16 --threads 4
--out 29_data/terms_D6_w6.json.gz --resume` (alone; checkpoint per level at `….partial.gz`, now at `h = 10`; levels cost
×1.3–1.5 each, §6). **The `--cover 32805` is essential** (§4.9).

Chronology (all jobs mine, one heavy job at a time, under `22_watch.py`; `26_*` files read and run only):
* 19:22 start; read README_FOR_PROVERS, RELAUNCH, 26 §§0, 1, 3, 7.1, 10, 12′, R26 G3, R26b §§6–7, 27 §5, R27 §§0–1.
  Other agent's job seen: `26_fibre.py A5_w3` (≈ 5.7 GB) — not touched.
* 19:22–19:34 job 1: `26_canon_fast.py D6_w6 --left` (outputs in `29_data`): identical to 26's file; 38 leftovers, all
  `d = 2` (§3).
* 19:36–19:46 literature (sub-agent, §1). ≈ 19:47 predictions P29.1–3 (§2). 19:49–19:53 `29_tri.py` on sl_6 ω_3, D_5 ω_5:
  V2 unit-triangular, V1 not integral, P29.3 failed (§2.1). Later: reversed / random orders also unit-triangular.
* 19:55–20:22 D_6 ω_6 `[q^0]` rounds with leading states: r1 +141, r2 +0, r3 (24 alphabet orders) +1 → 32 930 (§§4.1–4.3).
* 20:22–21:17 `29_shift.py` (level algorithm, Lemma 29.1) written, validated on sl_6 ω_3 (8 removed classes recovered
  exactly, §4.4), sped up (cached series factors, numpy column cache, screen); stopped attempts kept as
  `29_logs/shift_D6_w6_{sample_v1_stopped_slow,v1_stopped_mem,v2_stopped_slow,v3_stopped_mem}.log`.
* 21:17–23:17 shifted scans v4 (+8), r4 `[q^0]` pass (+4), r5 tail (+0), r6 middle (+6) → **32 948 at 23:17** (§4.5′);
  further speed-ups of `29_fam.py` (integral / Laurent parts separately, vectorised series), each re-validated.
* 20:58 coordinator's note on front 27: read 27 §§10–11; my labels' blocks = Lusztig's labels in both known cases (§2.1);
  27's code not run on D_6 ω_6 (estimate §7).
* 23:19 `29_cert.py` (160 new classes, (F1) to degree 2: 0 failures); 23:27 `29_f4.py` ((F1) to degree 1, (F4): hold) (§6).
* 23:28–23:36 and 01:08–01:27 terms levels 1–8 with cover 17 033 — **wrong cover, withdrawn** (§4.9; logs and data renamed
  `…WRONGCOVER…`).
* 23:36–01:05 `29_tri2.py D6_w6`: **P29.9 holds (32 948/32 948)**; labels of the 160 (§4.7).
* 01:06–01:07 `29_tri2.py A6_w3`: **P29.8 holds (7914/7914)** (§4.8).
* 01:25 found: the cover state is not whole (D_6 ω_6, E_6 ω_1, sl_8 ω_4); the cup's cover is 32 805 (§4.9). P29.10 recorded.
* 01:28–02:11 corrected terms (cover 32 805), levels 1–10: no negative coefficient, cover column = `P(OGr(6,12))` so far;
  **stopped by me at the level-10 checkpoint** (levels 11–16: 3–6 h more). Resume command in §6 and at the top.
* **02:12 finished; nothing of mine is running.**

## 0. Summary

* **D_6 ω_6: the 160 missing types were found and certified (given positivity and (S), like 26's complements).** The
  family now has **32 948 = Webster's count** classes: 22 764 whole-state classes, 10 166 integral complements (26's 10 024
  + 142 new) and 18 classes with Laurent coefficients (new). **(F1) to degree 1 and (F4) hold for all 32 948**
  (`[q^{<0}]C′ = 0`, `[q^0]C′ = I`, 715 130 arrows, connected). Type list: `checks/29_data/types_D6_w6.json.gz`. (§§3, 4, 6)
* **New fact: the D_6 ω_6 cover state `W6 6 4 3 2 1 5 4 3 2 6 4 3 5 4 6 W6` is not whole** (`[q^0]G = 2`): `Ae_{s_c} =
  P′_{17033} ⊕ P′_{32805}`, and **the projective cover of the cup is the new complement type 32 805** (label `(ν, 0, ∅)`,
  Lusztig's `1 ⊗ v_{w_0ω} ⊗ v′_{ω*}`; Prop. 29.3), not the whole class 17 033 that 26's code (and my first terms run)
  took as cover. 26's (F3) "`g_c = e_{s_c}`" and the wholeness remark after Prop. 26.13(a) fail here (§4.9); the cover
  state is not whole for E_6 ω_1 and sl_8 ω_4 either. **Terms with the right cover, `h ≤ 10`:** `1, 124, 677, 1877, 4472,
  9069, 17 080, 28 878, 44 410, 62 490, 82 639`, no negative coefficient, one parity per type, cover column = `P(OGr(6,12))(t²)`
  so far; levels 11–16 not computed (3–6 h; resume command at the top). 26's D_6 ω_6 terms run used the wrong cover (§6).
* **Why 26's completion stalled:** its candidates (≤ 2 H_loc defects, `G_ss` free of negative degrees) are too small a set —
  the 38 leftovers all have `d = 2` and can see at most 76 of the 160 (§3). Of the 160, **146 have a leading state with no
  shifted summand that simply was not a candidate**; **14 occur alone only in states where known types sit in non-zero
  degrees** (shifted summands), which Algorithm 26.9 excludes by design and the level algorithm of §4.4 handles (§§4.3, 4.7).
* **The rule.** Labels `(γ, γ′, π)` (weights `λ = ω − γ`, `λ′ = ω* − γ′`, Kostant partition `π` of `λ + λ′`); leading state
  `s = [KR word of π, repeated root blocks letter-wise divided] · W_ω · [path to λ] · W_{ω*} · [path to λ′]`; **Conjecture
  29.A: `[P′_s] = b_{U} + Σ_{earlier labels} c b`, `c ∈ ℕ[q^{±1}]`, label ↦ `U` bijective.** Theorem 29.B: given 29.A (and
  positivity, (S)) the classes follow by descending induction from Gram series alone; without 29.A the procedure is still
  sound (every output certified, Lemma 29.1) and completeness is checked by Webster's count. **29.A is computed for every
  label in four cases: sl_6 ω_3 and D_5 ω_5 (three alphabet orders), sl_7 ω_3 (7914) and D_6 ω_6 (32 948)**; in the first
  two the block `(λ, λ′)` of every label equals Lusztig's label of the canonical-basis element (front 27's data). It is
  proved nowhere; the literature gives the `U(n⁻)` part only with multiplicity `∏[m]!` (KR) and no canonical-basis
  statement for `T̃` (§§1, 5).
* **The brief's rule, as stated, fails in one point:** the "divided power of the root block" is not a projective summand
  of the KR state projective in general (`m_s/κ′` is not integral for 29 / 74 labels, §2.1); letter-wise division works.
  Root-block division makes no complement type whole (0 cases).
* The 160: 146 of them have a leading state with no shifted summand that lay outside 26's ≤ 2-defect candidates; 14 need
  the shifted recipe; 151 have multiplicity-free `π`, 7 have `π = ∅`; they are not otherwise special (§4.7).
* Predictions: P29.2, P29.8, P29.9 held; P29.10 (terms with the right cover) held for `h ≤ 10`; P29.1, P29.3, P29.4
  failed; P29.7 partly; P29.6 (stated with the wrong cover in mind) superseded by P29.10;
  see §8.

## 1. Literature: what is actually known (read by a sub-agent from the arXiv TeX sources, ≈ 19:36–19:46; numbering of the arXiv versions named)

* **[lit: Kleshchev–Ram, arXiv 0909.1984v1, Thm 7.2(ii), Lemma 6.2, Prop 8.4]** For the KLR algebra (no red strands),
  every word order on `I` gives good Lyndon words `l(β)`, one per positive root (Lemma 5.7 = Leclerc Prop 18); for a
  Kostant partition `π` the word `i_π := l(β_1)…l(β_k)` with `l(β_1) ≥ … ≥ l(β_k)` (non-increasing, repeats grouped) is the
  **lexicographically largest word of `L(π)`**, and `qdim e(i_π)L(π) = κ_{i_π} = ∏_k κ_{l(β_k)}^{n_k}[n_k]!` (graded quantum
  factorials over the repeated roots); in types A, D, E with the natural order `κ_{l(β)} = 1` (except 12 roots of E_8).
  Leclerc's recursion `l(β) = max_lex{ l(β_1)l(β_2) : β = β_1 + β_2, l(β_1) < l(β_2) }` is **[lit: Leclerc, math/0209133v3,
  Prop. 25]**. KR say nothing about projective covers or monomials with leading coefficient one.
* **[lit: Brundan–Kleshchev–McNamara, 1210.6900v4]** Root modules `Δ(α)` (Thm 3.3, `END = k[x]`), divided powers
  `Δ(α^m) := Δ(α)^{∘m}e_m` with `END(Δ(α)^{∘m}) ≅ NH_m` and `Δ(α)^{∘m} ≅ [m]!Δ(α^m)` (Lemma 3.10), standard modules,
  BGG reciprocity (Cor 3.14), `b_λ = [P(λ)]` (§4.2). **No statement that `P(π)` is a multiplicity-one summand of an
  induced divided-power projective or of `Re(i)`.** (The brief's "root-block divided power" is BKM's construction for the
  *standard* modules, not for projectives.)
* **[lit: Reineke, math/0104284 ("Quivers, desingularizations and canonical bases"), Thm 2.2, Props 5.3, 5.4]** For any
  Dynkin quiver and any directed partition of `R⁺`, every orbit `O_M` has a word with **letter-wise** divided powers
  (`ω_1 … ω_s`, `ω_t` the vertices of the support of the `t`-th part ordered compatibly with the arrows, exponents the
  dimension vector of that part of `M`) whose flag map is a resolution of `Ō_M`, an isomorphism over `O_M`; hence (Prop 5.4)
  the monomial is **`b_M + Σ_{O_N ⊂ ∂O_M} c_N b_N`, `c_N ∈ ℕ[v, v^{−1}]`** — unit leading coefficient, triangular in the
  degeneration order. (Lusztig JAMS 1990 §7 not read; cited for the same by Deng–Du.)
* **[lit: Webster, 1309.3796v3, Prop 4.39, Cor 5.23]** `K_0(T̃^λ) ≅ U^{−} ⊗ V_λ` (U^- the leftmost factor) and `T̃^λ` is
  standardly stratified (standard modules indexed by Stendhal triples / root functions, partial order: black strands
  moving left and reds moving right are "higher"; a partial order when all `λ_i` are minuscule, §8.1); the left block
  carries the full KLR algebra. **No canonical-basis statement for `T̃`** — neither there nor in 1209.0051 (Thm 8.7 /
  Cor 8.10 are cyclotomic) nor in Bao–Wang (Thm 2.12, integrable modules). Lusztig's 27.3: `Θ ∈ U^- ⊗ U^+` (via Bao–Wang
  Remark 2.1), so the corrections of `b ◇ b′` lower the first factor and raise the second (inferred; 27.3.1 not read).
* **Consequence for the brief's rule (i).** With the red strands, the brief's leading state is an extrapolation with no
  source; for the `U(n⁻)` factor, KR give the highest word and its multiplicity `∏[n_k]!` — **not 1 when a root repeats**,
  so the KR word alone is not a multiplicity-one leading state; Reineke gives multiplicity-one monomials, but with
  letter-wise divided powers and a different (quiver-adapted) word.

## 2. Predictions for step 2, recorded 2026-11-30 ≈ 19:47 (before the first run of the leading-state test, 19:49:32)

Setting. Labels `(γ, γ′, π)` as in `29_lib.py` (`λ = ω − γ`, `λ′ = ω* − γ′`, `π ⊢ β = ν − γ − γ′`). Leading state
`s(γ, γ′, π) = a(π) · W_ω · b(γ) · W_{ω*} · c(γ′)`, `b`, `c` fixed reduced minuscule paths (the lexicographically first),
`a(π)` one of
* **V1 (KR, divided):** `a = i_π` (KR word, natural order `1 < 2 < … < n` of 26's colour numbering), and the *leading vector*
  `x = m_s / κ′`, `κ′ := κ_{i_π}/F_{a}` (`κ_{i_π} = ∏[n_k]!` by KR, `F_a` the run factorials of `a`) — the `K_0` class a
  root-block divided-power idempotent would have *if* `Ae_s ≅ (Ag)^{⊕κ′}`;
* **V2 (KR, letter-wise):** `a` = `i_π` with each repeated root block `l(β)^m` replaced by `l(β)_1^m l(β)_2^m …` (each letter
  repeated `m` times, a run), `x = m_s`.
Order: blocks by `(ht γ′, γ′, ht γ, γ)` increasing (= higher blocks first), inside a block `i_π` lexicographically
decreasing. Test against the stored complete families (`26_data/canonfast_{A5_w3,D5_w5}.json.gz`), decomposing `x` exactly
(`c = C′^{−1}⟨b, x⟩`, the family being complete): *unit-triangularity* = processing labels in the order above, each `x`
contains exactly one class not used before, with coefficient exactly 1, and every other class with a non-zero coefficient
is already used.

* **P29.1 (V1).** For sl_6 ω_3 (1120 labels) and D_5 ω_5 (1630): `x` is integral (divisibility by `κ′`) and unit-triangular
  for **every** label; the labels ↔ stored classes bijectively. Confidence ~45 % (the block triangularity rests on the
  unproved canonical-basis picture for `T̃`; divisibility by `κ′` has no source).
* **P29.2 (V2).** Same for V2. Confidence ~35 %.
* **P29.3.** If unit-triangularity holds, the leading states of the 117 / 76 complement types have `G_ss` with a negative
  power of `q` in a majority of cases (i.e. the shifted summands are what Algorithm 26.9 excludes). Confidence ~60 %.

### 2.1 OUTCOMES (19:49–19:53; `checks/29_tri.py`, logs `checks/29_logs/tri_{A5_w3,D5_w5}_{V1,V2}.log`, data `29_data/tri_*.json.gz`)

Method [computed, exact over ℤ; no KLRW product]: Gram series of Lemma 26.1 by 26's C kernel; stored family (`canonfast`)
`C′` to degree 12 (checks: `[q^0]C′ = I`, symmetric — both exact); `g_T = ⟨b_T, x⟩` for every label from degree `−8`
(the lowest exponent of any (family state, leading state) pair is `−3` in both cases); `c = C′^{−1}g` by the recursion
`c_e = g_e − Σ_{k≥1} C′_k c_{e−k}`, degrees `−8 … 4`; the family is complete (Webster's count), so `c` is the exact
multiplicity vector of `x` (no unknown part). Unit-triangularity as defined in §2.

| case | variant | labels unit-triangular | label ↔ class bijection | `x` integral (palindromic, ≥ 0) | labels whose `x` has a shifted summand | support of `x` (max / mean classes) |
|---|---|---|---|---|---|---|
| sl_6 ω_3 | V1 | **1120 / 1120** | yes, 1120 | **no: 29 labels** (`m_s` not divisible by `κ′`) | 284 | 16 / 4.3 |
| sl_6 ω_3 | V2 | **1120 / 1120** | yes, 1120 | **yes, all** | 260 | 16 / 4.2 |
| D_5 ω_5 | V1 | **1630 / 1630** | yes, 1630 | **no: 74 labels** | 522 | 28 / 6.1 |
| D_5 ω_5 | V2 | **1630 / 1630** | yes, 1630 | **yes, all** | 459 | 28 / 5.9 |

* **P29.2 (V2) HOLDS** in both cases: for every label `(γ, γ′, π)` the leading state `s` (KR word with letter-wise divided
  repeated root blocks, then `W_ω`, a reduced path to `λ`, `W_{ω*}`, a reduced path to `λ′`) satisfies
  `m_s = b_{U(label)} + Σ c_T b_T`, `c_T ∈ ℕ[q^{±1}]` palindromic, every `T` with a non-zero `c_T` belonging to a label
  processed earlier (higher block, or same block and lexicographically larger KR word); label ↦ `U(label)` is a bijection
  onto the stored family.
* **P29.1 (V1) FAILS as stated** (divisibility): the new class always occurs in `m_s` with coefficient exactly
  `κ′ = κ_{i_π}/F` (consistent with KR Thm 7.2), and every other class is earlier — so the *multiplicity* part of the rule
  holds — but `m_s/κ′` is not an integral combination for 29 (sl_6 ω_3) / 74 (D_5 ω_5) labels: some earlier class occurs in
  `m_s` with a coefficient not divisible by `κ′` (e.g. `c = 1` where `κ′ = [2]`, giving the series `q − q³ + …`). So **a
  root-block divided-power idempotent `g` with `Ae_s ≅ (Ag)^{⊕κ′}` does not exist** for these labels: the brief's
  "divided power of the root block" is not a projective summand of the KR state projective in general. (BKM's divided powers
  are for the standard modules, §1.) The two variants give **the same label ↔ class map** (1120/1120, 1630/1630).
* **P29.3 FAILS:** the leading states of complement types are mostly *unshifted*: 8 of 117 (sl_6 ω_3) and 15 of 76
  (D_5 ω_5) have a shifted summand. Shifts are common for whole types instead (252 / 444).
* Labels of the complement types (V2 map): sl_6 ω_3 — 89 with `π` multiplicity-free, 27 with a repeated root, **1 with
  `π = ∅`** (`β = 0`: a complement with no `U(n⁻)` strands at all, so non-monomiality is not an f-phenomenon only);
  D_5 ω_5 — 58 multiplicity-free, 18 with a repeated root.
* **(iii) Root-block divided powers — do they make more types "whole"?** A leading vector equal to a single class exactly:
  sl_6 ω_3 V1 (KR word, root-block division in `K_0`) 163 / V2 (letter-wise) 171 of 1120 labels (repeated-root labels:
  19 / 27 of 177); D_5 ω_5 V1 128 / V2 149 of 1630 (repeated-root labels: 17 / 38 of 353). **In no case is that class a
  complement type** (0 in all four runs): root-block division (where it is even integral) produces only types that are
  already whole-state classes, and letter-wise division does slightly better. So (iii) does not reduce the complement
  problem. (Leading vectors equal to one class are *not* the same as whole states: most whole types have a non-whole
  leading state, and conversely.)
* **Comparison with front 27's canonical basis** (27 §10, computed from the quantum group alone, no KLRW input; read-only
  use of `27_data/cb_{A5_w3,D5_w5}.json.gz`, `cb_bij26_*.json`; my script `checks/29_cmp27.py`, run 21:00). 27 found that 26's
  family *is* Lusztig's canonical basis `B` of `𝕍_0` element by element in both cases; my tests above were against 26's
  family, so **my leading-state classes are 27's canonical basis elements** (vector equality, transitively). New
  information: each element of `B` carries Lusztig's label, its leading pure tensor `b ⊗ v_λ ⊗ v′_{λ′}` (27's `elabels`).
  **For every label of the rule, the block `(λ, λ′) = (ω − γ, ω* − γ′)` and `β` of my label equal 27's `(λ, λ′)` and `β` of
  the element** — sl_6 ω_3: 1120/1120 (natural and reversed order), D_5 ω_5: 1630/1630 (natural, reversed, `(3,1,5,2,4)`)
  [computed]. So the block part of the rule is exactly Lusztig's tensor-product labelling. (The `U(n⁻)` part `π` was not
  compared: 27 indexes `B(∞)_β` by its own extraction order, not by Kostant partitions.)
* What the test proves: nothing beyond the two cases (it is a finite computation using the stored families, which are
  themselves certified by explicit idempotents, 26 §§8.2, 9). It does show that **in these two cases the stored family
  could have been computed from the leading states alone** by the triangular recipe (§4), without any candidate search.

## 3. The 38 leftover candidates of the D_6 ω_6 completion [computed: D_6 ω_6, `26_canon_fast.py --left`, log `checks/29_logs/canonfast_D6_w6_left.log`]

Job 1 (19:22–19:34, 691 s, peak 1.03 GB, exit 0) reproduced round 3's run exactly: the class file
`29_data/canonfast_D6_w6_rerun.json.gz` is **identical** (as parsed JSON) to the stored `26_data/canonfast_D6_w6.json.gz`
(22 764 + 10 024 = 32 788; "DIFFERENT"; 38 active candidates left). The leftover list is `29_data/canonfast_D6_w6_left.json`.

**All 38 leftovers have `d(s) = 2` at the end** (none negative). By Lemma 26.8 (positivity + (S)) `d(s) = Σ_{U∉𝒦} c_U²`
with `c_U ∈ ℕ`, so each leftover contains **exactly two unknown types, each once, in degree 0**. Columns: `[q^0]G_ss`; `d`
after the whole classes; `d` at the end; number of whole / new (complement) classes found as degree-0 summands.

| # | state | `[q^0]G_ss` | `d` after whole | `d` final | whole summands | new summands |
|---|---|---|---|---|---|---|
| 1 | `1 2 3 2 4 5 6 W6 4 3 6 W6 4 5 6 4 3` | 4 | 2 | 2 | 2 | 0 |
| 2 | `1 3 2 4 5 6 W6 4 3 2 6 W6 4 5 6 4 3` | 4 | 2 | 2 | 2 | 0 |
| 3 | `1 3 4 5 6 W6 4 3 2 6 W6 4 5 6 4 3 2` | 4 | 2 | 2 | 2 | 0 |
| 4 | `2 1 2 3 4 5 6 W6 4 3 6 W6 4 5 6 4 3` | 4 | 2 | 2 | 2 | 0 |
| 5 | `2 3 2 1 4 5 6 W6 4 3 6 W6 4 5 6 4 3` | 4 | 2 | 2 | 2 | 0 |
| 6 | `3 2 1 2 4 5 6 W6 4 3 6 W6 4 5 6 4 3` | 4 | 2 | 2 | 2 | 0 |
| 7 | `3 2 1 4 5 6 W6 4 3 2 6 W6 4 3 4 5 6` | 7 | 2 | 2 | 5 | 0 |
| 8 | `3 2 1 4 5 6 W6 4 3 2 6 W6 4 4 3 5 6` | 4 | 2 | 2 | 2 | 0 |
| 9 | `3 2 1 4 5 6 W6 4 3 2 6 W6 4 5 4 3 6` | 10 | 3 | 2 | 7 | 1 |
| 10 | `3 2 1 4 5 6 W6 4 3 2 6 W6 4 6 4 3 5` | 9 | 3 | 2 | 6 | 1 |
| 11 | `3 2 1 5 4 6 W6 4 3 2 6 W6 4 3 5 4 6` | 7 | 2 | 2 | 5 | 0 |
| 12 | `3 2 1 5 4 6 W6 4 3 2 6 W6 4 3 6 4 5` | 17 | 3 | 2 | 14 | 1 |
| 13 | `3 2 1 5 4 6 W6 4 3 2 6 W6 4 5 6 4 3` | 9 | 3 | 2 | 6 | 1 |
| 14 | `3 2 1 5 6 W6 4 4 3 2 6 W6 4 3 5 4 6` | 5 | 2 | 2 | 3 | 0 |
| 15 | `3 2 1 5 6 W6 4 4 3 2 6 W6 4 3 6 4 5` | 8 | 2 | 2 | 6 | 0 |
| 16 | `3 2 1 5 6 W6 4 4 3 2 6 W6 4 5 6 4 3` | 4 | 2 | 2 | 2 | 0 |
| 17 | `3 2 1 6 W6 4 5 4 3 2 6 W6 4 3 5 4 6` | 13 | 3 | 2 | 10 | 1 |
| 18 | `3 2 1 6 W6 4 5 4 3 2 6 W6 4 3 6 4 5` | 9 | 2 | 2 | 7 | 0 |
| 19 | `3 2 1 6 W6 4 5 4 3 2 6 W6 4 5 6 4 3` | 10 | 3 | 2 | 7 | 1 |
| 20 | `3 2 4 5 6 W6 4 3 2 1 6 W6 4 5 6 4 3` | 4 | 2 | 2 | 2 | 0 |
| 21 | `3 4 5 6 W6 4 3 2 1 2 6 W6 4 5 6 4 3` | 4 | 2 | 2 | 2 | 0 |
| 22 | `3 4 5 6 W6 4 3 2 6 W6 4 5 6 4 3 2 1` | 4 | 2 | 2 | 2 | 0 |
| 23 | `3 4 5 6 W6 4 3 6 W6 4 5 6 4 3 2 1 2` | 4 | 2 | 2 | 2 | 0 |
| 24 | `4 3 2 1 2 3 4 5 6 W6 4 3 6 W6 4 5 6` | 4 | 2 | 2 | 2 | 0 |
| 25 | `5 4 3 2 1 2 3 4 5 6 W6 4 3 6 W6 4 6` | 4 | 2 | 2 | 2 | 0 |
| 26 | `5 4 3 2 1 6 W6 4 3 2 6 W6 4 3 4 5 6` | 16 | 3 | 2 | 13 | 1 |
| 27 | `5 4 3 2 1 6 W6 4 3 2 6 W6 4 4 3 5 6` | 8 | 2 | 2 | 6 | 0 |
| 28 | `5 4 3 2 1 6 W6 4 3 2 6 W6 4 5 4 3 6` | 9 | 2 | 2 | 7 | 0 |
| 29 | `5 4 3 2 1 6 W6 4 3 2 6 W6 4 6 4 3 5` | 17 | 3 | 2 | 14 | 1 |
| 30 | `5 6 W6 4 3 2 1 4 3 2 6 W6 4 3 5 4 6` | 11 | 3 | 2 | 8 | 1 |
| 31 | `5 6 W6 4 3 2 1 4 3 2 6 W6 4 3 6 4 5` | 16 | 3 | 2 | 13 | 1 |
| 32 | `5 6 W6 4 3 2 1 4 3 2 6 W6 4 5 6 4 3` | 7 | 2 | 2 | 5 | 0 |
| 33 | `5 6 W6 4 3 6 W6 4 5 6 4 3 2 1 2 3 4` | 4 | 2 | 2 | 2 | 0 |
| 34 | `6 W6 4 3 2 1 5 4 3 2 6 W6 4 3 4 5 6` | 11 | 3 | 2 | 8 | 1 |
| 35 | `6 W6 4 3 2 1 5 4 3 2 6 W6 4 4 3 5 6` | 5 | 2 | 2 | 3 | 0 |
| 36 | `6 W6 4 3 2 1 5 4 3 2 6 W6 4 3 5 4 6` | 13 | 3 | 2 | 10 | 1 |
| 37 | `6 W6 4 3 2 1 5 4 3 2 6 W6 4 6 4 3 5` | 7 | 2 | 2 | 5 | 0 |
| 38 | `6 W6 4 3 6 W6 4 5 6 4 3 2 1 2 3 4 5` | 4 | 2 | 2 | 2 | 0 |

(The order is the script's: by `d` final, then state.) **Consequence [proved, given Lemma 26.8's hypotheses]:** the
leftovers contain at most `2 · 38 = 76` distinct unknown types, fewer than the 160 missing; so **at least 84 missing types
occur in degree 0 of no candidate of the ≤ 2-defect, `G_ss ≥ 0` set** — the candidate set is too small, independently of
how the leftovers are split. (Pairings among leftovers: §4.1 — they do not separate their unknown summands.) Pattern visible by eye: every leftover has the segment between the reds in `{4 3 6, 4 3 2 6, 4 4 3 2 6, 4 5 4 3 2 6,
4 3 2 1 6, 4 3 2 1 2 6, 4 3 2 1 4 3 2 6, 4 3 2 1 5 4 3 2 6}` and (in 34 of 38) the segment right of `W6` ending in a
permutation of `{3, 4, 5, 6}` with `4` twice.

## 4. D_6 ω_6: completion by leading states

**Honest timing.** No prediction was recorded before the first two D_6 ω_6 runs (§4.1, 19:55 and 19:58; an omission). The
predictions P29.4–P29.6 below were recorded at ≈ 20:05, when run r3 (§4.3) had just been started; none of its output had been
read (its first attempt was stopped by me at 20:07 for memory — `29_logs/complete_D6_w6_r3_v1_stopped_mem.log`, no result —
and restarted with the candidates in blocks).

### 4.1 Rounds r1, r2 [computed: D_6 ω_6, `checks/29_complete.py`, logs `29_logs/complete_D6_w6_r{1,2}.log`, data `29_data/complete_D6_w6_r{1,2}.json.gz`]

Certificate (the same as Algorithm 26.9, i.e. **given positivity and (S)**, Lemma 26.8): for a candidate `s` with `G_ss` free of
negative degrees, `m_s = Σ_T c_T b_T` with `c_T ∈ ℕ` and `[q^0]G_ss = Σ c_T²`; `d(s) = [q^0]G_ss − Σ_{T known}([q^0]⟨b_T, m_s⟩)²`;
`d(s) = 1` ⇒ the residual is the class of a new type. Candidates: the **V2 leading states** of all 32 948 labels
(natural order), of which only **5 477 have `G_ss` free of negative degrees** (lowest exponents of `G_ss`: `0`: 5477, `−2`: 12 388,
`−4`: 8825, `−6`: 3970, `−8`: 1597, `−10`: 482, `−12`: 153, `−14`: 49, `−16`: 7). Only 3 of the 32 948 leading states are
states of 26's family (all three complement sources).

* r1 (family = 26's 32 788 classes; 80 M exact pair tests, 110 s, 1.7 GB): after the family, **134 leading states have
  `d = 1`, 15 have `d = 2`**, 5328 have `d = 0`. The loop adds **141 new classes → 32 929**; 8 candidates left, all `d = 2`.
* r2 (family = r1's 32 929; candidates = the leading states + round 3's 38 leftovers): 10 of the 38 leftovers now have
  `d = 0`, 28 still `d = 2`; with r1's 8: **36 candidates, all `d = 2`; nothing new; 19 types missing.**
* **The residual graph** (`checks/29_resgraph.py`, log `29_logs/resgraph_D6_w6_r2.log`): `[q^0]⟨r_s, r_t⟩` = number of shared
  unknown types. The 36 residuals fall into: 6 groups of 5 with pairwise value 2 (same unknown pair) and value 1 between
  groups — six pairs pairwise sharing one type, i.e. a **star**: `X + Y_1, …, X + Y_6` (7 unknown types); and four isolated
  pairs (`{0, 22}`, `{1, 21}`, `{30}`, `{35}`; 8 unknown types). All components are bipartite, so **no `ℤ`-combination of these
  residuals isolates a single type** at `q^0`; 15 of the 19 missing types are visible, 4 not at all.

### 4.2 Predictions P29.4–P29.6, recorded ≈ 20:05 (r3 started, output not read)

* **P29.4** r3 (candidates: V2 leading states for 24 alphabet orders — the natural one, its reverse, 22 random, seed 1 —
  keeping the 58 236 distinct states with `G_ss` free of negative degrees, + r2's 36 leftovers) reaches **32 948**.
  Confidence ~35 % (the star suggests that some of the 19 occur only in shifted leading states).
* **P29.5** Whatever the count, every new class `b` satisfies `⟨b, b⟩ ∈ 1 + qℕ[[q]]` and `⟨b, b_T⟩ ∈ qℕ[[q]]` for every other
  type to the degree checked ((F1)); confidence ~90 % (it is implied by the certificate if (S) holds).
* **P29.6** If 32 948 is reached: the terms run (26_thresh method) gives non-negative coefficients at every level, one parity
  per type, the cover's polynomial `1,1,1,2,2,3,3,3,3,3,3,2,2,1,1,1` at `t^0, t^2, …, t^30`
  (P26.4(iv)), and exactly one summand at `h = 0` and at `h = 30`. Confidence ~75 %.
  (The cover's polynomial is `∏_{i=1}^{5}(1 + t^{2i})`, i.e. the coefficients just listed at `t^0, t^2, …, t^30`.)

### 4.3 Round r3 — OUTCOME of P29.4 [computed: `29_logs/complete_D6_w6_r3.log`, data `29_data/complete_D6_w6_r3.json.gz`, candidates `29_data/extra_D6_w6_r3.json` from `checks/29_leadvar.py`, log `29_logs/leadvar_D6_w6_24.log`]

V2 leading states for 24 alphabet orders: 58 236 distinct states with `G_ss` free of negative degrees (+ r2's 36 leftovers);
52 787 new as candidates; 789 M exact pair tests, 878 s, 2.7 GB. After the 32 929 classes: **7 candidates with `d = 1` —
all seven contain the same unknown type — and 103 with `d = 2`.** **+1 class → 32 930; 18 missing. P29.4 FAILED.**
(A first attempt of r3 was stopped by me at 20:07 at 7.7 GB — the pair list of 52 787 candidates at once; no result,
`…_r3_v1_stopped_mem.log`; the candidates are now processed in blocks of 4000.)
Reading: unshifted states (whatever the alphabet order of the KR word) do not see the remaining 18 types alone; the
remaining types occur only in states where some *known* type sits in a non-zero degree. This is what §4.4 is for.

### 4.4 The triangular recipe with shifted summands — method and validation [computed: sl_6 ω_3, `checks/29_shift.py`, logs `29_logs/shift_validate_A5_w3.log`, `…_compare.log`]

For a candidate `s` with `lowest(G_ss) = −2K < 0`, Lemma 26.8 does not apply (summands in non-zero degrees). **Level
algorithm** (`29_shift.py`): `g_T = ⟨b_T, m_s⟩` in degrees `−K…0` for every known class; for `k = K, …, 1`:
`c_{T,−k} := [q^{−k}]g_T`, then `g ← g − Σ_V c_{V,−k} q^{−k} C′_{·V}` (columns of `C′` in degrees `1…k`, from the state series);
finally `c_{T,0} := [q^0]g_T`; `c_T` completed palindromically; residual `r = m_s − Σ_T c_T(q) b_T` (a combination of states
with Laurent coefficients); `[q^e]⟨r, r⟩` for `e ≤ 0` by the state series.
* **Lemma 29.1 [proved, given positivity and (S)].** (i) If every unknown type occurs in `m_s` only in degree 0, the `c_T`
  are the true multiplicities and `r = Σ_{U unknown} a_U b_U`, `a_U ∈ ℕ`. (ii) Whatever the extraction, if
  `[q^{<0}]⟨r, r⟩ = 0` and `[q^0]⟨r, r⟩ = 1`, then `r = ±b_U` for a type `U` not in the family; the sign is that of the first
  non-zero coefficient of `[q^{≤0}]⟨r, m_s⟩`. (iii) If `[q^{≤0}]⟨r, r⟩ = 0`, then `r = 0` in `K_0`.
  *Proof.* (i) `C′ ∈ I + qℕ[[q]]`, so the unknown part `Σ a_U C′_{TU}` of `g_T` lies in degrees `≥ 1` and the recursion is
  the triangular solve of `g = C′c` in degrees `≤ 0`. (ii) `r` is bar-invariant (`m_s`, the `b_T` and the palindromic
  `c_T` are) and an integral combination of the true classes, so Lemma 26.7 gives `r = ±b_U`; `[q^{≤0}]⟨b_T, r⟩ = 0` for every
  known `T` by construction of the `c_{T,≤0}` (the palindromic upper halves contribute only in degrees `≥ 1`), while
  `[q^0]⟨b_T, b_T⟩ = 1`, so `U` is not known; and `⟨b_U, m_s⟩ = Σ_V c_V C′_{UV}` has non-negative coefficients with a
  positive one in degree `≤ 0` (`b_U` occurs in `m_s`, with a palindromic multiplicity). (iii) If `r = Σ a_U b_U ≠ 0` with
  palindromic `a_U` of maximal exponent `K′`, the coefficient of `q^{−2K′}` in `⟨r, r⟩` is `Σ a_{U,K′}² > 0`. ∎
* **Validation (sl_6 ω_3):** the 8 complement types whose V2 leading states have a shifted summand were **removed** from
  the stored family (1112 classes left); `29_shift.py` run on all 1120 V2 leading states in label order found **exactly 8
  new classes** (all from leading states with `K = 1`, all with Laurent coefficients, all sign `+`), total **1120**; they are
  **exactly the 8 removed classes** (`29_cmpcls.py`: `[q^0]` pairing matrix a permutation matrix, `⟨a − b, a − b⟩ = 0` in
  degrees `−6…2` for each matched pair). A first version that did not feed classes with Laurent coefficients back into the
  family found 49 "new" classes — each one certified by (ii), i.e. **no false class, but duplicates** (`…_v1_bugs.log`); fixed.

### 4.5 Prediction P29.7, recorded ≈ 20:27 (before the run, started 20:27:27)

* **P29.7** `29_shift.py` on the 27 471 shifted V2 leading states of D_6 ω_6 (natural order, label order, `K ≤ 8`), starting
  from r3's 32 930 classes, finds **exactly 18** new classes, each certified by Lemma 29.1(ii), total **32 948**; and no
  candidate ends with a residual of norm ≠ 0, 1 at `q^{≤0}` that is not explained by a later new class. Confidence ~55 %
  (unit-triangularity was only tested in two smaller cases; the extraction is exact only if every higher label is known
  when its leading state is processed, which label order guarantees *if* 29.A holds).

### 4.5′ OUTCOME: the remaining 18 — the D_6 ω_6 family is complete [computed: D_6 ω_6; logs `29_logs/shift_D6_w6_{v3_stopped_mem,v4_paused_15000,r5,r6}.log`, `complete_D6_w6_r4.log`; data `29_data/types_D6_w6.json.gz`]

| round | method | candidates | new | total |
|---|---|---|---|---|
| v3 / v4 | shifted recipe (§4.4), V2 leading states in label order, candidates 0 – 15 000 | 15 000 (0 – 12 999 all residual 0) | **8** (candidates 13 323, 13 894, 14 138, 14 342, 14 367, 14 414, 14 544, 14 824; `K = 1,1,1,2,2,2,1,1`) | 32 938 |
| r4 | `[q^0]` completion (Lemma 26.8), r3's 103 `d = 2` leftovers + unshifted leading states | 46 with `d > 0` (44 with `d = 1`) | **4** | 32 942 |
| r5 | shifted recipe, the 978 labels with `|γ′| ≥ 7` (out of order, to test the guess that the rest sits there) | 978 | 0 (guess wrong) | 32 942 |
| r6 | shifted recipe, candidates 15 000 – 26 492 with `|γ′| ≤ 6`, label order | 11 493 | **6** (all `K = 1`) | **32 948 = Webster's count** |

* **Every one of the 18 is certified by Lemma 29.1(ii)** (norm `1 + qℤ[[q]]` at `q^{≤0}`, sign `+` in every case) or, for
  r4's four, by Lemma 26.8; all 18 have Laurent coefficients (they subtract known classes in non-zero degrees, or a class
  that does). **No candidate in any shifted run ended with a residual that was neither 0 nor certified** (0 such lines in
  the six logs).
* **The labels of the leading states that produced the 14 shifted classes** (label order position, `(γ, γ′)`): v4 — eight
  labels in the blocks `(000101|000111|001101|001111|001211, 000001)`; r6 — `(001211, γ′)` with `γ′ = 000101, 000111,
  011101, 011111, 111101, 111111`. Common feature: **`γ = 001211 = α_3+2α_4+α_5+α_6`** or a prefix of it in eleven of
  fourteen, i.e. `λ` is reached from `ω_6` by the path `6 4 3 5 4` — the first place in the crystal of the half-spin module
  where a colour (4) occurs twice in the path — and the right-hand path `c_{γ′}` starts `6 4` (`|γ′| ≥ 1`). (These are the
  labels at which the residual appeared; that the residual is the type of *that* label is Theorem 29.B's induction,
  which needs 29.A — tested in §4.7.)
* **P29.7 — partly held.** Predicted: the shifted recipe alone, in label order, finds exactly the 18, every residual
  certified. Outcome: the count was reached and every residual was 0 or certified (as predicted), but the 18 came from
  the shifted scan (14) *and* a `[q^0]` pass (4) run in between to save time; the scan was not run strictly in label
  order (paused, tail first). Whether the scan alone in strict order would have found all 18 was not tested.

### 4.6 Predictions P29.8, P29.9, recorded ≈ 20:45 (before either run)

* **P29.8** `29_tri2.py A6_w3` (sl_7 ω_3) against the stored family `26_data/canonfast_A6_w3.json.gz` (6636 whole + 1278
  complements — itself correct only given (S), 26 §10.2): V2 (natural order) is unit-triangular for **all 7914** labels.
  Confidence ~70 %.
* **P29.9** `29_tri2.py D6_w6` against the completed D_6 ω_6 family (if 32 948 is reached): unit-triangular for **all
  32 948** labels, and the residual-norm sample check finds no incomplete decomposition. Confidence ~60 %.

### 4.7 OUTCOME of P29.9 — the rule on D_6 ω_6, and the labels of the 160 [computed: D_6 ω_6, `checks/29_tri2.py`, log `29_logs/tri2_D6_w6.log` (5352 s, 5.5 GB), data `29_data/tri2_D6_w6.json.gz`; `29_labels160.py`, log `29_logs/labels160_D6_w6.log`, data `29_data/labels160_D6_w6.json`]

* **P29.9 HOLDS: the V2 leading states (natural order) are unit-triangular for all 32 948 labels of D_6 ω_6** against the
  completed family: processing the labels in the order `◁`, each `m_{s(L)}` contains exactly one class not used by an
  earlier label, with coefficient exactly 1, and every other class with a non-zero coefficient belongs to an earlier
  label; label ↦ class is a bijection onto the 32 948 classes. The decomposition is complete (residual norm `0` at `q^{≤0}`)
  at all 340 sampled labels (every 97th). Shifted summands occur in 27 471 of the leading states (whole types: 19 109 of
  22 764; 26's complements: 8349 of 10 024 + new; Laurent types: 13 of 18). So Conjecture 29.A is now **computed in three
  cases** (sl_6 ω_3, D_5 ω_5, D_6 ω_6), and Theorem 29.B would have produced the D_6 ω_6 family from the leading states
  alone, in one pass, with no candidate search.
* **The labels of the 160 types missed by Algorithm 26.9′** (`labels160_D6_w6.json`):
  * their leading states have `G_ss` free of negative degrees in **146** cases (`K = 0`), `K = 1` in 11, `K = 2` in 3 — so
    for 146 of the 160 the obstacle was only that the state lies outside the ≤ 2-defect candidate set; 14 genuinely need the
    shifted recipe;
  * `π` is multiplicity-free in 151 (a root repeated twice in 2), **`π = ∅` (`β = 0`, no `U(n⁻)` strands) in 7**; parts
    0–7; the largest root of `π` has height 4–5 in 87 cases;
  * 90 of the 462 blocks contain one; `γ = 0` (left red reaches `λ = ω`) in 58, then `γ = 000111` (23), `011101` (16),
    `111101` (16), `001101` (9), `001211` (8); `γ′` most often `000001` (24), `000000` (18), `001101` (18), `011101` (14);
  * nothing singles them out among their neighbours: in the same blocks 26's complements and whole types are far more
    numerous (e.g. `γ = 0`: 58 new vs 4215 of 26's complements vs 6685 whole); **the 160 are not a structurally special class
    — they are the complement types whose good source states were not among 26's candidates.**

### 4.8 OUTCOME of P29.8 — sl_7 ω_3 [computed: `29_tri2.py A6_w3`, log `29_logs/tri2_A6_w3.log`, data `29_data/tri2_A6_w3.json.gz`]

**P29.8 HOLDS:** against 26's stored sl_7 ω_3 family (6636 whole + 1278 complements; correct given (S), 26 §10.2) the V2
leading states are unit-triangular for **all 7914 labels**, decomposition complete at all 194 sampled labels (24 s,
0.2 GB). Leading states with shifted summands: 3480 of 6636 whole types, 422 of 1278 complement types.

### 4.9 FINDING: the D_6 ω_6 cover state is not whole; the projective cover of the cup is a complement type [computed + proved, see below]

* `s_c = W6 6 4 3 2 1 5 4 3 2 6 4 3 5 4 6 W6` (26_terms.cover_state; any linear extension of the heap gives an isomorphic
  `Ae_s`) has **`[q^0]G_{s_cs_c} = 2`**, lowest exponent 0 (C kernel and brute force over all 3456 bijections, `26_whole.g0`):
  **`Ae_{s_c}` is not indecomposable** — the first case where this happens (sl_6 ω_3, D_5 ω_5: whole, `[q^0] = 1`).
  Decomposition (`[q^0]` against the completed family): **`m_{s_c} = b_{17033} + b_{32805}`**, 17 033 a whole-state class,
  **32 805 one of the 160 new types** (found in r1). Labels (§4.7): 32 805 has label `(γ = ν, γ′ = 0, π = ∅)`, i.e. Lusztig's
  label `1 ⊗ v_{w_0ω} ⊗ v′_{ω*}` (27 §5.1: where `[L]` has its constant term); 17 033 has label `(011212, 000000, π ≠ ∅)`.
* **Proposition 29.3 [proved, given (F3)-as-used (`L` is a quotient of `Ae_{s_c}`, KIHRT Lemma 7.3 as read by R26b), the
  fact that the cup is a module over the cyclotomic quotient (so `e_tL = 0` for every state `t` with a black strand left of
  `W_ω`; KIHRT), positivity, and the computed decompositions]:** *the projective cover of the cup `L` in D_6 ω_6 is `P′_{32805}`.*
  *Proof.* `Ae_{s_c} ≅ P′_{17033} ⊕ P′_{32805}` (both in degree 0, `G_{s_cs_c}` free of negative degrees, Lemma 26.8), so `L`, a
  quotient, is `L_{17033}` or `L_{32805}`. The leading state `t = 4 6 5 3 2 3 4 1 W6 6 4 3 2 5 4 6 W6` of 17 033's label contains
  `b_{17033}` with coefficient 1 (§4.7), so `e_tL_{17033} ≠ 0`; `t` has black strands left of `W6`, so `e_tL = 0`. ∎
  Check: `Ext²(L, L) = #arrows(c) − [q^2]C′_cc` (from (26.6) at `h = 2`): **`124 − 123 = 1` for `c = 32 805`** (= `b_2(OGr(6,12))`),
  `20 − 13 = 7` for 17 033.
* **The same happens in all three threshold cases** (one self-pairing each, `29_logs/cover_wholeness.log`): the cover state
  has `[q^0]G = 2` for **D_6 ω_6, E_6 ω_1 (`W1 1 3 4 2 5 4 3 1 6 5 4 2 3 4 5 6 W6`) and sl_8 ω_4 (`W4 4 3 2 1 5 4 3 2 6 5 4 3 7 6 5 4
  W4`)**, and `= 1` (whole) in sl_4 ω_2, D_4 ω_1, sl_5 ω_2, sl_6 ω_2, D_5 ω_1, D_6 ω_1, sl_6 ω_3, sl_7 ω_3, D_5 ω_5. So any
  terms computation for E_6 ω_1 or sl_8 ω_4 must also take as cover the summand with label `(ν, 0, ∅)` (or the summand
  whose simple vanishes on states with strands left of the first red), not "the whole class isomorphic to the cover state"
  (there is none that is the cover).
* **Consequences.** (1) 26's terms run for D_6 ω_6 (`26_logs/thresh_D6_w6.log`) **and my first terms run (levels 1–8) used
  the wrong cover 17 033** (both pick "the whole class isomorphic to the cover state", which presupposes that the cover state
  is whole): those numbers (`1, 20, 229, …, 456 519`) are the column of `L_{17033}`, **not** the cup's; kept as
  `29_logs/thresh_D6_w6_part{1,2,3}_*_WRONGCOVER*.log`, `29_data/terms_D6_w6*_WRONGCOVER17033*`, and withdrawn. (2) 26's
  (F3) "`g_c = e_{s_c}`" and the remark after Prop. 26.13(a) ("`Ae_{s_c}` indecomposable … in all computed cases") **fail for
  D_6 ω_6**; Theorem 26.12 needs (F3) in the form "`c ∈ 𝒯` with `L` a quotient of `P′_c`" — which Prop. 29.3 supplies here
  with an explicit complement idempotent unavailable (the class is known, the idempotent `g_{s_c} − ε_{17033}` is not built).
  Front 26 / its referee should be told (I did not edit any `26_*` file).

### 4.10 Prediction P29.10, recorded ≈ 01:30 (before the corrected terms run)

`29_thresh.py D6_w6 --cover 32805 --hmax 16`: no negative coefficient at any level; one parity per type; **cover column
`E_{32805}` = `1, 1, 1, 2, 2, 3, 3, 3` at `h = 0, 2, …, 14`** and `3` at `h = 16` (the `t^{2k}` coefficients of
`∏_{i=1}^{5}(1+t^{2i})`); `E_{14} = E_{16}` type by type (palindromic about `t^{15}`), so that the palindromic completion has
exactly one summand at `h = 30`. Confidence ~80 %.

## 5. The rule (statement and status)

**Definition 29.2 (labels, leading states, order).** `g` simply laced, `ω` minuscule, `ν = ω + ω*` the content of the block.
A *label* is `L = (γ, γ′, π)`: `λ = ω − γ` a weight of `V(ω)`, `λ′ = ω* − γ′` a weight of `V(ω*)`, `β := ν − γ − γ′ ∈ Q⁺`
(`= λ + λ′`), `π` a Kostant partition of `β`. There are `Σ_{γ,γ′} P(β) = dim(U(n⁻) ⊗ V(ω) ⊗ V(ω*))_0` labels [proved: PBW,
`dim U(n⁻)_{−β} = P(β)`, and the weight spaces of minuscule modules are 1-dimensional; computed equal to Webster's numbers
in six cases, `29_lib.py`]. Fix a total order on `I` (the "alphabet"); `l(β)` = the good Lyndon word of the root `β` (Leclerc
Prop. 25 recursion). The **leading state** is
`s(L) := a_π · W_ω · b_γ · W_{ω*} · c_{γ′}`,
* `a_π` = the KR word of `π` (the good Lyndon words of its roots in non-increasing lexicographic order) in which every
  repeated block `l(β)^m` is replaced by `l(β)_1^m l(β)_2^m ⋯` (each letter `m` times in a row — a run, hence a divided
  power `F^{(m)}` in the state idempotent); for multiplicity-free `π` this is KR's highest word itself;
* `b_γ` a reduced path from `ω` to `ω − γ` in the crystal of `V(ω)`, `c_{γ′}` one from `ω*` to `ω* − γ′` (any choice: all are
  commutation-equivalent, minuscule elements being fully commutative, and so give isomorphic `Ae_s`).
The **order** `◁` on labels: `(|γ′|, γ′, |γ|, γ)` increasing (first the blocks in which the black strands sit furthest
left — Webster's "higher" strata), inside a block the KR word lexicographically decreasing.

**Conjecture 29.A (unit-triangularity)** [computed for every label in sl_6 ω_3, D_5 ω_5 (natural, reversed and one
random order), sl_7 ω_3 and D_6 ω_6 (natural order); §§2.1, 4.7, 4.8]. For every such case and every alphabet order,
`[P′_{s(L)}] = b_{U(L)} + Σ_{L′ ◁ L} c_{L L′}(q) b_{U(L′)}`, `c_{LL′} ∈ ℕ[q^{±1}]` palindromic, and `L ↦ U(L)` is a bijection
from the labels onto the indecomposable graded projectives (up to shift).

**Theorem 29.B (the recipe) [proved, given positivity (24 Thm 24.2) and (S); and given 29.A for the case at hand].**
Process the labels in the order `◁`; at each label decompose `m_{s(L)}` against the classes already found by the level
algorithm of §4.4 and take the residual. Then every residual is the class of an indecomposable projective, the residual at
`L` is `b_{U(L)}`, and after the last label the list is complete. Everything is computed from the Gram series of Lemma 26.1
alone (no candidate search, no KLRW product).
*Proof.* Induction along `◁`: when `L` is reached, `b_{U(L′)}` is known for every `L′ ◁ L`, so by 29.A the only unknown
summand of `P′_{s(L)}` is `P′_{U(L)}`, once, in degree 0; Lemma 29.1(i) gives residual `= b_{U(L)}`, Lemma 29.1(ii)
certifies it. Bijectivity gives completeness. ∎
**Soundness without 29.A [proved, given positivity and (S)]:** whatever the leading states do, every class the procedure
outputs carries the certificate of Lemma 29.1(ii), so it *is* the class of an indecomposable projective not found before;
if 29.A fails at some label, this is detected (the residual there is not of norm `1 + qℤ[[q]]`), and completeness is
checked at the end by Webster's count (F2). So the procedure is a **certifying algorithm**; it is a terminating algorithm
exactly where 29.A holds.

**What the literature gives, and what not.**
* *The `U(n⁻)` factor alone (no red strands)* [lit: KR Thm 7.2(ii), Lemma 6.2]: for the **plain** KR word, `[Re(i_π)] =
  κ_π b_π + Σ_{i_σ > i_π} (…) b_σ` with `κ_π = ∏[m_β]!` — triangular in the lexicographic order of good words, but **not
  unit** for repeated roots. That the letter-wise divided word has coefficient exactly 1 is **not** in KR, BKM or
  McNamara (BKM's divided powers live on the standard modules); Reineke's monomials [lit: math/0104284 Thm 2.2, Prop. 5.4]
  are unit-triangular, but they are quiver-adapted words, not KR words. So even for KLR algebras, 29.A's `U(n⁻)` part is
  computed, not cited.
* *The red strands:* the block order is what Lusztig's tensor-product canonical basis would give (corrections of
  `b ◇ v_λ ◇ v′_{λ′}` raise the right-hand factors, §1) **if** `[P′_T]` were that canonical basis for `T̃` — exactly the gap
  E2 of R27 (no source covers the non-cyclotomic algebra). Webster's standard stratification of `T̃` [lit: 1309.3796
  Cor. 5.23] is consistent with the order (black strands moving left = higher) but does not by itself give coefficient 1.
* So: **29.A is a conjecture**, proved nowhere; Theorem 29.B turns it into a complete recipe, and the certificate makes every
  output trustworthy independently of it.

## 6. D_6 ω_6: certification of the 32 948 classes, and the terms as far as computed

**What is certified, and how** [computed: D_6 ω_6; scripts `29_cert.py`, `29_f4.py`, `29_thresh.py`; logs `29_logs/cert_D6_w6.log`,
`f4_D6_w6.log`, `thresh_D6_w6_part1_levels1-6.log`]:
* **(F2) count:** 22 764 whole-state classes (26 §1.4) + 10 166 integral complements + 18 classes with Laurent coefficients
  = **32 948 = `dim(U(n⁻) ⊗ V(ω_6) ⊗ V(ω_6))_0`** (Webster; 26 §1.4; = `Σ_{γ,γ′} P(β)`, `29_lib.py`).
* **Every class is the class of an indecomposable projective, given positivity and (S):** whole classes by Prop. 26.2;
  26's 10 024 complements and r1/r3/r4's 146 by Lemma 26.8 / Algorithm 26.9 (`d(s) = 1`); the 14 shifted-scan classes by
  Lemma 29.1(ii). Distinctness: `[q^0]C′ = I` below.
* **(F1) to degree 1 and (F4) for the whole family** (`29_f4.py`, all `32 948²` pairs, exact): `[q^{−2}]C′ = [q^{−1}]C′ = 0`,
  **`[q^0]C′ = I`**, `[q^1]C′` symmetric, entries 0/1, 715 130 ordered arrows, **arrow quiver connected**. For the 160 new
  classes also degrees `−4 … 2` (`29_cert.py`): 160/160 rows correct.
* Hence, **given (S)**, Theorem 26.12(a)–(c) applies to this family: it is a complete irredundant set of indecomposable
  projectives up to shift, the minimal resolution of the cup is linear in its normalisation, and its terms are
  `E_U(t) = [C′(−t)^{−1}]_{U,c}`. Without (S) the identification of the 10 166 + 18 non-whole classes rests on (S) exactly as
  for sl_7 ω_3 (26 §10.2; R26b §6(iii)): explicit idempotents would remove it, not attempted (klrw products, out of scope).
* **Terms, levels `h ≤ 10`** (`29_thresh.py`, the 26_thresh method generalised to Laurent classes; **cover type 32 805**,
  Prop. 29.3; log `29_logs/thresh_D6_w6_cover32805_levels1-10.log`, 43 min, ≤ 1.06 GB; data
  `29_data/terms_D6_w6.json.gz.partial.gz`, Ext coefficients of every type for `h ≤ 10`): totals by `h = 0 … 10`:
  **`1, 124, 677, 1877, 4472, 9069, 17 080, 28 878, 44 410, 62 490, 82 639`** (251 717 summands so far); **no negative
  coefficient; one parity of `h` per type; cover column `1, 0, 1, 0, 1, 0, 2, 0, 2, 0, 3` = the coefficients `1, 1, 1, 2, 2, 3`
  of `P(OGr(6,12))(t²) = ∏_{i=1}^{5}(1+t^{2i})`** — P29.10 holds as far as computed. 28 471 of the 32 948 types occur by
  `h = 10`, among them 106 of the 160 new ones. **Stopped by me at the level-10 checkpoint** (level costs 0 … 841 s,
  growing ×1.3–1.5 per level; levels 11–16 estimated 3–6 h more). Not tested: `E_{14} = E_{16}` (palindromicity), the
  totals, the single summand at `h = 30`. **Resume:** `cd proofs/checks; python3 22_watch.py --mem-gb 8 --timeout 43200
  --log 29_logs/thresh_D6_w6.log -- python3 29_thresh.py D6_w6 --family 29_data/types_D6_w6.json.gz --cover 32805 --hmax 16
  --threads 4 --out 29_data/terms_D6_w6.json.gz --resume`.
  (The first run with the wrong cover 17 033, `1, 20, 229, 2512, 14 712, 48 950, 124 247, 258 540, 456 519`, is withdrawn,
  §4.9; its cover column `1, 0, 7, 0, 31, …` is what exposed the error.)
* **Against 26's P26.4 (§10.0) for D_6 ω_6:** types `32 948` ✓; the number of non-whole types is `10 184` as predicted ✓
  (but not all from ≤ 2-defect candidates — that part failed, §3); (i) no negative Ext coefficient — ✓ at the computed levels;
  (ii) one parity per type ✓ at the computed levels; (iv) cover column `= P(OGr(6,12))(t²)` ✓ at the computed levels;
  (iii) palindromicity and (v) Schubert types: only if `h ≤ 16` is reached (see the terms bullet).
* Stored: the type list `29_data/types_D6_w6.json.gz` (26's canonfast format + `new_laurent`: combinations of states with
  Laurent coefficients), arrows `29_data/arrows_D6_w6.json`, terms `29_data/terms_D6_w6.json.gz` (per type, `h ≤ 16`; the
  checkpoint `….partial.gz` while running).

## 7. Cost estimates for E_6 ω_1 and sl_8 ω_4 (nothing run)

Sizes (26 §1.4): E_6 ω_1 50 604 simples, 40 051 whole classes (deficit 10 553), 16 + 2 strands; sl_8 ω_4 97 301 simples,
64 598 whole classes (deficit 32 703), 16 + 2 strands; D_6 ω_6: 32 948, 22 764, 15 + 2. One more black strand roughly doubles
the kernel's mask space (`2^L`), and pair counts scale like the square of the number of types: factors ≈ 2–4 per pair and
`(50 604/32 948)² ≈ 2.4`, `(97 301/32 948)² ≈ 8.7`. Measured D_6 ω_6 costs of this front (one job at a time, 2–4 threads):
26's Algorithm 26.9′ 12 min / 1.1 GB; leading states without shifts + `[q^0]` test 2 min / 1.7 GB; 24 alphabet orders 15 min /
2.7 GB; the shifted recipe on the 27 471 shifted leading states ≈ 2 h in total over several runs (≤ 5.9 GB before the
memory fixes, ≤ 1.9 GB after); (F1)/(F4) 7 min / 1.9 GB; the unit-triangularity test of all 32 948 labels 89 min / 5.5 GB;
terms levels 1–8 see §6. Estimates (order of magnitude, not measured):
| step | E_6 ω_1 | sl_8 ω_4 |
|---|---|---|
| 26.9′ completion (≤ 2-defect candidates) | 0.5–1.5 h, 2–4 GB | 2–6 h, 6–12 GB (above the 8 GB cap: needs blocking) |
| leading states, unshifted + shifted recipe | 2–5 h, 4–8 GB | 8–20 h, column cache > 8 GB unless trimmed |
| (F1)/(F4) (`29_f4.py`) | 0.5–1 h | 2–4 h |
| terms (`29_thresh.py`, levels ≤ N + 1 = 17) | ≈ 2.5–5 × the D_6 ω_6 run (§6) | ≈ 10–30 × the D_6 ω_6 run |
Front 27's canonical-basis code (`27_cb_run.py`, dense `Ψ` matrix at 28 points mod p): measured 2.2 GB / 138 s (1120
elements) and 4.5 GB / 319 s (1630) — memory ∝ `n²`, time ≈ `n³`; for D_6 ω_6 (`n` = 32 948) that is ≈ 400 × 4.5 GB ≈ 1.8 TB
and ≈ 8000 × 319 s ≈ a month: **not feasible as written** (it would need the weight-block / sparse structure of `Ψ`); I did
not run it.

## 8. Status

**Proved** (full arguments above; standing facts: basis theorem, positivity 24 Thm 24.2, (S) where said):
* Lemma 29.1 (level algorithm, residual certificate, sign, `r = 0` criterion) — given positivity and (S) for (i), (ii).
* Theorem 29.B — given positivity, (S) and Conjecture 29.A for the case; and the soundness statement without 29.A.
* The consequences in §3 (at least 84 of the 160 types occur in degree 0 of no ≤ 2-defect candidate) — given Lemma 26.8.
* Proposition 29.3: the projective cover of the D_6 ω_6 cup is the complement type 32 805, not the whole class 17 033 —
  given (F3) as used by 26, the cyclotomic vanishing of `L`, positivity and the computed decompositions (§4.9).

**Found wrong elsewhere (reported, not edited):** 26's (F3) in the form "`g_c = e_{s_c}`" and the remark after Prop.
26.13(a) that `Ae_{s_c}` is indecomposable in all computed cases: false for D_6 ω_6, and the cover state is not whole for
E_6 ω_1 and sl_8 ω_4 either (§4.9); 26's D_6 ω_6 terms run (and my first one) used the wrong cover column.

**From the literature** [lit, read by the sub-agent in the arXiv sources]: KR Thm 7.2(ii), Lemma 6.2, Prop. 8.4 (highest words,
multiplicity `∏[n_k]!`); Leclerc Prop. 25 (good Lyndon words); BKM Lemma 3.10, Thm 3.11 (divided powers of *standard*
modules); Reineke math/0104284 Thm 2.2, Prop. 5.4 (unit-triangular monomials, quiver-adapted); Webster 1309.3796 Prop. 4.39,
Cor. 5.23 (`K_0(T̃)`, standard stratification). **No source for the leading-state rule with red strands, nor for the
canonical-basis identification of `T̃`'s projectives** (also front 27 §10.8).

**Computed** (exact; no KLRW product; all through 26's kernel of Lemma 26.1):
* Conjecture 29.A (unit-triangularity of the V2 leading states): sl_6 ω_3 (1120/1120, natural and reversed order), D_5 ω_5
  (1630/1630, three orders), against families certified by explicit idempotents (26) and equal to Lusztig's canonical
  basis (27 §10); the block `(λ, λ′)` of every label = Lusztig's label of the element (27's data). **sl_7 ω_3: 7914/7914**
  (against 26's family, itself given (S)); **D_6 ω_6: 32 948/32 948** (against the completed family, given (S)).
* D_6 ω_6: **the 160 missing types, found and certified given (S)** (§§4, 6): count = Webster's, (F1) to degree 1 and (F4)
  for the whole family, (F1) to degree 2 for the 160; terms with the correct cover: §6.
* V1 (root-block division) is not integral for 29 / 74 labels; letter-wise V2 is (§2.1).

**Conjectured:** 29.A in general; that the 160 D_6 ω_6 classes are Lusztig's canonical-basis elements (front 27's
equality holds in seven smaller cases; not computed here, 27's code does not scale, §7).

**Failed predictions (as prominent as the successes):** P29.1 (V1: divisibility by `κ′` fails); P29.3 (leading states of
complement types are mostly *unshifted*: 8/117, 15/76); P29.4 (24 alphabet orders of unshifted leading states do not
finish D_6 ω_6: +1 only); P29.7 only partly (the count was reached, but with a `[q^0]` pass in between and not strictly in
label order); my guess that the last types sit at `|γ′| ≥ 7` (r5: nothing there). P26.4 for D_6 ω_6 remains failed as
a statement about 26's candidate set (its first bullet); the family is now complete by a different method.

**Not checked / not done:** the D_6 ω_6 terms for `h = 11 … 16` (hence palindromicity, the totals and the single summand at
`h = 30` — P29.6 / P29.10 held only as far as `h ≤ 10`); an explicit idempotent for the cup's cover type 32 805
(`g_{s_c} − ε_{17033}`), which (F3) in 26's form would want; explicit idempotents for the 10 166 + 18 non-whole D_6 ω_6 types (would remove (S); klrw products);
the comparison of my `π` labels with 27's `B(∞)` indexing; any
proof of 29.A; E_6 ω_1, sl_8 ω_4 (estimates only, §7).

## 9. Scripts and data (all `checks/29_*`; nothing of `26_*` edited; `26_*` modules imported read-only: `26_whole`, `26_kern` (C kernel), `26_terms`, `26_isocount`, `26_canon_dfs`)

| script | what | validated on |
|---|---|---|
| `29_lib.py` | root data, Kostant partitions, minuscule paths, labels, good Lyndon words (any alphabet order), KR words, V1/V2 leading states, the order `◁` | label count = Webster's in 6 cases; Lyndon words of A_5 (natural/reversed) by hand |
| `29_tri.py` | dense unit-triangularity test against a complete stored family (small cases) | §2.1 |
| `29_tri2.py` | the same test at scale (level algorithm, `29_shift.Shift`), + sampled residual-norm check | D_5 ω_5: identical to `29_tri.py` |
| `29_fam.py` | families of classes with Laurent coefficients; exact pairings `[q^e]⟨b_T, m_s⟩` at scale (cached series factors, checked = `26_whole.Sseries`) | through the scripts below |
| `29_complete.py` | Algorithm 26.9 with leading states (+ extra candidates) as candidates, `[q^0]` certificate (Lemma 26.8) | D_6 ω_6 runs §4 |
| `29_leadvar.py` | V2 leading states for several alphabet orders, unshifted ones kept | — |
| `29_resgraph.py` | `[q^0]` Gram of `d = 2` residuals (graph of unknown types) | — |
| `29_shift.py` | the level algorithm / residual / norm certificate (Lemma 29.1) for shifted candidates | sl_6 ω_3: 8 removed classes recovered exactly (`29_cmpcls.py`), norm = direct state-pair norm |
| `29_cmpcls.py` | compare two lists of classes by the full pairing | — |
| `29_cert.py` | (F1) rows of new classes against the whole family, degrees `−4…2` | — |
| `29_f4.py` | (F1) to degree 1 and (F4) for a whole family (Laurent columns separately) | sl_6 ω_3: 13 772 arrows = 26's, both families |
| `29_cmp27.py` | my labels vs front 27's canonical-basis labels (read-only use of `27_data`) | — |
| `29_labels160.py` | labels of the types beyond index `n0` from a `29_tri2.py` output | — |
| `29_thresh.py` | terms (26.6) for families with Laurent classes (generalises `26_thresh.py`) | sl_6 ω_3: Ext multiset = 26's (integral and Laurent families) |

Data (`checks/29_data/`): **`types_D6_w6.json.gz` — the complete D_6 ω_6 type list** (26's canonfast format: `whole`,
`new` = integral combinations, plus `new_laurent` = combinations with Laurent coefficients `{exponent: coefficient}`);
**`terms_D6_w6.json.gz`(`.partial.gz`)** — Ext coefficients of every type for the computed levels; `arrows_D6_w6.json`
(`[q^1]C′`); `cert_D6_w6.json`; `tri2_D6_w6.json.gz`, `tri2_A6_w3.json.gz` (label → type and the decomposition of every
leading state); `labels160_D6_w6.json`; `canonfast_D6_w6_left.json` (the 38 leftovers); `canonfast_D6_w6_rerun.json.gz`
(= 26's file); `tri_*.json.gz` (small cases); `complete_D6_w6_r{1,2,3,4}.json.gz`, `shift_D6_w6_ck15000.json.gz`,
`shift_D6_w6_r{5,6}.json.gz`, `shift_D6_w6_r6_ck500.json.gz` (intermediate families); `extra_D6_w6_r3.json`,
`left_D6_w6_r3.json`, `leadvar_D6_w6_24.json`, `shifted_lead_D6_w6{,_tail7,_mid}.json` (candidate lists);
`resgraph_D6_w6_r{2,3}.json`; `shift_validate_A5_w3.json.gz`. Logs in `checks/29_logs/`.
