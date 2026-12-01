# 27 — A formula for the terms of the minimal resolution of the cup

## REVISION NOTES (after R29 §6, P-27.1; R29 fixer, 2026-12-01; changed text marked "[after R29]")

R29 (on front 29) found that `Ae_{s_c}` is not indecomposable at D_6 ω_6, E_6 ω_1, sl_8 ω_4. Two marked edits in §5.1′, no
other change: Theorem 27.1(I)'s hypothesis "26 (F3)" now names the only clause used ("`L` is a quotient of `Ae_{s_c}`", KIHRT
Lemma 7.3); in (b) Step 2 the false and unused clause "and `Ae_{s_c}` has simple head `L`" is replaced by "`L` is the pull-back
of `L_co`, both being the unique simple killed by `Γ_+ + Γ_−` (24 Prop. 24.1; 25 §2.6 step 3(e))". **Theorem 27.1(I) is
unaffected** (R29 §§3.2–3.3).

## REVISION NOTES (after R27, the referee report `R27_referee.md`; fixer = round 2, 2026-11-30 from 20:15; changed text marked "[after R27]")

**Outcome of the new test (Part B).** Lusztig's canonical basis of `𝕍_0 = (U(n⁻) ⊗ V(ω) ⊗ V(ω*))_0` was computed from the
quantum group alone (new code `checks/27_cb_*.py`, validated element by element against R27's `R27_cb.py` in three cases)
for **sl_6 ω_3 (1120 elements) and D_5 ω_5 (1630)** — the first cases with complements — and for sl_6 ω_2, D_5 ω_1. With
predictions recorded before the runs (§10.3, §10.5): **(II) held in full** — front 26's 1120 / 1630 classes, including all
117 / 76 complements, are exactly the canonical basis (vector equality in `𝕍_0`, forced bijection); the coefficients of `[L]`
are 26's Ext and the multiplicities of the stored minimal resolutions type by type; the Euler-form Gram matrix equals 26's
`C′` (at 3 points); exactly 117 / 76 elements are non-monomial, namely the complements. §10.

**Repairs (all twelve applied; none declined):**
* **E1** (mislabelled evidence) — §0, §4.4, §5.0, §5.2, §5.3, §6.3, §7, §9: round 1's quantum-group runs used 26's family as
  the basis; restated as a check of the `K_0` identity (26's Cartan data + class of `L`), not of (II); the genuine test is §10.
* **E2** (proof gap) — §5.1′: the statement is split into **Theorem 27.1(I)** (coefficient formula; proved) and
  **Conjecture 27.1(II)** (identification with the canonical basis; computed in seven cases, no source — §10.8 — route §11.2).
* **E3** (fitted normalisation) — §5.1′ Step 1: derived from KIHRT Prop. 7.5's proof (read in the TeX source) plus a two-line
  computation of the invariant vector; KIHRT's second extreme component confirms `(−q)^N`.
* **E4** (transfer to `T̃`) — §5.1′ Step 2: written with KIHRT Prop. 4.33, Lemma 4.36 and Prop. 4.39 (read).
* **E5** — §0, §5.1′ (Observation 27.1″), §5.3: "`d_{J,T}` = Ext of standards = hyperbolic stalks" moved out of the theorem;
  missing inputs listed.
* **E6** — §9: circularity stated; independent checks R27 + §10.7; misattributed quotation withdrawn; "Lusztig 27.3" claim
  replaced; Bédard's full reference.
* **E7** — §0, §5.0, §5.3: the D_5 ω_5 run described as a consistency check against public targets.
* **E8** — §6.3: "established on the KLRW side" → computed, given 26's family = `B` (now verified) and P1.
* **E9** — §6.1, L: (27.6) cited to Proudfoot Thm 4.3 + Rem. 4.4 and KWY's `T`-equivariance (as read by R27).
* **E10** — §5.1′: `[Ae_s] = Π[a]!·m_s`, `m_s = [P′_s]`; the positive normalisation of 25.7 is the balanced one up to a global
  shift (24 Lemma 24.3 + (F4), as in 26 Thm 26.12(b)).
* **E11** — §0, §5.1′: "inverse" tensor-product KL polynomials.
* **E12** — §0, §6.2: lower bounds conditional on (S), (R) *with* their KL Ext polynomials and on distinct varieties ↦ distinct
  types.
* **Structure** (R27 §6): §§6.3–6.4 moved to the end of §6; §7 marked superseded by the new Status **§11** at the end of the file.

## RESUME NOTES — round 2 (fixer after R27, from 2026-11-30 20:15; keep at the top)

* 20:15 start. Read README_FOR_PROVERS, R27 in full, 27 in full, 26 §0, §1.1, §1.7, §3, §7.1, §12′, `R27_cb.py`, R27 logs.
  Plan: Part B (own canonical-basis code `checks/27_cb_*.py`, data `checks/27_data/cb_*`, logs `checks/27_logs/cb_*`),
  Part A (repairs E1–E12, REVISION NOTES after R27 below).
* 20:27 own canonical-basis code (`27_cb_lib.py`, `27_cb_run.py`) validated: = R27's basis element by element in sl_4 ω_2,
  D_4 ω_1, sl_5 ω_2 (`27_cb_cmpref.py`, all states). 20:30 prediction P27.6 (§10.3) saved, then the sl_6 ω_3 run.
* 20:33–20:35 **sl_6 ω_3: P27.6 holds in all parts** (§10.4): 26's 1120 classes incl. 117 complements = Lusztig's canonical
  basis, Ext 1120/1120, stored resolution 1120/1120, Gram = C′ at 3 points, 117 non-monomial = 26's complements.
* 20:36 prediction P27.7 for D_5 ω_5 (§10.5) saved; run started (`27_cb_run.py D5_w5 --W 24`, watchdog 8 GB, log
  `27_logs/cb_D5_w5.log`). **To resume after it:** `sage -python 27_cb_cmp26.py D5_w5 --gram-points 3` and
  `sage -python 27_cb_mono.py D5_w5` (each under `22_watch.py`; run mono first so that cmp26 checks (c)). Then Part A, literature.
* 20:42–20:47 **D_5 ω_5: P27.7 holds in all parts** (§10.6). 20:48–20:58 sl_6 ω_2, D_5 ω_1 also = 26's family; §9 "whole
  states = tight monomials" class by class with the true basis in all 7 cases (§10.7). Literature §10.8 (KIHRT Prop. 7.5,
  4.33, 4.36, 4.39 read in the TeX source; weighted KLR; Fang–He). **All computations of round 2 are finished; nothing runs.**
* 21:00–21:25 Part A done: repairs E1–E12 and the structural repair applied (REVISION NOTES above); new Status §11 with the
  route §11.2. **Round 2 finished; no job of mine is running.** Open: §11.2 steps 2, 4, 5 (a proof of (II)); canonical-basis
  runs beyond D_5 ω_5 (D_6 ω_1, sl_7 ω_3) were not attempted — `sage -python checks/27_cb_run.py CASE` needs `CASES` entries in
  `27_cb_lib.py` (only A1…A5, D4, D5 are there).

## RESUME NOTES (round 1; keep at the top; updated after every finished result)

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

**[after R27] Current status in one paragraph (details §§10–11).** (I) *Coefficient formula* — `Σ_h dim Ext^h(L,L_T)(−q)^h` is
the coefficient of `[P′_T]` in `[L]`, and `[L]` is the invariant vector `Σ_λ (−q)^{ht(λ−w_0ω)} 1⊗v_λ⊗v′_{−λ}` of
`U(n⁻)⊗V(ω)⊗V(ω*)`: **theorem** (25 Cor. 25.7 + KIHRT Prop. 4.39, Lemma 4.36, Prop. 4.33, Prop. 7.5 and its proof, all read
in the source; the normalisation is derived, not fitted; §5.1). (II) *Identification* — the `[P′_T]` are Lusztig's canonical
basis of `(U^-⊗V(ω)⊗V(ω*))_0`: **conjecture** (no source for the non-cyclotomic algebra, §10.8), **computed in seven cases by
an independent computation of Lusztig's canonical basis** (R27's code in three cases; this round's code, validated against
R27's, in all seven: sl_4 ω_2, D_4 ω_1, sl_5 ω_2, sl_6 ω_2, D_5 ω_1, **sl_6 ω_3 (117 complements) and D_5 ω_5 (76 complements)**,
§10, predictions recorded before the runs). The round-1 claim of an "independent quantum-group check" was wrong as stated
(it used front 26's family as the basis; §5.2, E1).

**[after 30 / R30] Status of (II) now.** Conjecture 27.1(II) is **Theorem 30.1(c)** of `30_canonical_basis_proof.md`:
a theorem modulo the literature listed in 30 §2 — including Webster's *Canonical bases and higher representation theory*
Thm 7.4, whose proof for tensor products is a sketch at one substantive condition ((II) against the stringy standard
basis; 30 §5.2) — **or without Thm 7.4**, via 30's Prop. 30.7′ (VV Thm 4.5 + Webster's mixedness Cor. 8.10 + KIHRT's
standard stratification; the R30 fixer's argument, **not yet refereed**). Theorem 30.1 was refereed in R30 (theorem modulo
the cited literature, minor repairs, applied). Consequences for (I): Thm 27.1(I)(a) no longer needs (F4) (30 Cor. 30.10(b));
the transfer step of (I)(b) (Step 2, which took "`r_N` faithful in bounded degree" from KIHRT Prop. 4.39, where it is
unproved) now rests on 30 Prop. 30.2–30.3 and Thm 30.1(d′) (30 §7, E6 paragraph). The round-1 formula
`E_T(−q) = (−q)^N[b_T](x)` is 30 Cor. 30.10(c). Which parts of 30 need Thm 7.4 / Prop. 30.7′: 30 §5.3.

**Indexing of the types (Lie-theoretic).** Types ↔ canonical basis `B` of `(U_q^- ⊗ V(ω) ⊗ V(ω*))_0` [after R27: this is
conjecture (II); computed in the seven cases of §10; the *count* `Σ_{λ,λ′} P(λ+λ′)` is Webster's (KIHRT Prop. 4.39 + the
simples ↔ crystal, 26 (F2))], counted by `Σ_{λ,λ′} P(λ+λ′)`. Geometrically (23's model), **for every pair of fixed points `p ≤ p′` the components with
`(p_min, p_max) = (p, p′)` number exactly `P(μ_p − μ_{p′})`** (Observation 27.5 (R1); computed: 7 complete cases, 516 pairs;
partial threshold data, 956 pairs incl. E_6; 0 failures; and, with no geometric input, as a statement about supports of
canonical basis elements, §4.4). So a type is a triple (lowest fixed point `λ`, highest `−λ′`,
one of the `P(λ+λ′)` Kostant partitions / elements of `B(∞)_{−(λ+λ′)}`) — lead (a)'s indexing, realised by Richardson pairs.
The canonical bijection with crystal labels is not found (the leading terms of `b_T` do not give it, §5.4).

**The formula (lead (c)) — Theorem 27.1.** With `q = v^{−1}`, `x = 1 ⊗ coev = Σ_λ (−v)^{ht(ω−λ)} 1 ⊗ v_λ ⊗ v′_{−λ}`:

  `Σ_h dim Ext^h(L, L_T)(−q)^h = (−q)^N · [b_T](x)`  (coefficient of the canonical basis element `b_T` in `x`),

i.e. `[L] = Σ_λ (−q)^{ht(λ−w_0ω)} 1 ⊗ v_λ ⊗ v′_{−λ}` expanded in `B`; equivalently `E_T(t) = Σ_J t^{|J|} d_{J,T}(t)` with
`d_{J,T}(−q) = [b_T](1 ⊗ v_{w_0μ_J} ⊗ v′_{−w_0μ_J})`, an *inverse* Kazhdan–Lusztig polynomial of the tensor product
(coefficient of a canonical basis element in the expansion of a pure tensor) [after R27, E11: round 1 said "Kazhdan–Lusztig
polynomial"; the usual tensor-product KL polynomials are the coefficients of pure tensors in `b_T`], which equals 23's
hyperbolic stalk `t^{N−|J|}η_{K_T,p_J}` [after R27, E5: this last equality is an **observation** (computed), not part of the
theorem; §5.3].
~~Status: proved modulo two literature inputs (…) together with 26 (26.6) and 25 Cor. 25.7; verified by an independent
quantum-group computation (no KLRW algebra, no Cartan matrix) type by type — §5.3 (…)~~ **[after R27, E1, E2, E3, E7]
Status.** Split into (I) and (II) as in the paragraph at the top of this section. The round-1 runs of §5.3 used front 26's
family (representative states and complement combinations) as "the canonical basis": they verify the `K_0` identity
`[L] = Σ_T E^{26}_T(−q)[P′_T]` (a check of 26's Cartan data and of the class of `L`), not (II); the D_5 ω_5 run was a
consistency check against public targets, not a held-out prediction of unknown numbers (E7); the sign `(−q)^N` was fitted in
round 1 and is now derived from KIHRT Prop. 7.5's proof (E3, §5.1). The canonical-basis clause is tested genuinely in §10
(seven cases, two with complements). Per envelope, **type by type**: `d_{J,T}` = 23's hyperbolic stalks for every type of six
cases (15497 non-zero pairs); D_5 ω_5: 23's partial stalks are sub-multisets in all 16 envelopes [computed; an observation,
E5; since §10.7, with the true canonical basis].

**Idempotents (coordinator's pointer, §9).** 26's whole states are exactly the tight monomials of the tensor product
(computed for all states of three cases), its complements the non-monomial canonical basis elements; the tight-monomial
literature classifies only low rank, so it does not give the missing rule. [after R27, E6: round 1's computation was circular
(it used 26's family as `B`); R27 verified the first statement independently in three cases, and §10.7 verifies both statements
with the true canonical basis class by class in seven cases, including sl_6 ω_3 (1003 monomial / 117 non-monomial) and D_5 ω_5
(1554 / 76).]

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
being types [after R27, E12: *with* their Kazhdan–Lusztig Ext polynomials at these cups — i.e. on 23's geometric model for
those components — and on distinct varieties giving distinct types]. [after R27: the canonical-basis computation of §10
reached sl_6 ω_3 in 138 s and D_5 ω_5 in 319 s; it has not been tried at the thresholds.]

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
and refines `dim 𝕍_0 = Σ_{λ ≥ λ′} P(λ − λ′)`. *[after R27, E1: the "quantum-group output" used here is round 1's, whose basis
was 26's family, not a computed canonical basis; R27 re-verified 27.5′ on its own canonical basis for sl_4 ω_2, D_4 ω_1,
sl_5 ω_2 (`R27_support.py`). Since §10.7 shows that 26's family **is** Lusztig's canonical basis in sl_6 ω_2 and D_5 ω_1 as
well (and in sl_6 ω_3, D_5 ω_5, where 27.5′ was checked in §6.3's runs), the counts above are now counts for the true
canonical basis in all five cases listed — computed.]* *Heuristic:* the components with given `(p_min, p_max)` are the conormals
that live generically over the open Richardson cell; `P(β)` is the number of components of Lusztig's nilpotent variety
`Λ_β` (`B(∞)_{−β}`), so one expects the part of `Λ` over the open Richardson cell to be a family of such varieties —
not checked.

## 5. The canonical-basis formula (lead (c))

### 5.0 Held-out prediction, recorded 2026-11-30 08:11 (before any run of `27_qgroup.py` on D_5 ω_5)

*[after R27, E7: what this prediction tested. The basis of the run was 26's D_5 ω_5 family (states and complement
combinations), and the target numbers (26's `terms_D5_w5.json`, written 03:17, committed 04:39) were public for 4–5 h; so the
run is a **consistency check** of 26's D_5 ω_5 Cartan data (in the direction `C′^{−1}e_c`) and of the class of `L`, by
different code, not a prediction of unknown numbers and not a test of the canonical-basis clause. "Held out" only means
that nothing was tuned on D_5 ω_5. For `N = 10` the later sign correction `(−q)^N` is invisible. A genuine test of (II) on
D_5 ω_5, with a canonical basis computed from Lusztig's definition, is §10.5–10.6.]*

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

*[after R27, E2: the round-1 statement below is kept for the record and is **superseded** by Theorem 27.1(I) (a theorem)
and Conjecture 27.1(II) stated after it; its "Status" is replaced.]*

**Theorem 27.1 (canonical-basis formula for the terms) — round-1 form, superseded.** Put `q := v^{−1}` and
  `x := 1 ⊗ coev = Σ_{λ ∈ wt V(ω)} (−v)^{ht(ω−λ)} · 1 ⊗ v_λ ⊗ v′_{−λ}`  (the `Δ(E)`-invariant vector of `V(ω) ⊗ V(ω*)` in `𝕍_0`).
For every type `T`, with `b_T = [P′_T]` the canonical basis element of `T`:

  **`Σ_h dim Ext^h(L, L_T) (−q)^h = (−q)^N · [b_T](x)`**   (the coefficient of `b_T` in the expansion of `x` in `B`);

i.e. **`[L] = (−q)^N x = Σ_λ (−q)^{ht(λ − w_0ω)} · 1 ⊗ v_λ ⊗ v′_{−λ}`** (the invariant vector normalised by 1 at the lowest
weight) and `E_T(−q)` is the coefficient of `b_T` in `[L]`. *[Sign corrected 08:59: the first statement had `q^N`, which is
the same for even `N`; the odd case sl_6 ω_3 (`N = 9`) showed every coefficient negated, `27_logs/signcheck.log`.]*

Equivalently (BGG form): with `P_λ := 1 ⊗ v_λ ⊗ v′_{−λ}` and, for an envelope `J` (fixed point `p_J` of weight `μ_J`,
`|J| = ht(ω − μ_J)`), `λ_J := w_0 μ_J` (so `ht(λ_J − w_0ω) = |J|`), `[L] = Σ_J (−q)^{|J|} P_{λ_J}` and

  **`E_T(t) = Σ_J t^{|J|} d_{J,T}(t)`,  `d_{J,T}(−q) := [b_T](P_{λ_J})`** (`q = v^{−1}`; no sign),

~~and `d_{J,T}` is the hyperbolic stalk `t^{N−|J|} η_{K_T, p_J}` of 23's model (P1).~~ [after R27, E5: moved out of the
statement; Observation 27.1″ below.]

~~**Status.** `[P′_T] = b_T` with `m_s ↦ [A e_s]`: Webster's theorem (… [lit, not re-read here]) … So the theorem rests on one
literature identification, which the computations of §5.3 confirm in eight cases.~~ [after R27: replaced by what follows;
the cited "Webster's theorem" does not exist for the non-cyclotomic algebra (R27 E2), `[Ae_s] ≠ m_s` in general (E10), and the
"eight cases" of §5.3 did not test the canonical-basis clause (E1).]

#### 5.1′ The statement after R27 [after R27]

Conventions: `A ≅ T̃^{(ω,ω*)}_0 ⊗ κ` (21 Remark 1.2; `κ ⊇ ℚ`, non-zero parameters); `P′_T` the indecomposable graded projective of
type `T` in the balanced normalisation of 26 (`P′_s = Ag_s⟨N_s⟩`, self-dual), `L_T` its head in degree 0; `K_0` the Grothendieck
group of finitely generated graded projectives, `[P⟨h⟩] = q^h[P]` (`P⟨h⟩` has its generator in degree `h`), `q := v^{−1}` (R27
§1.1: Webster's `q_W` is Lusztig's `v`, and the project's shift raises degrees). `E_T(t) := Σ_h dim Ext^h(L, L_T) t^h`.
**KIHRT's map** (arXiv:1309.3796v3 Prop. 4.39, read): `K_0(T̃^{(ω,ω*)}) ≅ U_q^{−,ℤ} ⊗ V(ω)^ℤ ⊗ V(ω*)^ℤ`, `[P^κ_i] ↦ p^κ_i`;
with divided powers, `[Ae_s] = (Π_{runs of s}[a]!)·m_s` and **`[P′_s] = m_s`** (26 §1.1: `Ae_s ≅ P′_s ⊗ F_s`, `F_s = Π[a]!`
balanced) [E10]. KIHRT builds the `U^-` factor by *right* multiplication, this file and R27 by left multiplication; the two
models are intertwined by the word-reversing anti-automorphism of `f`, which preserves Lusztig's form and `B(∞)`; nothing
below depends on the choice (R27 §1.3).

**Theorem 27.1 (I) — coefficient formula [proved here, given 25 Cor. 25.7 (theorem mod lit., R25), 24 Lemma 24.3, ~~26 (F3)~~
[after R29, P-27.1: "`L` is a quotient of `Ae_{s_c}`" (KIHRT Lemma 7.3) — the only clause of 26's (F3) used here; 26's old (F3)
"`g_c = e_{s_c}`" fails at D_6 ω_6, E_6 ω_1, sl_8 ω_4],
and KIHRT Lemma 7.3, Prop. 7.5 with its proof, Prop. 4.33, Lemma 4.36, Prop. 4.39 with its proof — all read in the TeX
source for this round].** For every simply-laced minuscule pair `(ω, ω*)`:
(a) `[L] = Σ_T E_T(−q) [P′_T]` in `K_0`;
(b) under KIHRT's map, `[L] = Σ_{λ ∈ wt V(ω)} (−q)^{ht(λ − w_0ω)} · 1 ⊗ v_λ ⊗ v′_{−λ}` `(= (−q)^N x)`.
Hence `E_T(−q)` is the coefficient of `[P′_T]` in this invariant vector; it is palindromic about `q^N` whenever `[P′_T]` is
bar-invariant (self-dual `P′_T`; 26 Prop. 26.13 for the computed families), since the vector is bar-invariant.

*Proof of (a)* (R27 §1.1). By 25 Cor. 25.7 the minimal projective resolution `P_•` of `L` is linear in Webster's positive
normalisation; by 24 Lemma 24.3 and the connectivity of the arrow quiver (26 (F4), computed in all cases with a family) the
balanced normalisation differs from it by one global shift, so `P_h = ⊕_T P′_T⟨h⟩^{m_T(h)}` [E10; exactly the argument of
26 Thm 26.12(b)]. `P_•` is finite (25 Prop. 25.5). The Euler characteristic in `K_0`: `[L] = Σ_h (−1)^h [P_h] =
Σ_T (Σ_h m_T(h)(−q)^h)[P′_T]`. Only linearity is used — not front 26. ∎

*Proof of (b).* **Step 1 (the cyclotomic class; normalisation derived, E3).** KIHRT Lemma 7.3: `L_co` is the unique simple
quotient of the standard (= projective) module `P^{(0,2ρ^∨)}_{i_λ}` of the cyclotomic `T^{(ω,ω*)}`, where `i_λ` is the
divided-power sequence of a reduced word of `w_0` (Def. 7.1); for minuscule `ω` all its exponents are 0 or 1 and it has
`2ρ^∨(ω) = N` letters. KIHRT Prop. 7.5's proof, verbatim: "`[L_co]`'s projection to `(V_λ)_low ⊗ (V_{λ*})_high` is
`[P^{(0,2ρ^∨)}_{i_λ}] = [P^0_{i^λ}] ⊗ [P^0_∅] = F_{i^λ}v_h ⊗ v_{h*}`. Thus, by invariance, the projection to
`(V_λ)_high ⊗ (V_{λ*})_low` is `v_h ⊗ S(F_{i^λ})v_{h*} = (−1)^{2ρ^∨(λ)} q^{−2⟨λ,ρ⟩} v_h ⊗ v_l`", and `[L_co]` is invariant
(`Hom(F_iP, L_co) = 0`), the weight-0 invariants of `V_λ ⊗ V_{λ*}` being one-dimensional. For minuscule `ω`, `F_{i^λ}v_h =
v_{w_0ω}` in the 0/1 basis, so **`[L_co]` is the invariant vector with coefficient 1 at `v_{w_0ω} ⊗ v′_{ω*}`**. Its other
coefficients: write the invariant vector as `Σ_μ c_μ v_μ ⊗ v′_{−μ}` (the only weight-0 pure tensors). If `⟨μ, α_i^∨⟩ = −1`,
the coefficient of `v_{μ+α_i} ⊗ v′_{−μ}` in `Δ(E_i)(·)`, `Δ(E_i) = E_i ⊗ 1 + K̃_i ⊗ E_i` (Lusztig 3.1.4; the same as KIHRT's), is
`c_μ + v^{⟨μ+α_i, α_i^∨⟩} c_{μ+α_i} = c_μ + v·c_{μ+α_i}` (all `E_i` act by 0/1 on the minuscule bases), so `c_{μ+α_i} =
−v^{−1}c_μ = −q·c_μ`, and from `c_{w_0ω} = 1`: **`c_λ = (−q)^{ht(λ − w_0ω)}`** [proved; also computed in all seven cases of §10
and by R27]. At `λ = ω` this is `(−q)^N`, which is KIHRT's `(−1)^{2ρ^∨(ω)} q_W^{−2⟨ω,ρ⟩} = (−1)^N q_W^{−N}` with `q_W = v =
q^{−1}` — a consistency check of the convention `q = q_W^{−1}`. So the factor `(−q)^N` that round 1 fitted after the sl_6 ω_3
run (08:59) is derived. (Alternative, R27: `dim_q e_c L = 1`.)
**Step 2 (transfer to `T̃`, E4).** `L` is the pull-back of `L_co` along `T̃ → T^{(ω,ω*)}` (the quotient by the idempotents with a
black strand left of the first red strand): `L_co` is a quotient of `P^{(0,N)}_{i_λ}`, which is the image of `Ae_{s_c}` (26 (F3),
KIHRT's position vector `(0, N)`), ~~and `Ae_{s_c}` has simple head `L`~~ [after R29, P-27.1: that clause is false at D_6 ω_6,
E_6 ω_1, sl_8 ω_4, where `Ae_{s_c}` has two indecomposable summands (R29 §3.1), and it is not used; instead:] and `L` is the
pull-back of `L_co` because both are the unique simple killed by `Γ_+ + Γ_−` (24 Prop. 24.1; 25 §2.6 step 3(e)). By KIHRT Prop. 4.39 and its proof, the Euler form
`⟨[P],[P′]⟩ = dim_q Hom(P, P′)` of `T̃` is the `q`-adic limit of the Euler forms of `T^{(Nλ_0, ω, ω*)}` and corresponds to
`⟨u⊗w, u′⊗w′⟩ = lim_N ⟨q_N(u⊗w), q_N(u′⊗w′)⟩`, `q_N(u⊗w) = uv_{Nλ_0}⊗w`, where (Prop. 4.33 `unique-form`, Lemma 4.36) the form
on `V_{Nλ_0}⊗V(ω)⊗V(ω*)` is `⟨v, v′⟩ = ⟨Θ^{(3)}v, v′⟩_{Sha}` (product of Shapovalov forms, `Θ^{(3)}` the iterated quasi-R-matrix) and
equals `dim_q Hom` on cyclotomic projectives; `K_0(T̃)` is the quotient of the span of the `[P^κ_i]` by the kernel of the form.
Let `s` be a state and `x_c := 1 ⊗ coev` (normalised as in Step 1). Write `q_N(m_s) = Σ_β y_β v_{Nλ_0} ⊗ w_β`, `y_β ∈ f_β`.
`Θ^{(3)}` acts on the first tensor factor by elements of `U^-` only (both `Θ_{12}` and `(Δ⊗1)Θ` put `F`'s or 1 there), and the
Shapovalov form pairs equal weights; so the terms with `β ≠ 0` pair to 0 with `q_N(x_c) = v_{Nλ_0} ⊗ coev`, and the part of
`Θ^{(3)}` acting by weight 0 on the first factor is `1 ⊗ Θ^{(2)}`. If `s` has a black strand left of the first red strand,
`m_s` has only components with `β ≠ 0`, so `⟨m_s, x_c⟩ = 0 = dim_q Hom(P′_s, L)`. Otherwise the `β = 0` component of `m_s` is
`1 ⊗ m^{cyc}_s` with `m^{cyc}_s` the class of the cyclotomic projective of `s`, and `⟨m_s, x_c⟩ = ⟨Θ^{(2)}m^{cyc}_s, coev⟩_{Sha} =
⟨[P^{cyc}_s], [L_co]⟩ = dim_q Hom(P^{cyc}_s, L_co) = dim_q Hom(P′_s, L)` (Lemma 4.36 for `T^{(ω,ω*)}`, Step 1, and `L` killed by
the violating ideal). So `⟨m_s, x_c⟩ = ⟨m_s, [L]⟩` for every state `s` (`[L]` is a finite combination: finite projective
dimension); the `m_s` span and the form is non-degenerate, hence `[L] = x_c = (−q)^N x`. ∎
*What is not re-derived here:* the identification `q_W = v` and the direction of the shift (R27 §1.1, from WebCB Lemma 1.3 /
KIHRT §Notation as read by R27); the exact form of `Θ^{(3)}` in KIHRT's conventions (only "first factor receives `U^-`" is used).

**Conjecture 27.1 (II) — identification [conjecture; computed in seven cases, §10].** The classes `[P′_T]` are Lusztig's
canonical basis `B` of `𝕍_0 = (f ⊗ V(ω) ⊗ V(ω*))_0` (Lusztig 27.3 with `Ψ = Θ∘(‾⊗Ψ_{V⊗V*})`, `B(∞) ⊗` 0/1 bases as standard
basis; conventions of §10.1). Then Theorem 27.1(I) reads `E_T(−q) = (−q)^N[b_T](x)`, i.e. the round-1 formula.
*Evidence.* §10: for sl_4 ω_2, D_4 ω_1, sl_5 ω_2, sl_6 ω_2, D_5 ω_1, sl_6 ω_3, D_5 ω_5 the canonical basis computed from
Lusztig's definition (no KLRW algebra, no front 26) **equals** front 26's family `{[P′_T]}` element by element, including
the 117 resp. 76 complements, with predictions recorded before the two runs with complements; R27 independently in the
first three. *Literature:* no source (§10.8; WebCB covers the cyclotomic algebras only). *Route to a proof:* §11.2.

**Observation 27.1″ (per envelope) [computed; E5].** With `P_λ := 1 ⊗ v_λ ⊗ v′_{−λ}`, `λ_J := w_0μ_J`, (I) gives the identity
`E_T(t) = Σ_J t^{|J|} d_{J,T}(t)`, `d_{J,T}(−q) := [P′_T](P_{λ_J})` (coefficient of `[P′_T]` in the pure tensor; an *inverse*
tensor-product KL polynomial under (II), E11) — a theorem given (I). That `d_{J,T}(t) = Σ_h dim Ext^h(Δ_J, L_T)t^h` and that it
equals 23's hyperbolic stalk `t^{N−|J|}η_{K_T,p_J}` is **computed only** (§5.3: 15 497 pairs in six cases) and needs, for a proof:
(1) `[Δ_J] = P_{λ_J}` for the project's standard modules `Δ_J` (KIHRT Prop. 5.6 gives `[S^κ_i] = s^κ_i` for KIHRT's standard
modules; the identification of 23's `Δ_J` with them and the label `λ_J = w_0μ_J` — found from the data in round 1 — are not
proved); (2) linearity of the minimal resolutions of the `Δ_J`; (3) 23's P1 for the comparison with stalks.

**Further remarks (round 1, kept).**
* `x` is bar-invariant, so `[b_T](x)` is bar-invariant and `(−q)^N[b_T](x)` is palindromic about `q^N`: this is 26's Prop. 26.13
  (palindromic Ext type by type) from the quantum-group side.
* The BGG form is the same identity written out (`x = Σ_λ (−v)^{ht(ω−λ)} P_λ`, and `ht(ω − w_0 μ_J) = N − |J|`); the
  identification of `d_{J,T}` with `Ext(Δ_J, L_T)` and with the hyperbolic stalks is **[computed]** (§5.3), as multisets per
  envelope [after R27: an observation, 27.1″].

### 5.2 Method of the check (`checks/27_qgroup.py`, `checks/27_envcmp.py`; sage only for linear algebra mod p)

*[after R27, E1 — what this check is.* **No canonical basis is computed in `27_qgroup*.py`**: the columns `b_T` are front 26's
representative states and complement combinations (`26_data/terms_CASE.json`). Since 26's Ext is `C′(−t)^{−1}e_c` with `C′`
the Euler-form Gram matrix of the same vectors, agreement for all `T` is equivalent to `⟨m_U, (−q)^N x⟩ = δ_{U,c}` — the class
of `L` — and would hold for **any** family of projective classes. So the runs of §5.3 verify the `K_0` identity
`[L] = Σ_T E^{26}_T(−q)[P′_T]` (26's Cartan data and the class of `L`, by code independent of 26's), **not** (II). The earlier
phrases "independent quantum-group computation … type by type" (§0, §5.3, §7) are withdrawn in that sense. The genuine test of
(II) is §10; since it shows that 26's family is the canonical basis in all seven cases of §5.3's table, the per-envelope
results of §5.3 are, a posteriori, statements about the true canonical basis.]*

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
envelope) pairs**. ~~So 23's P1 holds on the quantum-group side in these cases: `Ext(Δ_J, L_T) = [b_T](P_{λ_J})|_{q=−t} =
t^{N−|J|}η_{K_T,p_J}`.~~ [after R27, E5: what is computed is `[b_T](P_{λ_J})|_{q=−t} = t^{N−|J|}η_{K_T,p_J}` (quantum-group
coefficients = 23's geometric stalks; types matched to components by (support, Ext) keys from the same data, label maps `w_0`,
`iota` found from the data); the reading as `Ext(Δ_J, L_T)` needs the inputs listed in Observation 27.1″. Not a proof of P1.] (A first matching through `23_data/map26_A5_w3.json` + `gr36_eta.json` `type` fields gave only 34
agreements: those two files use different type numberings; not used.)

**Held-out result (08:55, `27_qgroup_fast.py D5_w5 --env`, 379 s, 2.1 GB; log `27_logs/qgroup_D5_w5.log`): the §5.0 prediction
holds — all 1630 types, including the 76 complements, totals `1,26,109,211,496,773,1312,1567,2253,2103,2406,…` = 20108; no
interpolation inconsistency.** [after R27, E7: a consistency check of 26's D_5 ω_5 data and of `[L]` against public targets,
see the note in §5.0; the test of (II) for D_5 ω_5 is §10.6.] (Earlier attempts of the same computation were stopped for speed / memory and replaced; logs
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

*[after R27, E9: (27.6) is a theorem in the literature — Proudfoot, "The algebraic geometry of Kazhdan–Lusztig–Stanley
polynomials", arXiv:1712.01250, Thm 4.3 + Remark 4.4 (for `G/B`: `IP(X_w ∩ X^x) = Σ_{x≤y≤w} P_{y,w}(t) t^{ℓ(y)−ℓ(x)}
P_{w_0y,w_0x}(t^{−1})`); for minuscule `G/P` the preimage of `R_P(u,w)` in `G/B` is `R_B(u, w w_{0,P})`, a Zariski-locally trivial
`P/B`-bundle, so `IP(R_P) = Z_{u,ww_{0,P}}/P(P/B)`. KWY (arXiv:1209.4146) state after Thm 1.1 that the local isomorphism is
`T`-equivariant, for `G/P`. Both as read and reported by R27 (§4 of R27_referee.md); **not re-read here**. R27 recomputed
(27.6) = Proudfoot/`P(P/B)` = 23's IP for Gr(2,4), Gr(2,5). Status: **[lit: Proudfoot Thm 4.3 + Rem. 4.4, via the `P/B`-bundle]**;
the sketch below is an alternative outline (it would need Braden's purity statement for the sum over fixed points spelled
out).]*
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
the totals. [after R27, E12: "(S), (R) are types" is meant **with** the Kazhdan–Lusztig Ext polynomials `t^{codim}IP` at these
cups — i.e. it contains 23's Conjecture 2.1 for those components — and the bounds also assume that distinct varieties give
distinct types. Conjectural; evidence: the complete cells of 23's partial data (geometric model only).]

### 6.3 Prediction P27.4, recorded 2026-11-30 08:40 (D_5 ω_5 quantum-group run in progress, its output not yet written)

*[after R27, structure: §§6.3–6.4 moved here from after §7; text unchanged except the E8 correction.]*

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
is incomplete — (R1), (S), (R) are ~~established on the KLRW side, given P1 for the support identification~~ [after R27, E8]
**computed**, given 26's family = `B` (now verified for D_5 ω_5, §10.6) and P1 for the support identification (not proved).

### 6.4 Prediction P27.5, recorded 2026-11-30 08:42 (held-out sl_7 ω_3; before the comparison was run)

The multiset of KL Ext polynomials `t^{N−d}IP` of the 5301 members of (S) ∪ (R) for **sl_7 ω_3** (Gr(3,7)) is contained in
the multiset of 26's 7914 Ext polynomials (`26_data/terms_A6_w3.json`, completed by palindromicity); likewise for D_5 ω_5
(1154 members in 1630), sl_6 ω_3 (929 in 1120), D_6 ω_1 (1217 in 1624).

**Result (08:42; `27_sr_multiset.py`, log `27_logs/sr_multiset.log`): P27.5 holds** — sl_7 ω_3: all 5301 KL Ext polynomials
(41 distinct) occur in 26's multiset with sufficient multiplicity; also D_5 ω_5 (1154 in 1630), sl_6 ω_3, D_6 ω_1 and the five
small cases. (A necessary condition only: it does not identify the types.) [after R27: 26's sl_7 ω_3 multiset is itself
"given (S)" (26 §12′).]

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

*[after R27, E6 — status of this section.* (i) The computation below (`27_tight.py`) was **circular**: it used 26's family
as `B` ("tight" = `m_s` equals one of 26's columns). Independent checks: R27 (`R27_tight.py`, own canonical basis; three cases)
and **§10.7** (own canonical basis; seven cases, class by class, including sl_6 ω_3: 1251 commutation classes / 1003 elements, and
D_5 ω_5: 2216 / 1554), where the non-monomial elements are exactly the images of 26's complements (117, 76). (ii) The argument
"whole ⟺ `⟨m_s,m_s⟩ ∈ 1 + qℤ[[q]]` ⟺ `m_s ∈ ±B`" cited a characterisation from "Lusztig 27.3, from memory"; Lusztig 27.3
constructs the basis by `Ψ` and triangularity and does not state it (R27). What is true: **given (II)** and positivity
(`C′ ∈ I + qℕ[[q]]`, 26 (F1)), `m_s = [P′_s]` is a non-negative combination of `B` and is in `B` iff `P′_s` is indecomposable iff
`s` is whole (26 Prop. 26.2) — so "whole = tight" is a consequence of (II); without (II) it is the computed fact of §10.7.
(iii) "Tight monomial of the tensor product" (`m_s ∈ B`) is this file's definition; R27 found no paper defining or
classifying such monomials for tensor products.]*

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
[after R27: the "check" in the parenthesis was circular (the basis of §5.3 *was* 26's combinations); the statement is now
computed genuinely, §10.4, §10.6, §10.7. Side result of §10 (computed): `B(∞)` of `A_5` itself has non-monomial elements for
`β ≤ (1,2,3,2,1)` — 25 of them, the first at `β = α_2+3α_3+α_4` (an `A_3` weight), `θ_3θ_2θ_4θ_3^{(2)} − θ_2θ_4θ_3^{(3)}`; whether
this is Xi's example was not checked.]

**(2) Does the literature classify tight monomials? — No [lit, abstracts only].** What I found (generic searches,
2026-11-30): Lusztig (1993) gave a criterion and showed that in types `A_1, A_2, A_3` the monomials attached to the Lusztig
cones are tight; in `A_3`, 8 of the 10 regions of linearity of the reparametrisation correspond to families of tight
monomials and the remaining canonical basis elements, found by Xi, are not monomials [after R27: not verified, no source
located]; Marsh extended the cone result to
`A_4` (Carter–Marsh, arXiv:math/0008050, `A_4` regions of linearity); counterexamples of Xi and Reineke show that the cone
statement fails in higher rank ~~, "with fewer and fewer tight monomials"~~ (survey statements in arXiv:math/0008040 —
[after R27, E6: Marsh, "Rectangle diagrams for the Lusztig cones of quantized enveloping algebras of type A": "counter-examples
of Xi and Reineke show that this fails for higher rank"; the phrase formerly quoted here is in neither paper and is withdrawn]);
Robert Bédard, "On tight monomials in quantized enveloping algebras", *Represent. Theory* 8 (2004) 290–327, gives a criterion for
some monomials in simply-laced finite type. Nothing treats the
tensor-product (red-strand) monomials; in Webster's picture these are monomials of `f` for the Dynkin diagram extended by one
vertex per red strand (attached to `k`, resp. `k*`), which for our cases is a non-finite (often wild) diagram, where even less
is known. Algorithms exist (e.g. Antor, arXiv:2308.16254: canonical bases via pairing monomials, finite ADE type), and they are
the same in kind as 26's (Gram matrices of monomials + Lusztig–Shoji-type triangularity). **So the literature does not give a
classification usable as the missing rule for the idempotents at the thresholds**; the indexing set is "Lusztig's canonical
basis of `(U_q^- ⊗ V(ω) ⊗ V(ω*))_0`" (Webster, *Canonical bases and higher representation theory*, arXiv:1209.0051 — cited
after the coordinator, not read), with the tight monomials = whole states and the non-monomial elements = complements.
[after R27: that the indexing set is this canonical basis is conjecture (II) — WebCB covers only the cyclotomic algebras
(R27; §10.8) — computed in seven cases (§10).]

## L. Literature used, and what was checked

* Lusztig, *Introduction to quantum groups*: conventions for `Δ`, `f`, the derivations `r_i`, `{}_ir` (1.2.13), `Θ` and the
  canonical basis of tensor products (4.1, 24.1, 27.3) — from memory; the conventions are pinned down numerically by the
  computations of §5.3 (any wrong convention would have produced non-polynomial or non-matching coefficients).
* Webster (KIHRT 1309.3796 `tilde-iso`; 1904.05415): `K_0(T̃) ≅ U^- ⊗ V(ω) ⊗ V(ω*)`, projectives ↔ canonical basis;
  KIHRT §co-evaluation: `L_co` categorifies the invariant vector — as read and reported by 23 §§10, 12 and 24 §1
  (Prop. 24.1); not re-read here. **[after R27: superseded.** KIHRT arXiv:1309.3796v3 was read in its TeX source for round 2:
  Prop. 4.33 (`unique-form`), Lemma 4.36 (`Euler-inner`), Prop. 4.39 (`tilde-iso`) with proof, Def. 7.1, Prop. 7.2, Lemma 7.3
  (`lem:Lco-simple`), Prop. 7.5 (`coev`) with proof — numbers checked by counting the theorem environments of §§4, 7 (one
  commented-out example in §4). Prop. 4.39 is a `K_0` statement only: **"projectives ↔ canonical basis" is not in KIHRT for `T̃`**
  (nor in WebCB, which treats cyclotomic algebras; R27). See §10.8 for the full literature status of (II).**]**
* Knutson–Woo–Yong, arXiv:1209.4146, Thm. 1.1 — statement and its validity for `G/P` read on ar5iv (2026-11-30). [after R27:
  its `T`-equivariance is stated after Thm 1.1 (R27); (27.6) is Proudfoot arXiv:1712.01250 Thm 4.3 + Rem. 4.4 (R27); §6.1.]
* [after R27] Webster, *Weighted Khovanov–Lauda–Rouquier algebras*, arXiv:1209.2463 (TeX source of the 2016 version read);
  Fang–He, arXiv:2510.12154v2 (TeX source read); see §10.8.
* Kostant–Wallach (Gelfand–Zeitlin Borels) — only as the motivation of a candidate rule that failed.

## 7. Status

*[after R27: this is round 1's status, kept for the record; it is **superseded by §11** (end of the file). Its items
"Theorem 27.1 modulo Webster's `K_0` identification", "computed … by a quantum-group computation independent of KLRW products and
Cartan matrices" and "whole states = tight monomials (… §9)" are corrected there (E1, E2, E6).]*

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
| [after R27] `27_cb_lib.py`, `27_cb_run.py` | round 2: Lusztig's canonical basis of `𝕍_0` from the quantum group alone (§10.1) |
| [after R27] `27_cb_cmpref.py` | validation against R27's `R27_cb.py` output, all states (§10.2) |
| [after R27] `27_cb_cmp26.py`, `27_cb_mono.py`, `27_cb_monocheck.py`, `27_cb_tightcmp.py` | comparison with 26's types, Ext, stored resolution, `C′`; monomial elements; whole states = tight (§§10.4–10.7) |

*[after R27, structure: §§6.3–6.4, which stood here, were moved to the end of §6 (before §8).]*

# Round 2 (after R27): a genuine test of the canonical-basis identification (II) [after R27]

## 10. Lusztig's canonical basis of `𝕍_0` computed from the quantum group alone

### 10.1 Method (`checks/27_cb_lib.py`, `checks/27_cb_run.py`) [after R27]

No input from fronts 21, 23, 26, 29; no KLRW algebra. Conventions as in R27's `R27_cb.py` (Lusztig's `Δ`, `f` acting on
itself by left multiplication, `K̃` never acting on `f`, `m_s` of a state = `F`'s applied from left to right with divided powers
on maximal runs, `ι` = tensoring with the highest weight vector at a red letter); root data and the minuscule modules are
adapted from `R27_cb.py`; everything else is new code.

1. **`B(∞)_β` for every `β ≤ ν`, exactly**, also where it contains non-monomial elements (R27's code assumes that all of
   `B(∞)_β` are divided-power monomials; this fails for `A_5` from `β = α_2+3α_3+α_4` on). Level algorithm over the
   divided-power monomials (bar-invariant, spanning `_𝒜f`): pairings are exact power series in `q = v^{−1}`; a monomial `m`
   with `(m,m) ∈ ℤ[[q]]` is `Σ_b c_b b` with `c_b ∈ ℤ` (by almost orthonormality of `B(∞)`: a top coefficient `c_{b,K}`,
   `K ≥ 1`, would give `[v^{2K}](m,m) = Σ c_{b,K}² > 0`), so `c_b = [q^0](b, m)`, and if `[q^0](m,m) − Σ_{b found} c_b² = 1` then
   `m − Σ c_b b` is a new element (sign `+` by Lusztig's positivity for symmetric Cartan data). The Gram matrix of the result is
   verified to lie in `δ + qℤ[[q]]` for every `β` and the count is `P(β)`. Inputs [lit, from memory, not re-read]: Lusztig,
   *Introduction to quantum groups*, Ch. 14 (almost orthonormality and characterisation of `B`; positivity in the symmetric case).
2. Everything else **at points `v = t` of `GF(p)`, `p = 2097143`**, exact Laurent polynomials recovered by interpolation and
   checked at extra points: the left multiplications `L_i` in `B(∞)`-coordinates; the monomial vectors `m_s` in the
   e-basis `e = b ⊗ v_a ⊗ v′_b` (`b ∈ B(∞)`); the matrix of `Ψ` as `A(t) = M(t)M(1/t)^{−1}`, `M` = the `m_s` of a basis of
   "structured" states `u W w_a W z_b` (`u` the extraction words of step 1, `w_a`, `z_b` paths in the minuscule modules;
   `Ψ(m_s) = m_s` and `Ψ` antilinear) — its unitriangularity in the key `(ht β, −ht(ω*−λ′_b))` is **checked, not built in**;
   the canonical basis (Lusztig 27.3) by the triangular solve `P − P̄ = Σ_{lower} A P̄`, `P` off-diagonal in `v^{−1}ℤ[v^{−1}]`.
3. The invariant vector by solving `Δ(E_i)x = 0` (normalised at `v_{w_0ω} ⊗ v′_{ω*}`); its coefficients and those of the
   pure tensors in the canonical basis.

### 10.2 Validation against R27's code (three small cases) [computed]

`27_cb_run.py` (logs `27_logs/cb_{A3_w2,D4_w1,A4_w2}.log`, 2–6 s each): `Ψ` unitriangular at every point, `Ψ(b) = b` checked,
terms `1,6,10,24,18,24,10,6,1` (100), `1,9,26,35,83,76,94,76,83,35,26,9,1` (554), `1,10,21,57,77,129,102,129,77,57,21,10,1`
(692), as in R27. `27_cb_cmpref.py` (logs `27_logs/cb_cmpref_*.log`): **for every state of the block (180 / 5040 / 5040),
the expansion of `m_s` in my basis equals its expansion in R27's basis (`R27_logs/cb_*.json`, computed with `Θ` directly)
under the bijection read off from the tight states**; the bijection covers 34/34, 124/124, 143/143 elements; `E_k` and all
pure-tensor coefficients agree. Since the `m_s` span `𝕍_0`, the two canonical bases are equal. (This also validates the
route `A = M M̄^{−1}` against R27's direct `Θ`-construction.)

### 10.3 PREDICTION P27.6 for sl_6 ω_3, recorded 2026-11-30 20:30 — before any run of `27_cb_run.py` on `A5_w3`

*[Timing, from the file system: this paragraph was saved at 20:30:44 (mtime of this file, no later edit before the run); the
run `27_cb_run.py A5_w3` started at 20:30:47 (watchdog line of `27_logs/cb_A5_w3.log`). Front 26's sl_6 ω_3 numbers were
of course known (they are what is predicted); what is new is that the basis comes from Lusztig's definition.]*

(Already run before this paragraph: only the `f`-part, `B(∞)_β` for `β ≤ (1,2,3,2,1)`: 1123 elements, 25 of them
non-monomial, in 6.5 s — no tensor-product data.)

If (II) holds — the classes `[P′_T]` of front 26's 1120 types are Lusztig's canonical basis `B` of `𝕍_0` — then:
1. `dim 𝕍_0 = 1120`; every coefficient of `[L] = x` in `B` is, at `v = −1/t`, a palindromic polynomial in `ℕ[t]`; terms by `h`
   `1, 21, 62, 171, 377, 670, 1028, 1353, 1678, 1644, 1678, …, 1`, total **12 366**;
2. **each of 26's 1120 classes** (26's integer combination of states, mapped to `𝕍_0` by `s ↦ m_s` — the `K_0` map of KIHRT
   Prop. 4.39, `[P′_s] ↦ m_s`) **is a single element of `B` with coefficient 1, and distinct classes give distinct
   elements**; the bijection type ↔ `B` is then forced (equality of vectors); under it `E_T` = 26's Ext type by type, = the
   summand counts of the stored resolution `kosz26L_A5_w3.json.gz` per type and degree, and the Euler-form Gram matrix of `B`
   equals 26's `C′`;
3. exactly **117** elements of `B` are not of the form `m_s` for any state (non-monomial); 1003 are.

**What counts as a failure of (II):** any of 26's 1120 classes whose expansion in `B` is not a single element with
coefficient 1 (given 26's Theorem 26.12(a), 26's classes *are* the `[P′_T]`, so this is exactly (II) for sl_6 ω_3). A
mismatch only in 1. (terms) with 2. holding would point to an error in the class of `L` or in 26's Ext data; a mismatch in 3.
with 2. holding would point to an error in the count of monomial elements, not in (II). Before reporting a failure, the code
is rechecked (it is validated on three cases without complements only).

### 10.4 Outcome for sl_6 ω_3: **P27.6 holds in all three parts** [computed: sl_6 ω_3; scripts and logs below]

* **The canonical basis** (`27_cb_run.py A5_w3 --W 24`, log `27_logs/cb_A5_w3.log`, 138 s, 2.2 GB): `B(∞)_β` for all
  `β ≤ (1,2,3,2,1)` (1123 elements, **25 non-monomial**, in 9 weights, the first at `β = α_2+3α_3+α_4`:
  `θ_3θ_2θ_4θ_3^{(2)} − θ_2θ_4θ_3^{(3)}`), Gram in `δ + qℤ[[q]]` for every `β`; `dim 𝕍_0 = 1120`; `Ψ` unitriangular in the key
  order at all 28 points (0 violations, not built in); 0 interpolation failures; `Ψ(b) = b` checked at two points; max degree
  of the canonical-basis coefficients 8 (window 24); the invariant vector solved from `Δ(E_i)x = 0` has the coefficients
  `(−q)^{ht(λ−w_0ω)}` at all 56 points.
* **(1) the class of L in B:** all 1120 coefficients, at `v = −1/t`, are palindromic polynomials in `ℕ[t]`, none zero; terms
  by `h` **`1, 21, 62, 171, 377, 670, 1028, 1353, 1678, 1644, 1678, 1353, 1028, 670, 377, 171, 62, 21, 1`, total 12 366**;
  the BGG identity `E_k = Σ_λ t^{ht(λ−w_0ω)} d_{λ,k}` holds with all 20 × 1120 pure-tensor coefficients in `ℕ[t]`.
* **(2) front 26's types** (`27_cb_cmp26.py A5_w3`, log `27_logs/cb_cmp26_A5_w3.log`; the second run of that log also saves
  the bijection, `27_data/cb_bij26_A5_w3.json`): **every one of 26's 1120 classes — including the 117 complements
  `m_s − Σ c_T b_T` — expands in my `B` as exactly one element with coefficient 1, and distinct types give distinct
  elements.** The bijection is forced (equality of vectors in `𝕍_0`, exact: the expansions are interpolated with 0
  inconsistencies). Under it: `E_T` = 26's Ext **1120 / 1120**; = the number of summands of the stored minimal resolution
  `kosz26L_A5_w3.json.gz` per type and degree **1120 / 1120** (12 366 summands, by degree as above); the Euler-form Gram
  matrix of my `B` — computed from *my* structured states (`b = Σ_s C_s m_s`, `C = M^{−1}P`) with the word pairing of the
  extended diagram (the basis-theorem formula of `dim_q Hom`, `27_cb_lib.StatePairing`) — equals 26's `C′` (the same pairing
  applied to 26's combinations) in **all 1 254 400 entries at each of 3 random points** (an identity of rational functions
  tested at 3 points mod `p`, not proved exactly); and the pairing factors through `𝕍_0` (200 × 300 extra pairs, direct vs
  via the basis, equal at all 3 points).
* **(3) monomial elements** (`27_cb_mono.py A5_w3`, log `27_logs/cb_mono_A5_w3.log`): the block has 9000 commutation classes of
  states; each has a run-maximal representative `s*` (two consecutive equal letters can be made adjacent iff every letter
  between them commutes with them; any other representative `s` has `m_s` = product of quantum binomials × `m_{s*}`, which is in
  `B` only if it equals `m_{s*}`). `m_{s*} ∈ B` for 1251 classes, hitting **1003 distinct elements; 117 elements of `B` are
  non-monomial**, and they are exactly the images of 26's 117 complement types (`27_cb_cmp26.py`, line "(c)"). Exact
  confirmation for one representative per monomial element: 1003 / 1003.
* Validation of the counting script: sl_4 ω_2 54 classes, 34/34 monomial; sl_5 ω_2 378 classes, 143/143 monomial
  (`27_logs/cb_mono_{A3_w2,A4_w2}.log`) — as R27 found with its own code.

**So (II) holds for sl_6 ω_3, type by type, including the 117 complements: front 26's classes `[P′_T]` are Lusztig's canonical
basis of `𝕍_0`, the complements are exactly its non-monomial elements, and the canonical-basis coefficients of `[L]` are
26's Ext polynomials and the multiplicities of the stored minimal resolution.** [computed: sl_6 ω_3; the identification of
26's classes with `[P′_T]` is 26's Theorem 26.12(a) for its explicit family, and `[P′_s] ↦ m_s` is KIHRT Prop. 4.39 with the
divided-power normalisation.]

### 10.5 PREDICTION P27.7 for D_5 ω_5, recorded 2026-11-30 20:36 — before any run of `27_cb_run.py` on `D5_w5`

(Run before: only `B(∞)_β`, `β ≤ (1,2,3,2,2)`: 2813 elements, 72 non-monomial, 47 s.) *[Corrected 20:47: 78, not 72 — an
addition slip in copying the per-weight counts; the log `27_logs/cb_D5_w5.log` says 78 in 18 weights. Not part of the
prediction, which concerns `𝕍_0`.]* If (II) holds: `dim 𝕍_0 = 1630`;
all coefficients of `[L]` in `B` in `ℕ[t]`, palindromic; terms by `h` `1, 26, 109, 211, 496, 773, 1312, 1567, 2253, 2103, 2406,
2103, …, 1`, total **20 108**; each of 26's 1630 classes (`26_data/terms_D5_w5.json`, 76 complements) is one element of `B` with
coefficient 1, distinct types distinct elements; `E_T` = 26's Ext and = the stored resolution `kosz26L_D5_w5.json.gz` type by
type; Gram of `B` = 26's `C′`; exactly **76** non-monomial elements, = the images of 26's complements. Failure of (II): as
in §10.3.

### 10.6 Outcome for D_5 ω_5: **P27.7 holds in all parts** [computed: D_5 ω_5]

* `27_cb_run.py D5_w5 --W 24` (log `27_logs/cb_D5_w5.log`, 319 s, 4.5 GB): `B(∞)_β`, `β ≤ (1,2,3,2,2)`, 2813 elements (78
  non-monomial, in 18 weights); `dim 𝕍_0 = 1630`; `Ψ` unitriangular at all 28 points (0 violations); 0 interpolation
  failures; max degree 6 (window 24); invariant vector as predicted; **all 1630 coefficients of `[L]` in `ℕ[t]`, palindromic,
  terms `1, 26, 109, 211, 496, 773, 1312, 1567, 2253, 2103, 2406, 2103, …, 1`, total 20 108**; BGG identity with all 16 × 1630
  pure-tensor coefficients in `ℕ[t]`.
* `27_cb_cmp26.py D5_w5` (log `27_logs/cb_cmp26_D5_w5.log`): **26's 1630 classes, including the 76 complements, are 1630
  distinct elements of `B`, each with coefficient 1**; `E_T` = 26's Ext **1630 / 1630**; = the summand counts of
  `kosz26L_D5_w5.json.gz` per type and degree **1630 / 1630**; Gram of `B` = 26's `C′` in all 2 656 900 entries at 3 points;
  pairing factors through `𝕍_0`.
* `27_cb_mono.py D5_w5` (log `27_logs/cb_mono_D5_w5.log`; the first attempt `…_v1_hash_collision.log` stopped on a collision of
  a single random hash among the 1630 basis columns — a defect of the script, fixed by a triple hash; the sl_6 ω_3 count was
  rerun with the fix, `cb_mono_A5_w3.log`, identical result): 22 500 commutation classes, 2216 with `m_{s*} ∈ B`, **1554
  monomial elements, 76 non-monomial**, the latter = the images of 26's 76 complements (`27_cb_monocheck.py`, log
  `27_logs/cb_monocheck_D5_w5.log`).

### 10.7 The other round-1 cases, and §9 with the true basis [computed]

* **sl_6 ω_2, D_5 ω_1** (`27_logs/cb_{A5_w2,D5_w1}.log`, `cb_cmp26_*`, `cb_mono_*`): canonical basis 561 / 449 elements, terms
  4273 / 2854, 26's classes = `B` element by element (561/561, 449/449, no complements), Ext type by type, Gram = `C′` at 2 points,
  all elements monomial. With §10.2 (R27's basis = mine in sl_4 ω_2, D_4 ω_1, sl_5 ω_2; also `cb_cmp26_{A3_w2,D4_w1,A4_w2}.log`:
  26's classes = `B`, Ext and, for D_4 ω_1, the stored resolution type by type), **front 26's family is Lusztig's canonical
  basis in all seven cases with a computed family**: sl_4 ω_2, D_4 ω_1, sl_5 ω_2, sl_6 ω_2, D_5 ω_1, sl_6 ω_3, D_5 ω_5. *A
  posteriori*, every round-1 quantum-group computation of this file that used 26's family "as the canonical basis" (§§4.4,
  5.3, 6.3, 9) is a computation with the true canonical basis in these seven cases.
* **§9, whole states = tight monomials, class by class with the true basis** (`27_cb_tightcmp.py`, logs
  `27_logs/cb_tightcmp_*.log`): the commutation classes of states with `m_s ∈ B` (lexicographic normal forms) equal, as sets and
  with the same element of `B`, the representatives of 26's whole-state classes (`26_data/whole_CASE.json`): 34, 136, 155,
  689, 562, **1251 (sl_6 ω_3), 2216 (D_5 ω_5)**. (26's whole states are found with the KLRW criterion `[q^0]G_ss = 1`; the
  agreement is a computed fact in these seven cases.)

### 10.8 Literature for (II) (searched 2026-11-30 ~20:40–20:55, generic terms; read in the arXiv TeX sources unless said otherwise)

* **KIHRT** (Webster, arXiv:1309.3796v3; TeX source read for this round): Prop. 4.39 (`tilde-iso`): `K^0_q(T̃^λ) ≅ U_q^{−,ℤ} ⊗
  V_λ^ℤ` with `[P^κ_i] ↦ p^κ_i`, and (in its proof) the Euler form of `T̃` is the `q`-adic limit of the Euler forms of the
  cyclotomic `T^{(Nλ_0,λ)}`, matched with `⟨u⊗w,u′⊗w′⟩ = lim ⟨q_N(u⊗w), q_N(u′⊗w′)⟩`, `q_N(u⊗w) = uv_{Nλ_0}⊗w`; the functor
  `r_N : T̃^λ → T^{(Nλ_0,λ)}` is full, and faithful in degree `d` for `N ≥ N(d,μ)`. **No canonical-basis statement.**
* **WebCB** (Webster, arXiv:1209.0051v5): Thm 8.7 / Cor. 8.10 — orthodox = canonical basis for the *cyclotomic* tensor product
  algebras (as read and reported by R27; **not re-read here**). Not `T̃`.
* **Weighted KLR algebras** (Webster, arXiv:1209.2463, TeX source of the 2016 version read): Thm A (introduction) and the first
  theorem of §3.3 ("Relations to tensor product algebras", Thm 3.11 by my count of the source): `T̃^λ_{λ−ν}` is the reduced
  quotient (dots on the `0`-labelled strand set to 0) of the weighted KLR algebra of the Crawley-Boevey quiver of `λ = Σλ_j`,
  `W^ϑ_ν ≅ T̃^λ_{λ−ν} ⊗ 𝕜[t]`; Thm 4.5 (`thm:R-ext`): `W^ϑ_ν` is the Ext-algebra of pushforwards `Y_i` of constant sheaves on the
  representation space of the CB quiver, intertwining Verdier duality; Cor. 4.7 (`cor:positive-grading`): positivity; §4.4: an
  injective map from its Grothendieck group to Hall algebras. **No statement that the indecomposable projectives of `T̃` give
  Lusztig's tensor-product canonical basis of `U^- ⊗ V_λ`** (the only mention of canonical bases is a pointer to WebCB and to
  the analogous Varagnolo–Vasserot argument). This is the categorical half of a possible proof: indecomposable projectives ↔
  simple perverse sheaves occurring in the `Y_i`.
* **Fang–He**, "Canonical bases of tensor products and positivity properties", arXiv:2510.12154v2 (TeX source read): Lemma 2.2
  (`isomorphism varphi`): for `ζ ∈ X`, `λ ∈ X^+`, `M_ζ ⊗ Λ_λ ≅ (fθ_λf)_{ζ⊙λ}` ⊂ the Verma module of a "thickened" quantum group
  `Ũ` (vertex set `I ⊔ I′`, `θ_λ = Π_j θ_{j′}^{(⟨j,λ⟩)}`); Lemma 3.1: Lusztig's canonical basis of `M_ζ ⊗ Λ_λ` (Verma ⊗ simple)
  exists, defined by `Ψ` and triangularity as here; **Thm 3.6** (`positivity of transition matrix`): `φ_{ζ,λ}` is a bijection
  from `B((fθ_λf)_{ζ⊙λ})` (images of canonical basis elements of `f̃` lying in `fθ_λf`) onto `B(M_ζ ⊗ Λ_λ)`. Since `Ψ` on
  `M_ζ ⊗ Λ_λ` does not involve `ζ` (`K̃` never acts on the left factor), this is the quantum half of (II) **for one red strand**;
  for two red strands (`f ⊗ V(ω) ⊗ V(ω*)`) no such statement is made (the multi-factor results, Thm 6.3, concern tensor products of
  integrable modules only; not read in full). They cite Li, *Tensor product varieties, perverse sheaves, and stability
  conditions*, Selecta Math. 20 (2014), Thm 7.17, for the bijection by perverse sheaves (**not read**). Fang–Lan,
  arXiv:2504.14199 (abstract only): integrable highest weight modules only. Lacabanne–Vaz-type dg-categorifications of
  Verma ⊗ integrable (arXiv:2103.14760, search snippet only): `sl_2`, dg.
* **Conclusion: no source states (II) for `T̃^{(ω,ω*)}`.** The closest statements are Fang–He Thm 3.6 (quantum side, one simple
  factor) and the weighted-KLR geometry (Thm 3.11 + Thm 4.5 + Cor. 4.7; categorical side). A proof along R27's repair (1) is
  outlined in §11.2 with its unchecked steps.

## 11. Status (round 2, after R27; supersedes §7) [after R27]

Labels as in README_FOR_PROVERS. "[lit, read]" = read in the source for this round; "[lit, R27]" = as read and reported by
R27, not re-read here; "[lit, memory]" = from memory, not re-read.

### 11.1 Table

| statement | status |
|---|---|
| **Theorem 27.1(I)(a)** `[L] = Σ_T E_T(−q)[P′_T]` | **proved** given 25 Cor. 25.7 (theorem mod lit., R25), 24 Lemma 24.3, (F4) where a family is computed (26), `q = q_W^{−1} = v^{−1}` [lit, R27] (§5.1′) |
| **Theorem 27.1(I)(b)** `[L] = Σ_λ (−q)^{ht(λ−w_0ω)} 1⊗v_λ⊗v′_{−λ}` | **proved** given KIHRT Lemma 7.3, Prop. 7.5 + proof, Prop. 4.33, Lemma 4.36, Prop. 4.39 + proof [lit, read], 26 (F3); the normalisation is **derived** (E3), the transfer to `T̃` written out (E4); coefficients `(−q)^{ht}` proved directly (§5.1′ Step 1) and computed in all cases |
| **Conjecture 27.1(II)** `[P′_T] = b_T` (Lusztig's canonical basis) | ~~**conjecture**~~ **[after 30 / R30] theorem modulo the literature listed in 30 §2** (= 30 Thm 30.1(c); including Webster's WebCB Thm 7.4, whose proof is a sketch at one condition — or without it, via 30 Prop. 30.7′, not yet refereed); **refereed in R30** (route §11.2 carried out in 30); **computed** for sl_4 ω_2, D_4 ω_1, sl_5 ω_2, sl_6 ω_2, D_5 ω_1, **sl_6 ω_3, D_5 ω_5** (§10; the last two with 117 / 76 complements, predictions P27.6 / P27.7 recorded before the runs and held); R30 checked it independently in the cyclotomic model (sl_4 ω_2, sl_5 ω_2) |
| round-1 formula `E_T(−q) = (−q)^N[b_T](x)` | = (I) + (II): theorem given (II); computed type by type in the seven cases. **[after 30 / R30]** = 30 Cor. 30.10(c): theorem modulo the literature of 30 (same dependence on WebCB Thm 7.4 / Prop. 30.7′ as (II)); (F4) no longer needed for (I)(a) (30 Cor. 30.10(b)); (I)(b)'s transfer step now rests on 30 Props 30.2–30.3, Thm 30.1(d′) (30 §7, E6) |
| Observation 27.1″ (`d_{J,T}` = Ext of standards = hyperbolic stalks) | the identity `E_T = Σ_J t^{|J|}d_{J,T}` is a theorem given (I); the Ext/stalk readings are **computed** (15 497 pairs, six cases) and need the inputs listed in §5.1′ (E5) |
| round-1 quantum-group runs §5.3 (`27_qgroup*.py`) | **computed**: the `K_0` identity with 26's family (26's Cartan data + class of `L`); **not** a test of (II) (E1); D_5 ω_5 = a consistency check against public targets (E7); a posteriori about the true basis, since 26's family = `B` in all seven cases (§10.7) |
| §9 whole states = tight monomials; complements = non-monomial elements | **computed** with the true canonical basis, class by class, seven cases (§10.7); a consequence of (II) + positivity in general (E6) |
| Observation 27.5 (R1), 27.5′ | **computed** (geometric: 7 complete + partial data; quantum side: true basis in the five cases of §4.4 and in sl_6 ω_3, D_5 ω_5 via §6.3) |
| Prop. 27.2; Lemma 27.3, Prop. 27.4 | **proved** (27.3, 27.4 given 23's `D_n ω_1` model) |
| (27.6) | **[lit, R27]** Proudfoot Thm 4.3 + Rem. 4.4 via the `P/B`-bundle (E9) |
| (S), (R) types; threshold lower bounds | **conjectural**, conditional including the KL Ext polynomials (E12) |
| P27.1, P27.3, P27.4, P27.5 | held (computed); P27.2 **failed** (§4.3) |

### 11.2 A route to a proof of (II) (R27's repair (1)) — an outline, NOT a proof

1. [lit, read] KIHRT Prop. 4.39's proof: `r_N : T̃ → T^{(Nλ_0,ω,ω*)}` (add a red strand `Nλ_0` on the left, impose the violating
   relation) is full, and faithful in degree `d` on a fixed weight space for `N ≥ N(d, μ)`; `[r_N P] = q_N[P]`.
2. For `N` large: `End(r_N P′_T)_0` is the image of `End(P′_T)_0 = κ` (positivity), so `r_N P′_T` is indecomposable; and
   `Hom(r_N P′_T, r_N P′_U)_0` is the image of `Hom(P′_T,P′_U)_0 = 0` for `T ≠ U`. **Unchecked:** that `r_N` commutes with the
   duality `⊛`, so that `r_N P′_T` is the *self-dual* indecomposable.
3. [lit, R27] WebCB Thm 8.7: the self-dual indecomposable projectives of the cyclotomic `T^{(Nλ_0,ω,ω*)}` give Lusztig's
   canonical basis of `V(Nλ_0) ⊗ V(ω) ⊗ V(ω*)` (symmetric type, characteristic 0).
4. Quantum side (**not written**): `q_N` intertwines `Ψ` (the first-factor part of `Θ` lies in `U^-`; the bar involution of
   `V(Nλ_0)` is induced from `f`), maps `B(∞)_β` bijectively onto `B(V(Nλ_0))_{Nλ_0−β}` for `N` large (Lusztig 14.4.11-type
   statement [lit, memory]), hence maps Lusztig's canonical basis of `𝕍_0` bijectively onto the canonical basis of the target
   weight space (uniqueness in Lusztig 27.3; independence of bracketing, 27.3.6 [lit, memory]).
5. Then `q_N[P′_T] = [r_N P′_T]` is a canonical basis element, equal to `q_N(b)` for a unique `b ∈ B`, and `q_N` is injective on
   `𝕍_0` for `N` large: `[P′_T] = b`. **Unchecked:** the compatibility of KIHRT's right-multiplication model and WebCB's
   identification with Lusztig's conventions used here (§5.1′), at the level of the canonical bases.
Alternative for one red strand only: Fang–He Thm 3.6 (quantum) + weighted KLR Thm 3.11, Thm 4.5 (categorical), §10.8.

### 11.3 What round 2 did not check

* Lusztig's book (almost orthonormality and characterisation of `B(∞)`, Ch. 14; positivity) is cited from memory; it is used in
  §10.1 step 1 for "a monomial with `(m,m) ∈ ℤ[[q]]` has integer coefficients" and for the sign `+`. The output is checked
  (Gram in `δ + qℤ[[q]]`, count `P(β)`), and a posteriori by equality with R27's basis (three cases) and with 26's family (seven).
* The Gram-matrix equality `Gram(B) = C′` (§10.4, (b)) is tested at 2–3 random points mod `p`, not as an exact identity of
  rational functions (it follows exactly from the vector equality of (a) and the factorisation of the pairing through `𝕍_0`,
  which is itself only tested at points).
* The identification of 26's class vectors with the `[P′_T]` is 26's Theorem 26.12(a) for its explicit family (klrw products
  for the complement idempotents); the vector equality of §10 itself uses no klrw.
* WebCB, Proudfoot, KWY, Li (2014) Thm 7.17, Fang–He Thm 6.3: not (re-)read. The convention `q_W = v` and the direction of the
  degree shift: R27 §1.1, not re-derived.
* No canonical-basis computation beyond D_5 ω_5 (D_6 ω_1, sl_7 ω_3, the thresholds) was attempted.

### 11.4 Failed or withdrawn in round 2

* **Withdrawn:** round 1's "verified by an independent quantum-group computation type by type" (E1) and "proved modulo Webster's
  `K_0` theorem" for the canonical-basis clause (E2); the quotation "with fewer and fewer tight monomials" (E6); "Lusztig 27.3"
  as a source for the almost-orthonormality characterisation (E6).
* Process failures (no effect on results): the first D_5 ω_5 monomial count stopped on a hash collision of a single random
  functional among 1630 basis columns (script defect, fixed by three functionals; logs `cb_mono_D5_w5_v1_hash_collision.log`,
  `cb_mono_A5_w3_v1_single_hash.log`); an addition slip (72 for 78) in the preamble of P27.7, corrected at 20:47.
* No prediction of round 2 failed.
