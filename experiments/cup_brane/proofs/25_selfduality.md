# 25 — Self-duality of the cup's resolution (Conjecture 24.22)

## REVISION NOTES (after R25, the referee report `R25_referee.md`; fixer = round 2, 2026-11-30; changed text marked "[after R25]")

R25's verdict: no mathematical error in Lemmas 25.1–25.4, Prop. 25.5, Theorem 25.6, Corollary 25.7; Cor. 25.7 is a
theorem modulo the cited literature once the repairs E1–E5 are made. All repairs are applied; none is declined. The one
point where I do not follow R25 is optional (E5, characteristic; reason there). Sources re-read by me for this round, from
fresh arXiv TeX in the session scratchpad (never executed):
* KIHRT 1309.3796 **v3** (12 Aug 2015; v1 Sep 2013 and v2 Jul 2014 also exist). Numbering recomputed from the v3
  theorem counters (`\newtheorem{thm}{Theorem}[section]`, all theorem-like environments share it; commented-out and
  `\excise{}`d environments not counted): Def. 4.3 `viol-def`, Def. 4.7 `T-def`, Prop. 4.16 `basis`, Prop. 6.21 `serre`,
  Lemma 7.3 `lem:Lco-simple`, Prop. 7.11 `Lco-bra`, Def. 7.12 (ribbon functor), Prop. 8.3 `fin-dim`, Thm. 8.11.
  Section numbers as in v3: §4 tensor product algebras, §6 braiding functors, §7 rigidity structures, §8 knot invariants.
* Brundan 2305.05122 **v2** (3 Aug 2025): Lemma 11.1 `step`, Lemma 11.2 `logs`, Lemma 11.3 `lugs` (one counter per
  section; §11 "Homological dimensions").

Repairs:
* **E1 (the Serre step).** Theorem 25.6 step 3 now cites the real inputs — KIHRT Prop. 6.21 (`𝔖 = ℜ𝔖′`) and Prop. 7.11
  (`𝔹_{σ_1}L_co ≅ L_{λ*}[−2ρ^∨(λ)](−2⟨λ,ρ⟩−⟨λ,λ⟩)`), applied once for `ω` and once for `ω*` — and writes the
  bookkeeping out (§2.6, step 3(a)–(f)): one braiding sends the cup to the dual cup shifted by `N`; two braidings and the
  shift `(2⟨ω,ω⟩)` of `𝔖′` at weight 0 give `𝔖L ≅ L[2N](−2N)` (cohomological `[·]`, KIHRT's internal `(·)`), which is
  KIHRT Thm. 8.11. Every statement was checked by me in the v3 TeX. I agree with R25 that KIHRT's printed proof of Thm.
  8.11 ("follows immediately from Proposition `serre`") leaves Prop. 7.11 implicit. §0, §L and §3 changed accordingly.
* **E2 (label).** The parenthetical after Theorem 25.6 is relabelled. Proved: `R^⋆ ≅ L^⊛⟨−2N⟩` and `L^⊛ ≅ L⟨k⟩` for
  some `k` (Prop. 24.1). Only the normalisation `k = 0`, i.e. `R^⋆ ≅ L⟨−2N⟩`, rests on "`L` is one-dimensional at each
  cup state", which is **[computed]** (20 §5: sl_4 ω_2, D_4 ω_1, sl_5 ω_2). KIHRT Lemma 7.3 is no longer cited for it.
  It does not say this. A sentence in Cor. 25.7 records that 25.7 does not use it.
* **E3 (Brundan citation, harmonised with 24).** Prop. 25.5 and 24 Lemma 24.23 now name the same route: Brundan Lemma 11.1
  (`step`) + the change-of-rings inequality. Both say that Lemma 11.2 (`logs`) at `λ = 0` is, in substance, these two
  steps (its proof resolves over `A_λ`, applies `j^λ_!` and uses `step`).
  Also: `A_{≥0} = A_0 = T^+` (the special idempotents of the other strata are killed, so `ē_0 = 1`) replaces "Morita
  equivalent"; the base-change paragraph now uses the standard argument (Ext commutes with the flat extension `κ → κ̄` for
  finitely generated modules; `pd ≤ d` iff `Ext^{d+1}(M, −) = 0` on finitely generated modules). In 24: one paragraph
  after the proof of Lemma 24.23, and one line in 24's REVISION NOTES. The paragraph also corrects 24's "the Noetherian
  hypotheses enter only from Lemma 11.2 on" to "from Lemma 11.3 (`lugs`) on".
* **E4 (stale rows of §1.2).** Both runs were left to finish under the watchdog; no duplicate was started. `ps` at
  04:38: the sl_6 ω_2 run was still running and the D_5 ω_1 rerun was queued.
  * **sl_6 ω_2** (`dual_A5_w2_cup1_dual.log`): finished 04:45, exit 0, 2873 s, peak 4.32 GB.
  * **D_5 ω_1 rerun** (`dual_D5_w1_cup1_dual_rerun.log`, started 04:46 by `25_batch3.sh`): finished 05:07, exit 0,
    1284 s, peak 4.29 GB.
  At the one cup state tested in each (`W2 2 1 3 2 4 3 5 4 W4`, resp. `W1 1 2 3 4 5 3 2 1 W1`), the `⋆`-dual of the
  whole brane has fibre homology `binom(8,k)` in fibre degree `k` and internal degree `−16 + 2k` (`N = 8`), exactly
  prediction (P1). `d²` ok and the control is ok. Both rows are updated, labelled [computed], one cup state, dual only.
  Also recorded: the queued D_4 `25_indcoind.py` check was killed again by the watchdog, at 4 GB (§2.2).
* **E5.** §L: `𝔖 = 𝔑𝔖′` → `ℜ𝔖′`. §0 inputs now list Prop. 6.21 and 7.11. *Characteristic (R25's optional remark: only
  Cor. 25.7 needs characteristic 0):* recorded in §2.6, but the statement of Theorem 25.6 stays at characteristic 0.
  Reason: the homological epimorphism `T̃ → T^+` (24 Thm. 24.4) rests on 1611.06541, whose identification of the Steinberg
  algebra is geometric over `ℂ`. 24 transfers it only to fields `κ ⊇ ℚ`. Prop. 25.5's base change is also argued only
  for `κ ⊇ ℚ`. A positive-characteristic version would need these re-checked, and I have not done that.
* **New after R25.** §0 opens with the final statement (exact hypotheses and conclusions, literature inputs with exact
  citations, what is not claimed). Cor. 25.7 states the top and bottom terms (`P_0 = P_L`, `P_{2N} = P_L⟨2N⟩`), one line
  from (CY). §3 records R25's independent confirmations, labelled as R25's, and the status "refereed".

## RESUME NOTES (keep at the top; saved after every finished result)

* 2026-11-30 02:26, start. Read: README_FOR_PROVERS, STATUS, 24 (§0, §3.1, §§6–8 in full), PROOFS.md §§1–2.2,
  22 (How to run, §§0–1, §3), 22_load.py docstring, 24_selfdual.py and its log.
* Plan. Part 1 (evidence): `checks/25_dual.py` — load a brane file (22-brane-v1), apply the flip anti-involution `⋆`
  to every entry, transpose, and test at chosen states whether the dual complex is exact except at the top, with top
  homology `≅ L` (Singular over `κ[x_s]` as in 24_selfdual, and a cheap certificate by the dots-to-zero complex,
  §1.2 below). Part 2 (proof): the homological route (b) — reduce `RHom_{T̃}(L, T̃)` to `RHom_{T^+}(L, T^+)` (KIHRT's
  Serre functor) by a vanishing `RHom_{T̃}(L, T̃e(t)) = 0` for every state `t` with a black strand outside the red
  strands, which follows from an induction/coinduction lemma (`T̃e_{(i|·)} ≅ CoInd_R`, proved from the basis theorem).
* Literature reader (subagent) launched 02:30 for: KIHRT Serre functor / finite global dimension statements, global
  dimension of `T̃`, stratifying ideals.

* 02:55 Coordinator: R24b (referee of 24 §§6–8) has a proved fibre criterion (R24b §2.3, Lemma R1) and code
  `checks/R24b_sdfiber.py` (run on the minimal/Koszul complexes of 23, not on the branes); Lemma 24.21 needs finiteness of
  the resolution as a hypothesis. Literature readers' reports (02:45, 03:05) in §L below. `25_dual.py` = R24b's fibre
  criterion adapted to the 22-brane format (functions copied, attributed).

* 03:35 DONE so far. (a) sl_4 ω_2 whole brane, all 180 states, parameters 1 (mod p) and random parameters (over ℚ):
  (P1), (P2) confirmed exactly (`25_logs/dual_A3_w2_all_one.log`, `dual_A3_w2_all_rand1_QQ.log`). (b) Negative control
  (brane without the top envelope): dual non-acyclic at 8 non-cup states — (P3) confirmed. (c) Single envelopes of sl_4:
  (P4) confirmed at all 180 states for all 6 envelopes, internal shift −4 = −N (`25_envcompare.py`); chain level:
  `τ⋆(x) = ±(partner entry)` for all 200 envelope entries, signs = a vertex gauge (`25_logs/envchain_A3_w2.log`);
  gluing entries: 226 of 257 map to scalar multiples of brane entries. (d) PROOF FOUND (route (b)): Lemma 25.2
  (`Ae_{(i|·)} ≅ Hom_B(e_{(·|i)}A, B)`, from the basis theorem + Bruhat support lemma 25.1), Cor. 25.3, Lemma 25.4
  (homological epimorphism ⇒ stratifying ideal), Prop. 25.5 (pd L < ∞: Webster 1611.06541 Lemma 2.34 + Brundan
  2305.05122 Lemma 11.2 `logs` + KIHRT Prop. 8.3), Theorem 25.6 (SD for every minuscule pair). Checks of Lemma 25.2's
  ingredients: `25_indcoind.py` (logs `25_logs/indcoind_*.log`; 0 failures; D_4 run killed at 3 GB — rerun later).
  Batch `25_batch1.sh` (D_4 ω_1, D_4 ω_3, sl_5 ω_2 samples) running since 03:03. NEXT: write §2 (proof) in full, then
  §1 tables, then larger branes (sl_6 ω_2, D_5 ω_1, sl_6 ω_3 at cup states).

* 04:20 Proof written in full (§2), repaired after an internal pre-referee read (Opus sub-agent; report in the session
  scratchpad `preref25.md`: no fatal error; G1 shift/normalisation of `L^⊛`, G2 cite the Tor proof of Lemma 24.21 and
  relabel the palindromic remark, G3 length 2N, G4 sign of the Serre shift — all applied). §1 written (tables), §3, §L.
  24 now has Lemma 24.23 (= Prop. 25.5). Batch 1 done (D_4 ω_1, D_4 ω_3, sl_5 ω_2: as predicted). Batch 2 running
  (`25_batch2.sh`: envchain D_4 ω_1, sl_5 ω_2; D_5 ω_1 and sl_6 ω_2 at one cup state, dual only; indcoind D_4).
  If resumed: fill the placeholder RESULTS_BIG in §1 from the D_5 ω_1 / sl_6 ω_2 logs; then hand back.
* 04:55 Chain-level envelope duality done for sl_5 ω_2 (all 2056 entries) and D_4 ω_1 (matched part); §1.4 filled. The
  D_5 ω_1 cup run of batch 2 was killed at 6 GB (klrw product caches; `25_dual.py` now clears them inside the fibre
  loop); rerun queued as `25_batch3.sh` after the sl_6 ω_2 run (`dual_A5_w2_cup1_dual.log`). sl_6 ω_3 not attempted
  (estimated millions of klrw products per state).
* 04:38 **Fixer after R25 (round 2), start.** Read README_FOR_PROVERS, R25 in full, 25 in full, 24 Lemma 24.23. `ps` at
  04:38: `dual_A5_w2_cup1_dual` running since 03:57 (4.5 GB, 41 min CPU; watchdog 6 GB / 9000 s); `25_batch3.sh` waiting
  for `25_batch2.sh` (D_5 ω_1 rerun not started). No duplicates started. Plan: E1 (re-read KIHRT 6.21, 7.11, 8.11 in the
  TeX), E2, E3 (+ one paragraph in 24), E5, §0 final statement, §3 referee confirmations; E4 last, from the logs.
* 04:45 KIHRT v3 and Brundan v2 TeX re-read (scratchpad `kihrt/`, `brundan_src/`; numbering script
  `kihrt_scripts/num.py`, scratchpad). REVISION NOTES and §0.0 written. **sl_6 ω_2 dual run finished** (exit 0, 2873 s,
  peak 4.32 GB): cup state `W2 2 1 3 2 4 3 5 4 W4`, dual fibre homology `binom(8,k)` at internal degree `−16 + 2k` —
  as predicted. `25_batch2.sh` now runs `indcoind_d4w1_i2` (watchdog 4 GB / 3000 s); then `25_batch3.sh` starts the D_5
  ω_1 rerun (6 GB / 9000 s). Next: §1.2 row, E1 text in §2.6, E2, E3, §L, §3, 24.
* 04:50 DONE (clock checked with `date`): §1.2 sl_6 row; E1 (§2.6 step 3 (a)–(f)); E2 (Thm. 25.6 parenthetical, Cor. 25.7 hypotheses); E3 (Prop.
  25.5 steps 2–3, base change; 24: one paragraph after Lemma 24.23 + one line in its REVISION NOTES); E5; §L; §3 (status
  "refereed", R25's confirmations). Remaining: E4 — D_5 ω_1 rerun outcome (waiting; background waiter on
  `25_batch3.sh`), then fill `E4_PLACEHOLDER` in the REVISION NOTES and the D_5 row.
* 04:56 `indcoind_d4w1_i2` (batch 2) killed at 4 GB after 55 s (recorded in §2.2, §3). D_5 ω_1 rerun started 04:46
  (batch 3), RSS flat at ~4.1 GB since 04:50, in the fibre computation at its one cup state. Waiting until ~05:45 at
  most; if unfinished then, the row says so with the time of the check. Placeholders left: `E4_PLACEHOLDER` (REVISION
  NOTES), `D5_STATUS_PLACEHOLDER` (§3 Computed), the D_5 row of §1.2.
* 05:08 **D_5 ω_1 rerun finished** (exit 0, 1284 s, peak 4.29 GB): cup state `W1 1 2 3 4 5 3 2 1 W1`, dual fibre
  homology `binom(8,k)` at internal degree `−16 + 2k`, as predicted. E4 filled (REVISION NOTES, §1.2 rows and
  paragraph, §3). No jobs of 25 running (`25_batch2.sh`, `25_batch3.sh` ended). **Round 2 (after R25) complete;
  nothing left to do.**

**PREDICTIONS (recorded before the first run of `25_dual.py`, whose log starts 02:57:55; the label "03:10" first written here was a wrong guess of the clock, corrected at 03:50).**
* (P1) For every brane file (sl_4 ω_2, D_4 ω_1, D_4 ω_3, sl_5 ω_2, sl_6 ω_2, D_5 ω_1, sl_6 ω_3), at parameters 1 and at a
  random non-zero rational specialisation of `r, t, u`: the `⋆`-dual of the brane has acyclic dots-to-zero fibre at
  every state `s` that is not a cup state (in particular at every state with a black strand left of `W_L` or right of
  `W_R` — this part is *forced* by Lemma 25.3 below, given that the brane resolves `L`); at each cup state `W_L w W_R`
  the fibre homology is `binom(N, k)` in fibre-homological degree `k`, internal degree `d_0 + 2k`, with
  `d_0 = −2N` when the brane's projective at `(J = ∅, U = ∅)` is placed in degree 0. I.e.
  `RHom_{T̃}(L, T̃) ≅ (L⟨−2N⟩)^⋆[−2N]`.
* (P2) The original brane passes the same test with `d_0 = 0` (control of the machinery).
* (P3) Negative controls: the dual of the truncated brane (envelope of `J = P` removed) and the dual of the single
  envelope `S_∅` are **not** resolutions of `L` (some non-cup fibre is not acyclic, or the cup pattern fails).
* (P4) Single envelopes: `D(S_J)` has fibre homology only in fibre-degrees `≤ N` (i.e. `Ext^i(Δ_J, T̃) = 0` for
  `i ≠ N`), and at every state `s` its graded fibre homology equals that of the *original* envelope `S_{J'}`,
  `J' := w_0J` (the order ideal of the weight `w_0 μ_J`), at the mirrored state `τ(s)`, up to one overall internal
  shift: `D(S_J) ≅ τ(S_{J'})` up to shift.

**Labels.** [lit] theorem in the literature (citation, hypotheses checked); [proved] full argument here; [computed]
(field / prime, which states); [expected]; [open].

## 0. Results in brief

### 0.0 The final statement [after R25; refereed in R25, repairs E1–E5 applied]

**Theorem (= Theorem 25.6 + Corollary 25.7) [proved here, from the cited literature].**

*Hypotheses.*
* `g` is a simple Lie algebra of simply-laced type (A, D, E). `ω` is a **minuscule** fundamental weight: any `ω_i` of
  `A_n`; `ω_1, ω_{n−1}, ω_n` of `D_n`; `ω_1, ω_6` of `E_6`; `ω_7` of `E_7` (`E_8` has none). `ω* := −w_0ω`.
* `κ` is a field of **characteristic 0**.
* `A = T̃^{(ω,ω*)}_ν` is the KLRW (tensor product) algebra with exactly **two red strands**, labelled `ω` (left) and `ω*`
  (right), and black strands of total weight `ν = ω + ω*`, i.e. the **weight-0** space of `V(ω) ⊗ V(ω*)`. There are
  `N := ht ν = 2⟨ρ^∨, ω⟩ = dim G/P_ω` black strands.
* *Parameters.* The statement holds for Webster's (= KIHRT's) undeformed algebra `T̃` and, equally, for the project's
  presentation (README_FOR_PROVERS) with **all** parameters `r_c, t_{cc′}, u_k` **non-zero** (arbitrary values in
  `κ^×`, parameters 1 included). The two are isomorphic as graded algebras by an explicit generator-wise rescaling that fixes
  every idempotent `e(s)` (21 Remark 1.2; 24 §1.1), hence also `Γ_±` and `L`. Not covered: any parameter equal to 0
  (e.g. `r = 0`, the degenerate algebra). Lemmas 25.1–25.2 and Cor. 25.3 hold there too; Prop. 25.5 and KIHRT do not apply.
* *Grading.* Webster's KLRW grading. It equals the project's `q`-grading: dot 2, same-colour crossing −2, adjacent colours
  1, non-adjacent 0, red–black 1 if the colours match and 0 otherwise (24 §1.1).
* `L` is the cup: the unique simple `A`-module killed by `Γ_+ + Γ_-`, i.e. by every idempotent with a black strand
  outside the red strands (24 Prop. 24.1; it is KIHRT's `L_co`). `P_• → L` is its minimal graded projective resolution.

*Conclusions.*
1. *(Self-duality; Thm. 25.6.)* `Ext^i_A(L, A) = 0` for `i ≠ 2N`. As right `A`-modules, `R := Ext^{2N}_A(L, A)` satisfies
   `D(R) ≅ L⟨2N⟩`, `D = Hom_κ(−, κ)`, with `L` normalised as in 3. Equivalently, `Hom_A(P_•, A)^⋆` is a minimal graded
   projective resolution of `R^⋆ ≅ L^⊛⟨−2N⟩`, and `L^⊛ ≅ L⟨k⟩` for some `k`. Only `k = 0` is computed rather than proved
   (E2).
2. *(Length.)* `P_•` is finite of length exactly `2N`: `pd_A L = 2N`. Its end terms are `P_0 = P_L` and `P_{2N} = P_L⟨2N⟩`.
3. *(Linearity at every type; Cor. 25.7.)* Normalise by Webster's positive grading (24 Thm. 24.2; 1611.06541
   `cor:pos-grading`). There `A` is graded Morita equivalent to a non-negatively graded basic algebra `B` with
   `B_0 = ∏_T κ`, and every simple `L_T`, `L` included, is placed in degree 0, i.e. its image in `B`-gmod is the
   one-dimensional simple in degree 0. Then for every type `T`, every `h` and
   every `j`: `Ext^h_A(L, L_T⟨j⟩) = 0` unless `j = h`. In other words, the graded space
   `EXT^h_A(L, L_T) = ⊕_j Ext^h_A(L, L_T⟨j⟩)` is concentrated in internal degree `h`, and
   `P_h ≅ ⊕_T P_T⟨h⟩^{⊕ dim Ext^h(L, L_T⟨h⟩)}`. Here the multiplicity of `P_T⟨j⟩` in `P_h` is `dim Ext^h(L, L_T⟨j⟩)`, the
   shift convention of 24 Prop. 24.6.
4. *(CY.)* `dim Ext^h_A(L, Y) = dim Ext^{2N−h}_A(Y, L⟨2N⟩)` for every finite-dimensional graded `A`-module `Y`.

*Literature inputs (exact citations; each checked in the TeX by 24, R24, R24b, R25 or me, as stated in §L).*
* KIHRT = Webster, *Knot invariants and higher representation theory*, arXiv:1309.3796, numbering of **v3**:
  * Def. 4.3 and Def. 4.7: `T^+ = T^{(ω,ω*)}_0 = A/Γ_+`.
  * Prop. 4.16: basis of `T̃`, alongside the project's 01 Thm. A.5.
  * Lemma 7.3 (statement and proof): `L_co` is the unique simple of `T^{(λ,λ*)}_0` killed by all `E_i`.
  * Prop. 8.3 (`fin-dim`), its *proof*: `gl.dim T^+ < ∞` for minuscule labels.
  * **Prop. 6.21** (`serre`): `𝔖 = ℜ𝔖′`.
  * **Prop. 7.11** (`Lco-bra`): `𝔹_{σ_1}L_co`.
  * Thm. 8.11 is the consequence of 6.21 and 7.11 (§2.6 step 3).
* Webster, arXiv:1611.06541:
  * Lemma 2.34 (`lem:E-filtration`, graded triangular basis), `thm:steadied` (first sentence), `thm:wKLR`, with 1409.4461
    §5.1 (reduced weighted KLR algebra `= T̃`).
  * For conclusion 3 also `prop:ext-algebra` and `cor:pos-grading` (positivity, 24 Thm. 24.2).
* Brundan, *Graded triangular bases*, arXiv:2305.05122 **v2**:
  * Lemma 7.2 (`previousl`). With Lemma 2.34 it gives the homological epimorphism `A → T^+` (24 Thm. 24.4).
  * Lemma 11.1 (`step`) + change of rings (= Lemma 11.2 `logs` at `λ = 0`). This gives `pd_A L < ∞` (Prop. 25.5 = 24
    Lemma 24.23).
* For the shift in 1 and 3 only: linearity at the type of `L` (24 Prop. 24.6, from Koszulity of `T^+`, 24 Thm. 24.5).
  KIHRT's explicit internal shift in Thm. 8.11 plus positivity gives the same.
* New here (proved in §2): Lemma 25.1 (Bruhat support), Lemma 25.2 (left induction = right coinduction), Cor. 25.3, Lemma
  25.4 (stratifying ideal), and the assembly in 25.5–25.7.

*What is NOT claimed.*
* **Koszulity of the block** (of `T̃`). Resolutions of the simples other than `L` are not addressed.
* That the **stored branes** (22) resolve `L`. That is computed: a complete finite verification for sl_4 ω_2 at all 180
  states, and samples elsewhere (§1.2). The theorem concerns the abstract minimal resolution of `L`.
* The **geometric description of the terms** (23's model, Conjecture 23.2.1). The theorem gives the shape (length,
  linearity, end terms), not which `P_T` occur.
* The type-by-type symmetry `h ↔ 2N − h` of the multiplicity table. It needs property (S) of 24 §3.1, which is computed
  only (Remark 2.8.5(a)).
* `k = 0` above (`L` `⊛`-self-dual in degree 0). It rests on the computed support of `L` (E2).
* Anything for non-minuscule labels (where `pd L = ∞` is expected; R25 §6, §3 below), for a parameter equal to 0, in
  positive characteristic, or for more than two red strands.

### 0.1 The results in brief (the pre-referee summary, with the citations corrected after R25)

* **Theorem 25.6 (self-duality) [proved here, from cited theorems].** For every simply-laced `g` and every minuscule `ω`
  — `Λ⁴ℂ⁸`, the half-spin representations, `E_6`, `E_7` included — and a field `κ` of characteristic 0:
  `Ext^i_{T̃}(L, T̃) = 0` for `i ≠ 2N`, and `R := Ext^{2N}_{T̃}(L, T̃) ≅ D(L)` up to an internal shift, as right modules
  (`D = Hom_κ(−, κ)`). Equivalently: `Hom_{T̃}(P_•, T̃)^⋆` is again a (minimal) projective resolution of `L^⊛ ≅ L` up to
  shift, placed in homological degrees `0, …, 2N`; with `L` in degree 0 of Webster's positive normalisation,
  `D(R) ≅ L⟨2N⟩`. This is Conjecture 24.22, for all minuscule pairs (finiteness of the resolution: Prop. 25.5 = 24
  Lemma 24.23).
  * *Inputs from the literature:* KIHRT's Serre functor for the cyclotomic algebra `T^+ = T^{(ω,ω*)}`. *[After R25
    (E1, E5):]* that is 1309.3796 v3 Prop. 6.21 (`serre`, `𝔖 = ℜ𝔖′`) + Prop. 7.11 (`Lco-bra`, applied twice) + the
    shift `𝔖′` at weight 0, which together give Thm. 8.11; plus Prop. 8.3 (`fin-dim`, proof). Further: the homological
    embedding `T̃ → T^+` (24 Thm. 24.4: Webster 1611.06541 + Brundan 2305.05122 Lemma 7.2), the basis theorem, and for
    finiteness Brundan's Lemma 11.1 (`step`) + change of rings (= Lemma 11.2 `logs`; as in 24 Lemma 24.23; after R25
    (E3)).
  * *New here:* **Lemma 25.2** — for every KLRW algebra and every colour `i`, induction with a new strand at the far
    left equals coinduction with the new strand at the far right (an isomorphism of left modules
    `T̃e_{(i|·)} ≅ Hom_B(e_{(·|i)}T̃, B)`), proved from the basis theorem and a Bruhat-support lemma; hence
    `RHom_{T̃}(L, T̃e(t)) = 0` for every state `t` with a black strand left of `W_L` (Cor. 25.3). With the stratifying
    property of `Γ_+` (Lemma 25.4) this gives `RHom_{T̃}(L, T̃) ≅ RHom_{T^+}(L, T^+)`, and KIHRT computes the right side.
* **Corollary 25.7 (linearity at every type) [proved, from Thm. 25.6 and 24 Prop. 24.19, the Tor argument of Lemma
  24.21, Thm. 24.2, Prop. 24.6].** For every minuscule pair, over a field of characteristic 0, the minimal graded projective resolution of
  the cup over `T̃` (Webster's positive normalisation) is linear at **every** type: `P_T⟨j⟩` occurs in `P_h` only for
  `j = h`. It uses only the abstract module `L` — **not** that the brane resolves `L`.
* **Evidence (Part 1, §1) [computed].** The `⋆`-dual of the whole brane is a resolution of `L⟨−2N⟩` at every state
  tested: sl_4 ω_2 all 180 states (parameters 1 mod p, and random parameters over ℚ), and the samples of §1.2; negative
  controls detected. Single envelopes: `D(S_J) ≅ τ(S_{w_0J})` — the dual of the envelope of `J` is the mirror of the
  envelope of the dual weight `w_0J` — at the level of fibre homology at all 180 states of sl_4 ω_2 (all 6 envelopes)
  and **as complexes** (every envelope entry maps to ± an envelope entry, signs a vertex gauge); the dual gluing maps
  agree with the brane's up to scalars at 226 of 257 components in sl_4 ω_2 (2974 of 3342 in sl_5 ω_2); the others
  differ (not analysed further; both complexes resolve `L`).

## 1. Evidence (Part 1): the dual of every brane, of single envelopes, and of the gluing maps

### 1.1 Method [proved criterion; computed]

`checks/25_dual.py` reads a brane file (format `22-brane-v1`) and dualises the complex **as it is**: every entry `x`
(right multiplication `P_a → P_b`) is replaced by `⋆(x)` (flip anti-involution: braid word reversed, dots carried to the
other end), arrows are reversed and the homological degree becomes `H − h` (`H = 2N` for the whole brane). Exactness is
tested by the **fibre criterion** of the referee R24b (R24b §2.3, Lemma R1, proved there; functions copied from
`R24b_sdfiber.py`, input changed to the brane files): at a state `s`, `e_sQ` is a bounded complex of free modules over
the polynomial ring of the dots at `s`; its fibre `F_s` (all dots `:= 0`) is a finite complex of vector spaces
(basis: dot-free klrw braids `s → s_a`). (a) `H(F_s) = 0` iff `e_sQ` is exact; (b)+(c) if `H(e_sQ)` is finite-dimensional
and `H(F_s)` is `binom(N, k)` in fibre degree `k` and internal degree `d_0 + 2k`, then `e_sQ` is exact in degrees `≥ 1`
with `H_0 = κ⟨d_0⟩`. For the dual, (b) needs `H(Q)` finite-dimensional, which holds if the brane resolves `L`; the same
test on the original brane is the control (and, run at *all* states, a proof that the brane resolves `L`). Ranks mod
`p = 2^31 − 1` (a mod-`p` rank is at most the rational one, so "acyclic" and the cup pattern mod `p` imply the same over
ℚ, by the Euler characteristic in each internal degree), or over ℚ (`--field QQ`). Parameters `r, t, u` := 1, or random
non-zero integers in `[−9, 9]` (`--params rand:SEED`). Controls per state: `d² = 0` on the fibre; dropping the top map
must create homology.

### 1.2 Whole branes [computed; logs `checks/25_logs/dual_<tag>.log`, data `checks/25_data/dual_<tag>.json`]

Prediction (P1)/(P2) recorded before the first run (RESUME NOTES). "cup" = every cup state `W_L w W_R` (`w` a linear
extension of the minuscule poset); at each, both complexes gave exactly the predicted `Λ^•(κ^N)` pattern, internal
degrees `0, 2, …, 2N` (original) and `−2N, …, −2, 0` (dual), i.e. `H_0 = L⟨−2N⟩^{(⋆)}` at the cup states.

| case (brane file) | `N` | states tested | parameters / field | original: acyclic / cup | dual: acyclic / cup | time |
|---|---|---|---|---|---|---|
| sl_4 ω_2 (`brane_A3_w2`) | 4 | **all 180** | 1 / GF(p) | 178 / 2 | 178 / 2 | 98 s |
| sl_4 ω_2 | 4 | **all 180** | random (seed 1) / ℚ | 178 / 2 | 178 / 2 | 102 s |
| D_4 ω_1 (`brane_D4_w1_r2`) | 6 | 2 cup + 12 random + 6 between (of 5040) | 1 / GF(p) | 18 / 2 | 18 / 2 | 626 s |
| D_4 ω_1 | 6 | 2 cup | random (seed 2) / GF(p) | – / 2 | – / 2 | 56 s |
| D_4 ω_3 (`brane_D4_w3_r2`) | 6 | 2 cup + 12 + 6 (of 5040) | 1 / GF(p) | 18 / 2 | 18 / 2 | 545 s |
| sl_5 ω_2 (`brane_A4_w2_canon_r2`) | 6 | 5 cup + 12 + 6 (of 5040) | 1 / GF(p) | 18 / 5 | 18 / 5 | 790 s |
| sl_5 ω_2 | 6 | 5 cup | random (seed 3) / GF(p) | – / 5 | – / 5 | |
| D_5 ω_1 (`brane_D5_w1`) | 8 | 1 cup state (`W1 1 2 3 4 5 3 2 1 W1`, of 2), dual only | 1 / GF(p) | – | – / 1 *[after R25 (E4): first run killed at 6 GB (klrw caches); rerun (`25_batch3.sh`, caches cleared in the fibre loop) finished 05:07, exit 0, `25_logs/dual_D5_w1_cup1_dual_rerun.log`]*: `binom(8,k)` in fibre degree `k`, internal degree `−16 + 2k`; `d²` ok, control ok | 1284 s, 4.3 GB |
| sl_6 ω_2 (`brane_A5_w2`) | 8 | 1 cup state (`W2 2 1 3 2 4 3 5 4 W4`, of 14), dual only | 1 / GF(p) | – | – / 1 *[after R25 (E4): finished 04:45, exit 0, `25_logs/dual_A5_w2_cup1_dual.log`]*: `binom(8,k)` in fibre degree `k`, internal degree `−16 + 2k`; `d²` ok, control ok | 2873 s, 4.3 GB |
| sl_6 ω_3 (`brane_A5_w3`) | 9 | not run (estimated millions of klrw products per state) | | | | |

*Which states are covered.* sl_4 ω_2: all 180 states — so, by Lemma R1 applied at every state, the brane **is** a
resolution of `L` and its `⋆`-dual **is** a resolution of `L⟨−8⟩`: (SD) for the sl_4 brane is a complete finite
computation (mod p, and over ℚ at random parameters), independently of Theorem 25.6. For D_4 ω_1, D_4 ω_3, sl_5 ω_2 the
states listed (random states with seeds 1, 2, 3; "between" = all black strands between the red strands) — together with
R24b's 98 / 37 states on the minimal complexes of 23 — are evidence; the full statement is Theorem 25.6. *[After R25
(E4):]* sl_6 ω_2 and D_5 ω_1: one cup state each, dual only. This is a check of the predicted top homology of the dual
at that state. Lemma R1(b) needs `H` finite-dimensional, which here is not certified, because the original brane was not
tested at all states. Every random
state with a black strand outside `[W_L, W_R]` is acyclic for the dual, as Cor. 25.3 forces.

### 1.3 Negative controls [computed]

* Brane without the top envelope (`J = P`; `--sub drop:5`, sl_4 ω_2, all 180 states): the original has 2 extra
  non-acyclic states (`2 1 3 2 W2 W2`, `2 3 1 2 W2 W2`: the missing envelope's `Δ`), the dual has **8 non-acyclic
  non-cup states** — not a resolution of `L`; (P3) confirmed. (`--sub upto:3` is the same subcomplex for sl_4, same result.)
* Single envelope `S_∅` (`--sub env:0`): its dual is not a resolution of `L` (§1.4: it is `τ(Δ_P)`).
* Per state: dropping the top map creates homology at every state tested (all runs); `--neg` (one entry doubled) is
  available and is detected by the `d²` check (R24b's runs of the same functions).

### 1.4 Single envelopes and gluing maps [computed]

**Fibre level** (`25_envcompare.py`, sl_4 ω_2, all 6 envelopes × all 180 states, data `25_data/dual_A3_w2_env<k>_one.json`):
for every `J` and every state `s`, the graded fibre homology of `D(S_J)` at `s` equals that of the *original* envelope
`S_{J'}`, `J' = w_0J`, at the mirrored state `τ(s)`, with one internal shift `−4 = −N` throughout (1080 of 1080
comparisons; non-zero homology at 2 / 8 / 8 / 8 / 18 / 10 states). The pairing is `∅ ↔ P`, `{p1} ↔ {p1,p2,p3}`, and the
two ideals of size 2 are self-dual. The dual homology sits in fibre degrees `≤ N`, as it must (Remark 2.8.2: concentration
in one degree is automatic for a resolution of length `N`).

**Chain level** (`25_envchain.py`, log `25_logs/envchain_<case>.log`): vertices are matched by `a ↦ a′` = the vertex of
`S_{w_0J}` with state `τ(s_a)` (a bijection reversing the cube degree, `|U| + |U′| = N`), and every entry is compared.
* sl_4 ω_2: **all 200 envelope entries** satisfy `τ⋆(x_{ab}) = ±x_{b′a′}` (116 signs `−1`, 84 `+1`), and the signs are a
  vertex gauge (no inconsistent edge): **`D(S_J) ≅ τ(S_{w_0J})` as complexes**, for all six envelopes.
* sl_5 ω_2 (`brane_A4_w2_canon_r2`): vertex matching defined at all 640 vertices; **all 2056 envelope entries** are
  `±` their partners (1172 signs `−1`), signs a vertex gauge: `D(S_J) ≅ τ(S_{w_0J})` as complexes for all 10 envelopes.
  Gluing entries: 2974 scalar multiples of the partner entry, 186 different, 182 without partner.
* D_4 ω_1 (`brane_D4_w1_r2`): the matching by **exact** state is defined at 320 of 512 vertices; at the others `τ(s_a)`
  differs from a state of `S_{w_0J}` by reordering neighbouring black strands of non-adjacent colours (checked for all
  192: they match after such reorderings; the chains of `J` and of `θ(P∖J)` order the incomparable `p3, p4`
  differently) — isomorphic idempotents through invertible crossings (`ψ² = 1`); these entries were not compared. On the matched part all 784 envelope entries are `±` their partners, signs a
  vertex gauge; gluing entries (matched part): 924 scalar multiples, 58 different, 52 without partner.
* Gluing maps: for sl_4 ω_2, of the 257 gluing entries, `τ⋆(x)` is a scalar multiple of the brane's entry between the
  matched vertices at 226, differs at 10, and has no partner entry at 21. So `τ^{-1}D(brane)` is a twisted complex on the
  same envelopes, in the brane's order, which agrees with the brane on most gluing components and differs on the others
  (not analysed; both resolve `L`, §1.2; where 20 Prop. 7.1's uniqueness applies they are gauge-equivalent). Answer to the question "is the dual of the gluing map again a gluing
  map": yes up to homotopy — `τ⋆` maps the first-order gluing class `S_J → S_{J−p}` to a gluing class
  `S_{w_0(J−p)} → S_{w_0J}` of the brane (Prop. 25.8 and Remark 2.8.3); literally equal at most components.

## 2. The proof (Part 2)

### 2.0 Setting and conventions

* `κ` a field; for Cor. 25.7 `char κ = 0`. `A := T̃ := T̃^{(ω,ω^*)}_ν` (Webster's KLRW algebra, red strands `W_L`
  labelled `ω`, `W_R` labelled `ω^* = −w_0ω`, black strands of total weight `ν = ω + ω^*`). The project's algebra at
  non-zero parameters is isomorphic to it by an explicit rescaling (21 Remark 1.2; 24 §1.1). Grading: Webster's = the
  project's `q`-grading. Number of strands `n = N + 2`, where `N := ht(ν) = 2⟨ρ^∨, ω⟩ = dim G/P_ω` is the number of
  black strands (24 §8; e.g. 4 for sl_4 ω_2, 6 for D_4 ω_1, 9 for sl_6 ω_3).
* Products `ab` = first `a`, then `b`; `e(s)Ae(s')` = diagrams from `s` to `s'`; left modules; `Ae` is projective.
* For a colour `i`: `e^i_L := Σ_{t'} e(i·t')` (leftmost strand black of colour `i`), `e^i_R := Σ_{t'} e(t'·i)`.
  `e_+ := Σ_i e^i_L` (= sum of `e(s)` over the states whose leftmost strand is black, i.e. with a black strand left of
  `W_L`), `e_- := Σ_i e^i_R`. `Γ_± := Ae_±A`, `T^± := A/Γ_±`. `T^+` is KIHRT's cyclotomic algebra `T^{(ω,ω*)}`: KIHRT
  Def. 4.3 calls a black strand *violating* if it is the leftmost strand at some horizontal slice, and `T^λ := T̃/K`, `K`
  the ideal generated by violated diagrams; such a diagram factors through `e_+`, so `K = Γ_+`.
* `L` = the cup: the unique simple module killed by `Γ_+ + Γ_-` (24 Prop. 24.1), finite-dimensional, supported on the
  states `W_L w W_R`. In particular `e_+L = 0 = e_-L`.
* `⋆` = the flip anti-involution (reflection in a horizontal line; 24 §3.1; it fixes every `e(s)`, preserves the
  grading, and maps `Γ_±` to itself). `D(M) := Hom_κ(M, κ)` (graded dual; a right module if `M` is a left module);
  `M^⊛ := D(M)` made a left module through `⋆`. For a right module `R`, `R^⋆` is the left module with `a·r := r⋆(a)`.
* **Basis theorem (F1)** for two non-crossing red strands: 01 Theorem A.5 with Remark A.5′ (any number of red strands;
  post-referee, not checked numerically), and KIHRT 1309.3796 (basis of `T̃`, Prop. 4.16 as identified by the
  literature reader — not re-read by me). For states `s, s'` let `Bij(s, s') ⊂ S_n` be the colour-preserving bijections
  that keep the red strands in order, written as permutations `v` of `{1, …, n}`: `v(a)` = position in `s'` of the strand
  at position `a` of `s`. For every `v` fix any reduced word `ψ_v`. Then `e(s)Ae(s')` is free over `κ` on
  `{x^α ψ_v}`, `α` running over the monomials in the dots of `s` (dots at the left), and the analogous statement holds
  with the dots at the right.

### 2.1 Lemma 25.1 (Bruhat support)

For a word `a = (a_1, …, a_k)` in `{1, …, n−1}` let `π(a) := s_{a_k} ⋯ s_{a_1} ∈ S_n` (the permutation of positions after
the crossings `ψ_{a_1}, …, ψ_{a_k}`, applied in this order) and `Dem(a)` its *Demazure product*: `Dem(∅) = 1`,
`Dem(a·c) = s_c Dem(a)` if `ℓ(s_c Dem(a)) > ℓ(Dem(a))`, and `Dem(a·c) = Dem(a)` otherwise. Bruhat order `≤` on `S_n`.

*Standard facts* (0-Hecke monoid; Björner–Brenti, *Combinatorics of Coxeter groups*, Thm. 2.1.5 (criterion), Thm.
2.2.2 (subword property), Prop. 2.2.7 (lifting property); Knutson–Miller, Adv. Math. 2004, §3 (Demazure products) —
recalled, not re-read):
* (D1) if `a` is reduced, `Dem(a) = π(a)`; `Dem(a)` is the Bruhat-maximum of `{π(b) : b a subword of a}`;
* (D2) `Dem(b) ≤ Dem(a)` for every subword `b` of `a`; `Dem` is unchanged by braid and commutation moves;
* (D3) if `v ≤ Dem(a)` and `ℓ(s_cv) > ℓ(v)`, then `s_cv ≤ Dem(a·c)` (lifting property: `Dem(a·c) = max(y, s_cy)` for
  `y = Dem(a)`, and `v ≤ y` implies `s_cv ≤ max(y, s_cy)`).
* (D4) **Upper set.** `{v ∈ S_n : v(n) = 1}` is an upper set: if `v ≤ x` and `v(n) = 1` then `x(n) = 1`. *Proof.* By the
  criterion (BB Thm. 2.1.5), `v ≤ x` implies `#{a ≤ n−1 : v(a) ≥ 2} ≤ #{a ≤ n−1 : x(a) ≥ 2}`. The left side is `n − 1`
  iff `v(n) = 1`; then the right side is `n − 1`, i.e. `x(n) = 1`. ∎

**Lemma 25.1 [proved].** Let `s` be a state, `a = (a_1, …, a_k)` a word none of whose letters crosses two red strands
(read from `s`), and `z = x^{α_0}ψ_{a_1}x^{α_1}ψ_{a_2} ⋯ ψ_{a_k}x^{α_k}` (any dot monomials, any parameters). Then in the
basis (F1), `z` is a combination of `x^βψ_v` with `v ≤ Dem(a)` only.

*Proof.* Induction on `k`, the statement being for all states, words of length `k` and dot monomials.
1. *Dots to the left.* By the dot-sliding relations (README; `PROOFS.md` (R2)) a dot passes a crossing and lands on the
   other side of it, plus — only when the two crossing strands are black of one colour — a term `±r·(the same product with
   that crossing and that dot deleted)`. Deleting a letter does not increase `Dem` (D2), and the deleted terms have
   shorter words, so by induction they lie in the asserted span. Hence we may assume `z = x^α ψ_{a_1}⋯ψ_{a_k}`.
2. *The last letter.* Put `a' = (a_1, …, a_{k−1})`, `c = a_k`. By induction `ψ_{a'} = Σ μ x^β ψ_v` with `v ≤ Dem(a')`,
   so `z = Σ μ x^{α+β} ψ_vψ_c` and it suffices to treat `ψ_vψ_c` for one `v ≤ Dem(a')`.
3. *Case `ℓ(s_cv) > ℓ(v)`.* The word `(ψ_v's word)·c` is reduced for `s_cv`. By Matsumoto (F3) it is connected to the
   fixed reduced word of `s_cv` by commutation moves (exact relations) and braid moves; a braid move is exact except on the
   bad states of (R4), where it adds `±(r t or r u)·(the word with these three letters deleted)`. These defect words
   have length `ℓ(s_cv) − 3 < k` and `Dem ≤ s_cv` (D2), so by induction they lie in `span{x^βψ_u : u ≤ s_cv}`. Hence
   `ψ_vψ_c ∈ span{x^βψ_u : u ≤ s_cv}`, and `s_cv ≤ Dem(a)` by (D3).
4. *Case `ℓ(s_cv) < ℓ(v)`.* Then `v` has a reduced word ending in `c`, say `(u-word)·c` with `u = s_cv`. As in 3, the
   fixed word of `v` equals `ψ_uψ_c` plus defect words of length `ℓ(v) − 3` with `Dem ≤ v`. So
   `ψ_vψ_c = ψ_u ψ_cψ_c + Σ (defect word)·ψ_c`. Now `ψ_cψ_c` is `0`, `1`, `t x + t′x′` or `u x` (R3): a polynomial in the
   dots; moving these dots to the left through `ψ_u` (step 1) gives terms with words that are subwords of `u`'s word,
   all `≤ u < v`. Each defect word is a subword of an intermediate reduced word `r` of `v`, so `(defect word)·c` is a
   subword of `r·c`, whose `Dem` is `v` (since `ℓ(s_cv) < ℓ(v)`); by (D2) `Dem((defect word)·c) ≤ v`, and these words
   have length `ℓ(v) − 2 < k`, so by induction they lie in `span{u′ ≤ v}`. Finally `v ≤ Dem(a') ≤ Dem(a)`. ∎

*Remark.* The lemma is the familiar statement that the KLR(W) basis is triangular with respect to the Bruhat order; the
proof uses only the shape of the relations: every correction term is (a polynomial in the dots) × (the word with some
letters deleted). This is so for every KLRW algebra (any polynomials `Q_{cc′}`, any red labels: red bigons `x^{⟨λ,α^∨⟩}`,
braid defects polynomials in the dots times the identity on three strands), and the induction already allows dots; so
Lemmas 25.1–25.2 and Cor. 25.3 hold for every KLRW algebra.

### 2.2 Lemma 25.2 (left induction = right coinduction)

Fix a colour `i`. Let `T̃′` be the KLRW algebra with the same red strands and the black strands of weight `ν − α_i`,
and `B := T̃′ ⊗ κ[y]`, `deg y = 2`. Two embeddings (all states of `B` are states `t'` of `T̃′`):
* `ι_R : B → e^i_R A e^i_R`: a diagram of `T̃′` drawn on positions `1, …, n−1`, the extra strand of colour `i` vertical at
  position `n`, `y` = a dot on it;
* `ι_L : B → e^i_L A e^i_L`: the same on positions `2, …, n`, the extra strand at position `1`.
Both are injective algebra maps, and `e^i_RA` (resp. `Ae^i_L`) is a left (resp. right) `B`-module through them.
Let `θ := Σ_{t'} θ_{t'}`, `θ_{t'} ∈ e(t'·i)Ae(i·t')` the diagram in which the strand at position `n` moves to position 1
crossing every other strand once (word `ψ_{n−1}ψ_{n−2}⋯ψ_1`, which is the only reduced word of this permutation, `θ̄`
say). `deg θ_{t'} = d_i := Σ_{strands x of t'} (crossing degree of i with x)` depends only on `ν − α_i` and the reds.

**Lemma 25.2 [proved].** There is a degree-preserving ring automorphism `φ` of `B` fixing every idempotent `e(t')` and an
isomorphism of graded left `A`-modules
`Φ : Ae^i_L ⟶ Hom_B(e^i_RA, B)⟨d_i⟩` with `Φ(g·ι_L(b)) = Φ(g)·φ(b)`.
In particular `Ae(i·t') ≅ Hom_B(e^i_RA, Be(t'))⟨d_i⟩` for every state `t'` of `T̃′`, and `e^i_RA` is a finitely
generated projective left `B`-module. (Here `Hom_B(e^i_RA, N)` is a left `A`-module by `(a·f)(x) = f(xa)`.)

*Proof.* Write `e_R = e^i_R`, `e_L = e^i_L`.
1. *`e_RA` is f.g. projective over `B`.* Let `s` be a state and `p` a position of a black strand of colour `i` in `s`;
   `s∖p` = `s` without it. Let `ρ^s_p ∈ e((s∖p)·i)Ae(s)` be the diagram moving the strand at position `n` to position
   `p` (word `ψ_{n−1}⋯ψ_p`), the others keeping their order. Every `w ∈ Bij(t'·i, s)` has `w(n) = p` for exactly one such
   `p`, and `w = ρ̄_p ∘ u` with `u ∈ Bij(t', s∖p) ⊂ S_{n−1}` (first `u`, then `ρ̄_p`) and `ℓ(w) = ℓ(u) + (n − p)` (the
   inversions of `w` are those of `u` and the `n − p` pairs `(a, n)` with `w(a) > p`). So `(u-word)·(ρ_p-word)` is a
   reduced word of `w`, and choosing these words in (F1) gives the basis `{x^α ι_R(ψ_u) ρ^s_p} = {ι_R(x^αψ_u)ρ^s_p}`
   (`α` including the dot `y` on the strand at position `n`). Hence `e_RAe(s) = ⊕_p ι_R(Be(s∖p)) ρ^s_p`, a direct sum
   of the projective left modules `Be(s∖p)`, and `e_RA` is f.g. projective (finitely many states).
2. *`Ae_L` is free over `B`.* Symmetrically, let `λ^s_q ∈ e(s)Ae(i·(s∖q))` move the strand at position `q` (black, colour
   `i`) to position 1 (word `ψ_{q−1}⋯ψ_1`). The words `(λ_q-word)·(u-word shifted by one)` are reduced and give the basis
   `{x^αλ^s_q ι_L(ψ_u)}` of `e(s)Ae_L`. **Claim:** `{λ^s_q ι_L(x^βψ_u)}` is also a basis. Moving the dots `ι_L(x^β)`
   to the left through `λ_q` gives `x^{β′}λ_qι_L(ψ_u)` (`β ↦ β′` a bijection of monomials) plus, for every crossing of the
   moving strand with a black strand of colour `i` at a position `j < q`, a term in which that crossing is deleted: the
   moving strand then stops at `j + 1`, and the strand from `j` goes on to position 1 — the deleted word equals
   `(λ_j-word)·(letters ≥ 2)` up to commutation of disjoint letters, i.e. a term of the form `λ_jι_L(b′)`, `j < q`. So the
   transition matrix is unitriangular for the order by `q`, which proves the claim. Hence
   `e(s)Ae_L = ⊕_q λ^s_q ι_L(e(s∖q)B)`.
3. *The filtration.* Let `M := e_RAe_L`, and `M_rest := span{x^αψ_w : w(n) ≠ 1}` (the strand from position `n` does not
   end at position 1). By Lemma 25.1 and (D4), `M_rest` does not depend on the choice of reduced words. **`M_rest` is a
   `B`-sub-bimodule** (left via `ι_R`, right via `ι_L`): for `ι_R(x^γψ_u)·x^αψ_w` with `w(n) ≠ 1`, apply Lemma 25.1
   (which allows dots inside the word) to the word `(u-word)·(w-word)`. By (D1) its
   `Dem` is `π(b) = π(b_w)∘π(b_u)` for a subword `b = b_u·b_w`; `π(b_u)` fixes `n` (letters `≤ n − 2`), and
   `π(b_w) ≤ w` (D1, D2) has `π(b_w)(n) ≠ 1` by (D4). So `Dem(n) ≠ 1`, and every basis term `v ≤ Dem` has `v(n) ≠ 1`, again
   by (D4). On the right, `x^αψ_w·ι_L(x^γψ_u)`: the dots `ι_L(x^γ)` move left through `ψ_w`, producing words
   `(w-subword)·(u-word shifted)`; for a subword `b = b_w·b_u` of such a word, `π(b)(n) = π(b_u)(π(b_w)(n)) ≠ 1` because
   `π(b_w)(n) ≠ 1` (D4) and `π(b_u)` fixes position 1 (letters `≥ 2`); Lemma 25.1 and (D4) conclude.
4. *The quotient is free of rank one on both sides.* `Q := M/M_rest`. For `w` with `w(n) = 1`, `w = θ̄ ∘ u` with
   `u ∈ S_{n−1}` and `ℓ(w) = ℓ(u) + n − 1`; choosing the words `(u-word)·θ`, the classes of `ι_R(x^αψ_u)θ` form a basis
   of `Q`: **`Q = ι_R(B)θ̄` is free of rank one as a left `B`-module.** Also `w = (u shifted) ∘ θ̄` with the reduced word
   `θ·(u-word shifted)`; and `θι_L(x^βψ_u) ≡ x^{β′}θι_L(ψ_u) (mod M_rest)`: moving a dot of `ι_L(x^β)` left through `θ`
   creates, at a crossing of the moving strand with a black strand of colour `i` at position `j`, a term whose word is
   `θ` with that letter deleted (a reduced word, distinct letters, of a permutation `v_0` with `v_0(n) = j + 1 ≠ 1`)
   followed by `ι_L(…)`; as in 3 all its terms lie in `M_rest`. So **`Q = θ̄ι_L(B)` is free of rank one as a right
   `B`-module** as well.
5. *The twist `φ`.* For `b ∈ B` there is a unique `φ(b) ∈ B` with `θ̄·b = φ(b)·θ̄` in `Q`. Since the two actions
   commute, `φ(bb′)θ̄ = θ̄bb′ = φ(b)θ̄b′ = φ(b)φ(b′)θ̄`, so `φ` is a ring endomorphism; it is bijective because
   `b ↦ θ̄b` and `b ↦ bθ̄` are both bijections `B → Q`; it preserves degrees (θ homogeneous) and `φ(e(t')) = e(t')`
   (`θ̄ι_L(e(t')) = θ̄_{t'} = ι_R(e(t'))θ̄`). *(Computed: `φ = id` on all generators in the cases of the Checks below; not needed.)*
6. *The pairing.* Define `π : M → B` by `z ≡ ι_R(π(z))θ̄ (mod M_rest)`. Then `π(ι_R(c) z ι_L(b)) = c·π(z)·φ(b)` (by 3 and
   5), and `π` has degree `−d_i`. Put `Φ(g)(f) := π(fg)` for `g ∈ Ae_L`, `f ∈ e_RA`. Then `Φ(g)` is left `B`-linear,
   `Φ(ag) = a·Φ(g)` (`Φ(ag)(f) = π(fag) = Φ(g)(fa)`), and `Φ(gι_L(b)) = Φ(g)φ(b)`.
7. *`Φ` is bijective.* Both sides decompose over states `s`: `e(s)Ae_L → Hom_B(e_RAe(s), B) = ⊕_p Hom_B(Be(s∖p)ρ^s_p, B)
   ≅ ⊕_p e(s∖p)B` (`f ↦ f(ρ^s_p)`). In the bases of 1 and 2, `Φ(Σ_q λ_q b_q) = (Σ_q G_{pq} φ(b_q))_p` with the Gram matrix
   `G_{pq} := π(ρ^s_p λ^s_q)`. **`G_{pp} = e(s∖p)`**: `ρ_pλ_p` is the word `ψ_{n−1}⋯ψ_pψ_{p−1}⋯ψ_1 = θ`.
   **`G_{pq} = 0` for `p > q`**: in `ρ_pλ_q` the strand from `n` stops at `p`, the strand from `q < p` goes to 1, no two
   strands cross twice, so the word is reduced for a permutation `v` with `v(n) = p ≠ 1`, and by Lemma 25.1 and (D4)
   `ρ_pλ_q ∈ M_rest`. So `G` is unitriangular, and `Φ` is bijective because `φ` is. ∎

*Checks* (`checks/25_indcoind.py`, klrw, over ℚ; logs `25_logs/indcoind_*.log`): closure of `M_rest` under random
`ι_R(B)`, `ι_L(B)` generators (142 + 997 + 775 products in sl_4 ω_2 (`i = 2`), `A_2` "W1 1 1 2 1 W2" (`i = 1`, three
strands of colour 1), `A_2` "W1 1 2 1 2 W1" (`i = 2`)), `G_{pq} ∈ M_rest` for `q < p` at all states (180 + 180 + 90
pairs), `φ = id` on all generators (228–456 per case): **0 failures**. *[After R25:]* The fourth case queued in
`25_batch2.sh`, D_4 `"W1 1 2 3 4 2 1 W1"` (`i = 2`, 5040 states), did **not** complete: killed by the watchdog at 3 GB
(first run) and again at 4 GB after 55 s (rerun at 04:45; log `25_logs/indcoind_d4w1_i2.log`). No D_4 ingredient check
exists. The repeated-colour coverage is as listed in §3 (R25's limitation paragraph).

### 2.3 Corollary 25.3 (the cup does not see the induced projectives)

**Corollary 25.3 [proved].** Let `t` be a state whose leftmost strand is black. Then `Ext^n_{T̃}(L, T̃e(t)) = 0` for all
`n ≥ 0`. More generally `Ext^n_{T̃}(M, T̃e(t)) = 0` for every `T̃`-module `M` with `e_-M = 0`; and, by the mirror
argument (`μ` of 24 Thm. 24.13(d)), `Ext^n(M, T̃e(t)) = 0` for `t` with rightmost strand black and `e_+M = 0`.

*Proof.* `t = i·t'`. By Lemma 25.2, `T̃e(t) ≅ Hom_B(e^i_RT̃, Be(t'))⟨d_i⟩ =: CoInd(N)`, `N = Be(t')`. Let `P_• → M` be a
projective resolution. By the tensor–Hom adjunction `Hom_{T̃}(P_k, Hom_B(e_RT̃, N)) ≅ Hom_B(e_RP_k, N)`, naturally in
`k`. `e_RP_•` is a complex of projective `B`-modules (step 1 of Lemma 25.2: `e_RT̃e(s)` is `B`-projective) and a
resolution of `e_RM = 0` (`e_R` is exact), i.e. an exact complex of projectives, bounded on the right (homological degrees
`≥ 0`), hence split exact. So `Hom_B(e_RP_•, N)` is exact. ∎

### 2.4 Lemma 25.4 (a homological epimorphism onto `A/AeA` makes `AeA` stratifying)

**Lemma 25.4 [proved; standard, e.g. Cline–Parshall–Scott Mem. AMS 591 Rmk. 2.1.2, Geigle–Lenzing 1991 Thm. 4.4 for
finite-dimensional algebras — recalled; the proof below is for any ring].** Let `A` be a ring, `e` an idempotent,
`J = AeA`, `Ā = A/J`, `C = eAe`. If `Tor^A_n(Ā, Ā) = 0` for `n ≥ 1`, then the multiplication `Ae ⊗^L_C eA → J` is a
quasi-isomorphism (of complexes of left `A`-modules).

*Proof.* Let `X := Ae ⊗^L_C eA` (cohomological degrees `≤ 0`) and `μ : X → A` the multiplication, `Z := cone(μ)`, which is
bounded above, with `H^0(Z) = A/J = Ā`.
1. `eX = eAe ⊗^L_C eA = eA` and `eμ = id`, so `eZ ≃ 0`: every `H^j(Z)` is killed by `e`, hence by `J`; it is an
   `Ā`-module.
2. `Ā ⊗^L_A X = (Ā ⊗^L_A Ae) ⊗^L_C eA = 0`, since `Ae` is projective and `Ā ⊗_A Ae = Āe = 0`. So the triangle
   `X → A → Z` gives `Ā ⊗^L_A Z ≅ Ā ⊗^L_A A = Ā` (the map induced by `A → Z`).
3. For an `Ā`-module `V`, `Ā ⊗^L_A V ≅ Ā ⊗^L_A Ā ⊗^L_Ā V ≅ V` because `Ā ⊗^L_A Ā ≅ Ā` (the hypothesis). By induction on
   the number of non-zero cohomology groups this holds for bounded complexes with `Ā`-module cohomology, and for the
   bounded-above `Z`: `H^m(Ā ⊗^L Z) = H^m(Ā ⊗^L τ^{≥m}Z)` (the tensor product of a complex in degrees `≤ m − 1` lives in
   degrees `≤ m − 1`), and `τ^{≥m}Z` is bounded. So the natural map `Z → Ā ⊗^L_A Z` is an isomorphism.
4. By 2 and 3, `Z ≅ Ā`, i.e. `H^{<0}(Z) = 0`; so `X → A` has cone `Ā = A/J`, i.e. `X ≃ J`. ∎

### 2.5 Proposition 25.5 (the cup has finite projective dimension over `T̃`)

**Proposition 25.5 [lit, a chain of cited statements; the chain is assembled here; = 24 Lemma 24.23. After R25 (E3)
both files use the same route: Brundan's Lemma 11.1 (`step`) + a change of rings, which is Brundan's Lemma 11.2 (`logs`)
at `λ = 0`].** `L` has a finite graded projective
resolution by finitely generated projective `T̃`-modules; its minimal graded projective resolution is finite.

*Argument.*
1. `T̃` is graded Morita equivalent to Webster's Steinberg algebra `A_{I′_φ}` of the Crawley-Boevey quiver with the framed
   group (1611.06541 `thm:wKLR`; reduced form 1409.4461 §5.1), and that algebra has a **graded triangular basis** in
   Brundan's sense indexed by the Kirwan–Ness strata (1611.06541 Lemma 2.34, `lem:E-filtration`: "The data above define a
   graded triangular basis"). This is the same input as in 24 Thm. 24.4 (refereed in R24 and R24b).
2. The stratum `0` is the unique Kirwan–Ness-minimal stratum, i.e. Brundan-**maximal** (the orders are opposite; 24 Thm.
   24.4 step 4, R24b §1), and `A_{≥0} = A/I_{>0} = T^+` (1611.06541 `thm:steadied`, first sentence). *[After R25 (E3):]*
   In fact **`A_{≥0} = A_0 = T^+`**. `A_{≥0}` is the quotient by the special idempotents of the strata `μ ≱ 0`, i.e. of
   all strata `μ ≠ 0` (0 is maximal). The special idempotents sum to the identity (locally unital), so `ē_0 = 1` in
   `A_{≥0}`, and Brundan's Cartan algebra `A_0 = ē_0A_{≥0}ē_0` is all of `A_{≥0}`. Hence the standardisation `j^0_!` is
   inflation along `A → T^+`. Every finite-dimensional `T^+`-module, `L` included, is a `Δ̄`-layer of type 0
   (`L = j^0_!L`; Brundan Def. `defup`). `T^+ = j^0_!(A_0)` itself is a `Δ`-layer of type 0 (24 Lemma 24.23 step 2).
3. *[Harmonised with 24 Lemma 24.23 after R25 (E3).]* Brundan 2305.05122 (v2) **Lemma 11.1** (`step`, read in the TeX):
   "the graded projective (resp., injective) dimension of a Δ-layer (resp., a ∇-layer) of type λ is ≤ ℓ(λ)", with `ℓ(λ)`
   the maximal length of a descending chain from `λ` in `Λ`. Its proof uses only `gym` and `bggproj`, i.e. the
   triangular basis. So `pd_A T^+ ≤ ℓ(0) < ∞` (finitely many strata).
   *Change of rings* (24 Lemma 24.23 step 5; valid for any ring map, no homological epimorphism needed; R25 §3.5): take a
   graded projective `T^+`-resolution `0 → Q_n → ⋯ → Q_0 → L → 0` with `n ≤ gl.dim T^+` (item 4). Each `Q_i` is a summand
   of a sum of shifts of `T^+`, so `pd_A Q_i ≤ pd_A T^+`. Dimension shifting (Weibel Ex. 4.1.2(1)) gives
   **`pd_A L ≤ gl.dim T^+ + ℓ(0)`**.
   These two steps are, in substance, the proof of Brundan's **Lemma 11.2** (`logs`): "Suppose that we are given λ ∈ Λ such
   that A_λ has finite left graded global dimension d(λ). Then any Δ̄-layer of type λ has finite graded projective
   dimension that is ≤ ℓ(λ) + d(λ)". Its proof resolves `V̄` over `A_λ`, applies `j^λ_!` and uses `step`. Applied at
   `λ = 0`, with `A_0 = T^+` and `d(0) = gl.dim T^+`, it gives the same bound in one citation. Neither lemma uses a
   Noetherian hypothesis; that enters from Lemma 11.3 (`lugs`) on.
4. `T^+` has finite (graded) global dimension: KIHRT 1309.3796 Prop. `fin-dim` (proof): for minuscule labels `T^λ-mod`
   is a highest weight category with finitely many simples.
5. So the graded projective dimension of `L` is finite; `T̃` is graded Noetherian (finite over the central polynomial ring
   of colour-symmetric dots), so the minimal graded resolution is by f.g. projectives and has that length. ∎

*Status of the chain.* Brundan works over an algebraically closed field `κ̄`. *[Base change rewritten after R25 (E3),
the standard argument.]* Let `P_• → L` be a resolution of `L` by finitely generated graded projective `T̃_κ`-modules
(`T̃_κ` is graded Noetherian). Then `P_• ⊗_κ κ̄` is such a resolution of `L_κ̄ := L ⊗_κ κ̄` over `T̃_κ̄ = T̃_κ ⊗_κ κ̄`. For
every finitely generated `N`, `Hom_{T̃_κ̄}(P_k ⊗ κ̄, N ⊗ κ̄) = Hom_{T̃_κ}(P_k, N) ⊗ κ̄` (`P_k` f.g. projective), and
`− ⊗_κ κ̄` is exact, so `Ext^i_{T̃_κ̄}(L_κ̄, N_κ̄) ≅ Ext^i_{T̃_κ}(L, N) ⊗_κ κ̄`. `L_κ̄` is a finite-dimensional
`T^+_κ̄`-module, hence a `Δ̄`-layer of type 0 over `κ̄` (step 2), so `d := pd_{T̃_κ̄} L_κ̄ < ∞` by steps 3–4 over `κ̄`.
Then `Ext^{d+1}_{T̃_κ}(L, N) = 0` for every finitely generated `N`. For a finitely generated module over a Noetherian
ring this gives `pd ≤ d`: the `d`-th syzygy `Ω` is finitely generated, and `Ext^1(Ω, Ω′) = 0` for the next syzygy
`Ω′` splits `0 → Ω′ → F → Ω → 0`. So `pd_{T̃_κ} L ≤ d < ∞`. No absolute irreducibility of `L` is needed. The literature also
asserts the stronger "`T̃^{(j,j*)}` has finite global dimension" (Webster arXiv:2211.02099 Lemma 3.5, citing KIHRT Prop.
8.3, whose proof covers only `T^λ` — reader's report). *[computed]* In every case where a brane is a finite resolution of
`L` (sl_4 ω_2 at all states, §1.2), `pd L = 2N` directly.

### 2.6 Theorem 25.6 (self-duality)

**Theorem 25.6 [proved, from the cited theorems].** Let `ω` be a minuscule fundamental weight of a simply-laced `g`,
`κ` a field of characteristic 0, `A = T̃^{(ω,ω*)}_{ω+ω*}`, `L` the cup, `N = dim G/P_ω`. Then, as right `A`-modules,
`Ext^i_A(L, A) = 0` for `i ≠ 2N`, and `R := Ext^{2N}_A(L, A) ≅ D(L)⟨c⟩` for some `c ∈ ℤ`. Equivalently, if `P_•` is
the minimal graded projective resolution of `L` (finite, Prop. 25.5), then `Hom_A(P_•, A)^⋆` is a minimal graded
projective resolution of `R^⋆ ≅ D(L)^⋆⟨c⟩ = L^⊛⟨c⟩`, of length `2N`; and `L^⊛ ≅ L⟨k⟩` for some `k` (Prop. 24.1: `L^⊛`
is simple and killed by `Γ_+ + Γ_-`). With `L` in degree 0 of the positive normalisation of Theorem 24.2,
`D(R) ≅ L⟨2N⟩` (Cor. 25.7 step 3) **[proved]**. Hence `c = −2N` and `R^⋆ ≅ (L⟨2N⟩)^⊛ = L^⊛⟨−2N⟩ ≅ L⟨k − 2N⟩`
**[proved]**. This is Conjecture 24.22 / (SD) of 24 Lemma 24.21, up to shift as stated there.
*[Relabelled after R25 (E2).]* The sharper normalisation `k = 0`, i.e. `L^⊛ ≅ L` and `R^⋆ ≅ L⟨−2N⟩`, is **[computed, not
proved]**. It rests on "`L` is one-dimensional at each cup state `W_L w W_R` and zero elsewhere", which is computed: 20 §5
(sl_4 ω_2, D_4 ω_1, sl_5 ω_2) and 22 §4 (the cup of klrw's `EBrane`). Given that support, the argument is: two linear
extensions of the minuscule poset are connected by swaps of adjacent incomparable elements. These have distinct,
non-adjacent colours, so the swapping crossing has degree 0 and `ψ² = 1`. Hence all `e(s)L` sit in one internal degree,
and a module concentrated in degree 0 is `⊛`-self-dual. That this degree-0 placement is also the positive normalisation
uses 24's identification of Webster's offsets with the self-dual ones (24 Prop. 24.6, "Normalisation", from R24's data).
The earlier citation of KIHRT Lemma 7.3 for the support was wrong: Lemma 7.3 gives `L_co` as the head of
`P^{(0,2ρ^∨)}_{i_λ}`, not its support. **Nothing in Corollary 25.7 or in conclusions 2–4 of §0.0 uses `k = 0`.**
[after R29, optional note of R29 §6] At D_6 ω_6, E_6 ω_1, sl_8 ω_4 the cup state is not whole (`Ae_{s_c}` has two
indecomposable summands, 29 §4.9); `e_{s_c}L = Hom(Ae_{s_c}, L)` is still one-dimensional there (exactly one summand has head
`L`; R29 §3.2). Nothing in this file uses indecomposability of `Ae_{s_c}`; the `k = 0` normalisation is now 30 Cor. 30.10(a) /
26 Prop. 26.13(a) (first half, for every minuscule pair).

*Proof.*
1. *Reduction to `T^+`.* The triangle `Γ_+ → A → T^+ →` of `A`-bimodules gives a triangle
   `RHom_A(L, Γ_+) → RHom_A(L, A) → RHom_A(L, T^+) →` in the derived category of right `A`-modules. We show
   `RHom_A(L, Γ_+) = 0`.
   * `A → T^+` is a homological epimorphism, `Tor^A_{>0}(T^+, T^+) = 0` [lit: 24 Thm. 24.4 step 4 — Brundan 2305.05122
     Lemma 7.2 `previousl` applied to the graded triangular basis of 1611.06541 Lemma 2.34; refereed in R24, R24b].
   * By Lemma 25.4 (with `e = e_+`), `Γ_+ ≃ Ae_+ ⊗^L_C e_+A`, `C = e_+Ae_+`. Let `F_• → e_+A` be a resolution by projective
     left `C`-modules; then `Ae_+ ⊗_C F_•` is a complex of direct summands of direct sums of `Ae(t)`, `t` with leftmost
     strand black, quasi-isomorphic to `Γ_+`.
   * Let `P_•` be a finite resolution of `L` by f.g. projectives (Prop. 25.5). For f.g. projective `P`,
     `Hom_A(P, Ae_+ ⊗_C F) = Hom_A(P, Ae_+) ⊗_C F`. So `Hom_A(P_•, Ae_+ ⊗_C F_•) = Hom_A(P_•, Ae_+) ⊗_C F_•`, the tensor
     product of a **bounded acyclic** complex of right `C`-modules (`H(Hom_A(P_•, Ae_+)) = ⊕_t Ext(L, Ae(t)) = 0` by
     Cor. 25.3, `t ∈ e_+`, finitely many) with a complex `F_•` of projectives in homological degrees `≥ 0`; each column
     `Hom_A(P_•, Ae_+) ⊗_C F_q` is acyclic (`F_q` is flat), and in each total degree only finitely many columns contribute
     (the first factor is bounded), so the total complex is acyclic (finite filtration by `q` in each degree). Hence
     `RHom_A(L, Γ_+) = 0`.
2. *The homological embedding.* For `T^+`-modules `M, V`, `RHom_A(M, V) ≅ RHom_{T^+}(M, V)` (from
   `T^+ ⊗^L_A T^+ ≅ T^+`, as in Lemma 25.4 step 3). So `RHom_A(L, A) ≅ RHom_{T^+}(L, T^+)`, compatibly with the right
   `A`-action (through `A → T^+`).
3. *KIHRT: the Serre functor of `T^+` and its value on the cup.* *[Rewritten after R25 (E1). Every quotation below was
   checked by me in the TeX of arXiv:1309.3796 **v3**; numbering from its theorem counters (REVISION NOTES).]*
   (a) *Setting and conventions.* `T^+` is KIHRT's `T^{(ω,ω*)}_0`. In Def. 4.7, `T^λ_α` is the part in which the roots
   of the black strands sum to `λ − α`, so the index `α` is the weight; here `α = 0`. `T^+` is finite-dimensional of finite
   global dimension (Prop. 8.3 `fin-dim`, proof: for minuscule labels "`T^λ-mod` is a highest weight category. Any
   highest weight category with finitely many simples has finite homological dimension"). So KIHRT's category of perfect
   complexes `𝒞^{(ω,ω*)}_{per}` is `D^b(T^+) = per(T^+)` (graded). Its right Serre functor `𝔖`
   (`Hom(X, Y) ≅ D Hom(Y, 𝔖X)`, natural in both) is unique up to isomorphism: the Nakayama functor `D(T^+) ⊗^L_{T^+} −`.
   KIHRT's conventions: right modules; `(n)` is the internal shift; `[n]` is a homological shift written so that `κ[−n]`
   sits in *homological* degree `n`. In the proof of Prop. 7.11, `Tor_{2ρ^∨(λ)}` (Cor. 7.10, `LM`) is written
   `𝕂[−2ρ^∨(λ)]`. So KIHRT's `[−n]` is the cohomological shift `[n]` used here.
   (b) *Prop. 6.21 (`serre`).* "The right Serre functor of `𝒞^λ_per` is given by `𝔖 = ℜ𝔖′`". Here `ℜ = 𝔹_τ^2` is "the
   functor given by a full positive twist of the red strands" (`τ` = the half twist). For two red strands `τ = σ_1`, so
   `ℜ = 𝔹_{σ_1}∘𝔹_{σ_1}`, passing through `𝒞^{(ω*,ω)}`. `𝔖′` sends `M ∈ 𝒞^λ_α` to
   `M(−⟨α,α⟩ + Σ_i⟨λ_i,λ_i⟩)`. At `α = 0`, with `⟨ω*,ω*⟩ = ⟨ω,ω⟩` (`ω* = −w_0ω`, `w_0` an isometry):
   `𝔖′L_ω = L_ω(2⟨ω,ω⟩)`. Here `L_λ` is KIHRT's `L_co` for the pair `(λ, λ*)` (macro `\Lco` = `L_{\la}`), the cup.
   (c) *Prop. 7.11 (`Lco-bra`), applied twice.* "`𝔹_{σ_1}L_λ ≅ L_{λ*}[−2ρ^∨(λ)](−2⟨λ,ρ⟩−⟨λ,λ⟩)`": **one braiding sends the
   cup to the dual cup, shifted homologically by `2ρ^∨(λ)`.** For `λ = ω`: `2ρ^∨(ω) = N` (§2.0), and
   `2⟨ω,ρ⟩ = 2⟨ω,ρ^∨⟩ = N` (simply laced, roots of square length 2). So
   `𝔹_{σ_1}L_ω ≅ L_{ω*}[−N](−N − ⟨ω,ω⟩)`.
   For `λ = ω*` (so `λ* = ω`; `ρ^∨(ω*) = ρ^∨(ω)` and `⟨ω*,ρ⟩ = ⟨ω,ρ⟩` because `−w_0` fixes `ρ`, `ρ^∨`):
   `𝔹_{σ_1}L_{ω*} ≅ L_ω[−N](−N − ⟨ω,ω⟩)`.
   `𝔹_{σ_1} = − ⊗^L 𝔅_{σ_1}` (derived tensor product with a graded bimodule) is triangulated and commutes with `(n)`.
   Composing:
   `ℜL_ω = 𝔹_{σ_1}𝔹_{σ_1}L_ω ≅ L_ω[−2N](−2N − 2⟨ω,ω⟩)`.
   This is KIHRT's display after Def. 7.12, "`𝔹^2L_co = L_co[−4ρ^∨(λ)](−4⟨λ,ρ⟩−2⟨λ,λ⟩)`".
   (d) *Assembly (= KIHRT Thm. 8.11).* `𝔖L_ω = ℜ(𝔖′L_ω) = ℜ(L_ω(2⟨ω,ω⟩)) ≅ L_ω[−2N](−2N)` in KIHRT's conventions. The
   non-integral `⟨ω,ω⟩` (e.g. `1/2` for sl_2) cancels. In the cohomological convention of this file:
   **`𝔖L ≅ L[2N](−2N)`**, i.e. `H^{−2N}(𝔖L) ≅ L(−2N)` and `H^j(𝔖L) = 0` for `j ≠ −2N`. This is KIHRT Thm. 8.11
   (§"Functoriality"): "For a minuscule weights λ, we have a canonical isomorphism 𝔖L_co ≅ L_co(−4⟨λ,ρ⟩)[−4ρ^∨(λ)] …
   In particular, Ext^{4⟨λ,ρ⟩}(L_co, L_co) ≅ Hom(L_co, L_co)^*", with `4ρ^∨(ω) = 4⟨ω,ρ⟩ = 2N`. KIHRT's own proof of
   Thm. 8.11 is one line: "As we noted in the proof of `fin-dim`, `T^λ` has finite global dimension if the weights are
   minuscule. The result then follows immediately from Proposition `serre`". It leaves Prop. 7.11 implicit (R25 E1);
   (b)–(d) supply it. Minuscule enters through (a): `T^+` has finite global dimension, so `L ∈ 𝒞_per`, where Prop. 6.21
   applies. KIHRT before Prop. 6.21: `𝒞_per` "will contain all simple modules if and only if all `λ` are minuscule".
   Without it, `𝔖L` is not even defined.
   *Checks of the convention-independent parts.* The homological sign is forced: `𝔖L = D(T^+) ⊗^L_{T^+} L` has cohomology
   only in degrees `≤ 0`, so the shift must put `L` in cohomological degree `−2N`. It agrees with KIHRT's "in particular":
   `Hom(L, L) ≅ D Hom(L, 𝔖L) = D Ext^{2N}(L, L(−2N))`. KIHRT's `(n)` is not translated into this file's `⟨n⟩` here. We write
   `𝔖L ≅ L⟨a⟩[2N]` with `|a| = 2N`; Cor. 25.7 step 3 fixes the sign of `a` in Webster's positive normalisation. Only
   `i ≠ 2N ⇒ Ext^i = 0` and the module structure of `Ext^{2N}` are used below.
   (e) *Matching with the project's algebra and module.* The project's algebra at non-zero parameters is isomorphic to
   KIHRT's `T̃` (general `Q_{ij}`, nilHecke constant 1, red bigon `y^{λ^i}`) by a rescaling that fixes every `e(s)` (24
   §1.1). KIHRT's violating ideal (Def. 4.3: a black strand that is the leftmost strand at some slice) is `Γ_+` (§2.0).
   KIHRT's modules are right modules. `⋆` identifies right and left `T^+`-modules and the Serre functors. It sends KIHRT's
   `L_co` to a simple left module killed by `Γ_+ + Γ_-`, i.e. to `L` up to shift (Prop. 24.1). The reason: `L_co` is
   simple and killed by all `E_i`. Lemma 7.3 and its proof: "there is exactly one simple module over `T^{λ,λ*}_0` killed
   by all `E_i`". `E_iM = 0` for all `i` means `M e(i, κ) = 0` whenever a black strand lies right of the last red strand
   (proof of Lemma 7.3: `Hom(P^κ_i, L_co) = 0` for `κ(2) < 2ρ^∨(λ)`, "by adjunction" `E_iL_co = 0`).
   (f) *Ext into `T^+`.* For every `j`, by Serre duality and naturality in the second argument,
   `Ext^i_{T^+}(L, T^+⟨j⟩) = Hom(L, T^+⟨j⟩[i]) ≅ D Hom(T^+⟨j⟩[i], L⟨a⟩[2N]) = D H^{2N−i}(L)_{a−j}`, which
   vanishes for `i ≠ 2N`, and `⊕_j Ext^{2N}_{T^+}(L, T^+⟨j⟩) ≅ D(L)⟨c⟩` as right `T^+`-modules.
4. *Minimality and length.* By step 3 and Prop. 25.5, `Hom_A(P_•, A)` (cohomological degrees `0, …, ℓ`, `ℓ = ` the
   length of `P_•`) has cohomology only in degree `2N`, so it is a resolution of `R` by f.g. projective right modules; its
   components are radical because those of `P_•` are (minimality). If `ℓ > 2N`, the last map `Hom(P_{ℓ−1}, A) →
   Hom(P_ℓ, A)` would be surjective (no cohomology in degree `ℓ`) and radical, so `Hom(P_ℓ, A) = 0` by graded Nakayama,
   contradicting minimality; so `ℓ = 2N` (`pd L = 2N`). The shift: see the statement and Cor. 25.7. ∎

*What is used, exactly.*
(i) The basis theorem for `T̃` (Lemmas 25.1, 25.2).
(ii) `A → T^+` is a homological epimorphism [lit].
(iii) *[after R25 (E1)]* KIHRT (v3) Prop. 6.21 (`serre`), Prop. 7.11 (`Lco-bra`, twice), Def. 4.3/4.7, Lemma 7.3 and the
proof of Prop. 8.3 (`fin-dim`) [lit]; together these give Thm. 8.11 (step 3).
(iv) Prop. 25.5 [lit chain].
(v) Prop. 24.1 (the cup is the unique simple killed by `Γ_+ + Γ_-`), for `e_±L = 0` and `L^⊛ ≅ L⟨k⟩`.
No property of the brane, of the envelopes or of the gluing maps is used, and no computation. The computed normalisation
`k = 0` (E2) appears only in the relabelled parenthetical after the statement.
*Characteristic [after R25 (E5), recorded].* R25 notes that steps 1–4 do not use characteristic 0 as such; only Cor. 25.7
(positivity) does. The statement is nevertheless kept at characteristic 0, because input (ii) (24 Thm. 24.4, through the
geometric 1611.06541) and Prop. 25.5's base change were checked in 24 and here only for fields `κ ⊇ ℚ`.

### 2.7 Corollary 25.7 (linearity at every type)

**Corollary 25.7 [proved, from Thm. 25.6, Prop. 25.5, and 24's Thm. 24.2, Prop. 24.6, Prop. 24.19, Lemma 24.21].** For
every simply-laced `g` and minuscule `ω`, over a field of characteristic 0, the minimal graded projective resolution
`P_•` of the cup over `T̃^{(ω,ω*)}_{ω+ω*}` is finite of length `2N` and **linear at every type**: in the positive
normalisation of Theorem 24.2 (Webster 1611.06541 `cor:pos-grading`; every simple in degree 0, `L` included),
`P_T⟨j⟩` is a summand of `P_h` only if `j = h`. Moreover (CY) holds: `dim Ext^h(L, Y) = dim Ext^{2N−h}(Y, L⟨2N⟩)` for
every finite-dimensional graded `Y` (graded Ext, degree-0 maps).

*Proof (the Tor argument of 24 Lemma 24.21, written out; it does not use any ⋆-self-duality of the normalisation).*
1. `P_•` is finite (Prop. 25.5) and `Hom_A(P_•, A)` is a projective resolution of `R` placed in degree `2N` (Thm. 25.6).
   For finite-dimensional `Y`, `Hom_A(P_h, Y) = Hom_A(P_h, A) ⊗_A Y` (`P_h` f.g. projective), so
   `EXT^h(L, Y) ≅ Tor^A_{2N−h}(R, Y)` (graded spaces, grading by the degree of maps).
2. Graded tensor–Hom adjunction: `Tor_k(R, Y)^* ≅ EXT^k(Y, D(R))`, `D(R) = Hom_κ(R, κ)` a left module (duals of
   projective right modules are injective left modules). So `dim Ext^h(L, Y) = dim Ext^{2N−h}(Y, D(R))` in each degree.
3. `D(R) ≅ D(D(L)⟨c⟩) = L⟨−c⟩ =: L⟨m⟩`. Take `Y = L`, `h = 0`: `Ext^{2N}(L, L⟨m⟩) ≠ 0`. By Prop. 24.6 (linearity at the
   type of `L`, a theorem since `L ∈ Irr T^+`), in the positive normalisation with `L` in degree 0, `m = 2N`.
4. 24 Prop. 24.19 — positivity of the minimal resolutions of `L` and of `S` (Theorem 24.2), and only the dimension
   equalities of step 2 with `Y = S⟨j⟩` (R24b §2.1) — gives `j = h` at every simple `S`. ∎

*End terms [after R25; one line from (CY)].* For a minimal resolution, the multiplicity of `P_S⟨j⟩` in `P_h` is
`dim Ext^h(L, S⟨j⟩)` (24 Prop. 24.6 step 1; `End(S) = κ`). By (CY) with `h = 2N`:
`dim Ext^{2N}(L, S⟨j⟩) = dim Hom(S⟨j⟩, L⟨2N⟩)`, which is `1` if `S = L` and `j = 2N`, and `0` otherwise. With `h = 0`
it is `dim Hom(L, S⟨j⟩) = δ_{S,L}δ_{j,0}`. So **`P_{2N} = P_L⟨2N⟩` and `P_0 = P_L`**.

*Hypotheses, answered.* The statement concerns the **abstract** module `L` and its minimal resolution. It does **not**
need that the brane resolves `L` (which is computed only); nor Koszulity of `T̃`, nor (†b)_ξ, nor the geometric model of
23. *[After R25 (E2), confirmed by R25 §3.7]* Nor does it use the computed fact that `L` is one-dimensional at each cup
state, or the normalisation `L^⊛ ≅ L` in degree 0 (the parenthetical after Thm. 25.6). Steps 1–2 use only `D(R)`, a left
module, with no `⋆`. Step 3 uses `Ext^{2N}(L, L⟨m⟩) ≠ 0` with `L` in both arguments, which does not depend on how `L` is
normalised. Step 4 uses positivity and the dimension equalities. What it needs: Theorem 25.6's inputs (§2.6), positivity (Theorem 24.2, characteristic 0, [lit]) and Prop. 24.6 (for
the shift; KIHRT's explicit shift `4⟨ω,ρ⟩` gives the same). *Not used:* R24b's shorter route (24 Lemma 24.21's main proof
after R24b), which needs `Hom(P_T⟨j⟩, T̃)^⋆ ≅ P_{T^⋆}⟨−j⟩` with `T^⋆ = T` in the positive normalisation — expected (24
§3.1, property (S)), computed in three cases, not proved. *Consequences.* (a) With 21 Lemma 4.4 (= R21's Lemma R1),
the minimal resolution is the Koszul complex of `L`: `P_h = ⊕_T P_T ⊗ Ext^h(L, L_T)^*` with `(B^!)e_L = ⊕_T Ext^*(L,
L_T)` (24 Thm. 24.10, now in full, not only the diagonal part). (b) This includes the threshold cases `Λ⁴ℂ⁸` (97 301
types), `D_6` half-spin, `E_6` (50 604 types), `E_7` (15 302 509 types) — 24 §7's "extra types" are covered. (c) It is
**not** Koszulity of the algebra (resolutions of the other simples are not addressed).

### 2.8 Remarks

1. **Generality of the mechanism [proved].** Steps 1–2 of Theorem 25.6 use nothing about minuscule labels: *for any
   sequence of red labels `λ`, any weight space, and any `T̃^λ`-module `M` with `e_+M = 0 = e_-M` (i.e. a `T^0`-module: a
   finite-dimensional weight module of the Coulomb branch, KTWWY) and `pd_{T̃} M < ∞`, and whenever `T̃ → T^λ` is a
   homological epimorphism, `RHom_{T̃}(M, T̃) ≅ RHom_{T^λ}(M, T^λ)`* (Lemma 25.2 and Cor. 25.3 hold for every KLRW algebra).
   If moreover `T^λ` has finite global dimension, `Ext^i_{T^λ}(M, T^λ) ≅ D H^{−i}(𝔖M)` (Serre duality), i.e. the right side
   is governed by KIHRT's Serre functor `𝔖` (the full twist of the red strands, Prop. 6.21). Self-duality of the cup over `T̃` is thus the shadow, on the non-cyclotomic
   algebra, of `𝔖L_co ≅ L_co⟨−2N⟩[2N]` on the cyclotomic one — the "Calabi–Yau property of the cup" asked for in 24 §8.2(b).
2. **Why the statement is not formal [proved].** `T̃` is free of finite rank over the central ring `Z` of colour-symmetric
   dots, of Krull dimension `N` (the number of black strands). For a finite-dimensional module `M` with a projective
   resolution of length `ℓ ≤ N`, `Hom(P_•, T̃e(s))` is a complex of free graded modules over the polynomial ring of the
   dots at `s` (dimension `N`), of length `ℓ`, with finite-length homology (killed by `Z_+`); by the acyclicity lemma
   (Peskine–Szpiro; or R24b Lemma R1(b): the corner term `Tor_N` would sit in degree `> ℓ`) it is exact except at the
   end: **`Ext^i(M, T̃) = 0` for `i ≠ ℓ` automatically.** This applies to the standard modules `Δ_J` resolved by the
   envelopes (length `N`), so the concentration part of envelope duality (§1.4) is formal. For the cup `ℓ = 2N > N` and
   nothing formal applies (R24b §2.2: `T̃` is not a Gorenstein `Z`-order); Theorem 25.6 needs the cyclotomic input.
3. **Route (a) (structural, from the brane) [status].** It would need: (i) envelope duality `D(S_J) ≅ τ(S_{w_0J})` as
   complexes (Prop. 25.8 below: proved up to signs where 01 Thm. B.6 applies, signs a gauge computed); (ii) that the
   induced module maps of `τ^{-1}D(brane)` are non-zero; (iii) 20 Prop. 7.1's uniqueness of twisted complexes, which needs
   the vanishing of its ambiguity and obstruction groups — **computed for five branes only, not proved** (20 §4); and (iv)
   that the brane resolves `L` (computed). Route (b) needs none of these, so route (a) is not pursued as a proof. Conversely,
   Theorem 25.6 *implies* the duality of gluing maps at the level of twisted complexes: wherever the brane resolves `L` and
   (i) holds, `τ^{-1}D(brane)` is a twisted complex on the same envelopes, in the brane's order, resolving `L`; where 20's
   uniqueness applies it is gauge-equivalent to the brane.
4. **Route (c) (centre).** By Remark 2 a Koszul argument over `Z` alone gives the wrong degree (`N` instead of `2N`); the
   missing `N` comes from the cyclotomic quotient (KIHRT). Not pursued.
5. **Consequences for the data.** (a) [proved, given Thm. 25.6 and property (S) of 24 §3.1 (`L_T^⊛ ≅ L_T` up to shift,
   so `T^⋆ = T`) in the positive normalisation — (S) is computed in three cases, not proved] the multiplicity table of the
   minimal resolution is symmetric under `h ↦ 2N − h` (Ext polynomials palindromic about `t^N`), as R24b observed for 34
   / 143 / 124 types and 21 §13 for the 1120 types of sl_6 ω_3 (terms palindromic about `h = 9 = N`). (b) [proved, given
   that the dual complex is that of a resolution of `L`]
   `Ext^*_{T̃}(L, T̃e(t)) = 0` for every state `t` with a black strand outside `[W_L, W_R]` (Cor. 25.3) and for every
   state between the red strands that is not a cup state (since `D(L)e(t) = 0`): **the dual of any resolution of `L` has
   acyclic fibre at every non-cup state**, which is what §1 observes.

**Proposition 25.8 (envelope duality) [configurations and coefficients proved; diagrams proved where 01 Thm. B.6 applies;
signs computed].** Let `w` be a stack word with one red strand `W` (colour `k`), `C_w` its tree-formula cube (vertices
`I ⊆ {1, …, m}`), and `θ(w)` the word with colours `θ = −w_0` and red colour `θ(k)`. Then `τ := θ∘μ` maps the state `e_I`
of `w` to the state `e_{I^c}` of `θ(w)` (same slot order), and `τ⋆` maps the tree term of the configuration `(I; j, F)`
(target `J`) to `± ` the tree term of the configuration `(J^c; j, F)` of `θ(w)` (target `I^c`).
*Proof of what is proved.* (1) `pos_I(s) = ±s` and `μ` negates positions, so `τ(e_I) = e_{I^c}`. (2) `(J^c; j, F)` is a
configuration: `j ∈ J^c`, `a_p ∉ J^c`, `b_p ∈ J^c`, and its target is `(J^c ∖ ({j} ∪ {b_p})) ∪ {a_p} = I^c`; links and
blocks depend only on slots and colours, and `θ` preserves equality and adjacency, so admissibility and the trees agree.
(3) The connector `x_p` (a slot of the tree) lies in `I` iff it lies in `J^c` (`x_p ∈ {j} ∪ {a_q} ∪ {b_q}`), so the factor
`(−1)^{#{p : x_p ∈ I}}` agrees, and `∏ r_{c(p)}t_{c(p),c(x_p)}` agrees after relabelling the parameters by `θ`.
(4) `τ⋆(β(I; j, F))` is a reduced diagram (rotation by 180°) from `e_{J^c}` to `e_{I^c}` of the same bijection
`σ = ∏(a_p b_p)`, times the sign `(−1)^{#(same-colour black crossings)}` of `μ`; where 01 Thm. B.6 applies (no bad
triple: every colour at most twice, or cycle-free with multiplicities ≤ 3) it equals `β(J^c; j, F)`. (5) The Koszul signs
`κ` and the `μ`-signs: not proved to form a vertex gauge — **computed** (§1.4). For envelopes (two stacks, Koszul product,
`PROOFS.md` Prop. 6) `τ` exchanges the two stacks, so `D(S_J) ≅ τ(S_{J'})` with left word `J' = θ(P∖J)` read through the
order-reversing involution of the minuscule poset, i.e. `J' = w_0J`. ∎ (partial)

## L. Literature used, with what was checked

Two sub-readers read the arXiv TeX sources (session scratchpad, never executed); I re-read myself the statements marked (✓).
* **KIHRT, Webster arXiv:1309.3796** (✓ §6.2, Prop. 8.3, Thm. 8.11; *[after R25]* re-read by me in the **v3** TeX
  (12 Aug 2015), together with Def. 4.3, Def. 4.7, Lemma 7.3, Cor. 7.10, Prop. 7.11, Def. 7.12 and the display after it.
  Numbering from the v3 theorem counters; R25 found the same labels in v1). Def. 4.3: a black strand is *violating* if it
  is the leftmost strand at some slice; `T^λ = T̃^λ/K`. Modules are right modules; `(n)` internal, `[n]` homological shift
  (`κ[−n]` in homological degree `n`).
  Prop. 6.21 (`serre`): "The right Serre functor of 𝒞^λ_per is given by 𝔖 = ℜ𝔖′" *[typo `𝔑` corrected after R25 (E5)]*.
  Here `ℜ = 𝔹_τ^2` is the full positive twist of the red strands, and `𝔖′` is the internal shift
  `(−⟨α,α⟩ + Σ⟨λ_i,λ_i⟩)` on weight `α`. *[After R25 (E1):]* **Prop. 7.11 (`Lco-bra`):**
  "`𝔹_{σ_1}L_co ≅ L_{λ*}[−2ρ^∨(λ)](−2⟨λ,ρ⟩−⟨λ,λ⟩)`". After Def. 7.12: "`𝔹^2L_co = L_co[−4ρ^∨(λ)](−4⟨λ,ρ⟩−2⟨λ,λ⟩)`".
  Together with 6.21 at weight 0 this gives Thm. 8.11 (§2.6 step 3(b)–(d)); KIHRT's one-line proof of 8.11 leaves 7.11
  implicit. Prop. 8.3 (`fin-dim`), proof: for minuscule labels "T^λ-mod is a highest weight category. Any
  highest weight category with finitely many simples has finite homological dimension". Thm. 8.11 (§ Functoriality):
  "For a minuscule weights λ, we have a canonical isomorphism 𝔖L_co ≅ L_co(−4⟨λ,ρ⟩)[−4ρ^∨(λ)]. … In particular,
  Ext^{4⟨λ,ρ⟩}(L_co, L_co) ≅ Hom(L_co, L_co)^*" — for the cyclotomic `T^{(λ,λ*)}`, two red strands. Cor. 5.23
  (`tilde-SS`): `T̃^λ` is standardly stratified (CPS sense); no finite-global-dimension statement for `T̃` in KIHRT.
  No statement relating left induction and right coinduction for `T̃` (Lemma 25.2 is new as far as the readers found).
* **Webster arXiv:1611.06541.** Lemma 2.34 (`lem:E-filtration`): "The data above define a graded triangular basis";
  Lemma 2.36 (`lem:stratification`): `Ext^i_{A/I_{>β}}(M,N) ≅ Ext^i_A(M,N)` (via Brundan Lemma 7.4); `thm:steadied`. No
  global-dimension statement.
* **Brundan arXiv:2305.05122** (✓ §11; *[after R25]* re-read by me in the **v2** TeX of 3 Aug 2025). Lemma 11.1
  (`step`): pd of a `Δ`-layer of type λ `≤ ℓ(λ)` — with the change of rings, the route of Prop. 25.5 and 24 Lemma 24.23
  *[harmonised after R25 (E3)]*. Lemma 11.2 (`logs`): pd of a `Δ̄`-layer of type λ `≤ ℓ(λ) + d(λ)` if `A_λ` has
  finite graded global dimension `d(λ)` (its proof is Lemma 11.1 + that change of rings); Thm. 11.6 (`birdie`): unital, graded Noetherian on both sides, all `A_λ` of
  finite graded global dimension ⇒ finite graded global dimension. Lemma 7.2 (`previousl`): `Tor^A_m(1_iÂ, V) = 0` for
  `V` with a Δ-flag — the input of the homological epimorphism (24 Thm. 24.4, R24b). Standing assumption: `κ`
  algebraically closed.
* **Webster arXiv:2211.02099** (Coulomb branches II, §3; as reported): Lemma 3.5 asserts "if j = (j, j*), then the ring
  T̃^j has finite global dimension, so the simple L_0 has a finite length projective resolution", citing KIHRT Prop. 8.3,
  whose proof covers only the cyclotomic algebra. Def. 3.7 uses `∩ = ∪^*[−m](−m) = ∪^![m](m)` "by [KIHRT, Thm 8.11]" for
  the *cylindrical* algebra — the closest statement to Theorem 25.6 found; not for `T̃`, and justified there only by the
  cyclotomic theorem.
* **Lauda–Vazirani arXiv:0909.1810 Thm. 2.2** (as reported): for KLR algebras (no red strands)
  `Ind_{ν,η}(A ⊠ B) ≅ coInd_{η,ν}(B ⊠ A)` up to shift, by a "bump function" on the longest shuffle and a leading-term
  argument — the model for Lemma 25.2 (which adds red strands and uses a Bruhat filtration instead of their dimension
  count for finite-dimensional modules).
* **Stratifying ideals.** Cline–Parshall–Scott, Mem. AMS 591 (1996) Rmk. 2.1.2; Santana–Yudin arXiv:1409.5989 Prop. 2.3
  (finite-dimensional algebras); Hermann arXiv:1411.0836 (one direction); Lemma 25.4 is proved here for any ring.
* **Finite-type KLR algebras** have finite global dimension (Brundan–Kleshchev–McNamara arXiv:1210.6900, App.; Kato;
  McNamara) — not needed for the route of Prop. 25.5, which uses only the top stratum.
* Not found anywhere: a relative Calabi–Yau, Gorenstein or Serre-duality statement over the non-cyclotomic `T̃`; any
  statement that `RHom_{T̃}(L, T̃)` is concentrated in one degree.

## 3. Status

**Proved here (complete arguments). *[After R25:]* Refereed in R25 (`R25_referee.md`): no mathematical error, every
step checked line by line and every citation checked in the TeX; repairs E1–E5 (citations and labels) applied (REVISION
NOTES). Before that: one internal pre-referee read (no fatal error; repairs G1–G4 applied).**
* Lemma 25.1 (Bruhat support of products in the KLRW basis) — any KLRW algebra.
* **Lemma 25.2** (left induction ≅ right coinduction: `T̃e^i_L ≅ Hom_B(e^i_RT̃, B)` as left modules, twisted by an
  automorphism `φ` of `B` on the right) — any KLRW algebra, any colour.
* Cor. 25.3 (`Ext_{T̃}(M, T̃e(t)) = 0` for `e_-M = 0` and `t` with leftmost strand black; mirror statement).
* Lemma 25.4 (homological epimorphism `A → A/AeA` ⇒ `AeA` stratifying), any ring.
* **Theorem 25.6 (self-duality, Conjecture 24.22) for every minuscule pair**, characteristic 0, given the literature:
  *[after R25 (E1)]* KIHRT (v3) Prop. 6.21 (`serre`) and Prop. 7.11 (`Lco-bra`, applied twice), which give Thm. 8.11 by
  the bookkeeping of §2.6 step 3, and Prop. 8.3 (`fin-dim`, proof); the homological epimorphism `T̃ → T^+` (24 Thm.
  24.4); Prop. 25.5 (= 24 Lemma 24.23); the basis theorem for two red strands. Exact statement: §0.0. *[After R25 (E2):]*
  the normalisation `k = 0` (`L^⊛ ≅ L` in degree 0, so `R^⋆ ≅ L⟨−2N⟩`) is **computed** (support of `L`, 20 §5), not
  proved; `R^⋆ ≅ L^⊛⟨−2N⟩ ≅ L⟨k−2N⟩` is proved.
* **Corollary 25.7 (linearity of the cup's minimal resolution at every type) for every minuscule pair**, characteristic
  0, given in addition Theorem 24.2 (positivity, Webster) and Prop. 24.6; via the Tor argument of 24 Lemma 24.21 and Prop.
  24.19. Also `pd L = 2N`, `P_0 = P_L`, `P_{2N} = P_L⟨2N⟩`, and (CY). It does not use that the brane resolves `L`, nor
  the computed `k = 0` (R25 §3.7).
* Remark 2.8.1 (the mechanism for any red labels: `RHom_{T̃}(M, T̃) ≅ RHom_{T^λ}(M, T^λ)` for perfect `T^0`-modules `M`,
  given the homological epimorphism); Remark 2.8.2 (concentration in one degree is automatic for `pd ≤ N`; not for `L`).
* Prop. 25.8, parts (1)–(4): configurations, coefficients and diagrams of the dual envelope (diagrams where 01 Thm. B.6
  applies).

**Proved from the literature (a chain assembled here):** Prop. 25.5, `pd_{T̃} L < ∞` (Webster 1611.06541 Lemma 2.34 +
Brundan 2305.05122 Lemma 11.1 (`step`) + change of rings, i.e. Brundan Lemma 11.2 (`logs`) at `λ = 0` + KIHRT Prop. 8.3;
= 24 Lemma 24.23; *[route harmonised with 24 after R25 (E3)]*).

**Independent confirmations by the referee R25** *[recorded after R25; R25's code and logs (`checks/R25_*.py`,
`checks/R25_logs/`), not re-run by me]*.
* *Data-shape test* (R25 §5.1, `checks/R25_datashape.py`, log `checks/R25_logs/datashape.log`: ALL PASS). The stored
  minimal resolutions — sl_4 ω_2 (`top_A3_w2`, `N = 4`), sl_5 ω_2 (`top_A4_w2`, `N = 6`), D_4 ω_1 (`top_D4_w1`, `N = 6`)
  and all 1120 types of sl_6 ω_3 (`r8_types_A5_w3`, `N = 9`) — have exactly the shape of §0.0:
  * length `2N` (8 / 12 / 12 / 18);
  * a single top term `P_L⟨2N⟩`, of the type of `L`;
  * linear (sl_5 ω_2 and D_4 ω_1 after the known offsets `c_T = ±1` of a few types; sl_6 ω_3 in the self-dual
    normalisation);
  * symmetric `h ↔ 2N − h` type by type (34/34, 143/143, 124/124, 1120/1120). That symmetry is what Thm. 25.6 predicts
    given property (S).
  These tables are minimal models of the branes, so they are independent of the proof but not of the brane computations.
* *Independent exact implementation* (R25 §5.2, `checks/R25_tiled.py`, logs `checks/R25_logs/tiled_*.log`; no klrw).
  R25's own implementation of `T̃` for sl_n with red labels `(ω_1, ω_{n−1})` and one black strand of each colour
  `1, …, n−1` (`N = n − 1`):
  * `n = 2, 3, 4` at parameters 1 and random, over ℚ; `n = 5` (360 states) for the cup at parameters 1.
  * Minimal resolutions computed from scratch and certified by R24b's fibre criterion. (T1) Length `2N`, linear, top term
    one `P_L⟨2N⟩`, class-by-class symmetric.
  * (T2) `Ext^*(L, Ae(t)) = 0` at every state except `L`'s own, where `Ext^{2N} = ℚ⟨−2N⟩`: Theorem 25.6 at every state.
  * (T3) Cor. 25.3 in its general form, for every simple killed by `e_-` (resp. `e_+`), with a wrong-side control showing
    that the side matters.
  ALL PASS. *Limitation (R25):* these algebras have **no repeated colour**. They exercise the red-strand part of Lemma
  25.2 but not the same-colour dot corrections. Those are covered only by R25's hand check (`NH_2`), by
  `25_indcoind.py` (three repeated-colour algebras, 0 failures), and by R24b's independent code: `Ext(L, Ae(t)) = 0` at
  the 178 non-cup states of sl_4 ω_2 (colour 2 twice) and at 96 random states of D_4 ω_1.
* *"Does not prove too much"* (R25 §6). For sl_2 with labels `(2, 2)` (non-minuscule), KIHRT §8.2 ("The unknot for
  sl_2") shows that `Tor^{T^{(2,2)}}_i(L_co, L_co)` is non-zero for infinitely many `i`. I checked that the section and
  its resolution exist in the v3 TeX: the middle term reduces to `Tor` over `κ[y_1,y_2]/(y_1^2,y_2^2)`. Given the
  homological epimorphism `T̃ → T^{(2,2)}`, which is expected and not checked for label 2, this gives `pd_{T̃}L = ∞`, so
  the conclusion of Cor. 25.7 fails there. The argument breaks exactly where "minuscule" is used: Prop. 25.5 (KIHRT Prop.
  8.3) and step 3 (Prop. 6.21 needs `L ∈ 𝒞_per`; R25 also names Prop. 7.11 here). Lemmas 25.1–25.2 and Cor. 25.3 still hold there, and they
  claim no finiteness. R25 also checked the mechanism for several red strands (Remark 2.8.1; sl_2, labels `(1,1,1,1)`:
  concentration in degree `4`) and found no contradiction.

**Computed.**
* sl_4 ω_2 whole brane, all 180 states: the brane resolves `L`, its `⋆`-dual resolves `L⟨−8⟩` (mod p at parameters 1,
  over ℚ at random parameters) — a complete finite verification of (SD) for that brane.
* D_4 ω_1, D_4 ω_3, sl_5 ω_2 whole branes: all cup states (also at random parameters for D_4 ω_1, sl_5 ω_2) and 18
  random states each: as predicted. Larger branes: §1.2 table. *[After R25 (E4):]* sl_6 ω_2 (`N = 8`), one cup state,
  dual only: as predicted (`binom(8,k)` at internal degree `−16 + 2k`). D_5 ω_1 (`N = 8`), one cup state, dual only: as predicted (same pattern).
* Envelope duality `D(S_J) ≅ τ(S_{w_0J})`: fibre level at all states of sl_4 ω_2; chain level (signs a vertex gauge) in
  the cases of §1.4. Gluing maps: dual = brane's up to scalars at most components.
* Lemma 25.2's ingredients (closure of `M_rest`, Gram triangularity, `φ = id` on generators) in 3 small algebras
  (4 runs; `25_indcoind.py`), 0 failures. *[After R25:]* the D_4 case was killed twice by the watchdog (3 GB, 4 GB); see §2.2.

**Open / not done.**
* Prop. 25.8 part (5): that the Koszul and mirror signs form a vertex gauge in general (computed only). Not needed for
  Theorem 25.6.
* The literature inputs were read in the TeX by the sub-readers and, for KIHRT Thm. 8.11 / Prop. 8.3, Brundan §11, by me;
  *[after R25]* KIHRT v3 Prop. 6.21, Lemma 7.3, Prop. 7.11, Def. 7.12 and Brundan v2 Lemmas 11.1–11.3 re-read by the
  round-2 fixer, and all of them by R25. KIHRT's basis theorem for `T̃` (Prop. 4.16) and Webster's Lemma 2.34 data were
  not re-read by me (24, R24b and R25 did).
* `gl.dim T̃ < ∞` (stronger than Prop. 25.5): asserted by Webster 2211.02099 Lemma 3.5 with an inapplicable citation;
  not needed.
* Koszulity of `T̃` (other simples) remains open; so does the geometric model of 23.
* The whole-brane test for sl_6 ω_3 (10 240 projectives) was not run (estimated millions of klrw products per state);
  21 §13 has the numerical shadow (palindromic minimal model, envelope duality as reversed `h`-sequences).

**Failed attempts / not used.** Route (a) (structural, via 20's uniqueness) needs the vanishing of 20's obstruction groups,
computed only — superseded by route (b). Route (c) (Koszul over the centre) gives the wrong degree (`N`, Remark 2.8.2).
